#!/bin/bash
#SBATCH --partition=astro
#SBATCH --job-name=boston-road-ppo
#SBATCH --array=1-6%3
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=boston-road-ppo.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

ARMS=(profiled profiled profiled shuffled shuffled shuffled)
SEEDS=(0 1 2 0 1 2)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
ARM=${ARMS[TASK]}
SEED=${SEEDS[TASK]}
POOL=artifacts/road-networks/boston/ppo/boston-road-pool.npz
SCRIPT=experiments/boston-road-ppo/experiment.py
CASE="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID/$ARM-seed$SEED"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BASELINE=()
if [[ $ARM == profiled && $SEED == 0 ]]; then
    BASELINE=(--with-nearest)
fi

if [[ ! -r $POOL ]]; then
    printf 'Missing or unreadable Boston road pool at %s/%s\n' "$PWD" "$POOL" >&2
    printf 'Upload boston-road-pool.npz to that path before submitting the array again.\n' >&2
    exit 1
fi
sha256sum --check experiments/boston-road-ppo/pool.sha256
srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" --device cuda train \
    --arm "$ARM" --seed "$SEED" --epochs 40 --epoch-size 3200 --batch-size 64 \
    --val-size 48 --val-every 5 --width 128 --updates 4 --out "$CASE/models"

CHECKPOINTS=("$CASE"/models/*/*/best-validation.pth)
if (( ${#CHECKPOINTS[@]} != 1 )); then
    echo "Expected one validation-selected checkpoint under $CASE/models" >&2
    exit 1
fi
srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" evaluate \
    --checkpoint "${CHECKPOINTS[0]}" --test-size 192 --out "$CASE/test.csv" "${BASELINE[@]}"
