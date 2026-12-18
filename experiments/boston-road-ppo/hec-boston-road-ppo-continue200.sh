#!/bin/bash
#SBATCH --partition=astro
#SBATCH --job-name=boston-ppo-200
#SBATCH --array=1-6
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=boston-ppo-200.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

ARMS=(profiled profiled profiled shuffled shuffled shuffled)
SEEDS=(0 1 2 0 1 2)
MILESTONES=(160 200)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
ARM=${ARMS[TASK]}
SEED=${SEEDS[TASK]}
TAG="$ARM-seed$SEED"
ROOT=artifacts/road-networks/boston/ppo/hec
SOURCE="$ROOT/27035378/epoch-120/$TAG"
RESULT="$ROOT/$SLURM_ARRAY_JOB_ID"
SCRIPT=experiments/boston-road-ppo/experiment.py
POOL=artifacts/road-networks/boston/ppo/boston-road-pool.npz
COMPLETED=120
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
BASELINE=()
if [[ $ARM == profiled && $SEED == 0 ]]; then
    BASELINE=(--with-nearest)
fi

sha256sum --check experiments/boston-road-ppo/pool.sha256
awk -v prefix="$SOURCE/" 'index($2, prefix) == 1' experiments/boston-road-ppo/resume-27035378.sha256 |
    sha256sum --check -
CHECKPOINTS=("$SOURCE"/models/*/*/epoch-119.pt)
if (( ${#CHECKPOINTS[@]} != 1 )); then
    printf 'Expected one epoch-119.pt checkpoint under %s/models\n' "$SOURCE" >&2
    exit 1
fi
CHECKPOINT=${CHECKPOINTS[0]}

for TOTAL in "${MILESTONES[@]}"; do
    CASE="$RESULT/epoch-$TOTAL/$TAG"
    srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" --device cuda train \
        --arm "$ARM" --seed "$SEED" --epochs "$((TOTAL - COMPLETED))" --epoch-size 3200 --batch-size 64 \
        --val-size 48 --val-every 5 --width 128 --updates 4 --resume "$CHECKPOINT" --out "$CASE/models"

    CHECKPOINTS=("$CASE"/models/*/*/epoch-"$((TOTAL - 1))".pt)
    if (( ${#CHECKPOINTS[@]} != 1 )); then
        printf 'Expected one epoch-%s.pt checkpoint under %s/models\n' "$((TOTAL - 1))" "$CASE" >&2
        exit 1
    fi
    CHECKPOINT=${CHECKPOINTS[0]}
    srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" evaluate \
        --checkpoint "$CHECKPOINT" --test-size 192 --out "$CASE/test.csv" "${BASELINE[@]}"
    COMPLETED=$TOTAL
done
