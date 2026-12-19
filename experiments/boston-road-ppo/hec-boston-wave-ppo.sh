#!/bin/bash
#SBATCH --partition=astro
#SBATCH --job-name=boston-wave-ppo
#SBATCH --array=1-6
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=boston-wave-ppo.%A_%a.out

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
EPOCHS=200
SCRIPT=experiments/boston-road-ppo/experiment.py
POOL=artifacts/road-networks/boston/ppo/boston-road-pool.npz
CASE="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID/$ARM-seed$SEED"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# All six policies share the same test days. Score nearest neighbour once.
BASELINE=()
if [[ $ARM == profiled && $SEED == 0 ]]; then
    BASELINE=(--with-nearest)
fi

sha256sum --check experiments/boston-road-ppo/pool.sha256
srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" --device cuda train \
    --problem pdtrp --arrival-pattern district-waves --arm "$ARM" --seed "$SEED" \
    --epochs "$EPOCHS" --epoch-size 3200 --batch-size 64 --width 128 --updates 4 \
    --val-size 48 --val-every 5 --out "$CASE/models"

# Compare final policies at equal training budgets.
CHECKPOINTS=("$CASE"/models/*/*/epoch-"$((EPOCHS - 1))".pt)
if (( ${#CHECKPOINTS[@]} != 1 )); then
    echo "Expected one final checkpoint under $CASE/models" >&2
    exit 1
fi
srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" --device cpu evaluate \
    --arrival-pattern district-waves --checkpoint "${CHECKPOINTS[0]}" --test-size 192 \
    --save-routes --out "$CASE/test.csv" "${BASELINE[@]}"
