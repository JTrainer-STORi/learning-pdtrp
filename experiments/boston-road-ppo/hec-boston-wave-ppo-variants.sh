#!/bin/bash
#SBATCH --partition=astro
#SBATCH --job-name=boston-wave-variants
#SBATCH --array=1-18
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=boston-wave-variants.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

PROBLEMS=(pdctrp pdtrptw pdctrptw)
ARMS=(profiled profiled profiled shuffled shuffled shuffled)
SEEDS=(0 1 2 0 1 2)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
RUNS_PER_PROBLEM=${#ARMS[@]}
PROBLEM=${PROBLEMS[TASK / RUNS_PER_PROBLEM]}
RUN=$((TASK % RUNS_PER_PROBLEM))
ARM=${ARMS[RUN]}
SEED=${SEEDS[RUN]}
EPOCHS=200
SCRIPT=experiments/boston-road-ppo/experiment.py
POOL=artifacts/road-networks/boston/ppo/boston-road-pool.npz
CASE="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID/$PROBLEM/$ARM-seed$SEED"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# Score nearest neighbour and applicable window lookahead once per problem.
BASELINE=()
if [[ $ARM == profiled && $SEED == 0 ]]; then
    BASELINE=(--with-nearest)
fi

sha256sum --check experiments/boston-road-ppo/pool.sha256
srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" --device cuda train \
    --problem "$PROBLEM" --arrival-pattern district-waves --arm "$ARM" --seed "$SEED" \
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
