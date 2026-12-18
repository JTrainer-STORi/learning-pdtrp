#!/bin/bash
#SBATCH --partition=astro
#SBATCH --job-name=boston-ppo-variants
#SBATCH --array=1-18
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=boston-ppo-variants.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

PROBLEMS=(pdctrp pdtrptw pdctrptw)
ARMS=(profiled shuffled)
SEEDS=(0 1 2)
MILESTONES=(40 120 200)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
N_SEEDS=${#SEEDS[@]}
N_CASES=$((${#ARMS[@]} * N_SEEDS))
PROBLEM=${PROBLEMS[TASK / N_CASES]}
ARM=${ARMS[TASK % N_CASES / N_SEEDS]}
SEED=${SEEDS[TASK % N_SEEDS]}
ROOT="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID/$PROBLEM"
POOL=artifacts/road-networks/boston/ppo/boston-road-pool.npz
SCRIPT=experiments/boston-road-ppo/experiment.py
COMPLETED=0
RESUME=()
BASELINE=()
if [[ $ARM == profiled && $SEED == 0 ]]; then
    BASELINE=(--with-nearest)
fi
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

sha256sum --check experiments/boston-road-ppo/pool.sha256
for TOTAL in "${MILESTONES[@]}"; do
    CASE="$ROOT/epoch-$TOTAL/$ARM-seed$SEED"
    srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" --device cuda train \
        --problem "$PROBLEM" --arm "$ARM" --seed "$SEED" --epochs "$((TOTAL - COMPLETED))" \
        --epoch-size 3200 --batch-size 64 --val-size 48 --val-every 5 --width 128 --updates 4 \
        --out "$CASE/models" "${RESUME[@]}"

    CHECKPOINTS=("$CASE"/models/*/*/epoch-"$((TOTAL - 1))".pt)
    if (( ${#CHECKPOINTS[@]} != 1 )); then
        printf 'Expected one epoch-%s.pt checkpoint under %s/models\n' "$((TOTAL - 1))" "$CASE" >&2
        exit 1
    fi
    CHECKPOINT=${CHECKPOINTS[0]}
    srun --cpu-bind=cores python -u "$SCRIPT" --pool "$POOL" evaluate \
        --checkpoint "$CHECKPOINT" --test-size 192 --out "$CASE/test.csv" "${BASELINE[@]}"
    RESUME=(--resume "$CHECKPOINT")
    COMPLETED=$TOTAL
done
