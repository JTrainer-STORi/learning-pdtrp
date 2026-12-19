#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=boston-online-budget
#SBATCH --array=1-48
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=boston-online-budget.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

PROBLEMS=(pdtrptw pdctrptw)
TEST_ARMS=(profiled shuffled shifted)
BUDGETS_MS=(1000 5000)
SAMPLES_PER_TASK=12
SHARDS=$((48 / SAMPLES_PER_TASK))
TASK=$((SLURM_ARRAY_TASK_ID - 1))
CELL=$((TASK / SHARDS))
PROBLEM=${PROBLEMS[CELL / 6]}
TEST_ARM=${TEST_ARMS[CELL / 2 % 3]}
BUDGET_MS=${BUDGETS_MS[CELL % 2]}
OFFSET=$((TASK % SHARDS * SAMPLES_PER_TASK))
ROOT="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID"
SCRIPT=experiments/boston-road-ppo/benchmarks.py
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

sha256sum --check experiments/boston-road-ppo/pool.sha256
srun --cpu-bind=cores python -u "$SCRIPT" online-ortools --problem "$PROBLEM" --test-arm "$TEST_ARM" \
    --offset "$OFFSET" --num-samples "$SAMPLES_PER_TASK" \
    --online-time-ms "$BUDGET_MS" --online-no-improvement-ms "$BUDGET_MS" \
    --out "$ROOT/solve-${BUDGET_MS}ms/$PROBLEM/$TEST_ARM/offset-$OFFSET.csv"
