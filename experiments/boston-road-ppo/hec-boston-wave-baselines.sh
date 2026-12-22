#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=boston-wave-baselines
#SBATCH --array=1-144
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=boston-wave-baselines.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
TEST_ARMS=(profiled shuffled shifted)
NUM_SAMPLES=16
SHARDS=$((192 / NUM_SAMPLES))
TASK=$((SLURM_ARRAY_TASK_ID - 1))
CELL=$((TASK / SHARDS))
PROBLEM=${PROBLEMS[CELL / 3]}
TEST_ARM=${TEST_ARMS[CELL % 3]}
OFFSET=$((TASK % SHARDS * NUM_SAMPLES))
SCRIPT=experiments/boston-road-ppo/benchmarks.py
ROOT="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID"
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

sha256sum --check experiments/boston-road-ppo/pool.sha256
# Run the other baselines once, with the longer online route available to seed the oracle.
srun --cpu-bind=cores python -u "$SCRIPT" online-ortools --arrival-pattern district-waves \
    --problem "$PROBLEM" --test-arm "$TEST_ARM" --offset "$OFFSET" --num-samples "$NUM_SAMPLES" \
    --online-time-ms 1000 --online-no-improvement-ms 1000 \
    --out "$ROOT/solve-1000ms/$PROBLEM/$TEST_ARM/offset-$OFFSET.csv"

srun --cpu-bind=cores python -u "$SCRIPT" classical --arrival-pattern district-waves \
    --problem "$PROBLEM" --test-arm "$TEST_ARM" --offset "$OFFSET" --num-samples "$NUM_SAMPLES" \
    --online-time-ms 5000 --online-no-improvement-ms 5000 --static-no-improvement-ms 60000 \
    --out "$ROOT/solve-5000ms/$PROBLEM/$TEST_ARM/offset-$OFFSET.csv"
