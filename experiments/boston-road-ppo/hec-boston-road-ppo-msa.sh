#!/bin/bash
#SBATCH --partition=astro
#SBATCH --job-name=boston-ppo-msa
#SBATCH --array=1-288
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=boston-ppo-msa.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
TRAIN_ARMS=(profiled shuffled)
TEST_ARMS=(profiled shuffled shifted)
SEEDS=(0 1 2)
NUM_SAMPLES=48
SHARDS=$((192 / NUM_SAMPLES))
TASK=$((SLURM_ARRAY_TASK_ID - 1))
CELL=$((TASK / SHARDS))
CHECKPOINT_INDEX=$((CELL / 3))
PROBLEM=${PROBLEMS[CHECKPOINT_INDEX / 6]}
TRAIN_ARM=${TRAIN_ARMS[CHECKPOINT_INDEX % 6 / 3]}
SEED=${SEEDS[CHECKPOINT_INDEX % 3]}
TEST_ARM=${TEST_ARMS[CELL % 3]}
OFFSET=$((TASK % SHARDS * NUM_SAMPLES))
TAG="$TRAIN_ARM-seed$SEED"
SCRIPT=experiments/boston-road-ppo/benchmarks.py
HEC=artifacts/road-networks/boston/ppo/hec
ROOT="$HEC/$SLURM_ARRAY_JOB_ID"
if [[ $PROBLEM == pdtrp ]]; then
    CASE="$HEC/27036870/epoch-200/$TAG"
else
    CASE="$HEC/27039488/$PROBLEM/epoch-200/$TAG"
fi
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

sha256sum --check experiments/boston-road-ppo/pool.sha256
CHECKPOINTS=("$CASE"/models/*/*/epoch-199.pt)
if (( ${#CHECKPOINTS[@]} != 1 )); then
    printf 'Expected one epoch-199.pt checkpoint under %s/models\n' "$CASE" >&2
    exit 1
fi
srun --cpu-bind=cores python -u "$SCRIPT" ppo-msa --problem "$PROBLEM" --test-arm "$TEST_ARM" \
    --offset "$OFFSET" --num-samples "$NUM_SAMPLES" --scenarios 20 --candidates 3 \
    --priors profiled shuffled --device cuda --checkpoint "${CHECKPOINTS[0]}" --archive "$CASE/test.csv" \
    --out "$ROOT/$PROBLEM/$TAG/$TEST_ARM/offset-$OFFSET.csv"
