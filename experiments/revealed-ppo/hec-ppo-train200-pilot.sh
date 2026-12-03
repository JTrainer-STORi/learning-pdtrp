#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=ppo-train200-pilot
#SBATCH --array=1-2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=ppo-train200-pilot.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

PROBLEMS=(pdtrp pdctrptw)
PROBLEM=${PROBLEMS[$((SLURM_ARRAY_TASK_ID - 1))]}
SEED=0
CUSTOMERS=200
HORIZON=40
TEST_FAMILIES=(uniform-uniform)
TEST_ROOT="artifacts/revealed-ppo/train-200/$SLURM_ARRAY_JOB_ID/$PROBLEM/seed-$SEED/test"
TEST_SEED=26416
TEST_CHECKSUMS=
MILESTONES=(5 10 20)
export N_EPOCHS=20 EPOCH_SIZE=3200 BATCH_SIZE=64

source experiments/revealed-ppo/run-ppo-train-large.sh
