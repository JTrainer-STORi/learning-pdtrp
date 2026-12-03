#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=ppo-train100
#SBATCH --array=1-12%6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=24:00:00
#SBATCH --output=ppo-train100.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
SEEDS=(0 1 2)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
PROBLEM=${PROBLEMS[$((TASK / ${#SEEDS[@]}))]}
SEED=${SEEDS[$((TASK % ${#SEEDS[@]}))]}
CUSTOMERS=100
HORIZON=20
TEST_FAMILIES=(uniform-uniform ortec-locations)
TEST_ROOT=datasets
TEST_SEED=20
TEST_CHECKSUMS=experiments/revealed-ppo/seed20-test100.sha256
MILESTONES=(20 50 100)
export N_EPOCHS=100 EPOCH_SIZE=6400 BATCH_SIZE=128

source experiments/revealed-ppo/run-ppo-train-large.sh
