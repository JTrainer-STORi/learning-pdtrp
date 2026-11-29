#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=revealed-main
#SBATCH --array=0-23%15
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=revealed-main.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
TRAINING_FAMILIES=(uniform-uniform skew-spatio-temporal-v2)
SEEDS=(0 1 2)
TASK=$SLURM_ARRAY_TASK_ID
SEED=${SEEDS[$((TASK % 3))]}
FAMILY=${TRAINING_FAMILIES[$((TASK / 3 % 2))]}
PROBLEM=${PROBLEMS[$((TASK / 6))]}

if [[ $FAMILY == skew-spatio-temporal-v2 ]]; then
    source experiments/revealed-ppo/run-main-table.sh --skew-spatio-temporal-v2
else
    source experiments/revealed-ppo/run-main-table.sh
fi
