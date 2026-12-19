#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --job-name=boston-msa-k10-5s
#SBATCH --array=1-72
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=11
#SBATCH --mem-per-cpu=2G
#SBATCH --time=04:00:00
#SBATCH --output=boston-msa-k10-5s.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

SCENARIOS=10
SOLVER_TIME_MS=5000
source experiments/boston-road-ppo/run-road-msa-budget.sh
