#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --job-name=boston-wave-msa-k20-1s
#SBATCH --array=1-72
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=21
#SBATCH --mem-per-cpu=2G
#SBATCH --output=boston-wave-msa-k20-1s.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

SCENARIOS=20
SOLVER_TIME_MS=1000
ARRIVAL_PATTERN=district-waves
source experiments/boston-road-ppo/run-road-msa-budget.sh
