#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --job-name=skew-msa-k10-5s
#SBATCH --array=0-23%8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=11
#SBATCH --mem-per-cpu=2G
#SBATCH --time=0
#SBATCH --output=skew-msa-k10-5s.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

METHOD=msa-k10-5s
SCENARIOS=10
SOLVE_SECONDS=5
source experiments/revealed-ppo/run-skew-msa.sh
