#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --job-name=uniform-msa-k20-1s
#SBATCH --array=1-12%4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=21
#SBATCH --mem-per-cpu=2G
#SBATCH --time=0
#SBATCH --output=uniform-msa-k20-1s.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

METHOD=msa-k20-1s
SCENARIOS=20
SOLVE_SECONDS=1
source experiments/revealed-ppo/run-uniform-msa.sh
