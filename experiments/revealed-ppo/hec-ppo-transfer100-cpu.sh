#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=ppo-transfer100-cpu
#SBATCH --array=1-576%48
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=ppo-transfer100-cpu.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

DEVICE=cpu
source experiments/revealed-ppo/run-ppo-transfer100.sh
