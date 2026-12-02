#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=uniform-online
#SBATCH --array=1-12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0
#SBATCH --output=uniform-online.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

METHOD=online
SOLVE_SECONDS=(0.03 0.1 1 5)
source experiments/revealed-ppo/select-uniform-baseline-case.sh

exec srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python -u evaluate_online_ortools.py \
    "${EVAL_ARGS[@]}" --service-times-mean 3 --service-times-var 5 \
    --solve-seconds "${SOLVE_SECONDS[@]}" --output "$OUT"
