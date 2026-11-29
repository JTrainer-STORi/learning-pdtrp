#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=skew-oracle
#SBATCH --array=0-23
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0
#SBATCH --output=skew-oracle.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

METHOD=oracle
PATIENCE_MS=60000
source experiments/revealed-ppo/select-skew-baseline-case.sh

exec srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python -u evaluate_clairvoyant_ortools.py \
    "${EVAL_ARGS[@]}" --static-no-improvement-ms "$PATIENCE_MS" --output "$OUT"
