#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=larsen-oracle
#SBATCH --array=1-231%32
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=03:00:00
#SBATCH --output=larsen-oracle.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

source experiments/revealed-ppo/larsen-cases.sh
larsen_cell
OUT="$CELL/oracle/$SLURM_ARRAY_JOB_ID"
export OMP_NUM_THREADS=1

verify_larsen_files "$DOD.txt"
exec srun --cpu-bind=cores python -u evaluate_clairvoyant_ortools.py \
    --problem "$PROBLEM" --dataset "$DATASET" --num-samples 25 \
    --speed 4 --time-horizon 8 --latest-end 2 \
    --static-no-improvement-ms 60000 --static-time-ms 180000 --output "$OUT"
