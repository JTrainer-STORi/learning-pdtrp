#!/bin/bash
#SBATCH --partition=parallel
#SBATCH --job-name=larsen-msa
#SBATCH --array=1-231%10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=12G
#SBATCH --time=04:00:00
#SBATCH --output=larsen-msa.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

source experiments/revealed-ppo/larsen-cases.sh
larsen_cell
OUT="$CELL/msa/$SLURM_ARRAY_JOB_ID"
export OMP_NUM_THREADS=1

verify_larsen_files "$DOD.txt"
exec srun --cpu-bind=cores python -u evaluate_msa_ortools.py \
    --problem "$PROBLEM" --dataset "$DATASET" --num-samples 25 \
    --larsen-scenario "$SCENARIO" --scenarios 10 --workers 10 --seed 0 \
    --speed 4 --time-horizon 8 --latest-end 2 --service-times-mean 3 --service-times-var 5 \
    --solve-seconds 1 --output "$OUT/results.json"
