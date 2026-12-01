#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=larsen-online
#SBATCH --array=1-231%32
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=08:00:00
#SBATCH --output=larsen-online.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

source experiments/revealed-ppo/larsen-cases.sh
larsen_cell
HEURISTICS=(nearest_neighbour first_come_first_served)
if [[ $PROBLEM != pdtrp ]]; then HEURISTICS+=(earliest_deadline); fi
SOLVE_SECONDS=(0.03 0.1 1 5)
ARGS=(--problem "$PROBLEM" --dataset "$DATASET" --speed 4 --time-horizon 8 --latest-end 2)
OUT="$CELL/online/$SLURM_ARRAY_JOB_ID"
export OMP_NUM_THREADS=1

verify_larsen_files "$DOD.txt"
for METHOD in "${HEURISTICS[@]}"; do
    srun --cpu-bind=cores python -u evaluate_model_free.py "${ARGS[@]}" \
        --method "$METHOD" --num-samples 100 --output "$OUT/$METHOD"
done
srun --cpu-bind=cores python -u evaluate_online_ortools.py "${ARGS[@]}" \
    --num-samples 25 --service-times-mean 3 --service-times-var 5 \
    --solve-seconds "${SOLVE_SECONDS[@]}" --output "$OUT/ortools"
