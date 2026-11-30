#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=seed20-oracle-seeded
#SBATCH --array=1-24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0
#SBATCH --output=seed20-oracle-seeded.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

PROBLEMS=(pdtrp pdctrp)
ONLINE_JOBS=(25958837 25989872)
CUSTOMER_COUNTS=(50 100)
LOCATIONS=(uniform-uniform ortec-locations)
DODS=(0.2 0.5 0.8)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
PROBLEM=${PROBLEMS[$((TASK / 12))]}
ONLINE_JOB=${ONLINE_JOBS[$((TASK / 12))]}
N=${CUSTOMER_COUNTS[$((TASK / 6 % 2))]}
LOCATION=${LOCATIONS[$((TASK / 3 % 2))]}
DOD=${DODS[$((TASK % 3))]}
HORIZON=$((N / 5))
NAME="${PROBLEM}${N}-dod${DOD}-th${HORIZON}-seed20"
DATASET="$PWD/datasets/$LOCATION/$NAME.txt"
ONLINE="$PWD/results/online-ortools/$ONLINE_JOB"
OUTPUT="$PWD/results/oracle-online-seeded/$SLURM_ARRAY_JOB_ID/$LOCATION/$NAME"
PATIENCE_MS=60000
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

mkdir -p "$OUTPUT"
sha256sum "$DATASET" > "$OUTPUT/input.sha256"
git rev-parse HEAD > "$OUTPUT/git-revision.txt"
lscpu > "$OUTPUT/cpu.txt"
echo "Oracle on $LOCATION/$NAME using online array $ONLINE_JOB"

exec srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python -u evaluate_clairvoyant_ortools.py \
    --problem "$PROBLEM" --dataset "$DATASET" --num-samples 100 --offset 0 \
    --speed 4 --time-horizon "$HORIZON" --latest-end 2 --static-no-improvement-ms "$PATIENCE_MS" \
    --online-seed-results "$ONLINE/budget-1s/$LOCATION/$NAME/solve-1s" \
    --online-seed-results "$ONLINE/budget-5s/$LOCATION/$NAME/solve-5s" \
    --output "$OUTPUT"
