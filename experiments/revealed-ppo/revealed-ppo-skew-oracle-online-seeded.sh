#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=skew-oracle-seeded
#SBATCH --array=1-12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0
#SBATCH --output=skew-oracle-seeded.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

PROBLEMS=(pdtrp pdctrp)
PATTERNS=(intact shuffled-calls)
SUFFIXES=("" ".shuffled-calls")
DODS=(0.2 0.5 0.8)
ONLINE_BUDGETS=(0.03 0.1 1 5)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
PROBLEM=${PROBLEMS[$((TASK / 6))]}
PATTERN_INDEX=$((TASK / 3 % 2))
DOD=${DODS[$((TASK % 3))]}
CELL="$PROBLEM/${PATTERNS[$PATTERN_INDEX]}/dod-$DOD"
TEST="$PWD/artifacts/revealed-ppo/data/main-table-26414/test/$PROBLEM"
DATASET="$TEST/skew-spatio-temporal-v2/${PROBLEM}50-dod$DOD-th10-seed26414${SUFFIXES[$PATTERN_INDEX]}.txt"
RESULTS="$PWD/artifacts/revealed-ppo/skew-baselines"
OUTPUT="$RESULTS/$SLURM_ARRAY_JOB_ID/oracle-online-seeded/$CELL"
PATIENCE_MS=60000
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

(cd "$TEST" && sha256sum -c --quiet inputs.sha256)
ONLINE_JOB=0
SEED_ARGS=()
shopt -s nullglob
for ONLINE_ROOT in "$RESULTS"/*/online; do
    JOB_DIR=${ONLINE_ROOT%/online}
    JOB=${JOB_DIR##*/}
    if [[ ! "$JOB" =~ ^[1-9][0-9]*$ ]] || ((JOB <= ONLINE_JOB)); then
        continue
    fi
    CANDIDATES=()
    for BUDGET in "${ONLINE_BUDGETS[@]}"; do
        SOURCE="$ONLINE_ROOT/$CELL/solve-${BUDGET}s"
        if [[ ! -s "$SOURCE/samples.csv" || ! -s "$SOURCE/summary.json" ]]; then
            break
        fi
        CANDIDATES+=(--online-seed-results "$SOURCE")
    done
    if ((${#CANDIDATES[@]} == 2 * ${#ONLINE_BUDGETS[@]})); then
        ONLINE_JOB=$JOB
        SEED_ARGS=("${CANDIDATES[@]}")
    fi
done
if ((ONLINE_JOB == 0)); then
    echo "No completed skew-online result for $CELL. Run sbatch revealed-ppo-skew-online.sh if needed." >&2
    exit 1
fi

mkdir -p "$OUTPUT"
sha256sum "$DATASET" > "$OUTPUT/input.sha256"
git rev-parse HEAD > "$OUTPUT/git-revision.txt"
lscpu > "$OUTPUT/cpu.txt"
echo "Oracle on $CELL using online array $ONLINE_JOB"

exec srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python -u evaluate_clairvoyant_ortools.py \
    --problem "$PROBLEM" --dataset "$DATASET" --num-samples 100 --offset 0 \
    --speed 4 --time-horizon 10 --latest-end 2 --static-no-improvement-ms "$PATIENCE_MS" \
    "${SEED_ARGS[@]}" --output "$OUTPUT"
