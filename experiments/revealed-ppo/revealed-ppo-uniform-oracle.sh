#!/bin/bash
#SBATCH --partition=serial
#SBATCH --job-name=uniform-oracle
#SBATCH --array=1-12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=0
#SBATCH --output=uniform-oracle.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

METHOD=oracle
PATIENCE_MS=60000
ONLINE_BUDGETS=(0.03 0.1 1 5)
source experiments/revealed-ppo/select-uniform-baseline-case.sh

SEED_ARGS=()
if [[ $PROBLEM == pdtrp || $PROBLEM == pdctrp ]]; then
    # Use the newest online array with all four budgets present for this cell.
    ONLINE_JOB=0
    shopt -s nullglob
    for ONLINE_ROOT in "$RESULTS"/*/online; do
        JOB_DIR=${ONLINE_ROOT%/online}
        JOB=${JOB_DIR##*/}
        if [[ ! $JOB =~ ^[1-9][0-9]*$ ]] || ((JOB <= ONLINE_JOB)); then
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
        echo "No completed uniform-online result for $CELL. Wait for revealed-ppo-uniform-online.sh to finish." >&2
        exit 1
    fi
    echo "Using online array $ONLINE_JOB for oracle start routes"
fi

exec srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores python -u evaluate_clairvoyant_ortools.py \
    "${EVAL_ARGS[@]}" --static-no-improvement-ms "$PATIENCE_MS" "${SEED_ARGS[@]}" --output "$OUT"
