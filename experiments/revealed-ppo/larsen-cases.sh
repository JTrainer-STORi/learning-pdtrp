# Shared case order and frozen input checks for the Larsen follow-up.
LARSEN_PROBLEMS=(pdtrp pdtrp pdtrp pdtrptw pdtrptw pdtrptw pdtrptw pdctrptw pdctrptw pdctrptw pdctrptw)
LARSEN_SCENARIOS=(5-A 5-B 5-C 7-A-narrow 7-A-wide 7-B-narrow 7-B-wide 7-A-narrow 7-A-wide 7-B-narrow 7-B-wide)
LARSEN_DATA="$PWD/artifacts/revealed-ppo/larsen/26592592"
LARSEN_HASHES="$PWD/experiments/revealed-ppo/larsen-26592592.sha256"
LARSEN_RESULTS="$PWD/artifacts/revealed-ppo/larsen-followup-26592592"

larsen_case() {
    local index=$1
    PROBLEM=${LARSEN_PROBLEMS[$index]}
    SCENARIO=${LARSEN_SCENARIOS[$index]}
    TEST_PATH="$PROBLEM/$SCENARIO/attempt-0/test"
    TEST="$LARSEN_DATA/$TEST_PATH"
}

larsen_cell() {
    local task=$((SLURM_ARRAY_TASK_ID - 1))
    larsen_case "$((task / 21))"
    printf -v DOD 'dod-%03d' "$((5 * (task % 21)))"
    DATASET="$TEST/$DOD.txt"
    CELL="$LARSEN_RESULTS/$PROBLEM/$SCENARIO/$DOD"
}

verify_larsen_files() {
    local prefix="$TEST_PATH/${1:-dod-}"
    local expected=21 checks
    if (($#)); then expected=1; fi
    checks=$(awk -v prefix="$prefix" 'index($2, prefix) == 1' "$LARSEN_HASHES")
    if [[ $(awk 'NF { count++ } END { print count+0 }' <<< "$checks") != "$expected" ]]; then
        echo "Expected $expected pinned hashes for $prefix" >&2
        return 1
    fi
    (cd "$LARSEN_DATA" && sha256sum -c - <<< "$checks")
}
