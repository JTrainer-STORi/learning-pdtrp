# All methods use the same 24 cells. DoD varies fastest, followed by call pattern and problem.
PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
CALL_PATTERNS=(intact shuffled-calls)
SUFFIXES=("" ".shuffled-calls")
DODS=(0.2 0.5 0.8)
TASK=$SLURM_ARRAY_TASK_ID
PROBLEM=${PROBLEMS[$((TASK / 6))]}
PATTERN_INDEX=$((TASK / 3 % 2))
PATTERN=${CALL_PATTERNS[$PATTERN_INDEX]}
DOD=${DODS[$((TASK % 3))]}
ROOT="$PWD/artifacts/revealed-ppo"
TEST="$ROOT/data/main-table-26414/test/$PROBLEM"
DATASET="$TEST/skew-spatio-temporal-v2/${PROBLEM}50-dod$DOD-th10-seed26414${SUFFIXES[$PATTERN_INDEX]}.txt"
OUT="$ROOT/skew-baselines/$SLURM_ARRAY_JOB_ID/$METHOD/$PROBLEM/$PATTERN/dod-$DOD"
EVAL_ARGS=(--problem "$PROBLEM" --dataset "$DATASET" --num-samples 100 --offset 0
           --speed 4 --time-horizon 10 --latest-end 2)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

(cd "$TEST" && sha256sum -c --quiet inputs.sha256)
mkdir -p "$OUT"
sha256sum "$DATASET" > "$OUT/input.sha256"
git rev-parse HEAD > "$OUT/git-revision.txt"
lscpu > "$OUT/cpu.txt"
echo "$METHOD on $PROBLEM, $PATTERN calls, DoD $DOD"
