# DoD varies fastest. Every method uses all 100 routes in the same 12 files.
PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
DODS=(0.2 0.5 0.8)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
PROBLEM=${PROBLEMS[$((TASK / 3))]}
DOD=${DODS[$((TASK % 3))]}
BENCHMARK="$PWD/artifacts/revealed-ppo"
TEST="$BENCHMARK/data/main-table-26414/test"
INPUT="$PROBLEM/uniform-uniform/${PROBLEM}50-dod${DOD}-th10-seed26414.txt"
DATASET="$TEST/$INPUT"
CHECKSUMS=experiments/revealed-ppo/uniform-26414-test50.sha256
CELL="$PROBLEM/dod-$DOD"
RESULTS="$BENCHMARK/uniform-baselines"
OUT="$RESULTS/$SLURM_ARRAY_JOB_ID/$METHOD/$CELL"
EVAL_ARGS=(--problem "$PROBLEM" --dataset "$DATASET" --num-samples 100 --offset 0
           --speed 4 --time-horizon 10 --latest-end 2)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

DATASET_SHA256=$(awk -v input="$INPUT" '$2 == input { print $1; found = 1 } END { if (!found) exit 1 }' "$CHECKSUMS")
printf '%s  %s\n' "$DATASET_SHA256" "$DATASET" | sha256sum --check
mkdir -p "$OUT"
printf '%s  %s\n' "$DATASET_SHA256" "$DATASET" > "$OUT/input.sha256"
git rev-parse HEAD > "$OUT/git-revision.txt"
lscpu > "$OUT/cpu.txt"
echo "$METHOD on $PROBLEM, uniform test instances, DoD $DOD"
