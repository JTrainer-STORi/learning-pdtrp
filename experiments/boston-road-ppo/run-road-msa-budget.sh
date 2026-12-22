# Called by the Boston MSA launchers after library setup and budget selection.
PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
TEST_ARMS=(profiled shuffled shifted)
SAMPLES_PER_TASK=8
SHARDS=$((48 / SAMPLES_PER_TASK))
TASK=$((SLURM_ARRAY_TASK_ID - 1))
CELL=$((TASK / SHARDS))
PROBLEM=${PROBLEMS[CELL / 3]}
TEST_ARM=${TEST_ARMS[CELL % 3]}
OFFSET=$((TASK % SHARDS * SAMPLES_PER_TASK))
ROOT="artifacts/road-networks/boston/ppo/hec/$SLURM_ARRAY_JOB_ID"
SCRIPT=experiments/boston-road-ppo/benchmarks.py
export PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

sha256sum --check experiments/boston-road-ppo/pool.sha256
exec srun --cpu-bind=cores python -u "$SCRIPT" ortools-msa --problem "$PROBLEM" --test-arm "$TEST_ARM" \
    --arrival-pattern "${ARRIVAL_PATTERN:-hourly-profiles}" \
    --offset "$OFFSET" --num-samples "$SAMPLES_PER_TASK" --scenarios "$SCENARIOS" --workers "$SCENARIOS" \
    --seed 819575 --solver-time-ms "$SOLVER_TIME_MS" --solver-time-limit-only --priors profiled shuffled \
    --out "$ROOT/$PROBLEM/$TEST_ARM/offset-$OFFSET.csv"
