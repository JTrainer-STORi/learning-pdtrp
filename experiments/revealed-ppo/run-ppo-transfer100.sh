# Transfer the 50-customer validation winners to the archived 100-customer tests.
PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
TRAINING_FAMILIES=(uniform-uniform skew-spatio-temporal-v2)
SEEDS=(0 1 2)
TEST_FAMILIES=(uniform-uniform ortec-locations)
DODS=(0.2 0.5 0.8)
OFFSETS=(0 25 50 75)
SAMPLES=25
SCENARIOS=5
HORIZON=20

ROOT="$PWD/artifacts/revealed-ppo"
TRAINING_ROOT="$ROOT/main-table/26538350"
RESULT_ROOT="$ROOT/ppo-transfer100/$SLURM_ARRAY_JOB_ID/$DEVICE"
CHECKSUMS=experiments/revealed-ppo/seed20-test100.sha256
ORTEC_SOURCE="$PWD/datasets/sources/ORTEC-VRPTW-ASYM-00c5356f-d1-n258-k12.txt"
ORTEC_SHA256=ee5b9c738890919a23751a20903e0209cbe6e165385af0e856246a540728398d

# Offset varies fastest, then DoD, test family, seed, training family and problem.
TASK=$((SLURM_ARRAY_TASK_ID - 1))
OFFSET=${OFFSETS[$((TASK % 4))]}
DOD=${DODS[$((TASK / 4 % 3))]}
TEST_FAMILY=${TEST_FAMILIES[$((TASK / 12 % 2))]}
SEED=${SEEDS[$((TASK / 24 % 3))]}
TRAINING_FAMILY=${TRAINING_FAMILIES[$((TASK / 72 % 2))]}
PROBLEM=${PROBLEMS[$((TASK / 144))]}

DATASET="datasets/$TEST_FAMILY/${PROBLEM}100-dod${DOD}-th20-seed20.txt"
TRAINING_CASE="$TRAINING_ROOT/$PROBLEM/$TRAINING_FAMILY/seed-$SEED"
OUT="$RESULT_ROOT/$PROBLEM/$TRAINING_FAMILY/seed-$SEED/$TEST_FAMILY/dod-$DOD/offset-$OFFSET"

shopt -s nullglob
CHECKPOINTS=("$TRAINING_CASE"/models/*/*/best-validation-through-200.pth)
if ((${#CHECKPOINTS[@]} != 1)); then
    echo "Expected one 200-epoch validation checkpoint under $TRAINING_CASE" >&2
    exit 1
fi
read -r CHECKPOINT_SHA256 _ < "$TRAINING_CASE/epochs-200/checkpoint.sha256"
DATASET_SHA256=$(awk -v input="$DATASET" '$2 == input {print $1}' "$CHECKSUMS")
printf '%s  %s\n' "$CHECKPOINT_SHA256" "${CHECKPOINTS[0]}" | sha256sum --check
printf '%s  %s\n' "$DATASET_SHA256" "$DATASET" | sha256sum --check

PRIOR=()
if [[ $TEST_FAMILY == ortec-locations ]]; then
    printf '%s  %s\n' "$ORTEC_SHA256" "$ORTEC_SOURCE" | sha256sum --check
    PRIOR=(--ortec-locations "$ORTEC_SOURCE")
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
COMMON=(--problem "$PROBLEM" --checkpoint "${CHECKPOINTS[0]}" \
        --num-samples "$SAMPLES" --offset "$OFFSET" --device "$DEVICE" \
        --speed 4 --time-horizon "$HORIZON" --latest-end 2 --service-times-mean 3 --service-times-var 5)

mkdir -p "$OUT"
lscpu > "$OUT/cpu.txt"
git rev-parse HEAD > "$OUT/git-revision.txt"
sha256sum evaluate_ppo_msa.py evaluate_msa_ortools.py evaluate_trained_policy.py \
    nets/dynamic_attention_model.py nets/encoders/transformer_encoder.py > "$OUT/source.sha256"

srun --ntasks=1 --cpu-bind=cores python -u evaluate_trained_policy.py \
    "${COMMON[@]}" --datasets "$DATASET" --evaluation-seed 12346 \
    --rollout-candidates 0 --record-decision-times --output-dir "$OUT/greedy"

srun --ntasks=1 --cpu-bind=cores python -u evaluate_ppo_msa.py \
    "${COMMON[@]}" --dataset "$DATASET" --dod "$DOD" --scenarios "$SCENARIOS" \
    --candidates 2 --seed 0 --time-window-scenario wide "${PRIOR[@]}" --output-dir "$OUT/scenarios-$SCENARIOS"
