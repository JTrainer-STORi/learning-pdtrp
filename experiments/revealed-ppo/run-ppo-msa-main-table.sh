# Shared experiment for the CPU and GPU submission scripts.
PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
TRAINING_FAMILIES=(uniform-uniform skew-spatio-temporal-v2)
SEEDS=(0 1 2)
TEST_FAMILIES=(uniform-uniform skew-spatio-temporal-v2 skew-spatio-temporal-v2-shuffled-calls ortec-locations)
DODS=(0.2 0.5 0.8)
if ! declare -p SCENARIO_COUNTS >/dev/null 2>&1; then
    SCENARIO_COUNTS=(5 10)
fi

ROOT="$PWD/artifacts/revealed-ppo"
TRAINING_ROOT="$ROOT/main-table/26538350"
TEST_ROOT="$ROOT/data/main-table-26414/test"
RESULT_ROOT=${PPO_MSA_RESULT_ROOT:-"$ROOT/ppo-msa/$SLURM_ARRAY_JOB_ID/$DEVICE"}
ORTEC_SOURCE="$PWD/datasets/sources/ORTEC-VRPTW-ASYM-00c5356f-d1-n258-k12.txt"
ORTEC_SHA256=ee5b9c738890919a23751a20903e0209cbe6e165385af0e856246a540728398d

# DoD varies fastest, then test family, checkpoint seed, training family and problem.
TASK=${PPO_MSA_CASE_INDEX:-$((SLURM_ARRAY_TASK_ID - 1))}
DOD=${DODS[$((TASK % 3))]}
TEST_FAMILY=${TEST_FAMILIES[$((TASK / 3 % 4))]}
SEED=${SEEDS[$((TASK / 12 % 3))]}
TRAINING_FAMILY=${TRAINING_FAMILIES[$((TASK / 36 % 2))]}
PROBLEM=${PROBLEMS[$((TASK / 72))]}

DIRECTORY="$TEST_FAMILY"
SUFFIX=
PRIOR=()
case "$TEST_FAMILY" in
    skew-spatio-temporal-v2)
        PRIOR=(--skew-spatio-temporal-v2)
        ;;
    skew-spatio-temporal-v2-shuffled-calls)
        DIRECTORY=skew-spatio-temporal-v2
        SUFFIX=.shuffled-calls
        PRIOR=(--skew-spatio-temporal-v2 --shuffle-dynamic-calls)
        ;;
    ortec-locations)
        printf '%s  %s\n' "$ORTEC_SHA256" "$ORTEC_SOURCE" | sha256sum --check
        PRIOR=(--ortec-locations "$ORTEC_SOURCE")
        ;;
esac

INPUT="$DIRECTORY/${PROBLEM}50-dod${DOD}-th10-seed26414${SUFFIX}.txt"
DATASET="$TEST_ROOT/$PROBLEM/$INPUT"
TRAINING_CASE="$TRAINING_ROOT/$PROBLEM/$TRAINING_FAMILY/seed-$SEED"
OUT="$RESULT_ROOT/$PROBLEM/$TRAINING_FAMILY/seed-$SEED/$TEST_FAMILY/dod-$DOD"
if [[ -n ${PPO_MSA_SCENARIO_SEED:-} ]]; then
    OUT="$OUT/scenario-seed-$PPO_MSA_SCENARIO_SEED"
fi

shopt -s nullglob
CHECKPOINTS=("$TRAINING_CASE"/models/*/*/best-validation-through-200.pth)
if ((${#CHECKPOINTS[@]} != 1)); then
    echo "Expected one 200-epoch validation checkpoint under $TRAINING_CASE" >&2
    exit 1
fi

read -r CHECKPOINT_SHA256 _ < "$TRAINING_CASE/epochs-200/checkpoint.sha256"
DATASET_SHA256=$(awk -v input="$INPUT" '$2 == input {print $1}' "$TRAINING_CASE/evaluation-inputs.sha256")
printf '%s  %s\n' "$CHECKPOINT_SHA256" "${CHECKPOINTS[0]}" | sha256sum --check
printf '%s  %s\n' "$DATASET_SHA256" "$DATASET" | sha256sum --check

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
lscpu > "$OUT/cpu.txt"
git rev-parse HEAD > "$OUT/git-revision.txt"
sha256sum evaluate_ppo_msa.py evaluate_msa_ortools.py nets/dynamic_attention_model.py \
    nets/encoders/transformer_encoder.py > "$OUT/source.sha256"

for SCENARIOS in "${SCENARIO_COUNTS[@]}"; do
    srun --ntasks=1 --cpu-bind=cores python -u evaluate_ppo_msa.py \
        --problem "$PROBLEM" --checkpoint "${CHECKPOINTS[0]}" --dataset "$DATASET" \
        --num-samples 100 --offset 0 --speed 4 --time-horizon 10 --latest-end 2 \
        --time-window-scenario wide --service-times-mean 3 --service-times-var 5 \
        --device "$DEVICE" --seed "${PPO_MSA_SCENARIO_SEED:-0}" --dod "$DOD" --scenarios "$SCENARIOS" --candidates 2 \
        "${PRIOR[@]}" --output-dir "$OUT/scenarios-$SCENARIOS"
done
