# Train one fixed-size revealed PPO policy and evaluate it against the matched 50-customer run.
shopt -s nullglob
DODS=(0.2 0.5 0.8)
TEST_SAMPLES=100
ROOT="$PWD/artifacts/revealed-ppo"
CASE="$ROOT/train-$CUSTOMERS/$SLURM_ARRAY_JOB_ID/$PROBLEM/seed-$SEED"
TRANSFER_CASE="$ROOT/main-table/26538350/$PROBLEM/uniform-uniform/seed-$SEED"

export MIN_CUSTOMERS="$CUSTOMERS" MIN_DOD=0.2 MAX_DOD=0.8
export ENCODER=transformer NORMALIZATION=layer NEIGHBORS=-1 KNN_STRAT=fixed DEVICE=auto
export ARRIVAL_LSTM=off TIME_WINDOW_SLACK=off VALIDATION_SEED=26415
export VAL_SIZE=64 VAL_BATCH_SIZE=1 ENABLE_WANDB=0 NUM_WORKERS=2 OMP_NUM_THREADS=2
export OUTPUT_DIR="$CASE/models" LOG_DIR="$CASE/logs"
TRAINING_ARGS=(--use_time_feature --use_arrival_times --scale_times)
case "$PROBLEM" in
    pdtrptw) TRAINING_ARGS+=(--use-time-window-slack --use-action-lookahead) ;;
    pdctrptw) TRAINING_ARGS+=(--use-time-window-slack --use-capacity-aware-lookahead) ;;
esac

TRANSFER_CHECKPOINTS=("$TRANSFER_CASE"/models/*/*/best-validation-through-200.pth)
if (( ${#TRANSFER_CHECKPOINTS[@]} != 1 )); then
    echo "Expected one 50-customer checkpoint under $TRANSFER_CASE" >&2
    exit 1
fi
TRANSFER_CHECKPOINT=${TRANSFER_CHECKPOINTS[0]}
test -s "${TRANSFER_CHECKPOINT%/*}/args.json"
read -r TRANSFER_SHA256 _ < "$TRANSFER_CASE/epochs-200/checkpoint.sha256"
printf '%s  %s\n' "$TRANSFER_SHA256" "$TRANSFER_CHECKPOINT" | sha256sum --check

mkdir -p "$CASE"
ALL_TESTS=()
for FAMILY in "${TEST_FAMILIES[@]}"; do
    for DOD in "${DODS[@]}"; do
        DATASET="$TEST_ROOT/$FAMILY/${PROBLEM}${CUSTOMERS}-dod${DOD}-th${HORIZON}-seed${TEST_SEED}.txt"
        if [[ -n $TEST_CHECKSUMS ]]; then
            DIGEST=$(awk -v input="$DATASET" '$2 == input {print $1}' "$TEST_CHECKSUMS")
            printf '%s  %s\n' "$DIGEST" "$DATASET" | sha256sum --check
        else
            OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
                python -u generate_data.py --problem "$PROBLEM" --num-customers "$CUSTOMERS" \
                --num-samples "$TEST_SAMPLES" --dod "$DOD" --seed "$TEST_SEED" \
                --time-horizon "$HORIZON" --output "$DATASET"
        fi
        ALL_TESTS+=("$DATASET")
    done
done
sha256sum "${ALL_TESTS[@]}" > "$CASE/evaluation-inputs.sha256"
git rev-parse HEAD > "$CASE/git-revision.txt"
sha256sum run.py train.py options.py reinforce_baselines.py utils/training_data.py \
    nets/dynamic_attention_model.py nets/encoders/transformer_encoder.py scripts/train-policy.sh \
    generate_data.py evaluate_trained_policy.py experiments/revealed-ppo/run-ppo-train-large.sh \
    experiments/revealed-ppo/compare_large_training.py "$0" > "$CASE/source.sha256"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$CASE/gpu.csv"
lscpu > "$CASE/cpu.txt"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

srun --ntasks=1 --cpu-bind=cores bash scripts/train-policy.sh "$PROBLEM" "$CUSTOMERS" "$SEED" -- \
    "${TRAINING_ARGS[@]}" --training-algorithm ppo --ppo-encoding revealed --ppo-credit route \
    --ppo-update-epochs 4 --ppo-rollout-batches 4 --tanh_clipping 0 \
    --baseline current-revealed --bl_warmup_epochs 0 --training-data-seed "$((91230 + SEED))" \
    --time-horizon "$HORIZON" --validation-dods "${DODS[@]}" --val_every 5 \
    --save-best-validation --best-validation-milestones "${MILESTONES[@]}" --no_progress_bar

CHECKPOINTS=("$OUTPUT_DIR"/*/*/best-validation-through-"$N_EPOCHS".pth)
if (( ${#CHECKPOINTS[@]} != 1 )); then
    echo "Expected one completed training run under $OUTPUT_DIR" >&2
    exit 1
fi
CHECKPOINT=${CHECKPOINTS[0]}
sha256sum "$TRANSFER_CHECKPOINT" "$CHECKPOINT" > "$CASE/checkpoints.sha256"
cp "${CHECKPOINT%.pth}.json" "$CASE/selection.json"
cp "${CHECKPOINT%/*}/args.json" "${CHECKPOINT%/*}/history.csv" "$CASE"

for FAMILY in "${TEST_FAMILIES[@]}"; do
    DATASETS=()
    for DOD in "${DODS[@]}"; do
        DATASETS+=("$TEST_ROOT/$FAMILY/${PROBLEM}${CUSTOMERS}-dod${DOD}-th${HORIZON}-seed${TEST_SEED}.txt")
    done
    for MODEL_SIZE in 50 "$CUSTOMERS"; do
        EVAL_CHECKPOINT=$CHECKPOINT
        if (( MODEL_SIZE == 50 )); then
            EVAL_CHECKPOINT=$TRANSFER_CHECKPOINT
        fi
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
            python -u evaluate_trained_policy.py --problem "$PROBLEM" --checkpoint "$EVAL_CHECKPOINT" \
            --datasets "${DATASETS[@]}" --num-samples "$TEST_SAMPLES" --offset 0 \
            --speed 4 --time-horizon "$HORIZON" --latest-end 2 --evaluation-seed 12346 --device cpu \
            --record-decision-times --rollout-candidates 0 --output-dir "$CASE/greedy/train-$MODEL_SIZE/$FAMILY"
    done
done
python experiments/revealed-ppo/compare_large_training.py "$CASE" "$CUSTOMERS" "$TEST_SAMPLES"
