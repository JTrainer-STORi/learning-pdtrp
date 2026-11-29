# Train and evaluate one 50-customer main-table case. The launcher sets PROBLEM, FAMILY and SEED.
VALIDATION_FAMILIES=(uniform-uniform skew-spatio-temporal-v2)
TEST_FAMILIES=(uniform-uniform skew-spatio-temporal-v2 ortec-locations)
BUDGETS=(100 140 200)
DODS=(0.2 0.5 0.8)
ROOT="$PWD/artifacts/revealed-ppo"
VALIDATION="$ROOT/data/main-table-26414/validation/$PROBLEM"
TEST="$ROOT/data/main-table-26414/test/$PROBLEM"
CASE="$ROOT/main-table/$SLURM_ARRAY_JOB_ID/$PROBLEM/$FAMILY/seed-$SEED"

export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUM_WORKERS=2
export ENCODER=transformer NORMALIZATION=layer NEIGHBORS=-1 KNN_STRAT=fixed
export MIN_CUSTOMERS=50 HOURS_PER_CUSTOMER=0.2 MIN_DOD=0.2 MAX_DOD=0.8
export TIME_WINDOW_SLACK=off ARRIVAL_LSTM=off VALIDATION_SEED=12345
export N_EPOCHS=200 EPOCH_SIZE=12800 BATCH_SIZE=256 VAL_SIZE=64 VAL_BATCH_SIZE=1
export ROLLOUT_SIZE=1280 ROLLOUT_BATCH_SIZE=256 DEVICE=auto ENABLE_WANDB=0
export OUTPUT_DIR="$CASE/models" LOG_DIR="$CASE/logs"
TRAINING_ARGS=(--use_time_feature --use_arrival_times --scale_times)
case "$PROBLEM" in
    pdtrptw) TRAINING_ARGS+=(--use-time-window-slack --use-action-lookahead) ;;
    pdctrptw) TRAINING_ARGS+=(--use-time-window-slack --use-capacity-aware-lookahead) ;;
esac

(cd "$VALIDATION" && sha256sum -c inputs.sha256)
(cd "$TEST" && sha256sum -c inputs.sha256)
VAL_DATASETS=()
for VAL_FAMILY in "${VALIDATION_FAMILIES[@]}"; do
    for DOD in "${DODS[@]}"; do
        VAL_DATASETS+=("$VALIDATION/$VAL_FAMILY/${PROBLEM}50-dod$DOD-th10-seed26415.txt")
    done
done
mkdir -p "$CASE"
cp "$VALIDATION/inputs.sha256" "$CASE/validation-inputs.sha256"
cp "$TEST/inputs.sha256" "$CASE/evaluation-inputs.sha256"
git rev-parse HEAD > "$CASE/git-revision.txt"
sha256sum train.py run.py options.py reinforce_baselines.py utils/training_data.py problems/location_generation.py problems/ortec_locations.py \
    nets/dynamic_attention_model.py nets/encoders/transformer_encoder.py scripts/train-policy.sh \
    evaluate_trained_policy.py experiments/revealed-ppo/run-main-table.sh "$0" > "$CASE/source.sha256"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$CASE/gpu.csv"
lscpu > "$CASE/cpu.txt"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

srun --ntasks=1 --export=ALL --cpu-bind=cores bash scripts/train-policy.sh "$PROBLEM" 50 "$SEED" -- \
    "${TRAINING_ARGS[@]}" "$@" --training-algorithm ppo --ppo-update-epochs 4 --ppo-encoding revealed \
    --tanh_clipping 0 --baseline current-revealed --bl_warmup_epochs 0 \
    --training-data-seed "$((91230 + SEED))" --val_datasets "${VAL_DATASETS[@]}" \
    --val_every 2 --save-best-validation --best-validation-milestones "${BUDGETS[@]}" --no_progress_bar

for BUDGET in "${BUDGETS[@]}"; do
    CHECKPOINTS=("$OUTPUT_DIR"/*/*/best-validation-through-"$BUDGET".pth)
    (( ${#CHECKPOINTS[@]} == 1 )) || { echo "Expected one $BUDGET-epoch checkpoint in $CASE" >&2; exit 1; }
    OUT="$CASE/epochs-$BUDGET"
    mkdir -p "$OUT"
    sha256sum "${CHECKPOINTS[0]}" > "$OUT/checkpoint.sha256"
    cp "${CHECKPOINTS[0]%.pth}.json" "$OUT/selection.json"
    for LOCATION in "${TEST_FAMILIES[@]}"; do
        DATASETS=("$TEST/$LOCATION"/*.txt)
        OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --ntasks=1 --cpus-per-task=1 --export=ALL --cpu-bind=cores \
            python -u evaluate_trained_policy.py --problem "$PROBLEM" --checkpoint "${CHECKPOINTS[0]}" \
            --datasets "${DATASETS[@]}" --num-samples 100 --speed 4 --time-horizon 10 --latest-end 2 \
            --evaluation-seed 12346 --device cpu --record-decision-times --rollout-candidates 0 \
            --output-dir "$OUT/$LOCATION"
    done
done
