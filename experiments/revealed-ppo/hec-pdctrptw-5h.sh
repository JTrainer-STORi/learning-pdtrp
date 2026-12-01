#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=pdctrptw-5h
#SBATCH --array=1-6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=20:00:00
#SBATCH --output=pdctrptw-5h.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

PROBLEM=pdctrptw
CUSTOMERS=50
TRAIN_HOURS=5
EPOCHS=200
TRAIN_FAMILIES=(uniform-uniform skew-spatio-temporal-v2)
TEST_FAMILIES=(uniform-uniform skew-spatio-temporal-v2 skew-spatio-temporal-v2-shuffled-calls)
TEST_HOURS=(5 10)
DODS=(0.2 0.5 0.8)
SEEDS=(0 1 2)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
FAMILY=${TRAIN_FAMILIES[$((TASK / 3))]}
SEED=${SEEDS[$((TASK % 3))]}

ROOT="$PWD/artifacts/revealed-ppo"
REFERENCE="$ROOT/data/main-table-26414"
CASE="$ROOT/pdctrptw-5h/$SLURM_ARRAY_JOB_ID/$FAMILY/seed-$SEED"
DATA5="$CASE/data-th5"
ARCHIVED="$ROOT/main-table/26538350/$PROBLEM/$FAMILY/seed-$SEED"
STUDY=experiments/revealed-ppo/pdctrptw_horizon_study.py
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" NUM_WORKERS=2
export ENCODER=transformer NORMALIZATION=layer NEIGHBORS=-1 KNN_STRAT=fixed
export ARRIVAL_LSTM=off TIME_WINDOW_SLACK=off VALIDATION_SEED=12345
export MIN_CUSTOMERS="$CUSTOMERS" MIN_DOD=0.2 MAX_DOD=0.8
export N_EPOCHS="$EPOCHS" EPOCH_SIZE=12800 BATCH_SIZE=256 VAL_SIZE=64 VAL_BATCH_SIZE=1
export ROLLOUT_SIZE=1280 ROLLOUT_BATCH_SIZE=256 DEVICE=auto ENABLE_WANDB=0
export OUTPUT_DIR="$CASE/models" LOG_DIR="$CASE/logs"

TRAINING_PRIOR=()
if [[ $FAMILY == skew-spatio-temporal-v2 ]]; then
    TRAINING_PRIOR=(--skew-spatio-temporal-v2)
fi

ARCHIVED_CHECKPOINTS=("$ARCHIVED"/models/*/*/best-validation-through-200.pth)
if ((${#ARCHIVED_CHECKPOINTS[@]} != 1)); then
    echo "Expected one archived 200-epoch checkpoint under $ARCHIVED" >&2
    exit 1
fi
CHECKPOINT10=${ARCHIVED_CHECKPOINTS[0]}
read -r ARCHIVED_HASH _ < "$ARCHIVED/epochs-200/checkpoint.sha256"
printf '%s  %s\n' "$ARCHIVED_HASH" "$CHECKPOINT10" | sha256sum --check

mkdir -p "$CASE"
git rev-parse HEAD > "$CASE/git-revision.txt"
sha256sum "$STUDY" train.py run.py options.py generate_data.py scripts/train-policy.sh \
    evaluate_trained_policy.py nets/dynamic_attention_model.py > "$CASE/source.sha256"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$CASE/gpu.csv"
lscpu > "$CASE/cpu.txt"

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
    python -u "$STUDY" prepare "$DATA5" "$REFERENCE"

VAL_DATASETS=()
for VAL_FAMILY in "${TRAIN_FAMILIES[@]}"; do
    for DOD in "${DODS[@]}"; do
        VAL_DATASETS+=("$DATA5/validation/$VAL_FAMILY/${PROBLEM}${CUSTOMERS}-dod${DOD}-th5-seed26415.txt")
    done
done

srun --ntasks=1 --export=ALL --cpu-bind=cores bash scripts/train-policy.sh "$PROBLEM" "$CUSTOMERS" "$SEED" -- \
    --time-horizon "$TRAIN_HOURS" --speed 4 --latest_end 2 --time-window-scenario wide \
    --use-time-window-slack --use-capacity-aware-lookahead "${TRAINING_PRIOR[@]}" \
    --training-algorithm ppo --ppo-update-epochs 4 --ppo-encoding revealed --tanh_clipping 0 \
    --baseline current-revealed --bl_warmup_epochs 0 --training-data-seed "$((91230 + SEED))" \
    --val_datasets "${VAL_DATASETS[@]}" --val_every 2 --save-best-validation \
    --best-validation-milestones "$EPOCHS" --no_progress_bar

NEW_CHECKPOINTS=("$OUTPUT_DIR"/*/*/best-validation-through-200.pth)
if ((${#NEW_CHECKPOINTS[@]} != 1)); then
    echo "Expected one new 200-epoch checkpoint under $OUTPUT_DIR" >&2
    exit 1
fi
CHECKPOINT5=${NEW_CHECKPOINTS[0]}
sha256sum "$CHECKPOINT5" "$CHECKPOINT10" > "$CASE/checkpoints.sha256"

# Test both checkpoints on both call horizons using the paired files.
for CHECKPOINT_HOURS in 5 10; do
    CHECKPOINT="$CHECKPOINT5"
    if [[ $CHECKPOINT_HOURS == 10 ]]; then CHECKPOINT="$CHECKPOINT10"; fi
    for HOURS in "${TEST_HOURS[@]}"; do
        TEST_ROOT="$DATA5/test"
        if [[ $HOURS == 10 ]]; then TEST_ROOT="$REFERENCE/test/$PROBLEM"; fi
        for TEST_FAMILY in "${TEST_FAMILIES[@]}"; do
            DIRECTORY="$TEST_FAMILY"
            SUFFIX=
            if [[ $TEST_FAMILY == skew-spatio-temporal-v2-shuffled-calls ]]; then
                DIRECTORY=skew-spatio-temporal-v2
                SUFFIX=.shuffled-calls
            fi
            DATASETS=()
            for DOD in "${DODS[@]}"; do
                DATASETS+=("$TEST_ROOT/$DIRECTORY/${PROBLEM}${CUSTOMERS}-dod${DOD}-th${HOURS}-seed26414${SUFFIX}.txt")
            done
            OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
                python -u "$STUDY" evaluate --problem "$PROBLEM" --checkpoint "$CHECKPOINT" \
                --datasets "${DATASETS[@]}" --num-samples 100 --speed 4 --time-horizon "$HOURS" --latest-end 2 \
                --evaluation-seed 12346 --device cpu --record-decision-times --rollout-candidates 0 \
                --output-dir "$CASE/train-${CHECKPOINT_HOURS}h/test-${HOURS}h/$TEST_FAMILY"
        done
    done
done
