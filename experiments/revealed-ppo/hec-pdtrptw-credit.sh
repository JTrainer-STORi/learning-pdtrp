#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=pdtrptw-credit
#SBATCH --array=1-18%9
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=pdtrptw-credit.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

CREDIT_METHODS=(route decision rollout)
TRAINING_FAMILIES=(uniform-uniform skew-spatio-temporal-v2)
SEEDS=(0 1 2)
TEST_DIRECTORIES=(uniform-uniform skew-spatio-temporal-v2 ortec-locations)
DODS=(0.2 0.5 0.8)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
CREDIT=${CREDIT_METHODS[$((TASK / 6))]}
FAMILY=${TRAINING_FAMILIES[$((TASK / 3 % 2))]}
SEED=${SEEDS[$((TASK % 3))]}
ROOT="$PWD/artifacts/revealed-ppo"
VALIDATION="$ROOT/data/main-table-26414/validation/pdtrptw"
TEST="$ROOT/data/main-table-26414/test/pdtrptw"
CASE="$ROOT/pdtrptw-credit/$SLURM_ARRAY_JOB_ID/$CREDIT/$FAMILY/seed-$SEED"
TRAINING_PRIOR=()
if [[ $FAMILY == skew-spatio-temporal-v2 ]]; then
    TRAINING_PRIOR+=(--skew-spatio-temporal-v2)
fi
VAL_DATASETS=()
for VAL_FAMILY in "${TRAINING_FAMILIES[@]}"; do
    for DOD in "${DODS[@]}"; do
        VAL_DATASETS+=("$VALIDATION/$VAL_FAMILY/pdtrptw50-dod$DOD-th10-seed26415.txt")
    done
done

export ENCODER=transformer NORMALIZATION=layer NEIGHBORS=-1 KNN_STRAT=fixed DEVICE=auto
export MIN_CUSTOMERS=50 HOURS_PER_CUSTOMER=0.2 MIN_DOD=0.2 MAX_DOD=0.8
export ARRIVAL_LSTM=off TIME_WINDOW_SLACK=on VALIDATION_SEED=12345 ENABLE_WANDB=0
export N_EPOCHS=40 EPOCH_SIZE=12800 BATCH_SIZE=256 VAL_SIZE=64 VAL_BATCH_SIZE=1
export ROLLOUT_SIZE=1280 ROLLOUT_BATCH_SIZE=256 NUM_WORKERS=2 OMP_NUM_THREADS=2
export OUTPUT_DIR="$CASE/models" LOG_DIR="$CASE/logs"

(cd "$VALIDATION" && sha256sum -c inputs.sha256)
(cd "$TEST" && sha256sum -c inputs.sha256)
mkdir -p "$CASE"
cp "$VALIDATION/inputs.sha256" "$CASE/validation-inputs.sha256"
cp "$TEST/inputs.sha256" "$CASE/test-inputs.sha256"
git rev-parse HEAD > "$CASE/git-revision.txt"
sha256sum run.py train.py options.py reinforce_baselines.py utils/ppo_credit.py \
    nets/dynamic_attention_model.py evaluate_ppo_msa.py evaluate_msa_ortools.py \
    evaluate_trained_policy.py scripts/train-policy.sh "$0" > "$CASE/source.sha256"
nvidia-smi --query-gpu=name,memory.total --format=csv > "$CASE/gpu.csv"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'

srun --ntasks=1 --export=ALL --cpu-bind=cores bash scripts/train-policy.sh pdtrptw 50 "$SEED" -- \
    "${TRAINING_PRIOR[@]}" --use-action-lookahead --training-algorithm ppo --ppo-encoding revealed \
    --ppo-update-epochs 4 --ppo-credit "$CREDIT" --tanh_clipping 0 \
    --baseline current-revealed --bl_warmup_epochs 0 --training-data-seed "$((91230 + SEED))" \
    --val_datasets "${VAL_DATASETS[@]}" --val_every 2 --save-best-validation \
    --best-validation-milestones "$N_EPOCHS" --no_progress_bar

CHECKPOINTS=("$OUTPUT_DIR"/*/*/best-validation-through-"$N_EPOCHS".pth)
(( ${#CHECKPOINTS[@]} == 1 )) || { echo "Expected one completed training run in $CASE" >&2; exit 1; }
CHECKPOINT=${CHECKPOINTS[0]}
sha256sum "$CHECKPOINT" > "$CASE/checkpoint.sha256"
cp "${CHECKPOINT%.pth}.json" "$CASE/selection.json"
cp "${CHECKPOINT%/*}/args.json" "${CHECKPOINT%/*}/history.csv" "$CASE"
for LOCATION in "${TEST_DIRECTORIES[@]}"; do
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 srun --ntasks=1 --cpus-per-task=1 --cpu-bind=cores \
        python -u evaluate_trained_policy.py --problem pdtrptw --checkpoint "$CHECKPOINT" \
        --datasets "$TEST/$LOCATION/"*.txt --num-samples 100 --offset 0 \
        --speed 4 --time-horizon 10 --latest-end 2 --evaluation-seed 12346 --device cpu \
        --record-decision-times --rollout-candidates 0 --output-dir "$CASE/greedy/$LOCATION"
done
