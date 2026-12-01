#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=larsen-long
#SBATCH --array=1-66%12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=larsen-long.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

source experiments/revealed-ppo/larsen-cases.sh
ARMS=(poisson fixed-count)
SEEDS=(0 1 2)
BUDGETS=(10 50 100 200)
TASK=$((SLURM_ARRAY_TASK_ID - 1))
larsen_case "$((TASK / 6))"
ARM=${ARMS[$((TASK / 3 % 2))]}
SEED=${SEEDS[$((TASK % 3))]}
CASE="$LARSEN_RESULTS/training/$SLURM_ARRAY_JOB_ID/$PROBLEM/$SCENARIO/$ARM/seed-$SEED/attempt-${SLURM_RESTART_COUNT:-0}"
DATASETS=("$TEST"/dod-*.txt)
FEATURES=(--use_time_feature --use_arrival_times --scale_times)
PRIOR=(--larsen-scenario "$SCENARIO")
if [[ $ARM == fixed-count ]]; then PRIOR+=(--larsen-fixed-count); fi
case "$PROBLEM" in
    pdtrptw) FEATURES+=(--use-time-window-slack --use-action-lookahead) ;;
    pdctrptw) FEATURES+=(--use-time-window-slack --use-capacity-aware-lookahead) ;;
esac
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

verify_larsen_files
mkdir -p "$CASE"
git rev-parse HEAD > "$CASE/git-revision.txt"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
srun --cpu-bind=cores python -u run.py --problem "$PROBLEM" "${PRIOR[@]}" \
    --encoder transformer --normalization layer --neighbors -1 --knn_strat fixed \
    "${FEATURES[@]}" --training-algorithm ppo --ppo-encoding revealed --ppo-update-epochs 4 \
    --baseline current-revealed --tanh_clipping 0 --seed "$SEED" \
    --training-data-seed "$((91230 + SEED))" --validation-seed 12345 \
    --n_epochs 200 --epoch_size 3200 --batch_size 128 --val_size 128 --val_batch_size 1 \
    --num_workers 2 --val_every 2 --checkpoint_epochs 25 --save-best-validation \
    --best-validation-milestones "${BUDGETS[@]}" --no_progress_bar --no_videos \
    --no_wandb --no_tensorboard --output_dir "$CASE/models"

for BUDGET in "${BUDGETS[@]}"; do
    CHECKPOINTS=("$CASE"/models/*/*/best-validation-through-"$BUDGET".pth)
    (( ${#CHECKPOINTS[@]} == 1 )) || { echo "Expected one checkpoint through epoch $BUDGET" >&2; exit 1; }
    srun --cpu-bind=cores python -u evaluate_trained_policy.py --problem "$PROBLEM" \
        --checkpoint "${CHECKPOINTS[0]}" --datasets "${DATASETS[@]}" \
        --device cuda --speed 4 --time-horizon 8 --latest-end 2 --record-decision-times \
        --output-dir "$CASE/epochs-$BUDGET"
done
touch "$CASE/complete"
