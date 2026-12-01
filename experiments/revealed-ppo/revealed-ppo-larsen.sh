#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=revealed-larsen
#SBATCH --array=1-11%6
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=revealed-larsen.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

# The final four tasks apply Chapter 7 to our capacitated environment.
PROBLEMS=(pdtrp pdtrp pdtrp pdtrptw pdtrptw pdtrptw pdtrptw pdctrptw pdctrptw pdctrptw pdctrptw)
SCENARIOS=(5-A 5-B 5-C 7-A-narrow 7-A-wide 7-B-narrow 7-B-wide 7-A-narrow 7-A-wide 7-B-narrow 7-B-wide)
INDEX=$((SLURM_ARRAY_TASK_ID - 1))
PROBLEM=${PROBLEMS[$INDEX]}
SCENARIO=${SCENARIOS[$INDEX]}
CHAPTER=${SCENARIO%%-*}
NAME=${SCENARIO#*-}
SEED=0
EPOCHS=10
CASE="$PWD/artifacts/revealed-ppo/larsen/$SLURM_ARRAY_JOB_ID/$PROBLEM/$SCENARIO/attempt-${SLURM_RESTART_COUNT:-0}"
TEST="$CASE/test"
TRAINING_ARGS=(--use_time_feature --use_arrival_times --scale_times)
case "$PROBLEM" in
    pdtrptw) TRAINING_ARGS+=(--use-time-window-slack --use-action-lookahead) ;;
    pdctrptw) TRAINING_ARGS+=(--use-time-window-slack --use-capacity-aware-lookahead) ;;
esac
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"

mkdir -p "$CASE"
git rev-parse HEAD > "$CASE/git-revision.txt"
sha256sum options.py run.py train.py reinforce_baselines.py utils/training_data.py \
    problems/larsen_generation.py problems/time_windows.py \
    nets/dynamic_attention_model.py nets/encoders/transformer_encoder.py > "$CASE/training-source.sha256"
python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"'
python -u generate_larsen_data.py --chapter "$CHAPTER" --scenario "$NAME" --problem "$PROBLEM" \
    --seed 20 --output-dir "$TEST"

srun --cpu-bind=cores python -u run.py --problem "$PROBLEM" --larsen-scenario "$SCENARIO" \
    --encoder transformer --normalization layer --neighbors -1 --knn_strat fixed \
    "${TRAINING_ARGS[@]}" --training-algorithm ppo --ppo-encoding revealed --ppo-update-epochs 4 \
    --baseline current-revealed --tanh_clipping 0 \
    --seed "$SEED" --training-data-seed 91230 --validation-seed 12345 \
    --n_epochs "$EPOCHS" --epoch_size 3200 --batch_size 128 --val_size 128 --val_batch_size 1 \
    --num_workers 2 --val_every 2 --save-best-validation --no_progress_bar \
    --no_videos --no_wandb --no_tensorboard --output_dir "$CASE/models"

CHECKPOINTS=("$CASE"/models/*/*/best-validation.pth)
(( ${#CHECKPOINTS[@]} == 1 )) || { echo "Expected one validation winner under $CASE/models" >&2; exit 1; }
DATASETS=("$TEST"/dod-*.txt)
srun --cpu-bind=cores python -u evaluate_trained_policy.py --problem "$PROBLEM" \
    --checkpoint "${CHECKPOINTS[0]}" --datasets "${DATASETS[@]}" \
    --device cuda --speed 4 --time-horizon 8 --latest-end 2 --record-decision-times \
    --output-dir "$CASE/evaluation"
