#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=revealed-lateness
#SBATCH --array=0-5
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:30:00
#SBATCH --output=revealed-lateness.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

ARM=revealed
N_EPOCHS=40
SEEDS=(0 1 2 0 1 2)
WEIGHTS=(1 1 1 2 2 2)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}
WEIGHT=${WEIGHTS[$SLURM_ARRAY_TASK_ID]}
DATA_SEED=26413
ROOT="$PWD/artifacts/revealed-ppo"
DATA="$ROOT/data/$DATA_SEED"
ARCHIVE="$ROOT/continuation/26517908/seed-$SEED"
CASE="$ROOT/lateness/$SLURM_ARRAY_JOB_ID/seed-$SEED/gamma-$WEIGHT"
RESUME=("$ARCHIVE"/models/*/*/epoch-99.pt)

(( ${#RESUME[@]} == 1 )) || { echo "Expected one epoch-99.pt in $ARCHIVE" >&2; exit 1; }
(cd "$DATA" && sha256sum -c evaluation-inputs.sha256)
cmp "$DATA/evaluation-inputs.sha256" "$ARCHIVE/raw-100/evaluation-inputs.sha256"
mkdir -p "$CASE"
sha256sum "${RESUME[0]}" > "$CASE/resume.sha256"
source experiments/revealed-ppo/run-training.sh 0 current-revealed \
    --resume "${RESUME[0]}" --gamma "$WEIGHT" --validation-lateness-weight 1

CHECKPOINTS=("$CASE"/models/*/*/best-validation.pth)
(( ${#CHECKPOINTS[@]} == 1 )) || { echo "Expected one fine-tuned model in $CASE" >&2; exit 1; }
source experiments/revealed-ppo/evaluate-greedy.sh
evaluate_greedy_case "${CHECKPOINTS[0]}" "$DATA" "$CASE" "$DATA_SEED"
