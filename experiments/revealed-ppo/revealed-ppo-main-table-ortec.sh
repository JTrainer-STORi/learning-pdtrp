#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=revealed-ortec
#SBATCH --array=0-11
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=16:00:00
#SBATCH --output=revealed-ortec.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u
shopt -s nullglob

PROBLEMS=(pdtrp pdctrp pdtrptw pdctrptw)
SEEDS=(0 1 2)
TASK=$SLURM_ARRAY_TASK_ID
SEED=${SEEDS[$((TASK % 3))]}
PROBLEM=${PROBLEMS[$((TASK / 3))]}
FAMILY=ortec-locations
SOURCE_DIR="$PWD/artifacts/revealed-ppo/data/ortec-training-sources"

(cd "$SOURCE_DIR" && sha256sum -c sources.sha256)
mapfile -t MAPS < <(cut -d' ' -f3- "$SOURCE_DIR/sources.sha256")
SOURCES=()
for MAP in "${MAPS[@]}"; do
    SOURCES+=("$SOURCE_DIR/$MAP")
done
source experiments/revealed-ppo/run-main-table.sh --ortec-training-locations "${SOURCES[@]}"
cp "$SOURCE_DIR"/{sources.sha256,sources.json} "$CASE/"
