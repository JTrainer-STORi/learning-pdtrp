#!/bin/bash
#SBATCH --partition=astro
#SBATCH --gres=gpu:1
#SBATCH --job-name=ppo-msa-k20
#SBATCH --array=1-432%12
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00
#SBATCH --output=ppo-msa-k20.%A_%a.out

source /etc/profile
set -eo pipefail
module add miniforge
cd "$global_storage/learning-pdtrp"
source .venv/bin/activate
set -u

DEVICE=cuda
SCENARIO_COUNTS=(10 20)
MAIN_CASES=288
PDCTRPTW_CASES=72
PPO_MSA_RESULT_ROOT="$PWD/artifacts/revealed-ppo/ppo-msa-k20/$SLURM_ARRAY_JOB_ID/$DEVICE"
PPO_MSA_CASE_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
PPO_MSA_SCENARIO_SEED=0

# First run the 288 benchmark cases. Then repeat the 72 PDCTRPTW cases
# with scenario seeds 1 and 2, keeping both counts on the same GPU.
if ((PPO_MSA_CASE_INDEX >= MAIN_CASES)); then
    REPEAT_INDEX=$((PPO_MSA_CASE_INDEX - MAIN_CASES))
    PPO_MSA_SCENARIO_SEED=$((1 + REPEAT_INDEX / PDCTRPTW_CASES))
    PPO_MSA_CASE_INDEX=$((MAIN_CASES - PDCTRPTW_CASES + REPEAT_INDEX % PDCTRPTW_CASES))
fi

source experiments/revealed-ppo/run-ppo-msa-main-table.sh
