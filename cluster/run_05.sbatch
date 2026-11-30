#!/bin/bash
# Step 5 on Blanca: run ONE evaluated model on all tasks and conditions.
#   sbatch cluster/run_05.sbatch <hf-model-id> --limit 5     # pilot
#   sbatch cluster/run_05.sbatch <hf-model-id>               # all
# 24-32B models in bf16 need ~50-65 GB: two L40s (48 GB each).
#SBATCH --job-name=fengshen-05
#SBATCH --partition=blanca-clearlab2
#SBATCH --qos=blanca-clearlab2
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
MODEL="$1"; shift
module purge; module load anaconda
eval "$(conda shell.bash hook)"; conda activate fengshen
export HF_HOME=${HF_HOME:-/scratch/alpine/$USER/hf_cache}
export HF_HUB_OFFLINE=1
nvidia-smi
python src/05_run_models.py --processed data/processed --model "$MODEL" "$@"
