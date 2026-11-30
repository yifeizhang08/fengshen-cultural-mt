#!/bin/bash
# Step 6 on Blanca: LLM judge over all outputs of step 5.
#   HF_HOME=/projects/$USER/huggingface_cache sbatch cluster/run_06.sbatch zai-org/GLM-4-32B-0414
#   (the judge GLM lives in the /projects cache; the evaluated models in scratch)
# 24-32B models in bf16 need ~50-65 GB: two L40s (48 GB each).
#SBATCH --job-name=fengshen-06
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
python src/06_judge.py --processed data/processed --judge "$MODEL" "$@"
