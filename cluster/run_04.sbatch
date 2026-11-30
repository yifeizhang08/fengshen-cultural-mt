#!/bin/bash
# Step 4 on Blanca (blanca-clearlab2): generate cultural explanations.
# Usage (repo root, after `module load slurm/blanca`):
#   sbatch cluster/run_04.sbatch <hf-model-id> [--limit 10]
# bf16 needs ~2 GB GPU memory per billion parameters: use --gres=gpu:2 for ~30B models.

#SBATCH --job-name=fengshen-04
#SBATCH --partition=blanca-clearlab2
#SBATCH --qos=blanca-clearlab2
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
MODEL="$1"; shift

module purge
module load anaconda
eval "$(conda shell.bash hook)"
conda activate fengshen

: "${HF_HOME:?HF_HOME is not set - export it (or add it to ~/.bashrc) before sbatch}"
export HF_HUB_OFFLINE=1

nvidia-smi
python src/04_explanations.py --processed data/processed \
    --backend transformers --model "$MODEL" "$@"
