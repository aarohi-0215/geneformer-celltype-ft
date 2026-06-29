#!/bin/bash
#SBATCH --job-name=lc-perclass
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

module load anaconda3/2024.06
source $(conda info --base)/etc/profile.d/conda.sh
conda activate /scratch/$USER/geneformer-ft/env
export HF_HOME=/scratch/$USER/geneformer-ft/hf_cache
cd "$SLURM_SUBMIT_DIR"
mkdir -p "$HF_HOME" results/extended logs

echo "Node: $(hostname)"; nvidia-smi
python src/perclass.py
python src/learning_curve.py
echo "Done."
