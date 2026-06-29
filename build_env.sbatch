#!/bin/bash
#SBATCH --job-name=env_build
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/env_build_%j.log

module load anaconda3/2024.06
ENV=/scratch/$USER/geneformer-ft/env
cd ~/geneformer-celltype-ft

echo "=== PHASE 1: conda env ==="
conda env create -f environment_conda.yml -p $ENV
echo "=== CONDA EXIT: $? ==="

echo "=== PHASE 2: torch cu121 ==="
conda run -p $ENV pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu121
echo "=== TORCH EXIT: $? ==="

echo "=== PHASE 3: helical + datasets ==="
conda run -p $ENV pip install --no-cache-dir helical datasets
echo "=== BUILD EXIT CODE: $? ==="
