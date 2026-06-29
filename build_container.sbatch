#!/bin/bash
#SBATCH --job-name=build-sif
#SBATCH --partition=short
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

export APPTAINER_CACHEDIR=/scratch/$USER/apptainer_cache
export APPTAINER_TMPDIR=/scratch/$USER/apptainer_tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" logs

cd ~/geneformer-celltype-ft
apptainer build --fakeroot --ignore-fakeroot-command \
    /scratch/$USER/geneformer.sif geneformer.def

echo "=== BUILD EXIT: $? ==="
ls -lh /scratch/$USER/geneformer.sif
