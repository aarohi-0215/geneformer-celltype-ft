#!/bin/bash
#SBATCH --job-name=repro-pipeline
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

# One-command reproduction of the full analysis, entirely inside the Apptainer
# container. Regenerates results/ (core) and results/extended/ (follow-up analysis).
# Baseline reproduces deterministically; Geneformer reproduces up to fine-tuning
# stochasticity (single seed) -> see README.

SIF=/scratch/$USER/geneformer.sif
cd "$SLURM_SUBMIT_DIR"
mkdir -p results results/extended logs .hfcache "$HOME/.cache/helical"

# Helper: run a script through the container with GPU + repo bound at /work.
run () {
  apptainer exec --nv \
    --bind "$PWD":/work --pwd /work \
    --env HF_HOME=/work/.hfcache \
    "$SIF" python "$@"
}

echo "Node: $(hostname)"
echo "=== GPU hard-check (aborts pipeline if no CUDA) ==="
apptainer exec --nv "$SIF" python -c \
"import torch,sys; ok=torch.cuda.is_available(); \
print('CUDA:', ok, '|', torch.cuda.get_device_name(0) if ok else 'NONE'); \
sys.exit(0 if ok else 1)"

echo "=== 1/6 baseline (deterministic) ===";  run src/baseline.py --out results/baseline_metrics.json
echo "=== 2/6 geneformer fine-tune ===";       run src/finetune_geneformer.py --epochs 10 --out results/geneformer_metrics.json
echo "=== 3/6 confusion comparison ===";       run src/compare.py
echo "=== 4/6 UMAP (with integrity asserts) ==="; run src/viz.py
echo "=== 5/6 per-class table ===";            run src/perclass.py
echo "=== 6/6 learning curve ===";             run src/learning_curve.py

echo "=== PIPELINE COMPLETE ==="
ls -R results
