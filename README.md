# scRNA-seq foundation model vs. a simple baseline: does it actually win?

This project benchmarks a fine-tuned **Geneformer** foundation model against a classical
**PCA + logistic regression** baseline for cell-type annotation on human yolk-sac single-cell
RNA-seq data. It runs as a reproducible, containerized HPC pipeline.

**Headline result:** on this task, the simple baseline beats the foundation model on the
metric that matters for imbalanced data (macro-F1 of 0.925 vs 0.849). The whole gap comes
from two rare, biologically similar progenitor and lymphoid populations. This lines up with
several recent published benchmarks.

---

## TL;DR

| Model | Accuracy | macro-F1 |
|---|---|---|
| **Baseline (PCA + LogReg)** | **0.957** | **0.925** |
| Geneformer (`gf-6L-10M-i2048`, fine-tuned, 10 epochs) | 0.930 | 0.849 |

- Both models are near perfect on the four common, well-separated classes (ERYTHROID,
  MYELOID, MK, STROMA).
- The macro-F1 gap is entirely the rare PROGENITOR and LYMPHOID classes. They overlap in
  expression space (see the UMAP), and Geneformer confuses them more than the baseline does.
- A training-set-size sweep shows the baseline leading at every data scale tested, so
  Geneformer showed no few-shot advantage here.
- The whole analysis reproduces from a single SLURM submission inside an Apptainer container.

---

## Background

Single-cell foundation models (scFMs) like Geneformer, scGPT, and scFoundation are one of the
most active areas in computational biology, and a building block of the "virtual cell" idea.
They are pre-trained on tens of millions of cells and then fine-tuned for tasks like
**cell-type annotation**.

A simple question often gets skipped when a new method appears: does the foundation model
actually beat a simple, well understood baseline? This project
answers that for one concrete task and dataset, with a fair, controlled comparison,
and reports the result honestly, including where the foundation model loses.

## Data

- **Dataset:** [`helical-ai/yolksac_human`](https://huggingface.co/datasets/helical-ai/yolksac_human),
  human yolk-sac scRNA-seq, raw counts, 37,318 genes, 25,344 train and 6,336 test cells.
- **Label:** the `LVL1` annotation, which has 6 classes (ERYTHROID, LYMPHOID, MK, MYELOID,
  PROGENITOR, STROMA). The finer `LVL2` and `LVL3` labels are left for future work.
- **The classes are very imbalanced** (for example STROMA has about 11,800 cells in train,
  while LYMPHOID has about 53). This drives the main design choices below.

## Methods

Both models share one loader (`src/data_utils.py`), so they see the same cells, the same
classes, and the same splits. That is what makes the comparison fair.

**Stratified, class-balanced sampling.** Taking the first N cells gives only about 2 LYMPHOID
cells and a meaningless macro-F1. Instead, the loader samples a balanced set across all six
classes (up to 300 cells per class for training and 75 per class for testing, capped by how
many rare-class cells exist). All six classes are kept.

**Baseline (`src/baseline.py`):** `normalize_total(1e4)`, then `log1p`, then highly variable
gene selection (2,000 genes, chosen on the training set only to avoid leakage), then
`StandardScaler`, `PCA(50)`, and `LogisticRegression(class_weight="balanced")`. This is
deterministic.

**Foundation model (`src/finetune_geneformer.py`):** Geneformer `gf-6L-10M-i2048` through the
[Helical](https://github.com/helicalAI/helical) wrapper, with a classification head, the first
two encoder layers frozen, AdamW (lr 1e-4), and 10 epochs. Geneformer takes **raw counts**
because it does its own rank-value encoding, so it is not normalized. That is a deliberate,
model-specific choice.

**Why macro-F1 is the headline metric.** With imbalanced classes, accuracy is dominated by the
common classes and can hide a total failure on the rare ones. Macro-F1 weights every class
equally, so it is the honest metric here. Both are reported.

**Integrity checks (`src/viz.py`).** The visualization step refuses to run unless two things
hold: the test cells being plotted are exactly the ones the saved Geneformer predictions
correspond to, and a freshly recomputed baseline reproduces the saved baseline number within
tolerance. These checks make it impossible to quietly plot two mismatched runs together.

## Results

The core metrics are in the TL;DR table. Supporting figures:

| Confusion matrices | UMAP (true vs. predicted) |
|---|---|
| ![confusion](results/confusion_comparison.png) | ![umap](results/umap_true_vs_pred.png) |

The per-class breakdown (`results/extended/per_class_metrics.md`) shows where the gap lives:

| Class | Support | Baseline F1 | Geneformer F1 |
|---|---|---|---|
| ERYTHROID | 75 | 0.98 | 0.99 |
| LYMPHOID | 19 | **0.90** | **0.67** |
| MK | 38 | 0.99 | 0.99 |
| MYELOID | 75 | 0.98 | 0.97 |
| PROGENITOR | 19 | **0.74** | **0.51** |
| STROMA | 75 | 0.96 | 0.96 |

Geneformer's PROGENITOR recall drops to 0.47, meaning it misses more than half of the true
PROGENITOR cells and mostly labels them LYMPHOID. On the four common, separable classes the
two models are basically the same. The foundation model's deficit is specifically a
rare-progenitor confusion.

## Extended analysis: sample efficiency

The most cited advantage of foundation models is sample efficiency. Pre-training should help
most when labeled data is scarce. `src/learning_curve.py` tests this directly by training both
models on nested subsets (25 up to 300 cells per class) against the same fixed test set.

![learning curve](results/extended/learning_curve.png)

| Total train cells | Baseline macro-F1 | Geneformer macro-F1 |
|---|---|---|
| 150 | 0.833 | 0.789 |
| 300 | 0.861 | 0.840 |
| 553 | 0.921 | 0.862 |
| 996 | 0.916 | 0.895 |
| 1296 | 0.925 | 0.895 |

The baseline leads at every training size, including the smallest, so the expected few-shot
advantage of the foundation model does not show up here. (macro-F1 flattens at the high end
because the rare classes, which bottleneck the metric, hit their cell-count ceiling. Extra
data mostly goes to the already-easy common classes. The exact per-size class counts are saved
in `results/extended/learning_curve.json`.)

## How this compares to the literature

This single-task result is consistent with several recent, independent findings:

- Simple baselines are competitive with scFMs for cell-type annotation, even in the few-shot
  setting where pre-training was expected to help most. Boiarsky et al., *Deeper evaluation of
  a single-cell foundation model*, Nature Machine Intelligence (2024); preprint
  [bioRxiv 2023.10.19.563100](https://www.biorxiv.org/content/10.1101/2023.10.19.563100).
- Geneformer in particular shows higher accuracy but lower macro-F1, with the difference
  driven by rare cell types. *Biology-driven insights into the power of single-cell foundation
  models*, Genome Biology (2025),
  [s13059-025-03781-6](https://link.springer.com/article/10.1186/s13059-025-03781-6).
- Geneformer lags other models on imbalanced single-cell data, under undersampling protocols
  similar to the one used here. *Foundation Models Meet Imbalanced Single-Cell Data*,
  [bioRxiv 2023.10.24.563625](https://www.biorxiv.org/content/10.1101/2023.10.24.563625).
- In broader benchmarks, logistic-regression-based tools like CellTypist can match or beat
  several scFMs on annotation. BioLLM, ScienceDirect (2025).

Under matched and modest conditions, the simple baseline is a strong and sometimes better
choice for this task. Foundation models have real strengths (cross-dataset transfer,
batch-effect robustness, zero-shot embeddings), but those lie largely outside this single
in-distribution annotation setup.

## Limitations

- Undersampling to balance the classes throws away majority-class data, so the reported
  accuracy is not representative of the natural, imbalanced distribution. Balancing was chosen
  to keep the comparison clean. The natural-distribution version is future work.
- Small checkpoint (`gf-6L-10M`) and modest data (up to 300 cells per class, 10 epochs). A
  bigger model, more data, or longer fine-tuning could narrow or change the gap.
- Single-seed fine-tuning is stochastic. Across identical re-runs, Geneformer's macro-F1 ran
  from about 0.85 to 0.91, while the baseline is deterministic. The conclusion (baseline is at
  least as good as Geneformer) holds across that whole range, but a rigorous study would report
  mean and confidence intervals over several seeds.
- One dataset, one task, `LVL1` only. This is not a general claim about foundation models.

## Reproducibility

The full analysis runs inside an **Apptainer** container built from a text recipe
(`geneformer.def`), so the environment is portable and pinned (helical 1.8.3, datasets 3.6.0,
torch 2.7.0, transformers 4.51.3).

```bash
# 1. Build the container (CPU job, about 30 to 45 min). Produces /scratch/$USER/geneformer.sif
sbatch build_container.sbatch

# 2. Reproduce the whole pipeline through the container (GPU job, about 30 to 40 min)
sbatch run_pipeline.sbatch
```

`run_pipeline.sbatch` runs all six steps (baseline, fine-tune, compare, UMAP, per-class table,
learning curve) through `apptainer exec --nv`, with a fail-fast GPU check and `set -euo pipefail`.

What reproduces, and how exactly:

- The baseline reproduces bit for bit (accuracy `0.9568106312292359`), verified inside the
  container.
- The Geneformer fine-tune reproduces up to single-seed training randomness (macro-F1 of about
  0.85 to 0.91 across runs). The committed `results/` come from one reference run (macro-F1
  0.849), and every figure and the per-class table are generated from that same run.

> Note: the SLURM scripts target the Northeastern Explorer cluster (partitions `gpu` and
> `short`, Apptainer at `/usr/bin/apptainer`, scratch at `/scratch/$USER`, repo at
> `~/geneformer-celltype-ft`). Adjust the partition names and paths for your own cluster. The
> container recipe pins the Python packages but uses a `:latest` tag for the miniforge base
> image. Pin it by digest if you need strict bit-reproducibility of the build itself.

A non-container path using the original conda environment is also included
(`build_env.sbatch`, then `run_explorer.sbatch`).

## Repository layout

```
geneformer-celltype-ft/
├── README.md
├── geneformer.def              # Apptainer build recipe (the validated path)
├── environment.yml             # conda + pip spec (recipe)
├── environment_conda.yml       # conda-only deps (used by the phased build)
├── environment_full.yml        # full conda env export (manifest)
├── requirements_lock.txt       # pip freeze of the validated env (manifest)
├── activate_env.sh             # helper to load and activate the conda env on a node
├── build_container.sbatch      # build the .sif
├── run_pipeline.sbatch         # one-command reproduction (container, GPU)
├── build_env.sbatch            # build the conda env (non-container path)
├── run_explorer.sbatch         # run via conda env (non-container path)
├── learning_curve.sbatch       # the sample-efficiency experiment
├── src/
│   ├── data_utils.py           # shared stratified balanced loader (fair comparison)
│   ├── baseline.py             # PCA + logistic regression
│   ├── finetune_geneformer.py  # Geneformer fine-tuning via Helical
│   ├── compare.py              # side-by-side confusion matrices
│   ├── viz.py                  # UMAP plus integrity checks
│   ├── perclass.py             # per-class precision, recall, F1 table
│   └── learning_curve.py       # macro-F1 vs training-set size
└── results/
    ├── baseline_metrics.json
    ├── geneformer_metrics.json
    ├── geneformer_test_pred.json
    ├── confusion_comparison.png
    ├── umap_true_vs_pred.png
    └── extended/
        ├── per_class_metrics.md
        ├── learning_curve.json
        └── learning_curve.png
```

## Stack

`Python`, `PyTorch`, `Geneformer` (via Helical), `scanpy` and `anndata`, `scikit-learn`,
`SLURM`, `Apptainer`, NVIDIA GPU (Explorer `gpu` partition).

## Acknowledgements

Dataset and Geneformer wrapper by [Helical](https://github.com/helicalAI/helical).
Fine-tuning was run on Northeastern University's Explorer HPC cluster.
