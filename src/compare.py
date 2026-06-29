"""
Side-by-side comparison of baseline vs Geneformer, plus a confusion-matrix plot.

Usage:
    python src/compare.py
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def load(p):
    return json.loads(Path(p).read_text())


def main():
    base = load("results/baseline_metrics.json")
    gf = load("results/geneformer_metrics.json")

    print(f"{'model':<22}{'accuracy':>10}{'macro_f1':>10}")
    for m in (base, gf):
        print(f"{str(m['model']):<22}{m['accuracy']:>10.3f}{m['macro_f1']:>10.3f}")

    # confusion matrices side by side
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, m, title in zip(axes, (base, gf), ("Baseline (PCA+LogReg)", "Geneformer")):
        cm = np.array(m["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=m["labels"], yticklabels=m["labels"])
        ax.set_title(f"{title}\nmacro-F1 = {m['macro_f1']:.3f}")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/confusion_comparison.png", dpi=150)
    print("Saved results/confusion_comparison.png")


if __name__ == "__main__":
    main()
