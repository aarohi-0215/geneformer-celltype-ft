"""UMAP of held-out test cells: true labels vs baseline vs Geneformer predictions.
Reuses the SAME seeded stratified test set as the job, and self-verifies (a) row
alignment with saved Geneformer preds and (b) baseline reproducibility, via asserts."""
import json
from pathlib import Path
import numpy as np
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from data_utils import load_stratified, LABEL_COL

def dense(a):
    X = a.X
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)

def main():
    train, test, kept = load_stratified()

    gf = json.loads(Path("results/geneformer_test_pred.json").read_text())
    true_saved, gf_pred = gf["true"], gf["pred"]
    test_true = list(np.asarray(test.obs[LABEL_COL]).astype(str))
    assert test_true == true_saved, "ALIGNMENT ERROR: test order != saved Geneformer preds"

    for a in (train, test):
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(train, n_top_genes=2000)
    genes = [g for g in train.var_names[train.var["highly_variable"]]
             if g in set(test.var_names)]
    train = train[:, genes].copy(); test = test[:, genes].copy()

    Xtr, Xte = dense(train), dense(test)
    ytr = np.asarray(train.obs[LABEL_COL]).astype(str)
    clf = make_pipeline(StandardScaler(), PCA(n_components=50, random_state=42),
                        LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    base_pred = list(clf.predict(Xte))
    base_saved = json.loads(Path("results/baseline_metrics.json").read_text())
    _gap = abs(accuracy_score(test_true, base_pred) - base_saved["accuracy"])
    print(f"baseline recompute gap vs saved: {_gap:.4f}")
    assert _gap < 0.02, f"DRIFT too large ({_gap:.4f}); investigate before plotting"

    sc.pp.scale(test, max_value=10)
    sc.pp.pca(test, n_comps=50, random_state=42)
    sc.pp.neighbors(test, n_neighbors=15, random_state=42)
    sc.tl.umap(test, random_state=42)
    xy = test.obsm["X_umap"]

    palette = plt.cm.tab10(np.linspace(0, 1, len(kept)))
    cmap = {c: palette[i] for i, c in enumerate(kept)}
    gf_f1 = json.loads(Path("results/geneformer_metrics.json").read_text())["macro_f1"]
    panels = [("True labels", test_true),
              (f"Baseline (PCA+LogReg)\nmacro-F1 = {base_saved['macro_f1']:.3f}", base_pred),
              (f"Geneformer\nmacro-F1 = {gf_f1:.3f}", gf_pred)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, (title, labels) in zip(axes, panels):
        labels = np.array(labels)
        for c in kept:
            m = labels == c
            ax.scatter(xy[m, 0], xy[m, 1], s=14, color=cmap[c], label=c,
                       alpha=0.8, edgecolors="none")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("UMAP1"); ax.set_ylabel("UMAP2")
        ax.set_xticks([]); ax.set_yticks([])
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                    frameon=False, fontsize=9)
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/umap_true_vs_pred.png", dpi=150, bbox_inches="tight")
    print("saved results/umap_true_vs_pred.png")
    print("PASSED: alignment check + baseline reproducibility check")

if __name__ == "__main__":
    main()
