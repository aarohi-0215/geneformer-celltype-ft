"""Learning curve: macro-F1 vs training-set size for Baseline (PCA+LogReg) vs Geneformer.
Tests the foundation-model 'sample efficiency' claim. The held-out TEST set is the SAME
canonical set as the main result and is FIXED across all sizes; only training size varies.
All hyperparameters held constant (10 epochs, gf-6L-10M). Training sets are NESTED
(smaller sizes are subsets of larger), so the curve adds data rather than changing it."""
import json
from pathlib import Path
import numpy as np
import scanpy as sc
import torch
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from helical.models.geneformer import GeneformerConfig, GeneformerFineTuningModel
from data_utils import load_stratified, _full_anndata, _sample, _counts, LABEL_COL

SIZES = [25, 50, 100, 200, 300]
EPOCHS, MODEL = 10, "gf-6L-10M-i2048"

def dense(a):
    X = a.X
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)

def run_baseline(train, test, kept):
    tr, te = train.copy(), test.copy()
    for a in (tr, te):
        sc.pp.normalize_total(a, target_sum=1e4); sc.pp.log1p(a)
    sc.pp.highly_variable_genes(tr, n_top_genes=2000)
    genes = [g for g in tr.var_names[tr.var["highly_variable"]] if g in set(te.var_names)]
    tr, te = tr[:, genes].copy(), te[:, genes].copy()
    clf = make_pipeline(StandardScaler(), PCA(n_components=50, random_state=42),
                        LogisticRegression(max_iter=2000, class_weight="balanced"))
    clf.fit(dense(tr), np.asarray(tr.obs[LABEL_COL]).astype(str))
    pred = clf.predict(dense(te))
    yte = np.asarray(te.obs[LABEL_COL]).astype(str)
    return float(f1_score(yte, pred, average="macro", labels=kept))

def run_geneformer(train, test, kept, device):
    cid = {c: i for i, c in enumerate(kept)}; idc = {i: c for c, i in cid.items()}
    tr_int = [cid[c] for c in np.asarray(train.obs[LABEL_COL]).astype(str)]
    yte = list(np.asarray(test.obs[LABEL_COL]).astype(str))
    cfg = GeneformerConfig(model_name=MODEL, batch_size=10, device=device)
    model = GeneformerFineTuningModel(geneformer_config=cfg,
                                      fine_tuning_head="classification", output_size=len(kept))
    tr_ds = model.process_data(train); tr_ds = tr_ds.add_column(LABEL_COL, tr_int)
    te_ds = model.process_data(test)
    model.train(train_dataset=tr_ds, label=LABEL_COL, epochs=EPOCHS)
    logits = model.get_outputs(te_ds)
    pred = [idc.get(int(i), "UNK") for i in np.asarray(logits).argmax(axis=1)]
    return float(f1_score(yte, pred, average="macro", labels=kept))

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    _, test, kept = load_stratified(verbose=False)   # canonical FIXED test set + kept classes
    train_full = _full_anndata("train")
    print("kept classes:", kept)

    rows = []
    for n in SIZES:
        train = _sample(train_full, kept, n, np.random.RandomState(42))  # nested subsets
        counts = dict(_counts(np.asarray(train.obs[LABEL_COL])))
        total = int(sum(counts.values()))
        print(f"\n=== requested {n}/class | actual total train cells = {total} ===")
        b = run_baseline(train, test, kept)
        g = run_geneformer(train, test, kept, device)
        print(f"  baseline macroF1={b:.3f}   geneformer macroF1={g:.3f}")
        rows.append({"n_per_class": n, "total_train_cells": total,
                     "baseline_macro_f1": b, "geneformer_macro_f1": g,
                     "per_class_train_counts": counts})

    Path("results/extended").mkdir(parents=True, exist_ok=True)
    Path("results/extended/learning_curve.json").write_text(json.dumps(rows, indent=2))
    xs = [r["total_train_cells"] for r in rows]
    plt.figure(figsize=(7, 5))
    plt.plot(xs, [r["baseline_macro_f1"] for r in rows], "o-", label="Baseline (PCA+LogReg)")
    plt.plot(xs, [r["geneformer_macro_f1"] for r in rows], "s-", label="Geneformer (gf-6L-10M)")
    plt.xlabel("Total training cells (nested subsets)")
    plt.ylabel("macro-F1 on fixed held-out test set")
    plt.title("Sample efficiency: macro-F1 vs training-set size")
    plt.legend(frameon=False); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("results/extended/learning_curve.png", dpi=150)
    print("\nsaved results/extended/learning_curve.json + results/extended/learning_curve.png")

if __name__ == "__main__":
    main()
