"""Baseline: HVG -> scale -> PCA -> logistic regression (stratified LVL1)."""
import argparse, json
from pathlib import Path
import numpy as np
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data_utils import load_stratified, LABEL_COL

def prep(a):
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)

def dense(a):
    X = a.X
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)

def main(out):
    train, test, kept = load_stratified()
    prep(train); prep(test)

    sc.pp.highly_variable_genes(train, n_top_genes=2000)
    genes = [g for g in train.var_names[train.var["highly_variable"]]
             if g in set(test.var_names)]
    train = train[:, genes].copy(); test = test[:, genes].copy()

    Xtr, Xte = dense(train), dense(test)
    ytr = np.asarray(train.obs[LABEL_COL]).astype(str)
    yte = np.asarray(test.obs[LABEL_COL]).astype(str)

    clf = make_pipeline(
        StandardScaler(),
        PCA(n_components=50, random_state=42),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)

    metrics = {
        "model": "PCA+LogReg",
        "accuracy": float(accuracy_score(yte, pred)),
        "macro_f1": float(f1_score(yte, pred, average="macro")),
        "labels": kept,
        "confusion_matrix": confusion_matrix(yte, pred, labels=kept).tolist(),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in ("model","accuracy","macro_f1")}, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/baseline_metrics.json")
    main(p.parse_args().out)
