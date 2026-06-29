"""Shared stratified, class-balanced loader for yolksac_human (LVL1).
Imported by both baseline.py and finetune_geneformer.py so the two models
train and test on the EXACT same classes and sampling -> fair comparison.
"""
import collections
import numpy as np
from datasets import load_dataset
from helical.utils import get_anndata_from_hf_dataset

LABEL_COL = "LVL1"
DATASET = "helical-ai/yolksac_human"

def _full_anndata(split):
    ds = load_dataset(DATASET, trust_remote_code=True)
    a = get_anndata_from_hf_dataset(ds[split])
    a.var_names_make_unique()
    a.obs[LABEL_COL] = a.obs[LABEL_COL].astype(str)
    return a

def _counts(labels):
    return collections.Counter(np.asarray(labels).tolist())

def _report(name, labels):
    c = _counts(labels)
    print(f"[{name}]")
    for k in sorted(c):
        print(f"    {k:<12} {c[k]}")

def _sample(adata, classes, n_per_class, rng):
    labels = np.asarray(adata.obs[LABEL_COL])
    idx = []
    for c in classes:
        ci = np.where(labels == c)[0]
        rng.shuffle(ci)
        idx.extend(ci[: min(n_per_class, len(ci))].tolist())
    rng.shuffle(idx)
    return adata[idx].copy()

def load_stratified(n_train_per_class=300, n_test_per_class=75,
                    min_train=50, min_test=15, seed=42, verbose=True):
    """Returns (train_adata, test_adata, kept_classes), class-balanced."""
    rng = np.random.RandomState(seed)
    train_full = _full_anndata("train")
    test_full = _full_anndata("test")
    tl = np.asarray(train_full.obs[LABEL_COL])
    el = np.asarray(test_full.obs[LABEL_COL])
    if verbose:
        print("=== FULL split distributions ===")
        _report("train-full", tl)
        _report("test-full", el)
    tc, ec = _counts(tl), _counts(el)
    kept = [c for c in sorted(set(tc) & set(ec))
            if tc[c] >= min_train and ec[c] >= min_test]
    dropped = sorted((set(tc) | set(ec)) - set(kept))
    if verbose:
        print("KEPT  :", kept)
        print("DROPPED (too rare):", dropped)
    if len(kept) < 2:
        raise ValueError(f"Only {len(kept)} learnable class(es); lower thresholds.")
    train = _sample(train_full, kept, n_train_per_class, rng)
    test = _sample(test_full, kept, n_test_per_class, rng)
    if verbose:
        print("=== SAMPLED (what models actually see) ===")
        _report("train", np.asarray(train.obs[LABEL_COL]))
        _report("test", np.asarray(test.obs[LABEL_COL]))
    return train, test, kept
