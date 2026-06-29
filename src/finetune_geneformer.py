"""Fine-tune Geneformer for LVL1 cell-type annotation (stratified, fair vs baseline).
Uses the SAME data_utils.load_stratified loader as baseline.py.
Geneformer consumes RAW counts (process_data does rank-value encoding) -> no normalize."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from helical.models.geneformer import GeneformerConfig, GeneformerFineTuningModel
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from data_utils import load_stratified, LABEL_COL

def main(epochs, model_name, n_tr, n_te, out, pred_out):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    train, test, kept = load_stratified(n_train_per_class=n_tr, n_test_per_class=n_te)
    class_id = {c: i for i, c in enumerate(kept)}
    id_class = {i: c for c, i in class_id.items()}

    train_int = [class_id[c] for c in np.asarray(train.obs[LABEL_COL]).astype(str)]
    test_str = list(np.asarray(test.obs[LABEL_COL]).astype(str))

    cfg = GeneformerConfig(model_name=model_name, batch_size=10, device=device)
    model = GeneformerFineTuningModel(
        geneformer_config=cfg, fine_tuning_head="classification", output_size=len(kept))

    train_ds = model.process_data(train)
    assert len(train_ds) == len(train_int), \
        f"process_data dropped rows: {len(train_ds)} vs {len(train_int)} labels"
    train_ds = train_ds.add_column(LABEL_COL, train_int)
    test_ds = model.process_data(test)

    model.train(train_dataset=train_ds, label=LABEL_COL, epochs=epochs)

    logits = model.get_outputs(test_ds)
    pred = [id_class.get(int(i), "UNK") for i in np.asarray(logits).argmax(axis=1)]

    metrics = {
        "model": model_name, "epochs": epochs,
        "accuracy": float(accuracy_score(test_str, pred)),
        "macro_f1": float(f1_score(test_str, pred, average="macro")),
        "labels": kept,
        "confusion_matrix": confusion_matrix(test_str, pred, labels=kept).tolist(),
    }
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(metrics, indent=2))
    Path(pred_out).write_text(json.dumps({"true": test_str, "pred": pred, "labels": kept}, indent=2))
    print(json.dumps({k: metrics[k] for k in ("model","accuracy","macro_f1")}, indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--model_name", default="gf-6L-10M-i2048")
    p.add_argument("--n_tr", type=int, default=300)
    p.add_argument("--n_te", type=int, default=75)
    p.add_argument("--out", default="results/geneformer_metrics.json")
    p.add_argument("--pred_out", default="results/geneformer_test_pred.json")
    a = p.parse_args()
    main(a.epochs, a.model_name, a.n_tr, a.n_te, a.out, a.pred_out)
