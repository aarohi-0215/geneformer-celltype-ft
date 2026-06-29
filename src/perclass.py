"""Per-class precision/recall/F1 from the saved confusion matrices (no model re-run).
Pinpoints which classes drive the macro-F1 gap. Writes a markdown table for the README."""
import json
from pathlib import Path
import numpy as np

def per_class(metrics):
    labels = metrics["labels"]
    C = np.array(metrics["confusion_matrix"], dtype=float)
    rows = {}
    for i, lab in enumerate(labels):
        tp = C[i, i]; fp = C[:, i].sum() - tp; fn = C[i, :].sum() - tp
        sup = int(C[i, :].sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows[lab] = (p, r, f1, sup)
    return rows

def main():
    base = json.loads(Path("results/baseline_metrics.json").read_text())
    gf = json.loads(Path("results/geneformer_metrics.json").read_text())
    b, g = per_class(base), per_class(gf)
    out = ["| Class | Support | Base P | Base R | Base F1 | GF P | GF R | GF F1 |",
           "|---|---|---|---|---|---|---|---|"]
    for lab in base["labels"]:
        bp, br, bf, sup = b[lab]; gp, gr, gf1, _ = g[lab]
        out.append(f"| {lab} | {sup} | {bp:.2f} | {br:.2f} | {bf:.2f} | {gp:.2f} | {gr:.2f} | {gf1:.2f} |")
    out += ["", f"Baseline macro-F1: {base['macro_f1']:.3f}  |  Geneformer macro-F1: {gf['macro_f1']:.3f}"]
    table = "\n".join(out)
    print(table)
    Path("results/extended").mkdir(parents=True, exist_ok=True)
    Path("results/extended/per_class_metrics.md").write_text(table + "\n")
    print("\nsaved results/extended/per_class_metrics.md")

if __name__ == "__main__":
    main()
