"""metrics_utils.py -- multi-label metrics, threshold tuning and plots (no torch needed)."""
import json
import os

import numpy as np
from sklearn.metrics import (f1_score, hamming_loss, multilabel_confusion_matrix,
                             precision_recall_fscore_support)


def tune_thresholds(y_true, probs, grid=None):
    """Per-label threshold that maximises F1 on the validation set."""
    grid = np.arange(0.05, 0.96, 0.05) if grid is None else grid
    th = []
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            th.append(0.5)
            continue
        scores = [f1_score(y_true[:, j], probs[:, j] >= t, zero_division=0) for t in grid]
        th.append(float(grid[int(np.argmax(scores))]))
    return th


def compute_metrics(y_true, probs, thresholds, labels):
    th = np.asarray(thresholds)[None, :]
    y_pred = (probs >= th).astype(int)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, zero_division=0)
    per_label = {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                     "support": int(s[i]), "threshold": float(thresholds[i])}
                 for i, l in enumerate(labels)}
    present = [i for i in range(len(labels)) if y_true[:, i].sum() > 0]
    return {
        "n": int(len(y_true)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(np.mean([f[i] for i in present])) if present else 0.0,
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "exact_match": float((y_pred == y_true).all(axis=1).mean()),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
        "per_label": per_label,
    }, y_pred


def text_report(name, m):
    lines = [f"== {name}  (n={m['n']}) ==",
             f"micro-F1 {m['micro_f1']:.3f} | macro-F1 {m['macro_f1']:.3f} | samples-F1 {m['samples_f1']:.3f} "
             f"| exact-match {m['exact_match']:.3f} | hamming-loss {m['hamming_loss']:.3f}",
             f"{'label':20s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'support':>8s} {'thr':>5s}"]
    for l, d in m["per_label"].items():
        lines.append(f"{l:20s} {d['precision']:6.3f} {d['recall']:6.3f} {d['f1']:6.3f} {d['support']:8d} {d['threshold']:5.2f}")
    return "\n".join(lines)


def save_results(out_dir, results, preds, labels):
    """results: {split: metrics}; preds: {split: (y_true, y_pred, probs)}"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
        f.write("\n\n".join(text_report(k, v) for k, v in results.items()))

    # 1) per-label F1 across splits
    splits = list(results)
    x = np.arange(len(labels))
    w = 0.8 / len(splits)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, s in enumerate(splits):
        ax.bar(x + i * w, [results[s]["per_label"][l]["f1"] for l in labels], w, label=s)
    ax.set_xticks(x + w * (len(splits) - 1) / 2)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1")
    ax.set_title("Per-label F1 by evaluation split")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "per_label_f1.png"), dpi=150)
    plt.close(fig)

    # 2) macro-F1 summary
    fig, ax = plt.subplots(figsize=(7, 3.8))
    vals = [results[s]["macro_f1"] for s in splits]
    ax.bar(splits, vals, color="#4C72B0")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("macro-F1")
    ax.set_title("Generalisation: in-distribution vs held-out")
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "macro_f1_by_split.png"), dpi=150)
    plt.close(fig)

    # 3) per-label confusion matrices + label co-occurrence (on the first synthetic id split)
    key = "test_id" if "test_id" in preds else splits[0]
    y_true, y_pred, _ = preds[key]
    cms = multilabel_confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, cm, l in zip(axes.ravel(), cms, labels):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, int(v), ha="center", va="center", color="black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["pred 0", "pred 1"]); ax.set_yticklabels(["true 0", "true 1"])
        ax.set_title(l, fontsize=10)
    fig.suptitle(f"Per-label confusion matrices ({key})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=150)
    plt.close(fig)

    co = (y_true.T @ y_true).astype(float)
    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(co, cmap="Oranges")
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    for (i, j), v in np.ndenumerate(co):
        ax.text(j, i, int(v), ha="center", va="center", fontsize=7)
    ax.set_title(f"True label co-occurrence ({key})")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "label_cooccurrence.png"), dpi=150)
    plt.close(fig)
