"""
evaluate.py -- evaluate a trained blind-spot classifier on every test split.

    python evaluate.py --baseline models/baseline.joblib            # CPU, no torch
    python evaluate.py --model_dir models/deberta_cls               # transformer (needs torch)

Writes metrics.json, classification_report.txt and 4 PNG plots to results/<tag>/.
Splits: test_id, test_ood_template, test_ood_domain, test_liar (weak labels).
"""
import argparse
import os

import numpy as np
import pandas as pd

from metrics_utils import compute_metrics, save_results
from labels_util import get_labels

PREFERRED = ["test_id", "test_ood_template", "test_ood_domain", "test_liar"]


def load_predictor(args):
    if args.baseline:
        import joblib
        blob = joblib.load(args.baseline)
        return blob["model"].predict_proba, blob["thresholds"], os.path.splitext(os.path.basename(args.baseline))[0]
    from reasoning_engine import TransformerPredictor
    p = TransformerPredictor(args.model_dir)
    return p.predict_proba, p.thresholds, os.path.basename(os.path.normpath(args.model_dir))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/blind_spot_multilabel.csv")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--out_root", default="results")
    args = ap.parse_args()
    if not (args.baseline or args.model_dir):
        ap.error("give --baseline or --model_dir")

    predict, thresholds, tag = load_predictor(args)
    df = pd.read_csv(args.csv)
    LABELS = get_labels(df)
    found = [s for s in df.split.unique() if str(s).startswith("test")]
    EVAL_SPLITS = [s for s in PREFERRED if s in found] + sorted(s for s in found if s not in PREFERRED)
    results, preds = {}, {}
    for split in EVAL_SPLITS:
        sub = df[df.split == split]
        if sub.empty:
            continue
        y = sub[LABELS].values
        probs = np.asarray(predict(sub.text.astype(str).tolist()))
        m, y_pred = compute_metrics(y, probs, thresholds, LABELS)
        results[split], preds[split] = m, (y, y_pred, probs)
        print(f"{split:18s} n={m['n']:5d}  micro-F1 {m['micro_f1']:.3f}  macro-F1 {m['macro_f1']:.3f}  "
              f"exact {m['exact_match']:.3f}")

    out_dir = os.path.join(args.out_root, tag)
    save_results(out_dir, results, preds, LABELS)

    # error analysis: hardest mistakes on the held-out template split
    key = "test_ood_template" if "test_ood_template" in preds else list(preds)[0]
    y, yp, pr = preds[key]
    sub = df[df.split == key].reset_index(drop=True)
    wrong = np.where((y != yp).any(axis=1))[0][:25]
    rows = []
    for i in wrong:
        rows.append({"text": sub.text[i],
                     "true": ";".join(l for l, v in zip(LABELS, y[i]) if v),
                     "pred": ";".join(l for l, v in zip(LABELS, yp[i]) if v)})
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"errors_{key}.csv"), index=False)
    print("results written to", out_dir)


if __name__ == "__main__":
    main()
