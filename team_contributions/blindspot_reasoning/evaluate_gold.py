"""
evaluate_gold.py -- score a model on YOUR hand-labelled real texts (data/gold_sheet.csv).

    python evaluate_gold.py --baseline models/baseline.joblib
    python evaluate_gold.py --model_dir models/deberta-v3-base_cls      (needs torch)
Only rows with reviewed = 1 are used. Blank label cells count as 0.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

from metrics_utils import compute_metrics, text_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/gold_sheet.csv")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--model_dir", default=None)
    args = ap.parse_args()
    if not (args.baseline or args.model_dir):
        ap.error("give --baseline or --model_dir")

    if args.baseline:
        import joblib
        blob = joblib.load(args.baseline)
        predict, th, labels = blob["model"].predict_proba, blob["thresholds"], blob["labels"]
        tag = os.path.splitext(os.path.basename(args.baseline))[0]
    else:
        from reasoning_engine import TransformerPredictor
        p = TransformerPredictor(args.model_dir)
        predict, th, labels = p.predict_proba, p.thresholds, p.labels
        tag = os.path.basename(os.path.normpath(args.model_dir))

    df = pd.read_csv(args.gold, encoding="utf-8-sig")
    df["reviewed"] = pd.to_numeric(df["reviewed"], errors="coerce").fillna(0)
    df = df[df.reviewed == 1].reset_index(drop=True)
    if len(df) < 20:
        sys.exit(f"Only {len(df)} reviewed rows. Label at least 20 (ideally 100+) and put 1 in the 'reviewed' column.")
    missing = [l for l in labels if l not in df.columns]
    if missing:
        sys.exit(f"gold sheet is missing label columns {missing} - was it made with a different model?")

    y = df[labels].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int).clip(0, 1).values
    probs = np.asarray(predict(df.text.astype(str).tolist()))
    m, _ = compute_metrics(y, probs, th, labels)
    print(text_report(f"gold real-text set ({tag})", m))
    weak = [l for l in labels if y[:, labels.index(l)].sum() < 5]
    if weak:
        print("\n[note] fewer than 5 positive examples for:", weak, "-> their scores are unreliable; say so in the report.")
    print(f"\nrows with at least one blind spot: {(y.sum(1) > 0).mean():.0%}")
    out = os.path.join("results", f"gold_{tag}")
    os.makedirs(out, exist_ok=True)
    json.dump(m, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    open(os.path.join(out, "report.txt"), "w").write(text_report(f"gold real-text set ({tag})", m))
    print("saved to", out)


if __name__ == "__main__":
    main()
