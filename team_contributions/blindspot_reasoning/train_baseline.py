"""
train_baseline.py -- classical multi-label baseline (TF-IDF + one-vs-rest logistic regression).

Purpose: (1) a sanity floor the transformer must beat on the held-out splits,
         (2) a CPU-only fallback so reasoning_engine.py works without torch/GPU.
Then run:  python evaluate.py --baseline models/baseline.joblib
"""
import argparse
import os

import joblib
import pandas as pd
from baseline_model import TfidfOvR
from metrics_utils import tune_thresholds
from labels_util import get_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/blind_spot_multilabel.csv")
    ap.add_argument("--out", default="models/baseline.joblib")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    LABELS = get_labels(df)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    model = TfidfOvR().fit(tr.text.astype(str).tolist(), tr[LABELS].values)
    probs = model.predict_proba(va.text.astype(str).tolist())
    thresholds = tune_thresholds(va[LABELS].values, probs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump({"model": model, "labels": LABELS, "thresholds": thresholds}, args.out)
    print("trained on", len(tr), "rows; val rows", len(va))
    print("tuned thresholds:", dict(zip(LABELS, thresholds)))
    print("saved", args.out)


if __name__ == "__main__":
    main()
