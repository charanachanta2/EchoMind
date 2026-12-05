"""
make_gold_sheet.py -- build a small HAND-LABELLED real-world test set from your Kaggle Psych_data.csv.

The Kaggle file has no blind-spot labels, so the honest way to get real-data results is:
  1. sample real patient questions (the 'Question' column = the person's own words)
  2. YOU label ~100-150 of them by hand (about 30-40 minutes)
  3. score the model on them with evaluate_gold.py

    python make_gold_sheet.py                      # auto-finds the CSV inside data/
    python make_gold_sheet.py --n 150 --csv "data\\Psych_data.csv\\Psych_data.csv"
Creates data/gold_sheet.csv and data/gold_labeling_guide.md
"""
import argparse
import glob
import os
import sys

import joblib
import pandas as pd

GUIDE = """# Labelling guide (1 = the blind spot is present, leave blank/0 = absent)

For each row read the `text` (the person's own words) and fill the label columns.
Put `1` in the `reviewed` column for EVERY row you looked at, including rows with no blind spot.

| label | mark 1 when the speaker ... | example |
|---|---|---|
| unsupported_claim | states something confidently with no reason or evidence | "I just know it will work out." |
| logical_leap | draws a big conclusion from a thin or unrelated reason | "He didn't reply, so he hates me." |
| missing_context | is deciding/judging while key information is missing or unchecked | "I haven't asked her, but I'm sure she's angry." |
| contradiction | says two things that conflict | "I don't care what they think, I need their approval." |
| overgeneralization | turns a few cases into always / never / everyone / nothing | "Nothing ever works out for me." |
| ignored_risk | ignores downsides or other options, or sees only two extremes | "Either I get it perfect or I quit." |

Rules: label what is IN THE TEXT, not what you think of the person. A text can have several labels or none.
If unsure, leave it 0. Do not look at `model_suggestion` first if you can avoid it (it can bias you).
"""


def read_csv_safe(path):
    for enc in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    sys.exit("Could not read the CSV.")


def find_csv():
    found = [p for p in glob.glob(os.path.join("data", "**", "*.csv"), recursive=True)
             if os.path.isfile(p) and not any(k in os.path.basename(p) for k in ("multilabel", "gold_sheet", "blind_spot"))]
    if not found:
        sys.exit("No CSV found in data/. Pass --csv path.")
    pref = [p for p in found if any(k in p.lower() for k in ("psych", "therap"))]
    return max(pref or found, key=os.path.getsize)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--model", default="models/baseline.joblib", help="only used to add a 'model_suggestion' column")
    ap.add_argument("--out", default="data/gold_sheet.csv")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    path = args.csv or find_csv()
    df = read_csv_safe(path)
    print("source:", path, "| columns:", list(df.columns), "| rows:", len(df))
    cols = {c.lower(): c for c in df.columns}
    tcol = cols.get("question") or cols.get("text") or max(df.columns, key=lambda c: df[c].astype(str).str.len().mean())
    print("using text column:", tcol)

    df = df.dropna(subset=[tcol]).copy()
    df["text"] = df[tcol].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df.text.str.len().between(40, 600)].drop_duplicates("text")
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)

    blob = joblib.load(args.model)
    labels, th = blob["labels"], blob["thresholds"]
    probs = blob["model"].predict_proba(df.text.tolist())
    sugg = [";".join(l for l, p, t in zip(labels, row, th) if p >= t) for row in probs]

    out = pd.DataFrame({"id": range(len(df)), "text": df.text, "model_suggestion": sugg, "reviewed": ""})
    for l in labels:
        out[l] = ""
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False, encoding="utf-8-sig")
    guide_path = os.path.join(os.path.dirname(args.out) or ".", "gold_labeling_guide.md")
    open(guide_path, "w", encoding="utf-8").write(GUIDE)
    print(f"\nSaved {args.out} ({len(out)} rows) and {guide_path}")
    print("Next: open gold_sheet.csv in Excel, label the rows following the guide, put 1 in 'reviewed', save as CSV,")
    print("then run:  python evaluate_gold.py --baseline models/baseline.joblib")


if __name__ == "__main__":
    main()
