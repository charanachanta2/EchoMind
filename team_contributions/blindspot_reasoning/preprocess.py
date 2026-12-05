"""
preprocess.py -- tokenise the multi-label dataset for RoBERTa / DeBERTa.

Changes vs. the old version
  * multi-label float targets (no LabelEncoder)
  * attention_mask is saved (old version dropped it, so padding was attended to)
  * explicit train / val / test splits come from the CSV (no random re-split)
  * tokenizer is configurable: roberta-base, microsoft/deberta-v3-base, ...

    python preprocess.py --model_name microsoft/deberta-v3-base
"""
import argparse
import json
import os

import pandas as pd
import torch
from transformers import AutoTokenizer

from labels_util import get_labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/blind_spot_multilabel.csv")
    ap.add_argument("--model_name", default="microsoft/deberta-v3-base")
    ap.add_argument("--max_len", type=int, default=128)
    ap.add_argument("--out_dir", default="processed")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    LABELS = get_labels(df)
    tok = AutoTokenizer.from_pretrained(args.model_name)
    os.makedirs(args.out_dir, exist_ok=True)

    for split, sub in df.groupby("split"):
        enc = tok(sub.text.astype(str).tolist(), truncation=True, padding="max_length",
                  max_length=args.max_len, return_tensors="pt")
        labels = torch.tensor(sub[LABELS].values, dtype=torch.float32)
        torch.save({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"],
                    "labels": labels}, os.path.join(args.out_dir, f"{split}.pt"))
        print(f"{split:18s} {tuple(enc['input_ids'].shape)}  labels {tuple(labels.shape)}")

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({"labels": LABELS, "model_name": args.model_name, "max_len": args.max_len}, f, indent=2)
    print("Preprocessing complete ->", args.out_dir)


if __name__ == "__main__":
    main()
