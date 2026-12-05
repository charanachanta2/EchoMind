"""
Validate reasoning_blindspot_dataset.csv against the schema described in
DATASET_README.md and against stt_emotion.config (EMOTION_LABELS / the
blind-spot category taxonomy), so a bad row or a drifted label set is
caught before it's used to train or demo anything.

Usage:
    python scripts/validate_dataset.py reasoning_blindspot_dataset.csv
"""

import argparse
import os
import sys

import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
# Import config.py directly (not `from stt_emotion import ...`) so this
# script doesn't need torch/transformers installed just to check a CSV.
import importlib.util

_config_path = os.path.join(os.path.dirname(__file__), "..", "stt_emotion", "config.py")
_spec = importlib.util.spec_from_file_location("stt_emotion_config", _config_path)
_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_config)
DATASET_EMOTION_TAG_TO_LABEL = _config.DATASET_EMOTION_TAG_TO_LABEL
EMOTION_LABELS = _config.EMOTION_LABELS

REQUIRED_COLUMNS = [
    "id", "statement", "context", "blind_spot_category",
    "confidence_tier", "emotion_tag", "suggested_response",
]
VALID_CATEGORIES = {
    "unsupported_assumption", "overgeneralization", "contradiction",
    "logical_leap", "one_sided_reasoning", "none",
}
VALID_TIERS = {"low", "medium", "high"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", nargs="?", default="reasoning_blindspot_dataset.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_path)
    errors = []

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")

    if df["id"].duplicated().any():
        errors.append(f"Duplicate ids: {df[df['id'].duplicated()]['id'].tolist()}")

    null_counts = df[REQUIRED_COLUMNS].isna().sum()
    if null_counts.any():
        errors.append(f"Null values found:\n{null_counts[null_counts > 0]}")

    bad_categories = set(df["blind_spot_category"]) - VALID_CATEGORIES
    if bad_categories:
        errors.append(f"blind_spot_category values outside the taxonomy: {bad_categories}")

    bad_tiers = set(df["confidence_tier"]) - VALID_TIERS
    if bad_tiers:
        errors.append(f"confidence_tier values outside low/medium/high: {bad_tiers}")

    unmapped_tags = set(df["emotion_tag"]) - set(DATASET_EMOTION_TAG_TO_LABEL)
    if unmapped_tags:
        errors.append(
            f"emotion_tag values with no entry in DATASET_EMOTION_TAG_TO_LABEL "
            f"(add them to stt_emotion/config.py): {unmapped_tags}"
        )
    else:
        mapped = set(DATASET_EMOTION_TAG_TO_LABEL[t] for t in df["emotion_tag"])
        assert mapped <= set(EMOTION_LABELS), "mapping produced a label outside EMOTION_LABELS"

    print(f"Loaded {len(df)} rows from {args.csv_path}")
    print(f"Category distribution:\n{df['blind_spot_category'].value_counts()}\n")
    print(f"Confidence tier distribution:\n{df['confidence_tier'].value_counts()}\n")
    print(f"emotion_tag -> EMOTION_LABELS mapping in use: {DATASET_EMOTION_TAG_TO_LABEL}\n")

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)

    print("VALIDATION PASSED: schema, taxonomy, and emotion_tag mapping are all consistent.")


if __name__ == "__main__":
    main()
