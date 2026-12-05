"""
Dataset download script.

Fetches the two public datasets named in the finalized plan:

  - GoEmotions  (Demszky et al., 2020)  -- fine-grained text emotion,
    27 categories + neutral, ~58k Reddit comments.
    Source: google-research/google-research GitHub repo.

  - MELD        (Poria et al., 2019)    -- multimodal conversational
    emotion recognition, Friends TV show dialogues.
    Source: declare-lab/MELD GitHub repo.

IMPORTANT — what this script does and does NOT get you:
  - It downloads the TEXT + EMOTION/SENTIMENT LABEL CSVs/TSVs for both
    datasets (the part needed to train/evaluate the text-emotion module
    and to prototype the fusion/memory/reasoning modules on real labels).
  - MELD's AUDIO and VIDEO files are ~10GB+ and hosted separately from
    the GitHub repo (not on GitHub at all). This script does not fetch
    them. Wav2Vec2 fine-tuning (Week 2-3 of the plan) will need that
    audio download run separately, from an environment with access to
    MELD's hosting site.
  - GoEmotions' raw per-rater annotations (with rater IDs / agreement
    counts) are a separate, larger file. This script fetches the
    train/dev/test splits already prepared with majority-vote labels,
    which is what's needed for training a classifier.

Usage:
    python scripts/download_datasets.py
    python scripts/download_datasets.py --out datasets   # default
"""
import argparse
import os
import urllib.request

GOEMOTIONS_BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"
MELD_BASE = "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD"

GOEMOTIONS_FILES = ["train.tsv", "dev.tsv", "test.tsv", "emotions.txt",
                     "ekman_mapping.json", "sentiment_mapping.json"]
MELD_FILES = {
    "train_sent_emo.csv": "train_sent_emo.csv",
    "dev_sent_emo.csv": "dev_sent_emo.csv",
    "test_sent_emo.csv": "test_sent_emo.csv",
}


def _download(url: str, dest: str):
    print(f"  {url}\n  -> {dest}")
    urllib.request.urlretrieve(url, dest)
    size_kb = os.path.getsize(dest) / 1024
    print(f"     {size_kb:.1f} KB")


def download_goemotions(out_dir: str):
    target = os.path.join(out_dir, "goemotions")
    os.makedirs(target, exist_ok=True)
    print("Downloading GoEmotions (text emotion, Demszky et al. 2020) ...")
    for fname in GOEMOTIONS_FILES:
        _download(f"{GOEMOTIONS_BASE}/{fname}", os.path.join(target, fname))


def download_meld(out_dir: str):
    target = os.path.join(out_dir, "meld")
    os.makedirs(target, exist_ok=True)
    print("Downloading MELD text + emotion/sentiment labels (Poria et al. 2019) ...")
    for remote, local in MELD_FILES.items():
        _download(f"{MELD_BASE}/{remote}", os.path.join(target, local))
    print("  NOTE: MELD audio/video is NOT downloaded by this script (separate,")
    print("        large hosting outside GitHub). Only text + emotion labels.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets"))
    parser.add_argument("--only", choices=["goemotions", "meld", "all"], default="all")
    args = parser.parse_args()

    if args.only in ("goemotions", "all"):
        download_goemotions(args.out)
    if args.only in ("meld", "all"):
        download_meld(args.out)

    print("\nDone. See modules/dataset_loader.py to load these into the pipeline's format.")


if __name__ == "__main__":
    main()
