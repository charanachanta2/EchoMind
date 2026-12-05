"""
Dataset Loader
-----------------
Reads the downloaded GoEmotions and MELD files and maps their native
label sets onto the 5-class emotion schema the prototype pipeline
already uses (stressed, frustrated, sad, happy, neutral) -- the same
schema `modules/text_emotion.py` predicts. This is what lets us run a
real, dataset-grounded evaluation instead of only the small hand-picked
sanity set.

GoEmotions has 27 fine-grained categories + neutral; MELD has 7
(anger, disgust, fear, joy, neutral, sadness, surprise). Both are
collapsed onto our 5 classes via the mappings below, which follow the
same grouping logic as GoEmotions' own published Ekman mapping.
"""
import csv
import json
import os
import random

_HERE = os.path.dirname(os.path.abspath(__file__))
_DATASETS_DIR = os.path.join(os.path.dirname(_HERE), "datasets")

GOEMOTIONS_DIR = os.path.join(_DATASETS_DIR, "goemotions")
MELD_DIR = os.path.join(_DATASETS_DIR, "meld")

# Fine-grained GoEmotions label -> our 5-class schema.
_GOEMOTIONS_TO_OURS = {
    "fear": "stressed", "nervousness": "stressed",
    "anger": "frustrated", "annoyance": "frustrated", "disapproval": "frustrated", "disgust": "frustrated",
    "sadness": "sad", "disappointment": "sad", "embarrassment": "sad", "grief": "sad", "remorse": "sad",
    "joy": "happy", "amusement": "happy", "approval": "happy", "excitement": "happy", "gratitude": "happy",
    "love": "happy", "optimism": "happy", "relief": "happy", "pride": "happy", "admiration": "happy",
    "desire": "happy", "caring": "happy",
    "neutral": "neutral", "surprise": "neutral", "realization": "neutral", "confusion": "neutral", "curiosity": "neutral",
}

# MELD's 7-class label -> our 5-class schema.
_MELD_TO_OURS = {
    "fear": "stressed",
    "anger": "frustrated", "disgust": "frustrated",
    "sadness": "sad",
    "joy": "happy",
    "neutral": "neutral", "surprise": "neutral",
}


def _load_emotion_index(goemotions_dir: str):
    with open(os.path.join(goemotions_dir, "emotions.txt")) as f:
        return [line.strip() for line in f if line.strip()]


def load_goemotions(split: str = "dev", limit: int = None, seed: int = 42):
    """Returns a list of (text, mapped_label) tuples.

    GoEmotions rows can carry multiple labels per example (comma-separated
    indices); we keep the row only when all its labels map to the SAME one
    of our 5 classes, to avoid injecting ambiguous supervision signal.
    """
    assert split in ("train", "dev", "test")
    emotions = _load_emotion_index(GOEMOTIONS_DIR)
    path = os.path.join(GOEMOTIONS_DIR, f"{split}.tsv")

    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) < 2:
                continue
            text, label_ids = row[0], row[1]
            ids = [int(i) for i in label_ids.split(",")]
            mapped = {_GOEMOTIONS_TO_OURS.get(emotions[i], "neutral") for i in ids}
            if len(mapped) == 1:
                rows.append((text, next(iter(mapped))))

    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def load_meld(split: str = "dev", limit: int = None, seed: int = 42):
    """Returns a list of (utterance_text, mapped_label) tuples from MELD."""
    assert split in ("train", "dev", "test")
    path = os.path.join(MELD_DIR, f"{split}_sent_emo.csv")

    rows = []
    with open(path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row.get("Utterance", "").strip()
            emotion = row.get("Emotion", "").strip().lower()
            if not text or emotion not in _MELD_TO_OURS:
                continue
            rows.append((text, _MELD_TO_OURS[emotion]))

    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def load_synthetic_conversations(path: str = None):
    """Loads the generated custom conversational dataset (see
    scripts/generate_synthetic_conversations.py)."""
    path = path or os.path.join(_DATASETS_DIR, "synthetic", "custom_conversations.json")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    ge = load_goemotions("dev", limit=5)
    print("GoEmotions sample:")
    for text, label in ge:
        print(f"  [{label}] {text}")

    meld = load_meld("dev", limit=5)
    print("\nMELD sample:")
    for text, label in meld:
        print(f"  [{label}] {text}")
