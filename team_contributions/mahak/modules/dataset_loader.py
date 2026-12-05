"""Loaders mapping GoEmotions / MELD to the 5 broad classes."""
import os
import pandas as pd
from .labels import GOEMO_MAP, MELD_MAP, C2I


def load_goemotions(root="datasets/goemotions", split="train"):
    """Returns DataFrame[text, label(int)]. Uses first emotion of multi-label rows."""
    names = [l.strip() for l in open(os.path.join(root, "emotions.txt"))]
    df = pd.read_csv(os.path.join(root, f"{split}.tsv"), sep="\t", header=None,
                     names=["text", "ids", "id"])
    def lab(ids):
        return GOEMO_MAP.get(names[int(str(ids).split(",")[0])], "neutral")
    df["label"] = df["ids"].map(lab).map(C2I)
    return df[["text", "label"]]


def load_meld(root="datasets/meld", split="train", audio_dir=None):
    """Returns DataFrame[text, label, audio_path]. Audio path expects
    <audio_dir>/dia{Dialogue_ID}_utt{Utterance_ID}.wav (extract from MELD videos with ffmpeg)."""
    df = pd.read_csv(os.path.join(root, f"{split}_sent_emo.csv"))
    df["label"] = df["Emotion"].map(MELD_MAP).map(C2I)
    df["text"] = df["Utterance"]
    audio_dir = audio_dir or os.path.join(root, f"audio_{split}")
    df["audio_path"] = df.apply(
        lambda r: os.path.join(audio_dir, f"dia{r.Dialogue_ID}_utt{r.Utterance_ID}.wav"), axis=1)
    return df[["text", "label", "audio_path"]]
