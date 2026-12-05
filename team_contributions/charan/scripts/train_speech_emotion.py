"""
Fine-tune the Wav2Vec2 speech emotion model on a MELD-style manifest CSV
(columns: `audio_path`, `label` — label is a string in EMOTION_LABELS).

This trains SpeechEmotionModel (encoder + classification head) end-to-end
with a plain PyTorch loop, since the model isn't a HF
AutoModelForSequenceClassification subclass.

Usage:
    python scripts/train_speech_emotion.py \
        --train_csv data/speech_emotion_train.csv \
        --val_csv data/speech_emotion_val.csv \
        --output checkpoints/speech_emotion_wav2vec2.pt
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from stt_emotion.config import PipelineConfig, EMOTION_LABELS
from stt_emotion.speech_emotion import SpeechEmotionModel

LABEL2ID = {label: i for i, label in enumerate(EMOTION_LABELS)}


class SpeechEmotionDataset(Dataset):
    def __init__(self, csv_path: str, sample_rate: int = 16000):
        self.df = pd.read_csv(csv_path)
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        waveform, sr = sf.read(row["audio_path"], dtype="float32", always_2d=False)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if sr != self.sample_rate:
            raise ValueError(
                f"{row['audio_path']} is {sr}Hz, expected {self.sample_rate}Hz — resample your manifest first"
            )
        label = LABEL2ID[row["label"]]
        return waveform, label


def collate_batch(batch, model: SpeechEmotionModel):
    """Feature-extract + pad each waveform individually (Wav2Vec2 inputs
    are variable-length), returning a padded input tensor + labels."""
    waveforms, labels = zip(*batch)
    inputs = model.feature_extractor(
        list(waveforms),
        sampling_rate=model.config.speech_emotion_sample_rate,
        return_tensors="pt",
        padding=True,
    )
    return inputs.input_values, torch.tensor(labels, dtype=torch.long)


def run_epoch(model, head, loader, optimizer, device, train: bool):
    model.encoder.train(train)
    head.train(train)
    total_loss, all_preds, all_labels = 0.0, [], []
    loss_fn = torch.nn.CrossEntropyLoss()

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for input_values, labels in tqdm(loader, leave=False):
            input_values, labels = input_values.to(device), labels.to(device)

            hidden = model.encoder(input_values).last_hidden_state.mean(dim=1)
            logits = head(hidden)
            loss = loss_fn(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            all_preds.extend(logits.argmax(dim=-1).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return avg_loss, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--output", default="checkpoints/speech_emotion_wav2vec2.pt")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()

    config = PipelineConfig()
    model = SpeechEmotionModel(config)  # encoder + head, uninitialized head weights
    device = model.device

    train_ds = SpeechEmotionDataset(args.train_csv, config.speech_emotion_sample_rate)
    val_ds = SpeechEmotionDataset(args.val_csv, config.speech_emotion_sample_rate)

    collate = lambda batch: collate_batch(batch, model)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    params = list(model.encoder.parameters()) + list(model.head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    best_f1 = -1.0
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(model, model.head, train_loader, optimizer, device, train=True)
        val_loss, val_acc, val_f1 = run_epoch(model, model.head, val_loader, optimizer, device, train=False)

        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), args.output)
            print(f"  -> saved new best checkpoint to {args.output}")

    print(f"Done. Best val F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
