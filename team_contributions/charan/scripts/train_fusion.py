"""
Train AttentionFusion on top of frozen (already fine-tuned) speech + text
emotion encoders, using a paired manifest CSV (columns: `audio_path`,
`text`, `label`) — e.g. MELD, which has aligned audio + transcript +
emotion label per utterance.

The unimodal encoders are frozen here; only the fusion module is
trained. This keeps training fast and avoids catastrophic forgetting of
the unimodal models, matching the "attention-based fusion" role in
Section 4 (combine, don't retrain, the unimodal predictions).

Usage:
    python scripts/train_fusion.py \
        --train_csv data/paired_train.csv \
        --val_csv data/paired_val.csv \
        --speech_checkpoint checkpoints/speech_emotion_wav2vec2.pt \
        --text_checkpoint checkpoints/text_emotion_roberta \
        --output checkpoints/fusion.pt
"""

import argparse
import os
import sys

import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from stt_emotion.config import PipelineConfig, EMOTION_LABELS
from stt_emotion.speech_emotion import SpeechEmotionModel
from stt_emotion.text_emotion import TextEmotionModel
from stt_emotion.fusion import AttentionFusion

LABEL2ID = {label: i for i, label in enumerate(EMOTION_LABELS)}


class PairedEmotionDataset(Dataset):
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
            raise ValueError(f"{row['audio_path']} is {sr}Hz, expected {self.sample_rate}Hz")
        return waveform, row["text"], LABEL2ID[row["label"]]


def collate(batch):
    waveforms, texts, labels = zip(*batch)
    return list(waveforms), list(texts), torch.tensor(labels, dtype=torch.long)


def run_epoch(speech_model, text_model, fusion, loader, optimizer, device, train: bool):
    fusion.train(train)
    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss, all_preds, all_labels = 0.0, [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for waveforms, texts, labels in tqdm(loader, leave=False):
            labels = labels.to(device)

            # Unimodal encoders are frozen — embeddings computed without grad.
            speech_embeds = torch.cat(
                [speech_model.embed(w, speech_model.config.speech_emotion_sample_rate) for w in waveforms],
                dim=0,
            )
            text_embeds = torch.cat([text_model.embed(t) for t in texts], dim=0)

            logits = fusion(speech_embeds, text_embeds)
            loss = loss_fn(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            all_preds.extend(logits.argmax(dim=-1).detach().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return avg_loss, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--speech_checkpoint", required=True)
    parser.add_argument("--text_checkpoint", required=True)
    parser.add_argument("--output", default="checkpoints/fusion.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--hidden_dim", type=int, default=256)
    args = parser.parse_args()

    config = PipelineConfig(
        speech_emotion_checkpoint=args.speech_checkpoint,
        text_emotion_checkpoint=args.text_checkpoint,
        fusion_hidden_dim=args.hidden_dim,
    )

    speech_model = SpeechEmotionModel(config)
    text_model = TextEmotionModel(config)
    device = speech_model.device

    # Freeze unimodal encoders — only the fusion head is trained here.
    for p in speech_model.parameters():
        p.requires_grad = False
    for p in text_model.parameters():
        p.requires_grad = False

    fusion = AttentionFusion(
        speech_dim=speech_model.encoder.config.hidden_size,
        text_dim=text_model.model.config.hidden_size,
        hidden_dim=args.hidden_dim,
        num_labels=config.num_emotions,
    ).to(device)

    train_ds = PairedEmotionDataset(args.train_csv, config.speech_emotion_sample_rate)
    val_ds = PairedEmotionDataset(args.val_csv, config.speech_emotion_sample_rate)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(fusion.parameters(), lr=args.lr)

    best_f1 = -1.0
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(
            speech_model, text_model, fusion, train_loader, optimizer, device, train=True
        )
        val_loss, val_acc, val_f1 = run_epoch(
            speech_model, text_model, fusion, val_loader, optimizer, device, train=False
        )
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(fusion.state_dict(), args.output)
            print(f"  -> saved new best fusion checkpoint to {args.output}")

    print(f"Done. Best val F1 = {best_f1:.4f}")


if __name__ == "__main__":
    main()
