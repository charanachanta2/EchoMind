"""
Fine-tune BlindSpotClassifier (shared encoder + category head + confidence
tier head) on reasoning_blindspot_dataset.csv (or an expanded version of
it). Plain PyTorch loop, since it's a two-head model rather than a single
HF AutoModelForSequenceClassification.

IMPORTANT — dataset size: at 53 rows (the current dataset), this is only
enough to sanity-check that the training loop runs and to catch gross
bugs; the roadmap slide's target is 40-60 examples *per category*
(~240-360 rows) before treating classifier metrics as meaningful. Loss
and F1 numbers from this run are diagnostic, not a claim of a validated
model.

Usage:
    python scripts/train_reasoning_classifier.py \
        --csv reasoning_blindspot_dataset.csv \
        --output checkpoints/blindspot_classifier.pt \
        --val_fraction 0.2
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from stt_emotion.config import BLIND_SPOT_CATEGORIES, CONFIDENCE_TIERS, ReasoningConfig
from reasoning.classifier import BlindSpotClassifier

CATEGORY2ID = {c: i for i, c in enumerate(BLIND_SPOT_CATEGORIES)}
TIER2ID = {t: i for i, t in enumerate(CONFIDENCE_TIERS)}


class BlindSpotDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return row["statement"], row["context"], CATEGORY2ID[row["blind_spot_category"]], TIER2ID[row["confidence_tier"]]


def collate(batch, tokenizer, max_length, device):
    statements, contexts, cat_labels, tier_labels = zip(*batch)
    texts = [f"Context: {c}\nStatement: {s}" for s, c in zip(statements, contexts)]
    inputs = tokenizer(
        list(texts), truncation=True, padding=True, max_length=max_length, return_tensors="pt"
    ).to(device)
    return inputs, torch.tensor(cat_labels, dtype=torch.long).to(device), torch.tensor(tier_labels, dtype=torch.long).to(device)


def run_epoch(model, loader, optimizer, tier_loss_weight, train: bool):
    model.encoder.train(train)
    model.category_head.train(train)
    model.confidence_head.train(train)

    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss, all_cat_preds, all_cat_labels = 0.0, [], []
    n = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for inputs, cat_labels, tier_labels in tqdm(loader, leave=False):
            pooled = model.encoder(**inputs).last_hidden_state[:, 0, :]
            cat_logits = model.category_head(pooled)
            tier_logits = model.confidence_head(pooled)

            cat_loss = loss_fn(cat_logits, cat_labels)
            tier_loss = loss_fn(tier_logits, tier_labels)
            loss = cat_loss + tier_loss_weight * tier_loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            bsz = cat_labels.size(0)
            total_loss += loss.item() * bsz
            n += bsz
            all_cat_preds.extend(cat_logits.argmax(dim=-1).detach().cpu().numpy())
            all_cat_labels.extend(cat_labels.cpu().numpy())

    avg_loss = total_loss / max(n, 1)
    acc = accuracy_score(all_cat_labels, all_cat_preds)
    f1 = f1_score(all_cat_labels, all_cat_preds, average="weighted", zero_division=0)
    return avg_loss, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="reasoning_blindspot_dataset.csv")
    parser.add_argument("--output", default="checkpoints/blindspot_classifier.pt")
    parser.add_argument("--model_name", default="distilroberta-base")
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--tier_loss_weight", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.csv)

    # Stratify on category so small classes still appear in both splits.
    # NOTE: this is a random split of the *same* authored batch, which
    # DATASET_README.md explicitly flags as not a substitute for a
    # genuinely held-out split (different sources/authors). Fine for a
    # sanity-check run; replace before reporting real eval numbers.
    train_df, val_df = train_test_split(
        df, test_size=args.val_fraction, random_state=args.seed,
        stratify=df["blind_spot_category"],
    )
    print(f"Train rows: {len(train_df)}  Val rows: {len(val_df)}")

    config = ReasoningConfig(classifier_model_name=args.model_name, device=args.device)
    model = BlindSpotClassifier(config)
    device = model.device

    collate_fn = lambda b: collate(b, model.tokenizer, config.classifier_max_length, device)
    train_loader = DataLoader(BlindSpotDataset(train_df), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(BlindSpotDataset(val_df), batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    params = list(model.encoder.parameters()) + list(model.category_head.parameters()) + list(model.confidence_head.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    best_f1 = -1.0
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_f1 = run_epoch(model, train_loader, optimizer, args.tier_loss_weight, train=True)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, optimizer, args.tier_loss_weight, train=False)
        print(
            f"Epoch {epoch}: train_loss={train_loss:.4f} train_f1={train_f1:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), args.output)
            print(f"  -> saved new best checkpoint to {args.output}")

    print(f"Done. Best val F1 = {best_f1:.4f}")
    if len(df) < 240:
        print(
            f"NOTE: trained on {len(df)} rows total, well under the "
            "40-60/category (~240-360 row) target — treat these metrics as "
            "a smoke test, not a validated result."
        )


if __name__ == "__main__":
    main()
