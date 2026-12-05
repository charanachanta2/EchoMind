"""
Fine-tune RoBERTa for text emotion classification on a MELD/GoEmotions-
style CSV (columns: `text`, `label` — label is a string in EMOTION_LABELS).

Usage:
    python scripts/train_text_emotion.py \
        --train_csv data/text_emotion_train.csv \
        --val_csv data/text_emotion_val.csv \
        --output_dir checkpoints/text_emotion_roberta
"""

import argparse

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from stt_emotion.config import EMOTION_LABELS, NUM_EMOTIONS

LABEL2ID = {label: i for i, label in enumerate(EMOTION_LABELS)}


def load_dataset(csv_path: str, tokenizer, max_length: int) -> Dataset:
    df = pd.read_csv(csv_path)
    df["label"] = df["label"].map(LABEL2ID)
    if df["label"].isna().any():
        bad = df[df["label"].isna()]
        raise ValueError(f"Found labels outside EMOTION_LABELS: {bad}")

    ds = Dataset.from_pandas(df[["text", "label"]])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)

    return ds.map(tokenize, batched=True)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="weighted", zero_division=0)
    return {
        "accuracy": accuracy_score(labels, preds),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", required=True)
    parser.add_argument("--val_csv", required=True)
    parser.add_argument("--model_name", default="roberta-base")
    parser.add_argument("--output_dir", default="checkpoints/text_emotion_roberta")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=NUM_EMOTIONS)

    train_ds = load_dataset(args.train_csv, tokenizer, args.max_length)
    val_ds = load_dataset(args.val_csv, tokenizer, args.max_length)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        fp16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Saved fine-tuned text emotion model to {args.output_dir}")


if __name__ == "__main__":
    main()
