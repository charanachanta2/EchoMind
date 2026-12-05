"""
train_model.py -- fine-tune RoBERTa / DeBERTa for MULTI-LABEL blind-spot detection.
(Replaces train_cnn.py; the original TextCNN head is kept as --head cnn.)

    python preprocess.py --model_name microsoft/deberta-v3-base
    python train_model.py --model_name microsoft/deberta-v3-base --head cls --epochs 4 --out models/deberta_cls
    python train_model.py --model_name roberta-base --head cnn --out models/roberta_cnn     # your original idea

Key differences from the old script
  * BCEWithLogitsLoss (+ pos_weight) instead of CrossEntropy -> several labels can be on at once
  * attention_mask is used; padded positions are masked in pooling / CNN
  * AdamW, separate LR for encoder vs head, linear warm-up/decay, grad clipping, fp16 on GPU
  * validation set drives model selection and per-label threshold tuning (test set is never touched)
"""
import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from metrics_utils import compute_metrics, tune_thresholds


class BlindSpotModel(nn.Module):
    def __init__(self, model_name, num_labels, head="cls", dropout=0.3, n_filters=128):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        h = self.encoder.config.hidden_size
        self.head = head
        if head == "cnn":
            self.convs = nn.ModuleList([nn.Conv1d(h, n_filters, k, padding=k // 2) for k in (3, 4, 5)])
            feat = n_filters * 3
        else:
            feat = h
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feat, num_labels)

    def forward(self, input_ids, attention_mask):
        hs = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(hs.dtype)
        if self.head == "cnn":
            x = (hs * m).transpose(1, 2)                       # zero the padding, [B, H, T]
            pooled = torch.cat([torch.relu(c(x)).max(dim=2).values for c in self.convs], dim=1)
        else:                                                  # masked mean pooling
            pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
        return self.classifier(self.dropout(pooled))


def load_split(path, batch, shuffle):
    d = torch.load(path)
    ds = TensorDataset(d["input_ids"], d["attention_mask"], d["labels"])
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for ids, mask, y in loader:
        logits = model(ids.to(device), mask.to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="microsoft/deberta-v3-base")
    ap.add_argument("--head", choices=["cls", "cnn"], default="cls")
    ap.add_argument("--data_dir", default="processed")
    ap.add_argument("--out", default="models/deberta_cls")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    labels = meta["labels"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    train_loader = load_split(os.path.join(args.data_dir, "train.pt"), args.batch, True)
    val_loader = load_split(os.path.join(args.data_dir, "val.pt"), args.batch * 2, False)

    y_tr = train_loader.dataset.tensors[2]
    pos = y_tr.sum(0).clamp(min=1)
    pos_weight = ((len(y_tr) - pos) / pos).clamp(max=10.0).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = BlindSpotModel(args.model_name, len(labels), args.head).to(device)
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    opt = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": args.lr},
        {"params": head_params, "lr": args.head_lr},
    ], weight_decay=0.01)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for ids, mask, y in train_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(ids, mask)
            loss = criterion(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
        y_val, p_val = predict(model, val_loader, device)
        m, _ = compute_metrics(y_val, p_val, [0.5] * len(labels), labels)
        history.append({"epoch": epoch, "train_loss": running / len(train_loader),
                        "val_macro_f1": m["macro_f1"], "val_micro_f1": m["micro_f1"]})
        print(f"epoch {epoch}/{args.epochs}  loss {running/len(train_loader):.4f}  "
              f"val macro-F1 {m['macro_f1']:.3f}  micro-F1 {m['micro_f1']:.3f}")
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    y_val, p_val = predict(model, val_loader, device)
    thresholds = tune_thresholds(y_val, p_val)
    print("tuned thresholds:", dict(zip(labels, thresholds)))

    os.makedirs(args.out, exist_ok=True)
    torch.save(best_state, os.path.join(args.out, "model.pt"))
    AutoTokenizer.from_pretrained(args.model_name).save_pretrained(args.out)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({"model_name": args.model_name, "head": args.head, "labels": labels,
                   "thresholds": thresholds, "max_len": meta["max_len"], "history": history}, f, indent=2)
    print("saved model to", args.out)
    print(f"next: python evaluate.py --model_dir {args.out}")


if __name__ == "__main__":
    main()
