"""
BlindSpotClassifier: multi-task text classifier over (statement, context)
pairs, predicting:
    1. blind_spot_category  (6-way: the 5 categories + "none")
    2. confidence_tier      (3-way: low/medium/high) — trained jointly as
       an auxiliary target, per DATASET_README.md's plan for this dataset.

Architecture: a shared transformer encoder (default distilroberta-base —
small enough to fine-tune on a ~50-100 row seed set without immediately
overfitting into noise) with two independent linear heads over the pooled
[CLS] representation, matching the pattern already used by
stt_emotion.text_emotion.TextEmotionModel (encoder + head(s), optional
fine-tuned checkpoint).

Until scripts/train_reasoning_classifier.py has been run and produces a
checkpoint, this class is still usable end-to-end with an *untrained*
head — exactly like SpeechEmotionModel/TextEmotionModel behave before
fine-tuning. Callers should treat predictions from an untrained model as
noise, not signal; `BlindSpotClassifier.is_trained` tells you which case
you're in.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from stt_emotion.config import (
    BLIND_SPOT_CATEGORIES,
    CONFIDENCE_TIERS,
    NUM_BLIND_SPOT_CATEGORIES,
    NUM_CONFIDENCE_TIERS,
    ReasoningConfig,
)


@dataclass
class ClassifierOutput:
    category: str
    category_probs: np.ndarray          # (NUM_BLIND_SPOT_CATEGORIES,)
    category_confidence: float          # softmax max prob for `category`
    confidence_tier: str
    confidence_tier_probs: np.ndarray   # (NUM_CONFIDENCE_TIERS,)


class BlindSpotClassifier(nn.Module):
    def __init__(self, config: Optional[ReasoningConfig] = None):
        super().__init__()
        self.config = config or ReasoningConfig()

        self.tokenizer = AutoTokenizer.from_pretrained(self.config.classifier_model_name)
        self.encoder = AutoModel.from_pretrained(self.config.classifier_model_name)
        hidden = self.encoder.config.hidden_size

        self.category_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, NUM_BLIND_SPOT_CATEGORIES),
        )
        self.confidence_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, NUM_CONFIDENCE_TIERS),
        )

        self.is_trained = False
        if self.config.classifier_checkpoint:
            state_dict = torch.load(self.config.classifier_checkpoint, map_location="cpu")
            self.load_state_dict(state_dict)
            self.is_trained = True

        self.device = torch.device(
            self.config.device if (self.config.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.to(self.device)
        self.eval()

    @staticmethod
    def _format_input(statement: str, context: str) -> str:
        # Matches the two-field structure of reasoning_blindspot_dataset.csv:
        # the classifier sees the statement in its context, not in isolation.
        return f"Context: {context}\nStatement: {statement}"

    def _tokenize(self, statement: str, context: str):
        text = self._format_input(statement, context)
        return self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.config.classifier_max_length,
            return_tensors="pt",
        ).to(self.device)

    def forward(self, statement: str, context: str):
        inputs = self._tokenize(statement, context)
        pooled = self.encoder(**inputs).last_hidden_state[:, 0, :]  # (1, H), CLS token
        return self.category_head(pooled), self.confidence_head(pooled)

    @torch.no_grad()
    def predict(self, statement: str, context: str = "") -> ClassifierOutput:
        category_logits, tier_logits = self.forward(statement, context)

        category_probs = torch.softmax(category_logits, dim=-1).squeeze(0).cpu().numpy()
        tier_probs = torch.softmax(tier_logits, dim=-1).squeeze(0).cpu().numpy()

        category_idx = int(np.argmax(category_probs))
        tier_idx = int(np.argmax(tier_probs))

        return ClassifierOutput(
            category=BLIND_SPOT_CATEGORIES[category_idx],
            category_probs=category_probs,
            category_confidence=float(category_probs[category_idx]),
            confidence_tier=CONFIDENCE_TIERS[tier_idx],
            confidence_tier_probs=tier_probs,
        )
