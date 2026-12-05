"""
Attention-based fusion of speech and text emotion embeddings
(methodology Section 4, "Multimodal Fusion" row).

Design: project both modality embeddings to a shared dimension, then use
a small cross-attention layer where each modality attends to the other
before the two are concatenated and classified. This lets the model
down-weight a modality when it's less informative for a given utterance
(e.g. noisy audio) rather than averaging blindly.
"""

import torch
import torch.nn as nn

from .config import NUM_EMOTIONS


class CrossModalAttention(nn.Module):
    """Single-head scaled dot-product cross-attention, query = one
    modality, key/value = the other."""

    def __init__(self, dim: int):
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.scale = dim ** 0.5

    def forward(self, x_query: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        # x_query, x_kv: (B, dim) -> treat as a length-1 sequence per sample
        q = self.query(x_query).unsqueeze(1)   # (B, 1, dim)
        k = self.key(x_kv).unsqueeze(1)        # (B, 1, dim)
        v = self.value(x_kv).unsqueeze(1)      # (B, 1, dim)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # (B, 1, 1)
        attn_weights = torch.softmax(attn_scores, dim=-1)
        attended = torch.matmul(attn_weights, v).squeeze(1)  # (B, dim)
        return attended


class AttentionFusion(nn.Module):
    """
    Fuses a speech embedding and a text embedding into a single emotion
    prediction.

    Inputs are raw encoder-pooled embeddings (arbitrary, possibly
    different, dimensions); each is first projected into a shared
    `hidden_dim` space, then each modality attends to the other, and the
    two attended vectors are concatenated and classified.
    """

    def __init__(self, speech_dim: int, text_dim: int, hidden_dim: int = 256,
                 num_labels: int = NUM_EMOTIONS, dropout: float = 0.1):
        super().__init__()
        self.speech_proj = nn.Linear(speech_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)

        self.speech_attends_text = CrossModalAttention(hidden_dim)
        self.text_attends_speech = CrossModalAttention(hidden_dim)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_labels),
        )

    def forward(self, speech_embedding: torch.Tensor, text_embedding: torch.Tensor) -> torch.Tensor:
        """
        Args:
            speech_embedding: (B, speech_dim)
            text_embedding:   (B, text_dim)
        Returns:
            fused emotion logits, (B, num_labels)
        """
        speech_h = self.speech_proj(speech_embedding)  # (B, hidden_dim)
        text_h = self.text_proj(text_embedding)         # (B, hidden_dim)

        speech_attended = self.speech_attends_text(speech_h, text_h)
        text_attended = self.text_attends_speech(text_h, speech_h)

        fused = torch.cat([speech_attended, text_attended], dim=-1)  # (B, 2*hidden_dim)
        return self.classifier(fused)
