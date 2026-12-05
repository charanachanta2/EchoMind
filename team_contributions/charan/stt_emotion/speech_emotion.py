"""
Speech emotion recognition via Wav2Vec2 (methodology Section 2, Step 2 /
Section 4 "Speech Emotion" row).

Loads a pretrained Wav2Vec2 encoder and attaches a small classification
head over the pooled hidden states. If `speech_emotion_checkpoint` is
set, the fine-tuned classifier weights are loaded on top.
"""

from typing import Optional

import torch
import torch.nn as nn
import numpy as np
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor

from .config import PipelineConfig, NUM_EMOTIONS


class Wav2Vec2EmotionHead(nn.Module):
    """Mean-pool the Wav2Vec2 hidden states, then classify."""

    def __init__(self, encoder_dim: int, num_labels: int = NUM_EMOTIONS, dropout: float = 0.1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(encoder_dim // 2, num_labels),
        )

    def forward(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.classifier(pooled_hidden)


class SpeechEmotionModel(nn.Module):
    """Wav2Vec2 encoder + emotion classification head, plus an embedding
    accessor for use by the fusion module."""

    def __init__(self, config: PipelineConfig):
        super().__init__()
        self.config = config
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            config.speech_emotion_model_name
        )
        self.encoder = Wav2Vec2Model.from_pretrained(config.speech_emotion_model_name)
        self.head = Wav2Vec2EmotionHead(self.encoder.config.hidden_size, config.num_emotions)

        if config.speech_emotion_checkpoint:
            state_dict = torch.load(config.speech_emotion_checkpoint, map_location="cpu")
            self.load_state_dict(state_dict)

        self.device = torch.device(
            config.device if (config.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.to(self.device)
        self.eval()

    def _prepare(self, waveform: np.ndarray, sample_rate: int) -> torch.Tensor:
        inputs = self.feature_extractor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        )
        return inputs.input_values.to(self.device)

    def embed(self, waveform: np.ndarray, sample_rate: int) -> torch.Tensor:
        """Return the pooled (mean-over-time) hidden state — used as the
        speech-side embedding for fusion."""
        input_values = self._prepare(waveform, sample_rate)
        with torch.no_grad():
            hidden_states = self.encoder(input_values).last_hidden_state  # (1, T, H)
            pooled = hidden_states.mean(dim=1)  # (1, H)
        return pooled

    @torch.no_grad()
    def forward(self, waveform: np.ndarray, sample_rate: int) -> torch.Tensor:
        """Return raw emotion logits, shape (1, num_emotions)."""
        pooled = self.embed(waveform, sample_rate)
        return self.head(pooled)

    def predict(self, waveform: np.ndarray, sample_rate: int):
        logits = self.forward(waveform, sample_rate)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs
