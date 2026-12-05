"""
Text emotion recognition via fine-tuned RoBERTa (methodology Section 2,
Step 2 / Section 4 "Text Emotion" row).

Uses `AutoModelForSequenceClassification` so a checkpoint fine-tuned with
scripts/train_text_emotion.py (or the Hugging Face Trainer generally)
loads directly, head included.
"""

import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from .config import PipelineConfig, NUM_EMOTIONS


class TextEmotionModel(nn.Module):
    def __init__(self, config: PipelineConfig):
        super().__init__()
        self.config = config
        model_source = config.text_emotion_checkpoint or config.text_emotion_model_name

        self.tokenizer = AutoTokenizer.from_pretrained(config.text_emotion_model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_source,
            num_labels=config.num_emotions,
        )

        self.device = torch.device(
            config.device if (config.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.to(self.device)
        self.eval()

    def _tokenize(self, text: str):
        return self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=self.config.text_emotion_max_length,
            return_tensors="pt",
        ).to(self.device)

    def embed(self, text: str) -> torch.Tensor:
        """Return the [CLS]-equivalent pooled hidden state from the base
        encoder — used as the text-side embedding for fusion."""
        inputs = self._tokenize(text)
        with torch.no_grad():
            outputs = self.model.base_model(**inputs, output_hidden_states=False)
            pooled = outputs.last_hidden_state[:, 0, :]  # (1, H) — <s>/CLS token
        return pooled

    @torch.no_grad()
    def forward(self, text: str) -> torch.Tensor:
        """Return raw emotion logits, shape (1, num_emotions)."""
        inputs = self._tokenize(text)
        outputs = self.model(**inputs)
        return outputs.logits

    def predict(self, text: str):
        logits = self.forward(text)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs
