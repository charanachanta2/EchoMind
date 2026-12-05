"""
Shared configuration and constants for the STT + emotion recognition module.

The 7-way label set matches MELD (Section 3 of the plan) so that the
speech-emotion model (fine-tuned on MELD audio) and the text-emotion
model (fine-tuned on MELD/GoEmotions transcripts) share a common output
space and can be fused directly.
"""

from dataclasses import dataclass, field
from typing import List

# Canonical emotion label set, index-aligned across speech + text models.
EMOTION_LABELS: List[str] = [
    "neutral",
    "joy",
    "sadness",
    "anger",
    "surprise",
    "fear",
    "disgust",
]

NUM_EMOTIONS = len(EMOTION_LABELS)

# The reasoning_blindspot_dataset.csv `emotion_tag` column was hand-written
# independently of EMOTION_LABELS and uses everyday words instead of the
# model's 7-class taxonomy. This maps that column onto EMOTION_LABELS so the
# two can actually be combined (e.g. as an auxiliary classifier input), as
# DATASET_README.md claims they can be. Update this if the CSV grows new
# emotion_tag values.
DATASET_EMOTION_TAG_TO_LABEL = {
    "neutral": "neutral",
    "sad": "sadness",
    "frustrated": "anger",
    "anxious": "fear",
    "stressed": "fear",
}

# Blind-spot category taxonomy (Section 3), shared by the classifier,
# training script, and dataset validator so they can't drift apart.
BLIND_SPOT_CATEGORIES: List[str] = [
    "unsupported_assumption",
    "overgeneralization",
    "contradiction",
    "logical_leap",
    "one_sided_reasoning",
    "none",
]
NUM_BLIND_SPOT_CATEGORIES = len(BLIND_SPOT_CATEGORIES)

CONFIDENCE_TIERS: List[str] = ["low", "medium", "high"]
NUM_CONFIDENCE_TIERS = len(CONFIDENCE_TIERS)


@dataclass
class PipelineConfig:
    """Model checkpoints and runtime options for EmotionPipeline."""

    # --- Speech-to-text ---
    whisper_model_name: str = "openai/whisper-large-v3"
    whisper_device: str = "cuda"          # "cuda" | "cpu" | "mps"
    whisper_language: str = "en"          # set None to let Whisper auto-detect
    whisper_chunk_length_s: int = 30

    # --- Speech emotion (Wav2Vec2) ---
    speech_emotion_model_name: str = "facebook/wav2vec2-base-960h"
    speech_emotion_checkpoint: str = None  # path to fine-tuned weights, if any
    speech_emotion_sample_rate: int = 16000

    # --- Text emotion (RoBERTa) ---
    text_emotion_model_name: str = "roberta-base"
    text_emotion_checkpoint: str = None    # path to fine-tuned weights, if any
    text_emotion_max_length: int = 128

    # --- Fusion ---
    fusion_hidden_dim: int = 256
    fusion_checkpoint: str = None          # path to fine-tuned fusion weights

    # --- Misc ---
    num_emotions: int = field(default=NUM_EMOTIONS)
    device: str = "cuda"                   # device for emotion + fusion models


@dataclass
class ReasoningConfig:
    """Model checkpoints and runtime options for the reasoning blind-spot
    classifier + LLM reasoning modules (methodology Section 4/5)."""

    # --- Trained classifier (reasoning/classifier.py) ---
    classifier_model_name: str = "distilroberta-base"
    classifier_checkpoint: str = None      # path to fine-tuned weights, if any
    classifier_max_length: int = 256
    device: str = "cuda"

    # --- LLM reasoning fallback/complement (reasoning/llm_reasoner.py) ---
    # Set GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment to use this.
    # Swap the model string for whichever Gemini model you have access to.
    llm_model: str = "gemini-2.5-flash"
    llm_max_tokens: int = 400
    llm_temperature: float = 0.4

    # --- Adaptive intervention thresholds (Section 5) ---
    # Below low_confidence_threshold: no intervention, just acknowledge.
    # Between the two: ask a reflective question.
    # At/above high_confidence_threshold: offer a supportive alternative
    # perspective. These operate on the classifier's softmax confidence,
    # not the dataset's hand-labeled confidence_tier column.
    low_confidence_threshold: float = 0.45
    high_confidence_threshold: float = 0.75
