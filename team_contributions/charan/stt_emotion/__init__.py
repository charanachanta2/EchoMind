"""
stt_emotion
-----------
Speech-to-text + multimodal emotion recognition module for the
Multimodal Voice Companion project (Section 1-2 of the methodology,
"Speech Processing" + "Emotion Recognition" stages).

Public API:
    WhisperTranscriber   - speech -> text (Whisper-large-v3)
    SpeechEmotionModel   - speech -> emotion logits (Wav2Vec2)
    TextEmotionModel     - text -> emotion logits (RoBERTa)
    AttentionFusion      - combine speech + text emotion representations
    EmotionPipeline      - end-to-end orchestrator (audio in -> transcript + emotion out)
"""

from .config import EMOTION_LABELS, PipelineConfig
from .stt import WhisperTranscriber
from .speech_emotion import SpeechEmotionModel
from .text_emotion import TextEmotionModel
from .fusion import AttentionFusion
from .pipeline import EmotionPipeline, PipelineOutput

__all__ = [
    "EMOTION_LABELS",
    "PipelineConfig",
    "WhisperTranscriber",
    "SpeechEmotionModel",
    "TextEmotionModel",
    "AttentionFusion",
    "EmotionPipeline",
    "PipelineOutput",
]
