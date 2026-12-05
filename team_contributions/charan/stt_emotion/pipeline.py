"""
EmotionPipeline: ties Whisper -> Wav2Vec2 -> RoBERTa -> AttentionFusion
into the "Speech Processing" + "Emotion Recognition" stages of the
overall methodology (Section 2, Steps 1-2).

    audio (waveform or file path)
        |
        +--> WhisperTranscriber -----------------> transcript (str)
        |
        +--> SpeechEmotionModel.embed() --> speech_embedding
        |
    transcript --> TextEmotionModel.embed() --> text_embedding
        |
        +--> AttentionFusion(speech_embedding, text_embedding) --> fused emotion

If no fusion checkpoint has been trained yet, `EmotionPipeline` falls
back to averaging the two unimodal softmax distributions, so the
pipeline is runnable end-to-end before AttentionFusion is fine-tuned.
"""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch

from .config import PipelineConfig, EMOTION_LABELS
from .stt import WhisperTranscriber, TranscriptionResult
from .speech_emotion import SpeechEmotionModel
from .text_emotion import TextEmotionModel
from .fusion import AttentionFusion


@dataclass
class PipelineOutput:
    transcript: str
    speech_emotion_probs: np.ndarray   # (num_emotions,)
    text_emotion_probs: np.ndarray     # (num_emotions,)
    fused_emotion_probs: np.ndarray    # (num_emotions,)
    predicted_emotion: str
    used_trained_fusion: bool


class EmotionPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()

        self.transcriber = WhisperTranscriber(self.config)
        self.speech_emotion = SpeechEmotionModel(self.config)
        self.text_emotion = TextEmotionModel(self.config)

        self.fusion: Optional[AttentionFusion] = None
        if self.config.fusion_checkpoint:
            speech_dim = self.speech_emotion.encoder.config.hidden_size
            text_dim = self.text_emotion.model.config.hidden_size
            self.fusion = AttentionFusion(
                speech_dim=speech_dim,
                text_dim=text_dim,
                hidden_dim=self.config.fusion_hidden_dim,
                num_labels=self.config.num_emotions,
            )
            state_dict = torch.load(self.config.fusion_checkpoint, map_location="cpu")
            self.fusion.load_state_dict(state_dict)
            self.fusion.to(self.speech_emotion.device)
            self.fusion.eval()

    def run(
        self,
        audio: Union[str, np.ndarray],
        sample_rate: Optional[int] = None,
    ) -> PipelineOutput:
        # 1. Speech -> text
        transcription: TranscriptionResult = self.transcriber.transcribe(audio, sample_rate=sample_rate)
        transcript = transcription.text

        # Need a waveform + sample rate for the speech-emotion model even
        # if `audio` was passed as a file path to Whisper. Resample to the
        # rate Wav2Vec2 was trained on — the feature extractor will not do
        # this for us.
        waveform, sr = self._as_waveform(audio, sample_rate)
        waveform, sr = self._speech_emotion_input(waveform, sr)

        # 2. Unimodal emotion predictions
        speech_probs = self.speech_emotion.predict(waveform, sr)
        text_probs = self.text_emotion.predict(transcript)

        # 3. Fusion (trained cross-attention fusion if available, else average)
        if self.fusion is not None:
            with torch.no_grad():
                speech_embed = self.speech_emotion.embed(waveform, sr)
                text_embed = self.text_emotion.embed(transcript)
                fused_logits = self.fusion(speech_embed, text_embed)
                fused_probs = torch.softmax(fused_logits, dim=-1).squeeze(0).cpu().numpy()
            used_trained_fusion = True
        else:
            fused_probs = (speech_probs + text_probs) / 2.0
            used_trained_fusion = False

        predicted_idx = int(np.argmax(fused_probs))
        predicted_emotion = EMOTION_LABELS[predicted_idx]

        return PipelineOutput(
            transcript=transcript,
            speech_emotion_probs=speech_probs,
            text_emotion_probs=text_probs,
            fused_emotion_probs=fused_probs,
            predicted_emotion=predicted_emotion,
            used_trained_fusion=used_trained_fusion,
        )

    @staticmethod
    def _as_waveform(audio: Union[str, np.ndarray], sample_rate: Optional[int]):
        """Ensure we have (waveform: np.ndarray, sample_rate: int) for the
        speech-emotion model, loading from disk if `audio` was a path."""
        if isinstance(audio, np.ndarray):
            if sample_rate is None:
                raise ValueError("sample_rate is required when passing a raw waveform")
            return audio, sample_rate

        import soundfile as sf
        waveform, sr = sf.read(audio, dtype="float32", always_2d=False)
        if waveform.ndim > 1:  # downmix stereo -> mono
            waveform = waveform.mean(axis=1)
        return waveform, sr

    def _speech_emotion_input(self, waveform: np.ndarray, sr: int):
        """Resample to the rate SpeechEmotionModel/Wav2Vec2 actually expects.

        Wav2Vec2's feature extractor does NOT resample on its own — passing
        a mismatched `sampling_rate` just mislabels the array, it doesn't
        fix it. Any file that isn't already at the target rate must be
        resampled here or speech-emotion embeddings will be silently wrong.
        """
        target_sr = self.config.speech_emotion_sample_rate
        if sr == target_sr:
            return waveform, sr
        import librosa
        resampled = librosa.resample(waveform, orig_sr=sr, target_sr=target_sr)
        return resampled, target_sr
