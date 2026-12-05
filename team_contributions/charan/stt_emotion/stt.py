"""
Speech-to-text via Whisper-large-v3 (methodology Section 2, Step 1).

Wraps Hugging Face's `automatic-speech-recognition` pipeline so the rest
of the codebase depends on a small, stable interface rather than the
Whisper API directly.
"""

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import torch
from transformers import pipeline as hf_pipeline

from .config import PipelineConfig


@dataclass
class TranscriptionResult:
    text: str
    language: Optional[str] = None
    chunks: Optional[list] = None  # word/segment-level timestamps, if requested


class WhisperTranscriber:
    """Thin wrapper around Whisper-large-v3 for speech -> text."""

    def __init__(self, config: PipelineConfig):
        self.config = config
        device = 0 if config.whisper_device == "cuda" and torch.cuda.is_available() else -1

        self._asr = hf_pipeline(
            task="automatic-speech-recognition",
            model=config.whisper_model_name,
            device=device,
            chunk_length_s=config.whisper_chunk_length_s,
            return_timestamps=False,
        )

    def transcribe(
        self,
        audio: Union[str, np.ndarray],
        sample_rate: Optional[int] = None,
        return_timestamps: bool = False,
    ) -> TranscriptionResult:
        """
        Transcribe an audio file path or a raw waveform (float32 numpy array).

        Args:
            audio: path to a wav/mp3 file, or a mono float32 waveform in [-1, 1].
            sample_rate: required if `audio` is a raw waveform.
            return_timestamps: if True, also returns segment-level timestamps.
        """
        generate_kwargs = {}
        if self.config.whisper_language:
            generate_kwargs["language"] = self.config.whisper_language
            generate_kwargs["task"] = "transcribe"

        if isinstance(audio, np.ndarray):
            if sample_rate is None:
                raise ValueError("sample_rate is required when passing a raw waveform")
            input_payload = {"array": audio, "sampling_rate": sample_rate}
        else:
            input_payload = audio  # file path; pipeline handles loading + resampling

        output = self._asr(
            input_payload,
            return_timestamps=return_timestamps,
            generate_kwargs=generate_kwargs,
        )

        text = output["text"].strip()
        chunks = output.get("chunks") if return_timestamps else None
        return TranscriptionResult(text=text, language=self.config.whisper_language, chunks=chunks)
