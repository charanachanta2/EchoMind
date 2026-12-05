"""
Quick end-to-end demo: run an audio file through the full
speech-to-text + emotion recognition pipeline.

Usage:
    python scripts/demo.py path/to/audio.wav
    python scripts/demo.py path/to/audio.wav --fusion_checkpoint checkpoints/fusion.pt
"""

import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))  # project-root .env

from stt_emotion.config import PipelineConfig, EMOTION_LABELS
from stt_emotion.pipeline import EmotionPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path")
    parser.add_argument("--whisper_model", default="openai/whisper-large-v3")
    parser.add_argument("--speech_checkpoint", default=None)
    parser.add_argument("--text_checkpoint", default=None)
    parser.add_argument("--fusion_checkpoint", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = PipelineConfig(
        whisper_model_name=args.whisper_model,
        whisper_device=args.device,
        speech_emotion_checkpoint=args.speech_checkpoint,
        text_emotion_checkpoint=args.text_checkpoint,
        fusion_checkpoint=args.fusion_checkpoint,
        device=args.device,
    )

    pipeline = EmotionPipeline(config)
    result = pipeline.run(args.audio_path)

    print(f"\nTranscript: {result.transcript}\n")
    print(f"{'Emotion':<10} {'Speech':>8} {'Text':>8} {'Fused':>8}")
    for i, label in enumerate(EMOTION_LABELS):
        print(
            f"{label:<10} {result.speech_emotion_probs[i]:>8.3f} "
            f"{result.text_emotion_probs[i]:>8.3f} {result.fused_emotion_probs[i]:>8.3f}"
        )

    fusion_note = "trained cross-attention fusion" if result.used_trained_fusion else "unimodal average (no fusion checkpoint loaded)"
    print(f"\nPredicted emotion: {result.predicted_emotion}  ({fusion_note})")


if __name__ == "__main__":
    main()
