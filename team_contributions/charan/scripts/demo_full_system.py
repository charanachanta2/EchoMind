"""
End-to-end demo: audio in -> transcript + emotion -> blind-spot reasoning
-> adaptive intervention -> spoken response out. This is the "Working
end-to-end prototype" roadmap deliverable, using whichever modules have
real checkpoints/API keys available and falling back gracefully (see
voice_companion.py's docstring) where they don't yet.

Usage:
    python scripts/demo_full_system.py path/to/clip.wav
    python scripts/demo_full_system.py path/to/clip.wav --context "talking about a coworker" --tts_out reply.wav
"""

import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))  # project-root .env

from voice_companion import VoiceCompanion
from stt_emotion.config import PipelineConfig, ReasoningConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_path")
    parser.add_argument("--context", default="")
    parser.add_argument("--speech_checkpoint", default=None)
    parser.add_argument("--text_checkpoint", default=None)
    parser.add_argument("--fusion_checkpoint", default=None)
    parser.add_argument("--classifier_checkpoint", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tts_out", default=None, help="Path to write spoken response .wav, if TTS is available")
    args = parser.parse_args()

    pipeline_config = PipelineConfig(
        speech_emotion_checkpoint=args.speech_checkpoint,
        text_emotion_checkpoint=args.text_checkpoint,
        fusion_checkpoint=args.fusion_checkpoint,
        device=args.device,
        whisper_device=args.device,
    )
    reasoning_config = ReasoningConfig(
        classifier_checkpoint=args.classifier_checkpoint,
        device=args.device,
    )

    companion = VoiceCompanion(pipeline_config=pipeline_config, reasoning_config=reasoning_config)
    result = companion.process(args.audio_path, context=args.context, tts_output_path=args.tts_out)

    print(f"\nTranscript:          {result.transcript}")
    print(f"Detected emotion:    {result.detected_emotion}")
    print(f"Blind-spot category: {result.blind_spot_category}  (confidence {result.blind_spot_confidence:.2f})")
    print(f"Intervention:        {result.intervention_type}")
    print(f"Reasoning source:    {'LLM (Claude)' if result.used_llm_reasoning else 'template fallback'}")
    print(f"\nResponse: {result.response_text}")
    if result.audio_path:
        print(f"\nSpoken response saved to: {result.audio_path}")
    elif args.tts_out:
        print("\n(TTS unavailable in this environment — response shown as text only.)")


if __name__ == "__main__":
    main()
