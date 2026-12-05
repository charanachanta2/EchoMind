"""
End-to-End Pipeline Orchestrator
-----------------------------------
Wires together every module in the finalized methodology
(Voice/Text Input -> Emotion Recognition -> Fusion -> Memory ->
Reasoning -> Response -> TTS) so the full architecture can be
demoed on sample conversation turns, even before the production
models (Whisper, Wav2Vec2, fine-tuned RoBERTa, Llama, Coqui TTS)
are wired in.
"""
import os

from dotenv import load_dotenv
load_dotenv()  # picks up a .env file placed next to this script, if present

from modules import text_emotion, speech_emotion, fusion, memory, reasoning, tts


def _llm_status_banner():
    if reasoning._CLIENT is not None:
        print(f"[reasoning] LLM mode ON -- using Gemini ({reasoning._MODEL}) for intent + response generation.")
    else:
        print("[reasoning] LLM mode OFF -- no GEMINI_API_KEY (or GOOGLE_API_KEY) found in the environment, "
              "so responses are coming from the rule-based fallback templates.")
        print("            Set GEMINI_API_KEY (and `pip install google-genai`) to enable real LLM responses.")


class VoiceCompanionPipeline:
    def __init__(self):
        self.memory = memory.VectorMemory()

    def process_turn(self, transcript: str, audio_mood_hint: str = "calm", remember: bool = True):
        # 1. Voice Input & Transcription -- Whisper stand-in: transcript given directly.
        # 2. Multimodal Emotion Recognition
        t_emotion = text_emotion.analyze(transcript)
        wav = speech_emotion.synthesize_demo_waveform(audio_mood_hint)
        s_emotion = speech_emotion.analyze(wav)

        # 3 & 5. Contextual Understanding + Reasoning/Intent (fusion feeds both)
        fused = fusion.fuse(t_emotion, s_emotion)

        # 4. Personalized Memory retrieval
        retrieved = self.memory.retrieve(transcript)

        # 6. Agentic / Adaptive Response
        result = reasoning.generate_response(transcript, fused, retrieved)

        # 7. Voice Generation
        audio_out = tts.synthesize_speech(result.response)

        if remember:
            self.memory.add(transcript, tag="context")

        return {
            "transcript": transcript,
            "text_emotion": t_emotion,
            "speech_emotion": s_emotion,
            "fused_emotion": fused,
            "retrieved_memories": retrieved,
            "intent": result.intent,
            "tone": result.tone,
            "response": result.response,
            "audio_output": audio_out,
        }


def _print_turn(turn_num, out):
    print(f"\n--- Turn {turn_num} ---")
    print(f"User (transcript):     {out['transcript']}")
    print(f"Text emotion:          {out['text_emotion'].label} "
          f"(valence={out['text_emotion'].valence:.2f})")
    print(f"Speech emotion (sim):  {out['speech_emotion'].label} "
          f"(energy={out['speech_emotion'].energy}, pitch_var={out['speech_emotion'].pitch_var})")
    print(f"Fused emotion:         {out['fused_emotion'].fused_label} "
          f"(weights: {out['fused_emotion'].modality_weights})")
    if out["retrieved_memories"]:
        print(f"Retrieved memory:      {[m.text for m in out['retrieved_memories']]}")
    print(f"Detected intent:       {out['intent']}")
    print(f"Response tone:         {out['tone']}")
    print(f"Companion response:    {out['response']}")
    print(f"Voice output:          {out['audio_output']}")


def run_demo():
    pipeline = VoiceCompanionPipeline()
    conversation = [
        ("I have three deadlines this week and I don't know how I'll manage it.", "agitated"),
        ("I just found out I got the internship offer, I'm so excited!", "upbeat"),
        ("Remember what I said about deadlines? I have another one tomorrow and I'm stressed again.", "agitated"),
    ]

    print("=" * 90)
    print("MULTIMODAL VOICE COMPANION -- PROTOTYPE PIPELINE DEMO (fixed sample conversation)")
    print("=" * 90)
    _llm_status_banner()

    for turn_num, (transcript, mood) in enumerate(conversation, start=1):
        out = pipeline.process_turn(transcript, audio_mood_hint=mood)
        _print_turn(turn_num, out)

    print("\n" + "=" * 90)
    print("Turn 3 shows memory retrieval working: the companion recalls the")
    print("earlier deadline-stress conversation from Turn 1 when responding to Turn 3.")
    print("=" * 90)


def run_interactive():
    """Live mode: type your own messages and get real responses from the
    pipeline, with memory persisting across turns in this session.

    There's no live microphone in this prototype, so speech "tone" is
    simulated -- you pick a mood tag each turn (or press Enter for a
    neutral/calm default) to stand in for how the audio would sound.
    """
    pipeline = VoiceCompanionPipeline()
    moods = ["calm", "agitated", "upbeat", "flat"]

    print("=" * 90)
    print("MULTIMODAL VOICE COMPANION -- INTERACTIVE MODE")
    print("Type a message and press Enter. Type 'quit' or 'exit' to stop.")
    print(f"Simulated tone options: {', '.join(moods)} (Enter = calm; no live mic in this prototype)")
    print("=" * 90)
    _llm_status_banner()

    turn_num = 0
    while True:
        try:
            transcript = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEnding session.")
            break
        if not transcript:
            continue
        if transcript.lower() in ("quit", "exit"):
            print("Ending session.")
            break

        mood = input(f"Simulated tone [{'/'.join(moods)}] (Enter = calm): ").strip().lower()
        if mood not in moods:
            mood = "calm"

        turn_num += 1
        out = pipeline.process_turn(transcript, audio_mood_hint=mood)
        _print_turn(turn_num, out)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multimodal voice companion prototype pipeline")
    parser.add_argument("-i", "--interactive", action="store_true",
                         help="Type your own messages instead of running the fixed demo conversation")
    args = parser.parse_args()

    if args.interactive:
        run_interactive()
    else:
        run_demo()
