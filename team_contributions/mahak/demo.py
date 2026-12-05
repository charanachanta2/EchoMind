"""Interactive demo: python demo.py
Choose text only, speech only, or text + speech. Speech = record from mic or give a .wav path."""
import os
from modules.pipeline import EmotionPipeline


def get_audio(sec=5, sr=16000):
    p = input("Audio file path (or press Enter to record from mic): ").strip().strip('"')
    if p:
        if not os.path.exists(p): print(f"  '{p}' not found."); return None
        return p
    try:
        import sounddevice as sd, soundfile as sf
    except ImportError:
        print("  Install recorder first: pip install sounddevice"); return None
    input(f"  Press Enter, then speak for {sec} seconds...")
    y = sd.rec(sec * sr, samplerate=sr, channels=1); sd.wait(); y = y[:, 0]
    y = y / (abs(y).max() + 1e-9) * 0.9
    sf.write("sample.wav", y, sr, subtype="PCM_16"); print("  Recorded -> sample.wav")
    return "sample.wav"


def show(r):
    print("\n--- Result ---")
    if r["text"]: print(f"Text emotion:   {r['text'][0]} ({r['text'][1]:.2f})")
    if r["speech"]: print(f"Speech emotion: {r['speech'][0]} ({r['speech'][1]:.2f})")
    print(f"FINAL emotion:  {r['final'][0]} ({r['final'][1]:.2f})")
    if r["mismatch"]: print("Note: text and voice disagree - possible emotional mismatch.")
    if r["modality_attention"]: print("Attention (text, speech): %.2f, %.2f" % tuple(r["modality_attention"]))


pipe = EmotionPipeline()
print(f"Multimodal Emotion Fusion  [{pipe.mode}]")
while True:
    c = input("\nInput type?  1) Text   2) Speech   3) Text + Speech   q) Quit : ").strip().lower()
    if c == "q": break
    if c not in ("1", "2", "3"): print("Please enter 1, 2, 3 or q."); continue
    text = audio = None
    if c in ("1", "3"):
        text = input("Type what the user says: ").strip()
        if not text: print("  Empty text."); continue
    if c in ("2", "3"):
        audio = get_audio()
        if not audio: continue
    try:
        show(pipe.predict(text, audio))
    except Exception as e:
        print("  Error:", e)
