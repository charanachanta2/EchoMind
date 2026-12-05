"""Creates sample.wav (synthetic, only for testing the pipeline). Record your own voice for real demos:
python scripts/make_sample.py record 5   (needs: pip install sounddevice)"""
import sys, numpy as np, soundfile as sf
sr = 16000
if len(sys.argv) > 1 and sys.argv[1] == "record":
    import sounddevice as sd
    sec = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    print("Recording..."); y = sd.rec(sec * sr, samplerate=sr, channels=1); sd.wait(); y = y[:, 0]; y = y / (abs(y).max() + 1e-9) * 0.9  # normalize quiet mics
else:
    t = np.linspace(0, 3, 3 * sr, endpoint=False)
    f = 180 + 60 * np.sin(2 * np.pi * 3 * t)          # wobbling pitch
    y = 0.6 * np.sin(2 * np.pi * np.cumsum(f) / sr) * (0.6 + 0.4 * np.sin(2 * np.pi * 2 * t))
sf.write("sample.wav", y, sr, subtype="PCM_16"); print("saved sample.wav")
