"""Server-side trained speech-emotion model (optional). Loads models/speech_emotion.pkl if scripts/train_speech_emotion.py was run."""
import json, pickle
from pathlib import Path
from . import speech_features as SF
M = Path(__file__).resolve().parents[1] / "models"; _m = [None, False]
def available():
    if not _m[1]:
        _m[1] = True
        try: _m[0] = pickle.load(open(M / "speech_emotion.pkl", "rb"))
        except Exception: _m[0] = None
    return _m[0] is not None
def metrics():
    try: return json.loads((M / "speech_emotion_metrics.json").read_text())
    except Exception: return None
def predict_wav(wav_bytes):
    """-> {"label","confidence","source"} or None if no trained model / audio unreadable."""
    if not available(): return None
    try: x = SF.extract(SF.read_wav(wav_bytes)).reshape(1, -1)
    except ValueError: return None
    pr = _m[0].predict_proba(x)[0]; i = int(pr.argmax())
    return {"label": str(_m[0].classes_[i]), "confidence": round(float(pr[i]), 2), "source": "trained_ravdess_model"}
