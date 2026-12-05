"""Speech branch. Acoustic prototype and WavLM/Wav2Vec2 classifier."""
import numpy as np
from ._torch import torch, nn
from .labels import CLASSES


def load_audio(path, sr=16000, max_sec=8):
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True, duration=max_sec)
    return y


class SpeechPrototype:
    """Energy + ZCR + pitch variability heuristics -> (probs[5], label, conf)."""
    def predict(self, y, sr=16000):
        import librosa
        rms = float(np.mean(librosa.feature.rms(y=y)))
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
        f0 = librosa.yin(y, fmin=70, fmax=400, sr=sr)
        pv = float(np.std(f0) / (np.mean(f0) + 1e-6))
        s = dict(stressed=0.1, frustrated=0.1, sad=0.1, happy=0.1, neutral=0.3)
        if rms > 0.08 and pv > 0.25: s["frustrated"] += 0.6
        elif pv > 0.25 and zcr > 0.1: s["stressed"] += 0.6
        elif rms < 0.02: s["sad"] += 0.5
        elif rms > 0.05 and pv > 0.15: s["happy"] += 0.4
        else: s["neutral"] += 0.4
        tot = sum(s.values())
        p = [s[c] / tot for c in CLASSES]
        i = max(range(5), key=lambda k: p[k])
        return p, CLASSES[i], p[i]


class SpeechEmotionModel(nn.Module):
    """WavLM / Wav2Vec2 encoder, mean-pooled + head. forward(list of np waveforms)."""
    def __init__(self, name="microsoft/wavlm-base-plus", n=5):
        super().__init__()
        from transformers import AutoModel, AutoFeatureExtractor
        self.fe = AutoFeatureExtractor.from_pretrained(name)
        self.enc = AutoModel.from_pretrained(name)
        self.dim = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.dim, n))

    def embed(self, waves, device):
        b = self.fe(list(waves), sampling_rate=16000, return_tensors="pt", padding=True).to(device)
        return self.enc(**b).last_hidden_state.mean(1)

    def forward(self, waves, device="cpu"):
        e = self.embed(waves, device)
        return self.head(e), e
