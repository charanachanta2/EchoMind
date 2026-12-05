"""
Speech Emotion Recognition Module
-----------------------------------
FINAL PLAN:      Wav2Vec2 fine-tuned on MELD audio, feeding a
                  speech-emotion representation into the fusion layer.
PROTOTYPE STAGE: Classical acoustic-feature extraction (pitch proxy via
                  zero-crossing rate, short-time energy, tempo) plus a
                  threshold classifier, run on synthetic waveforms so the
                  fusion/memory/reasoning modules downstream can already be
                  wired to a real "speech representation" object.

Interface (`analyze(waveform, sample_rate) -> SpeechEmotionResult`) is the
contract the Wav2Vec2 module will honour once real MELD audio + GPU
inference are wired up in Week 2-3.
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class SpeechEmotionResult:
    label: str
    energy: float        # 0..1, short-time energy (arousal proxy)
    pitch_var: float      # 0..1, pitch variability (tone-shift proxy)
    embedding: np.ndarray  # placeholder fixed-length "speech representation"


def _zero_crossing_rate(x: np.ndarray) -> float:
    signs = np.sign(x)
    signs[signs == 0] = 1
    return np.mean(signs[:-1] != signs[1:])


def _frame_zcr_std(x: np.ndarray, frame_len: int = 160, hop: int = 80) -> float:
    """Pitch-variability proxy: how much the zero-crossing rate itself
    swings frame-to-frame (a steady tone has near-constant ZCR across
    frames; a wavering/shaky tone does not)."""
    zcrs = []
    for start in range(0, len(x) - frame_len, hop):
        frame = x[start:start + frame_len]
        zcrs.append(_zero_crossing_rate(frame))
    if len(zcrs) < 2:
        return 0.0
    return float(np.std(zcrs))


def analyze(waveform: np.ndarray, sample_rate: int = 16000) -> SpeechEmotionResult:
    frame = waveform.astype(np.float32)
    energy = float(np.sqrt(np.mean(frame ** 2)))
    energy_norm = min(1.0, energy / 0.3)

    zcr_std = _frame_zcr_std(frame)
    pitch_var = min(1.0, zcr_std * 25)

    if energy_norm > 0.5 and pitch_var > 0.45:
        label = "agitated"       # loud + erratic -> frustration/stress
    elif energy_norm < 0.25:
        label = "flat"           # low energy -> sad / tired
    elif energy_norm > 0.4 and pitch_var < 0.3:
        label = "upbeat"         # loud + steady -> happy/excited
    else:
        label = "calm"

    # 16-d placeholder embedding (Wav2Vec2 would emit 768-d); deterministic
    # so the fusion layer can be unit-tested against fixed vectors.
    rng = np.random.default_rng(int(energy_norm * 1000) + int(pitch_var * 1000))
    embedding = rng.normal(loc=energy_norm - pitch_var, scale=0.1, size=16).astype(np.float32)

    return SpeechEmotionResult(label=label, energy=round(energy_norm, 3),
                                pitch_var=round(pitch_var, 3), embedding=embedding)


def synthesize_demo_waveform(mood: str, sample_rate: int = 16000, duration: float = 1.0) -> np.ndarray:
    """Generates a synthetic waveform standing in for a recorded utterance,
    so the pipeline can be demoed without a live microphone / audio file."""
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    presets = {
        "agitated": (220, 0.35, 6.0),
        "flat":     (110, 0.08, 0.5),
        "upbeat":   (260, 0.28, 1.0),
        "calm":     (180, 0.15, 1.2),
    }
    base_freq, amp, jitter_hz = presets.get(mood, presets["calm"])
    jitter = np.sin(2 * np.pi * jitter_hz * t) * 20
    wave = amp * np.sin(2 * np.pi * (base_freq + jitter) * t)
    noise = np.random.default_rng(0).normal(0, amp * 0.05, size=wave.shape)
    return (wave + noise).astype(np.float32)


if __name__ == "__main__":
    for mood in ["agitated", "flat", "upbeat", "calm"]:
        wav = synthesize_demo_waveform(mood)
        result = analyze(wav)
        print(f"input mood={mood:9s} -> predicted={result.label:9s} "
              f"energy={result.energy} pitch_var={result.pitch_var}")
