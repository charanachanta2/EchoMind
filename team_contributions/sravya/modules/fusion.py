"""
Multimodal Fusion Module
--------------------------
FINAL PLAN:      Learned attention-based fusion layer over Wav2Vec2 + RoBERTa
                  hidden states (trained jointly, Week 3-4).
PROTOTYPE STAGE: A working attention-weighted fusion of the two emotion
                  signals already available (text_emotion, speech_emotion).
                  Weights are computed from each modality's confidence
                  (intensity / energy-pitch spread) rather than learned --
                  this is the same softmax-attention *mechanism* the final
                  model will use, just with hand-set instead of learned
                  query/key vectors.
"""
from dataclasses import dataclass
import numpy as np

from modules.text_emotion import EmotionResult
from modules.speech_emotion import SpeechEmotionResult

# Maps each modality's raw label onto a shared emotion space so the two
# streams can be reconciled even when they disagree (e.g. flat text but
# agitated tone -> "masking distress").
_SPEECH_TO_SHARED = {
    "agitated": "stressed",
    "flat": "sad",
    "upbeat": "happy",
    "calm": "neutral",
}


@dataclass
class FusedEmotion:
    text_label: str
    speech_label: str
    fused_label: str
    confidence: float
    modality_weights: dict


def _softmax(scores: np.ndarray) -> np.ndarray:
    e = np.exp(scores - np.max(scores))
    return e / e.sum()


def fuse(text_result: EmotionResult, speech_result: SpeechEmotionResult) -> FusedEmotion:
    text_conf = text_result.intensity
    speech_conf = max(speech_result.energy, speech_result.pitch_var)

    weights = _softmax(np.array([text_conf, speech_conf]) * 3.0)  # temperature=1/3
    w_text, w_speech = float(weights[0]), float(weights[1])

    speech_mapped = _SPEECH_TO_SHARED.get(speech_result.label, "neutral")

    # Disagreement rule: if speech signals distress but text reads neutral,
    # trust the higher-weighted / more intense modality (tone often leaks
    # emotion text hides) -- a simple version of what the learned attention
    # layer is meant to discover on its own.
    if text_result.label == speech_mapped:
        fused_label = text_result.label
    else:
        fused_label = text_result.label if w_text >= w_speech else speech_mapped

    confidence = round(max(w_text, w_speech) * max(text_conf, speech_conf), 3)

    return FusedEmotion(
        text_label=text_result.label,
        speech_label=speech_mapped,
        fused_label=fused_label,
        confidence=confidence,
        modality_weights={"text": round(w_text, 3), "speech": round(w_speech, 3)},
    )


if __name__ == "__main__":
    from modules.text_emotion import analyze as text_analyze
    from modules.speech_emotion import analyze as speech_analyze, synthesize_demo_waveform

    t = text_analyze("I'm fine, don't worry about it.")
    s = speech_analyze(synthesize_demo_waveform("agitated"))
    print(fuse(t, s))
