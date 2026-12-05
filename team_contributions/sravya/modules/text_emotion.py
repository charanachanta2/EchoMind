"""
Text Emotion Recognition Module
--------------------------------
FINAL PLAN:      RoBERTa fine-tuned on GoEmotions + MELD text turns.
PROTOTYPE STAGE: A lexicon/rule-based emotion scorer (VADER + keyword maps).

Why a prototype stand-in: fine-tuning RoBERTa needs GPU time and the
GoEmotions/MELD downloads, which are scheduled for Week 2-3 of the
implementation plan. This module already exposes the exact interface
(`analyze(text) -> EmotionResult`) that the fine-tuned model will
plug into later, so the rest of the pipeline (fusion, memory, reasoning)
can be built and tested end-to-end right now.
"""
from dataclasses import dataclass, field
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# Small keyword map used to move from a single valence score to one of the
# discrete emotion categories the rest of the pipeline (and GoEmotions) uses.
_EMOTION_KEYWORDS = {
    "stressed": ["stressed", "overwhelmed", "deadline", "anxious", "pressure", "worried"],
    "frustrated": ["annoyed", "frustrated", "angry", "sick of", "fed up"],
    "sad": ["sad", "down", "upset", "lonely", "hurt", "crying"],
    "happy": ["happy", "excited", "great", "awesome", "thrilled", "glad"],
    "neutral": [],
}


@dataclass
class EmotionResult:
    label: str
    valence: float          # -1 (very negative) .. +1 (very positive)
    intensity: float        # 0 (calm) .. 1 (intense)
    scores: dict = field(default_factory=dict)


def analyze(text: str) -> EmotionResult:
    vs = _analyzer.polarity_scores(text)
    valence = vs["compound"]
    intensity = max(vs["neg"], vs["pos"])
    lowered = text.lower()

    label = "neutral"
    for emotion, keywords in _EMOTION_KEYWORDS.items():
        if any(k in lowered for k in keywords):
            label = emotion
            break
    else:
        if valence <= -0.4:
            label = "sad"
        elif valence >= 0.4:
            label = "happy"

    return EmotionResult(label=label, valence=valence, intensity=round(intensity, 3), scores=vs)


if __name__ == "__main__":
    samples = [
        "I have three deadlines this week and I don't know how I'll manage it.",
        "I just got the internship offer, I'm so excited!",
        "Nothing new, just a regular day I guess.",
    ]
    for s in samples:
        print(s, "->", analyze(s))
