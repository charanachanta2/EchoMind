"""
AdaptiveIntervention: confidence-gated decision logic for whether/how to
intervene on a detected reasoning blind spot (methodology Section 5,
"Adaptive Intervention" stage — the PENDING roadmap item).

This is deliberately a small, explicit rule layer sitting between
"has a blind spot been detected, and how confident are we" (reasoning/)
and "what do we actually say" (response/generator.py) — the design
principle from the Review-2 methodology slide is that intervention only
happens *above a confidence threshold*, and low/medium/high confidence
map to three different behaviors:

    below low_confidence_threshold   -> NONE (just acknowledge)
    between the two thresholds       -> REFLECTIVE_QUESTION
    at/above high_confidence_threshold -> ALTERNATIVE_PERSPECTIVE

category == "none" always forces NONE regardless of confidence — a
confident "no blind spot here" should never trigger an intervention.

Emotion is a second gate, not just metadata: even a high-confidence blind
spot gets softened to a reflective question (rather than a firmer
alternative-perspective statement) when the user's detected emotion
suggests they're already distressed, since a stronger challenge is more
likely to land as criticism in that state.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional

from stt_emotion.config import ReasoningConfig

# Emotions where we deliberately soften the intervention by one level,
# per stt_emotion.config.EMOTION_LABELS.
HIGH_DISTRESS_EMOTIONS = {"sadness", "fear", "anger"}


class InterventionType(str, Enum):
    NONE = "none"
    REFLECTIVE_QUESTION = "reflective_question"
    ALTERNATIVE_PERSPECTIVE = "alternative_perspective"


@dataclass
class InterventionDecision:
    intervention_type: InterventionType
    category: str
    confidence: float
    softened_for_emotion: bool
    reason: str


class AdaptiveIntervention:
    def __init__(self, config: Optional[ReasoningConfig] = None):
        self.config = config or ReasoningConfig()

    def decide(
        self,
        category: str,
        confidence: float,
        emotion: Optional[str] = None,
    ) -> InterventionDecision:
        if category == "none":
            return InterventionDecision(
                intervention_type=InterventionType.NONE,
                category=category,
                confidence=confidence,
                softened_for_emotion=False,
                reason="classifier/LLM found no blind spot",
            )

        if confidence < self.config.low_confidence_threshold:
            intervention = InterventionType.NONE
            reason = f"confidence {confidence:.2f} below low threshold {self.config.low_confidence_threshold}"
        elif confidence < self.config.high_confidence_threshold:
            intervention = InterventionType.REFLECTIVE_QUESTION
            reason = f"confidence {confidence:.2f} in medium band"
        else:
            intervention = InterventionType.ALTERNATIVE_PERSPECTIVE
            reason = f"confidence {confidence:.2f} at/above high threshold {self.config.high_confidence_threshold}"

        softened = False
        if intervention == InterventionType.ALTERNATIVE_PERSPECTIVE and emotion in HIGH_DISTRESS_EMOTIONS:
            intervention = InterventionType.REFLECTIVE_QUESTION
            softened = True
            reason += f"; softened one level because detected emotion is '{emotion}'"

        return InterventionDecision(
            intervention_type=intervention,
            category=category,
            confidence=confidence,
            softened_for_emotion=softened,
            reason=reason,
        )
