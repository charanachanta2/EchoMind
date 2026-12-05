"""
ResponseGenerator: turns an AdaptiveIntervention decision into the actual
text the companion says back — the "Response Generation (LLM)" half of
the last PENDING roadmap item (voice output / TTS is tts/engine.py).

Two response sources, matching how reasoning/ is split:
    - If an LLM-produced response string is available (from
      reasoning.llm_reasoner.LLMReasoner), use it — it's tailored to the
      specific statement.
    - Otherwise fall back to a small per-category template bank. This is
      the same rule-based-mock approach the Review-2 demo slide already
      used over the seed dataset, kept here so the whole pipeline still
      produces a reasonable response with zero API dependency (no
      ANTHROPIC_API_KEY, no internet, classifier not trained yet).

Either way, when intervention_type is NONE, no blind-spot framing is
added at all — the response is a short, emotion-aware acknowledgment,
since Section 5's rule is "only intervene above the confidence
threshold".
"""

from dataclasses import dataclass
from typing import Optional

from intervention.adaptive import InterventionDecision, InterventionType

# Fallback templates, one per blind-spot category, used when no LLM
# response is available. Intentionally similar in spirit to
# reasoning_blindspot_dataset.csv's suggested_response column.
CATEGORY_TEMPLATES = {
    "unsupported_assumption": "That's one read of it — is there another explanation that also fits what happened?",
    "overgeneralization": "That's a strong pattern to draw from this — does it hold up if you think about the times it wasn't like that?",
    "contradiction": "I want to make sure I'm following — how do those two things fit together for you?",
    "logical_leap": "That's a big jump from what happened — what would it look like if this were a smaller, one-off thing instead?",
    "one_sided_reasoning": "That's a lot of weight to put on one side — is there any part of this that might involve more than one person?",
}

EMOTION_ACKNOWLEDGMENTS = {
    "sadness": "That sounds like it's been weighing on you.",
    "anger": "That sounds really frustrating.",
    "fear": "That sounds stressful to be sitting with.",
    "joy": "That's great to hear.",
    "surprise": "That sounds like it caught you off guard.",
    "disgust": "That sounds like it really didn't sit right with you.",
    "neutral": "Got it, thanks for sharing that.",
}


@dataclass
class GeneratedResponse:
    text: str
    intervention_type: InterventionType
    used_llm: bool


class ResponseGenerator:
    def generate(
        self,
        transcript: str,
        decision: InterventionDecision,
        emotion: Optional[str] = None,
        llm_response: Optional[str] = None,
    ) -> GeneratedResponse:
        if decision.intervention_type == InterventionType.NONE:
            text = EMOTION_ACKNOWLEDGMENTS.get(emotion, EMOTION_ACKNOWLEDGMENTS["neutral"])
            return GeneratedResponse(text=text, intervention_type=decision.intervention_type, used_llm=False)

        if llm_response:
            return GeneratedResponse(text=llm_response, intervention_type=decision.intervention_type, used_llm=True)

        template = CATEGORY_TEMPLATES.get(decision.category)
        if template is None:
            # Unrecognized category (shouldn't happen if the classifier is
            # constrained to BLIND_SPOT_CATEGORIES) — acknowledge rather
            # than fabricate a response for a category we don't have a
            # template for.
            template = EMOTION_ACKNOWLEDGMENTS.get(emotion, EMOTION_ACKNOWLEDGMENTS["neutral"])

        return GeneratedResponse(text=template, intervention_type=decision.intervention_type, used_llm=False)
