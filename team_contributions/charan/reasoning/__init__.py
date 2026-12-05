"""
reasoning
---------
Reasoning blind-spot detection for the Multimodal Voice Companion
(methodology Section 4, "Reasoning & Blind-Spot Detection" stage).

Two complementary components, matching the roadmap slide:
    BlindSpotClassifier - trained multi-task classifier (category +
                           confidence tier) over (statement, context).
                           This is the PENDING item from Review-2: "trained
                           reasoning blind-spot classifier" — trainable via
                           scripts/train_reasoning_classifier.py once the
                           dataset is large enough; falls back cleanly to
                           an untrained head (like the rest of the codebase
                           does) so the pipeline still runs before that.
    LLMReasoner          - Claude-based reasoning step that takes the
                           classifier's output (or runs standalone) and
                           produces the actual gentle, non-judgmental
                           alternative-perspective text. This is the
                           "LLM reasoning integration" PENDING item.
"""

from .classifier import BlindSpotClassifier, ClassifierOutput
from .llm_reasoner import LLMReasoner, LLMReasoningResult

__all__ = [
    "BlindSpotClassifier",
    "ClassifierOutput",
    "LLMReasoner",
    "LLMReasoningResult",
]
