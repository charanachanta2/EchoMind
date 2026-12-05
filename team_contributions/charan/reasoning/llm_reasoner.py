"""
LLMReasoner: uses an LLM (Google Gemini) to do the actual reasoning-blind-spot
judgment and to phrase the gentle, non-judgmental alternative perspective —
the "LLM reasoning integration" item on the roadmap slide.

Why an LLM step at all, given BlindSpotClassifier exists: the classifier
is fast and cheap but, per DATASET_README.md, is trained on a still-small
seed set and only outputs a category + confidence tier — it can't explain
*why* something looks like a blind spot or phrase a response that's
actually attuned to the specific statement. LLMReasoner can be used two
ways:
    1. Standalone (`classifier_output=None`) — ask Gemini to do the whole
       judgment itself. Useful before the classifier is trained, or as a
       higher-quality path when latency/cost allow it.
    2. As a second stage after BlindSpotClassifier — pass its output in,
       and Gemini explains/phrases around that category + confidence
       rather than re-deciding it from scratch. Cheaper prompt, and lets
       the trained classifier's judgment stay authoritative.

Requires the `google-genai` package and a `GEMINI_API_KEY` (or
`GOOGLE_API_KEY`) in the environment. If neither is available,
`LLMReasoner.available` is False and callers should fall back to the
rule-based response_map behavior the Review-2 demo already used (see
response/generator.py).
"""

import json
import os
from dataclasses import dataclass
from typing import Optional

from stt_emotion.config import BLIND_SPOT_CATEGORIES, ReasoningConfig
from reasoning.classifier import ClassifierOutput

SYSTEM_PROMPT = f"""You are the reasoning module of a supportive voice companion app.
Your job is NOT to correct or lecture the user. Given a statement they made (with
context and their detected emotion), decide whether it shows a "reasoning blind
spot" — a pattern where they've jumped to a conclusion that outruns the evidence
they actually have.

Blind-spot categories: {", ".join(c for c in BLIND_SPOT_CATEGORIES if c != "none")}, or "none" if the
reasoning is sound.

If you detect a blind spot with real confidence, respond with a short, warm,
non-judgmental reflective question or an alternative perspective — never a
correction, never "you're wrong". If confidence is low, or there's no blind
spot, don't push an alternative framing at all — just briefly acknowledge what
they said.

Respond ONLY with a JSON object, no other text:
{{"category": "<one of the categories or none>", "confidence": <float 0-1>,
 "response": "<what to say back to the user>"}}"""


@dataclass
class LLMReasoningResult:
    category: str
    confidence: float
    response: str
    raw_model_output: Optional[str] = None


class LLMReasoner:
    def __init__(self, config: Optional[ReasoningConfig] = None):
        self.config = config or ReasoningConfig()
        self.available = False
        self._client = None
        self._genai = None

        try:
            from google import genai
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if api_key:
                self._genai = genai
                self._client = genai.Client(api_key=api_key)
                self.available = True
        except ImportError:
            pass  # `pip install google-genai` not done yet — caller should fall back

    def _build_user_prompt(
        self,
        statement: str,
        context: str,
        emotion: Optional[str],
        classifier_output: Optional[ClassifierOutput],
    ) -> str:
        parts = [f"Statement: {statement}", f"Context: {context}"]
        if emotion:
            parts.append(f"Detected emotion: {emotion}")
        if classifier_output is not None:
            parts.append(
                "A trained classifier already scored this statement — treat its "
                f"judgment as a starting point, not a ground truth to just repeat: "
                f"category={classifier_output.category}, "
                f"confidence={classifier_output.category_confidence:.2f}. "
                "Agree, refine, or override it if the statement clearly warrants a "
                "different read."
            )
        return "\n".join(parts)

    def reason(
        self,
        statement: str,
        context: str = "",
        emotion: Optional[str] = None,
        classifier_output: Optional[ClassifierOutput] = None,
    ) -> LLMReasoningResult:
        if not self.available:
            raise RuntimeError(
                "LLMReasoner is not available — install the `google-genai` package and "
                "set GEMINI_API_KEY (or GOOGLE_API_KEY), or use BlindSpotClassifier / the "
                "rule-based response_map fallback instead."
            )

        user_prompt = self._build_user_prompt(statement, context, emotion, classifier_output)

        response = self._client.models.generate_content(
            model=self.config.llm_model,
            contents=user_prompt,
            config=self._genai.types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                max_output_tokens=self.config.llm_max_tokens,
                temperature=self.config.llm_temperature,
            ),
        )

        raw_text = response.text or ""

        try:
            cleaned = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            parsed = json.loads(cleaned)
            category = parsed.get("category", "none")
            if category not in BLIND_SPOT_CATEGORIES:
                category = "none"
            return LLMReasoningResult(
                category=category,
                confidence=float(parsed.get("confidence", 0.0)),
                response=str(parsed.get("response", "")).strip(),
                raw_model_output=raw_text,
            )
        except (json.JSONDecodeError, ValueError, KeyError):
            # Model didn't return clean JSON — surface the raw text rather
            # than silently fabricating a category/confidence.
            return LLMReasoningResult(
                category="none",
                confidence=0.0,
                response=raw_text.strip(),
                raw_model_output=raw_text,
            )
