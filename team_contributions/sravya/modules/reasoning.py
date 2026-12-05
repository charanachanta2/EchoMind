"""
Reasoning / Intent + Adaptive Response Module
------------------------------------------------
FINAL PLAN:      Llama 3.3 70B (or similar LLM) for intent understanding and
                  response generation, conditioned on emotion + memory +
                  personality, plus a confidence-based agentic tool router.
CURRENT STAGE:   Wired to a real LLM (Google Gemini via the API) for
                  intent classification + response generation, conditioned
                  on the fused emotion signal, retrieved memories, and the
                  transcript. If no API key is configured, or the call
                  fails for any reason (offline demo, rate limit, etc.),
                  this module automatically falls back to the original
                  deterministic rule-based templates below, so the pipeline
                  never crashes and always returns something.
"""
import json
import os
from dataclasses import dataclass
from typing import List, Optional

from modules.fusion import FusedEmotion
from modules.memory import MemoryItem

_API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")

try:
    from google import genai
    _CLIENT: Optional["genai.Client"] = genai.Client(api_key=_API_KEY) if _API_KEY else None
except Exception:
    # google-genai package not installed, or client construction failed --
    # fall back to rule-based mode instead of crashing the pipeline.
    genai = None
    _CLIENT = None

_MODEL = "gemini-2.5-flash"

_SYSTEM_PROMPT = """You are the reasoning component of a multimodal voice \
companion app. You are given the user's latest message, their detected \
emotional state (fused from text + simulated speech tone), and any \
relevant memories retrieved from past turns.

Decide:
- intent: one short snake_case label for what the user is doing \
(e.g. vent, share_good_news, ask_advice, small_talk, check_in, reflect, \
other -- pick whatever label best fits, you are not limited to a fixed list)
- tone: a short natural-language description of the tone you should \
respond in (e.g. "calm and reassuring", "warm and enthusiastic")
- response: the companion's actual reply to speak back to the user. \
Keep it warm, natural, conversational, and fairly short (1-3 sentences). \
Reference a retrieved memory only if it's actually relevant -- don't force \
it in. Never mention that you are an AI model, a prompt, or JSON.

Respond with ONLY a JSON object, no markdown fences, no preamble, in \
exactly this shape:
{"intent": "...", "tone": "...", "response": "..."}
"""

_INTENT_KEYWORDS = {
    "vent": ["stressed", "tired", "overwhelmed", "annoyed", "don't know how"],
    "share_good_news": ["excited", "got the", "offer", "passed", "happy"],
    "ask_advice": ["should i", "what do you think", "how do i", "any suggestions"],
    "small_talk": [],
}

_TONE_BY_EMOTION = {
    "stressed": "calm and reassuring",
    "sad": "gentle and supportive",
    "frustrated": "steady and validating",
    "happy": "warm and enthusiastic",
    "neutral": "friendly and even",
}


@dataclass
class ReasoningOutput:
    intent: str
    tone: str
    response: str


def detect_intent(text: str) -> str:
    lowered = text.lower()
    for intent, keywords in _INTENT_KEYWORDS.items():
        if any(k in lowered for k in keywords):
            return intent
    return "small_talk"


def _rule_based_response(text: str, fused: FusedEmotion, memories: List[MemoryItem]) -> ReasoningOutput:
    """Original deterministic stand-in. Used as a fallback when no LLM
    is configured/reachable, so the pipeline always still works."""
    intent = detect_intent(text)
    tone = _TONE_BY_EMOTION.get(fused.fused_label, "friendly and even")

    memory_note = ""
    if memories:
        memory_note = f" I remember {memories[0].text.lower().rstrip('.')}, so I'll keep that in mind."

    if intent == "vent":
        response = (f"That sounds like a lot to carry right now.{memory_note} "
                     f"Let's break it down together, one piece at a time.")
    elif intent == "share_good_news":
        response = f"That's genuinely great to hear!{memory_note} You should be proud of that."
    elif intent == "ask_advice":
        response = (f"Good question.{memory_note} Here's how I'd think about it, "
                     f"step by step, based on what usually works best for you.")
    else:
        response = f"Got it.{memory_note} I'm here if you want to talk through anything."

    return ReasoningOutput(intent=intent, tone=tone, response=response)


def _llm_response(text: str, fused: FusedEmotion, memories: List[MemoryItem]) -> ReasoningOutput:
    memory_lines = "\n".join(f"- ({m.tag}) {m.text}" for m in memories) or "(none)"
    user_prompt = (
        f"User message: {text!r}\n"
        f"Fused emotion: {fused.fused_label} "
        f"(text signal: {fused.text_label}, speech signal: {fused.speech_label}, "
        f"confidence: {fused.confidence})\n"
        f"Retrieved memories:\n{memory_lines}\n"
    )

    reply = _CLIENT.models.generate_content(
        model=_MODEL,
        contents=user_prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            response_mime_type="application/json",
            max_output_tokens=300,
        ),
    )
    raw = reply.text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(raw)

    return ReasoningOutput(
        intent=data.get("intent", "other"),
        tone=data.get("tone", _TONE_BY_EMOTION.get(fused.fused_label, "friendly and even")),
        response=data["response"],
    )


def generate_response(text: str, fused: FusedEmotion, memories: List[MemoryItem]) -> ReasoningOutput:
    if _CLIENT is not None:
        try:
            return _llm_response(text, fused, memories)
        except Exception as exc:  # network/API errors, bad JSON, etc.
            print(f"[reasoning] LLM call failed ({exc}); falling back to rule-based response.")
    return _rule_based_response(text, fused, memories)


if __name__ == "__main__":
    from modules.fusion import fuse
    from modules.text_emotion import analyze as text_analyze
    from modules.speech_emotion import analyze as speech_analyze, synthesize_demo_waveform
    from modules.memory import VectorMemory

    mem = VectorMemory()
    mem.add("User gets stressed before project deadlines.", tag="preference")

    text = "I have three deadlines this week and I don't know how I'll manage it."
    fused = fuse(text_analyze(text), speech_analyze(synthesize_demo_waveform("agitated")))
    hits = mem.retrieve(text)
    out = generate_response(text, fused, hits)
    print(out)
