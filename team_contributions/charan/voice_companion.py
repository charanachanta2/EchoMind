"""
VoiceCompanion: the full end-to-end system from the roadmap slide's
"Working end-to-end prototype: speech in -> supportive spoken response
out" deliverable. Wires together every module built so far:

    audio
      -> EmotionPipeline           (stt_emotion/)   transcript + emotion
      -> BlindSpotClassifier       (reasoning/)     category + confidence   [if trained]
      -> LLMReasoner                (reasoning/)     category + confidence + phrased response  [if available]
      -> AdaptiveIntervention      (intervention/)  none / reflective_question / alternative_perspective
      -> ResponseGenerator          (response/)      final response text
      -> ConversationMemory        (memory/)        stores the turn, retrievable for future context
      -> TTSEngine                  (tts/)           spoken output (falls back to text if unavailable)

Every stage degrades gracefully rather than hard-failing when a
dependency or trained checkpoint isn't available yet — matching how the
rest of the codebase already treats "not yet trained" as a normal,
expected state (e.g. EmotionPipeline's fusion fallback). Concretely:
    - No trained BlindSpotClassifier checkpoint -> its prediction is
      skipped, LLMReasoner (if available) does the judgment standalone.
    - No ANTHROPIC_API_KEY / `anthropic` package -> falls back to
      ResponseGenerator's rule-based per-category templates.
    - No TTS backend -> `PipelineTurnResult.audio_path` is None; the text
      response is still returned.
"""

from dataclasses import dataclass
from typing import Optional

from stt_emotion import EmotionPipeline, PipelineConfig
from stt_emotion.config import ReasoningConfig
from reasoning.classifier import BlindSpotClassifier
from reasoning.llm_reasoner import LLMReasoner
from intervention.adaptive import AdaptiveIntervention
from response.generator import ResponseGenerator
from memory.store import ConversationMemory
from tts.engine import TTSEngine


@dataclass
class TurnResult:
    transcript: str
    detected_emotion: str
    blind_spot_category: str
    blind_spot_confidence: float
    intervention_type: str
    response_text: str
    used_llm_reasoning: bool
    audio_path: Optional[str]


class VoiceCompanion:
    def __init__(
        self,
        pipeline_config: Optional[PipelineConfig] = None,
        reasoning_config: Optional[ReasoningConfig] = None,
        enable_memory: bool = True,
        enable_tts: bool = True,
    ):
        self.reasoning_config = reasoning_config or ReasoningConfig()

        self.emotion_pipeline = EmotionPipeline(pipeline_config)
        self.classifier = BlindSpotClassifier(self.reasoning_config)
        self.llm_reasoner = LLMReasoner(self.reasoning_config)
        self.intervention = AdaptiveIntervention(self.reasoning_config)
        self.response_generator = ResponseGenerator()
        self.memory = ConversationMemory() if enable_memory else None
        self.tts = TTSEngine() if enable_tts else None

    def process(
        self,
        audio_path: str,
        context: str = "",
        tts_output_path: Optional[str] = None,
    ) -> TurnResult:
        # 1-2. Speech -> text, and speech+text -> fused emotion.
        emotion_result = self.emotion_pipeline.run(audio_path)
        transcript = emotion_result.transcript
        emotion = emotion_result.predicted_emotion

        # 3. Context understanding: recent history + relevant memory.
        # (A dedicated context-understanding module isn't built yet — see
        # README's "Notes / next steps" — so this passes what's already
        # available: the caller-supplied `context` plus whatever
        # ConversationMemory can retrieve.)
        memory_context = ""
        if self.memory is not None and self.memory.available:
            relevant = self.memory.retrieve(transcript, top_k=3)
            if relevant:
                memory_context = " | ".join(t.text for t in relevant)
        full_context = " ".join(c for c in [context, memory_context] if c)

        # 4. Reasoning & blind-spot detection.
        classifier_output = None
        if self.classifier.is_trained:
            classifier_output = self.classifier.predict(transcript, full_context)

        llm_response_text = None
        if self.llm_reasoner.available:
            llm_result = self.llm_reasoner.reason(
                transcript, full_context, emotion=emotion, classifier_output=classifier_output,
            )
            category = llm_result.category
            confidence = llm_result.confidence
            llm_response_text = llm_result.response
            used_llm = True
        elif classifier_output is not None:
            category = classifier_output.category
            confidence = classifier_output.category_confidence
            used_llm = False
        else:
            # Neither a trained classifier nor an LLM available — nothing
            # can respectably claim to detect a blind spot here.
            category, confidence, used_llm = "none", 0.0, False

        # 5. Adaptive intervention.
        decision = self.intervention.decide(category, confidence, emotion=emotion)

        # 6. Response generation.
        generated = self.response_generator.generate(
            transcript, decision, emotion=emotion, llm_response=llm_response_text,
        )

        # Store this turn for future memory retrieval.
        if self.memory is not None and self.memory.available:
            self.memory.add(transcript, emotion=emotion, category=category)

        # 7. Voice output.
        audio_out_path = None
        if self.tts is not None and self.tts.available and tts_output_path:
            if self.tts.speak_to_file(generated.text, tts_output_path):
                audio_out_path = tts_output_path

        return TurnResult(
            transcript=transcript,
            detected_emotion=emotion,
            blind_spot_category=category,
            blind_spot_confidence=confidence,
            intervention_type=decision.intervention_type.value,
            response_text=generated.text,
            used_llm_reasoning=used_llm,
            audio_path=audio_out_path,
        )
