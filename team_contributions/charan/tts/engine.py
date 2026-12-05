"""
TTSEngine: speech output — the last leg of the "Speech in -> supportive
spoken response out" pipeline from the roadmap slide, and half of the
"Response Generation (LLM) and voice output (TTS) integration" PENDING
item (the other half is response/generator.py).

Uses Google's Gemini text-to-speech models (via the `google-genai` SDK,
the same package/key already used by reasoning/llm_reasoner.py) to
synthesize the response text to a .wav file.

Unlike the previous offline pyttsx3 version, this needs a GEMINI_API_KEY
(or GOOGLE_API_KEY) and network access to work. Like LLMReasoner and
ConversationMemory, it degrades gracefully: if the `google-genai` package
isn't installed, no key is set, or a call fails, `TTSEngine.available` is
False (or the call just returns False) and callers should fall back to
displaying/logging the text response, which voice_companion.py already
does.
"""

import os
import tempfile
import wave
from typing import Optional


class TTSEngine:
    def __init__(self, voice_name: str = "Kore", model: str = "gemini-2.5-flash-preview-tts"):
        self.available = False
        self._client = None
        self._genai = None
        self.voice_name = voice_name
        self.model = model

        try:
            from google import genai
            api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if api_key:
                self._genai = genai
                self._client = genai.Client(api_key=api_key)
                self.available = True
        except ImportError:
            pass  # `pip install google-genai` not done yet — caller should fall back

    def _synthesize_pcm(self, text: str) -> Optional[bytes]:
        """Calls Gemini's TTS model and returns raw 16-bit PCM audio bytes
        (24kHz, mono) — the format Gemini's audio-out models return."""
        response = self._client.models.generate_content(
            model=self.model,
            contents=text,
            config=self._genai.types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=self._genai.types.SpeechConfig(
                    voice_config=self._genai.types.VoiceConfig(
                        prebuilt_voice_config=self._genai.types.PrebuiltVoiceConfig(
                            voice_name=self.voice_name
                        )
                    )
                ),
            ),
        )
        return response.candidates[0].content.parts[0].inline_data.data

    def speak_to_file(self, text: str, output_path: str) -> bool:
        """Synthesize `text` to a .wav file at `output_path`. Returns False
        (and does nothing else) if TTS isn't available or the call fails."""
        if not self.available:
            return False
        try:
            pcm_data = self._synthesize_pcm(text)
        except Exception as exc:
            print(f"[tts] Gemini TTS call failed ({exc}); no audio written.")
            return False
        if not pcm_data:
            return False

        with wave.open(output_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)       # 16-bit PCM
            wf.setframerate(24000)   # Gemini TTS's fixed output sample rate
            wf.writeframes(pcm_data)
        return True

    def speak(self, text: str) -> bool:
        """Synthesize `text` and play it immediately through the default
        audio device. Returns False if TTS isn't available, the call
        fails, or no local playback backend is found (the synthesized
        .wav is still kept on disk in that last case, path printed)."""
        if not self.available:
            return False

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        if not self.speak_to_file(text, tmp_path):
            return False

        try:
            self._play_wav(tmp_path)
            return True
        except Exception as exc:
            print(f"[tts] Synthesized audio but couldn't play it locally ({exc}). "
                  f"The .wav was written to {tmp_path} -- open it manually.")
            return False

    @staticmethod
    def _play_wav(path: str) -> None:
        import sys
        if sys.platform.startswith("win"):
            import winsound
            winsound.PlaySound(path, winsound.SND_FILENAME)
        else:
            # Optional dependency, only needed for local playback on
            # macOS/Linux -- speak_to_file() doesn't need it at all.
            import simpleaudio as sa
            sa.WaveObject.from_wave_file(path).play().wait_done()
