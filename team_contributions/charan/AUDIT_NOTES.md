# Audit notes (Review-2 code check)

Checked: all 10 files in `stt_emotion/`, all 4 scripts, `reasoning_blindspot_dataset.csv`,
and how the two connect. All Python files compile cleanly; the pipeline
architecture (Whisper -> Wav2Vec2 + RoBERTa -> cross-attention fusion, with
a fallback to unimodal averaging) is wired correctly end to end.

## Fixed

1. **Audio input wasn't resampled before reaching Wav2Vec2.**
   `EmotionPipeline._as_waveform()` read a file with `soundfile` and passed
   whatever sample rate the file happened to have straight into the
   Wav2Vec2 feature extractor. Wav2Vec2 expects 16kHz; the feature
   extractor does **not** resample for you, it just uses the array as
   given, so a 44.1kHz clip would silently produce wrong-length,
   wrong-pitch embeddings with no error. The training scripts already
   guarded against this (they raise if a CSV row isn't 16kHz already) but
   the inference path (`demo.py` / `pipeline.py`) did not.
   Fix: added `EmotionPipeline._speech_emotion_input()`, which resamples
   with `librosa.resample()` whenever the source rate doesn't match
   `config.speech_emotion_sample_rate`, and wired it into `run()` before
   both the unimodal prediction and the fusion-embedding paths.

2. **`emotion_tag` in the dataset didn't match `EMOTION_LABELS`.**
   `DATASET_README.md` claimed the CSV's `emotion_tag` column "lines up
   with the `EMOTION_LABELS` used by the STT+emotion module," but the CSV
   uses everyday words (`frustrated`, `sad`, `anxious`, `stressed`,
   `neutral`) while `EMOTION_LABELS` is the 7-class MELD set (`neutral,
   joy, sadness, anger, surprise, fear, disgust`). Only `neutral` actually
   matched — the rest would silently fail to line up if ever used as an
   auxiliary input, exactly the use case the dataset README describes.
   Fix: added `DATASET_EMOTION_TAG_TO_LABEL` to `stt_emotion/config.py`
   (an explicit, editable mapping), corrected the README's claim, and
   added `scripts/validate_dataset.py`, which checks schema, the
   blind-spot category taxonomy, and that every `emotion_tag` value in the
   CSV has a mapping entry. Run it any time the CSV is extended — it
   currently passes on all 31 rows.

## Confirmed OK (no change needed)

- Checkpoint save/load round-trips are consistent (`SpeechEmotionModel`
  saves/loads its own full `state_dict`; `TextEmotionModel` uses HF's
  `from_pretrained`/`save_model`, tokenizer included).
- Fusion training correctly freezes both unimodal encoders and only
  updates `AttentionFusion`'s parameters.
- Dataset schema is complete: no null values, no duplicate ids, all
  `blind_spot_category` values are in the 5-category + `none` taxonomy,
  all `confidence_tier` values are `low`/`medium`/`high`.
- The gap between "PARTIAL" and "PENDING" items on the roadmap slide
  matches what's actually in the code (fine-tuning scripts are written
  but untrained; there's no reasoning classifier, LLM integration, TTS,
  or memory module yet — that's the honest, correct status, not a bug).

## Second pass: built out the PENDING roadmap items

- Expanded `reasoning_blindspot_dataset.csv` from 31 to 53 rows (still
  short of the 40-60/category target, but a meaningfully bigger seed).
- `reasoning/classifier.py` + `scripts/train_reasoning_classifier.py` —
  trained multi-task classifier (blind-spot category + confidence tier),
  same "usable untrained, better once fine-tuned" pattern as the existing
  emotion models.
- `reasoning/llm_reasoner.py` — Claude-based reasoning + response
  phrasing, degrades to unavailable (not a crash) without an API key.
- `intervention/adaptive.py` — confidence-gated intervention decision,
  plus an emotion-based softening rule (a high-confidence blind spot gets
  downgraded to a reflective question, not an alternative-perspective
  statement, when the detected emotion suggests real distress).
- `response/generator.py` — LLM phrasing when available, rule-based
  per-category templates otherwise.
- `memory/store.py` — FAISS + sentence-transformers conversation memory,
  feeding "relevant memory" into the reasoning step per the Section 4
  design principle.
- `tts/engine.py` — offline speech synthesis (pyttsx3).
- `voice_companion.py` + `scripts/demo_full_system.py` — wires all of the
  above to `EmotionPipeline` into one `VoiceCompanion.process(audio_path)`
  call, with every stage degrading gracefully rather than hard-failing
  when a checkpoint/dependency/API key isn't available.
- Verified: every file compiles; `intervention.adaptive` +
  `response.generator`'s decision logic was run directly (confidence
  thresholds, the "none" override, and the emotion-softening rule all
  behave as specified) — see the transcript in this conversation. The
  torch/transformers-dependent modules (`reasoning/classifier.py`,
  `stt_emotion/*`) could not be executed in this sandbox (no torch
  install available here), only syntax-checked — run them yourself once
  `pip install -r requirements.txt` completes in an environment with
  space/network for the ~2GB of ML packages.

## Still not built (see README's "What's still not built")

A dedicated Context Understanding module, a genuinely held-out eval
split, the evaluation report, and `scripts/augment_dataset.py` for
synthetic paraphrase augmentation.
