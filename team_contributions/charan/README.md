# Speech-to-Text + Multimodal Emotion Recognition

Implements Section 2 (Steps 1-2) and the corresponding rows of Section 4
of the research plan: **Speech Processing** and **Emotion Recognition**
for the Multimodal Voice Companion.

```
audio
  ├─> WhisperTranscriber (Whisper-large-v3)  ──────────> transcript
  │
  ├─> SpeechEmotionModel (Wav2Vec2)  ──> speech_embedding ─┐
  │                                                        ├─> AttentionFusion ──> fused emotion
  transcript ─> TextEmotionModel (RoBERTa) ──> text_embedding ─┘
```

## Layout

```
voice_companion/
├── stt_emotion/
│   ├── config.py          # PipelineConfig, EMOTION_LABELS (7-class, MELD-aligned)
│   ├── stt.py              # WhisperTranscriber
│   ├── speech_emotion.py   # Wav2Vec2 encoder + classification head
│   ├── text_emotion.py     # RoBERTa (AutoModelForSequenceClassification)
│   ├── fusion.py           # AttentionFusion (cross-modal attention)
│   └── pipeline.py         # EmotionPipeline — orchestrates all of the above
├── scripts/
│   ├── train_text_emotion.py    # fine-tune RoBERTa on a text/label CSV
│   ├── train_speech_emotion.py  # fine-tune Wav2Vec2 on an audio/label CSV
│   ├── train_fusion.py          # train AttentionFusion on frozen encoders
│   └── demo.py                   # run the full pipeline on one audio file
└── requirements.txt
```

## Install

```bash
pip install -r requirements.txt
```

## Quick start (no fine-tuning yet)

Runs Whisper + off-the-shelf Wav2Vec2/RoBERTa with an *untrained*
classification head — good for wiring/latency testing, not for real
emotion accuracy yet:

```bash
python scripts/demo.py path/to/clip.wav --device cpu
```

Without a `--fusion_checkpoint`, the pipeline falls back to averaging
the two unimodal softmax outputs so it still runs end-to-end.

## Fine-tuning path (matches Section 3/4 of the plan)

1. **Text emotion** — fine-tune RoBERTa on GoEmotions / MELD transcripts
   (CSV columns: `text`, `label`, label ∈ `EMOTION_LABELS`):
   ```bash
   python scripts/train_text_emotion.py \
     --train_csv data/text_train.csv --val_csv data/text_val.csv \
     --output_dir checkpoints/text_emotion_roberta
   ```

2. **Speech emotion** — fine-tune Wav2Vec2 on MELD audio (CSV columns:
   `audio_path`, `label`, all clips resampled to 16kHz):
   ```bash
   python scripts/train_speech_emotion.py \
     --train_csv data/speech_train.csv --val_csv data/speech_val.csv \
     --output checkpoints/speech_emotion_wav2vec2.pt
   ```

3. **Fusion** — freeze both fine-tuned encoders and train only the
   cross-attention fusion head on paired MELD utterances (CSV columns:
   `audio_path`, `text`, `label`):
   ```bash
   python scripts/train_fusion.py \
     --train_csv data/paired_train.csv --val_csv data/paired_val.csv \
     --speech_checkpoint checkpoints/speech_emotion_wav2vec2.pt \
     --text_checkpoint checkpoints/text_emotion_roberta \
     --output checkpoints/fusion.pt
   ```

4. **Run the full, fine-tuned pipeline:**
   ```bash
   python scripts/demo.py path/to/clip.wav \
     --speech_checkpoint checkpoints/speech_emotion_wav2vec2.pt \
     --text_checkpoint checkpoints/text_emotion_roberta \
     --fusion_checkpoint checkpoints/fusion.pt
   ```

## Programmatic use

```python
from stt_emotion import PipelineConfig, EmotionPipeline, EMOTION_LABELS

config = PipelineConfig(
    speech_emotion_checkpoint="checkpoints/speech_emotion_wav2vec2.pt",
    text_emotion_checkpoint="checkpoints/text_emotion_roberta",
    fusion_checkpoint="checkpoints/fusion.pt",
    device="cuda",
)
pipeline = EmotionPipeline(config)
result = pipeline.run("clip.wav")

print(result.transcript)
print(result.predicted_emotion)
print(dict(zip(EMOTION_LABELS, result.fused_emotion_probs)))
```

`result` (`PipelineOutput`) exposes: `transcript`, `speech_emotion_probs`,
`text_emotion_probs`, `fused_emotion_probs`, `predicted_emotion`,
`used_trained_fusion`.

## Dataset check

Before training or demoing against `reasoning_blindspot_dataset.csv`, run:

```bash
python scripts/validate_dataset.py reasoning_blindspot_dataset.csv
```

This checks the schema, the blind-spot category taxonomy, and that every
`emotion_tag` value has an entry in `stt_emotion.config.DATASET_EMOTION_TAG_TO_LABEL`
(the CSV's tags are everyday words like `frustrated`/`anxious`, not the
model's raw `EMOTION_LABELS` — that map is what bridges the two).

## Full system: reasoning, intervention, response, memory, voice output

Everything downstream of the emotion pipeline — the roadmap slide's
PENDING items — now has a first working implementation:

```
transcript + fused emotion
  ├─> BlindSpotClassifier (reasoning/classifier.py)   — trained multi-task classifier
  │     category + confidence, IF a checkpoint exists (see below)
  ├─> LLMReasoner (reasoning/llm_reasoner.py)          — Claude-based judgment + phrasing
  │     IF `anthropic` is installed and ANTHROPIC_API_KEY is set
  ├─> AdaptiveIntervention (intervention/adaptive.py)  — confidence-gated:
  │     none / reflective_question / alternative_perspective
  ├─> ResponseGenerator (response/generator.py)        — final text (LLM phrasing
  │     if available, else per-category templates)
  ├─> ConversationMemory (memory/store.py)              — FAISS + sentence-transformers,
  │     stores each turn, retrievable for future "relevant memory" context
  └─> TTSEngine (tts/engine.py)                          — offline speech synthesis (pyttsx3)
```

`voice_companion.py`'s `VoiceCompanion` class wires all of this to
`EmotionPipeline` into one `process(audio_path, context)` call. Every
stage degrades gracefully when a checkpoint/dependency/API key isn't
available yet, the same way `EmotionPipeline`'s fusion already falls back
to unimodal averaging — see `voice_companion.py`'s docstring for exactly
what falls back to what.

Run the whole thing:

```bash
python scripts/demo_full_system.py path/to/clip.wav --device cpu
```

### Training the blind-spot classifier

```bash
python scripts/train_reasoning_classifier.py \
  --csv reasoning_blindspot_dataset.csv \
  --output checkpoints/blindspot_classifier.pt
```

The dataset is currently 53 rows (up from the original 31-row seed) —
enough to run this end-to-end and sanity-check the training loop, but
still well under the 40-60-examples-per-category target the roadmap
slide calls for before treating its metrics as a real result. Run
`scripts/validate_dataset.py` after any edits to the CSV.

### Using the LLM reasoning module

```bash
export ANTHROPIC_API_KEY=your-key-here
```

`reasoning/llm_reasoner.py` defaults to `claude-sonnet-4-5` — change
`ReasoningConfig.llm_model` to whichever Claude model you have access to.
Without a key set, `LLMReasoner.available` is `False` and
`ResponseGenerator` uses its rule-based per-category templates instead
(functionally similar to the rule-based mock in the Review-2 demo slide).

### What's still not built

- **Context Understanding** as its own module (Section 4, stage 3) —
  `VoiceCompanion.process()` currently passes caller-supplied `context`
  plus `ConversationMemory` retrieval straight through; there's no
  dedicated summarization/coreference step yet.
- A genuinely held-out evaluation split, an inter-annotator agreement
  pass, and an evaluation report (classifier metrics, response quality,
  latency) — still to do, per the roadmap slide.
- `scripts/augment_dataset.py` for human-reviewed synthetic paraphrases
  (the roadmap slide's "careful synthetic augmentation" step) is not
  built yet.

## Notes / next steps

- The 7-way label set (`neutral, joy, sadness, anger, surprise, fear,
  disgust`) matches MELD so speech and text models share one output
  space. If you fine-tune on GoEmotions instead, map its ~27 labels down
  to these 7 first (or extend `EMOTION_LABELS` and retrain both heads).
- `AttentionFusion` currently does single-head cross-attention over
  pooled (non-sequential) embeddings — sufficient as a first version;
  swap in `nn.MultiheadAttention` over the full hidden-state sequences
  if you want richer fusion later.
- Downstream modules (Context Understanding, Reasoning/Blind-Spot
  Detection, Adaptive Intervention, Response Generation) consume
  `PipelineOutput` — pass `result.transcript` and
  `result.fused_emotion_probs` into those once built.
