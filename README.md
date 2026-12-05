# Voice Companion — Integrated Review Prototype

> **v6 architecture (current):** Gemini does four things: speech-to-text, text-to-speech, **review** (judges the emotion from the words AND the measured voice, drops unsupported blind spots, adds clear missed ones) and **row selection** (picks which rows of `data/response_corpus.csv` to say).
> Everything in between is ours: trained emotion + blind-spot models (`data/*.csv`) -> adaptive intervention -> reply retrieved from
> Every spoken word is still a row of `data/response_corpus.csv` (`vc/responder.py`): Gemini never writes or edits reply text, and ids it returns are validated against the offered rows. Without a key, or if Gemini fails, the local classifiers + similarity pick are used (`GEMINI_DECIDE=0` turns the decision layer off).
> Regenerate the reply dataset with `python scripts/build_response_corpus.py`.
>
> **v4 additions (free sources):**
> * **Phone calls:** call a Twilio trial number; `/voice/incoming` + `/voice/turn` webhooks run the same pipeline -> see `PHONE_SETUP.md`.
> * **Live conversation mode:** tick the checkbox in the web UI for hands-free turns (silence detection -> transcribe -> reply -> speak -> listen again).
> * **Real training data:** GoEmotions (54k human-labelled comments) lifts text-emotion accuracy on unseen real text from 25% to 64% -> see `DATASETS.md` for sources, licences and honest numbers.
> * **Speech-emotion training:** `python scripts/train_speech_emotion.py` trains on free RAVDESS audio (numpy-only features, speaker-independent evaluation). Not run in this zip; heuristic is used until you do.
> * **Optional persistent memory:** `VC_PERSIST_MEMORY=1` (off by default).
> Refresh/retrain everything: `python scripts/download_public_datasets.py` (needs internet).


A single local prototype that brings the four team workstreams into one runnable demo for the review.

## Quick start (Windows)

1. Extract the latest voice-enabled prototype ZIP to a folder.
2. Install Python 3.10+ if it is not already installed.
3. Double-click `run.bat`, or open PowerShell in this folder and run:

   ```powershell
   python app.py
   ```

4. Open **http://127.0.0.1:8000** in Chrome or Edge.
5. Press `Ctrl+C` in the terminal to stop the app.

### Voice input

1. Use current Chrome or Edge and open the local address above.
2. Click **Start voice recording**, allow microphone access, and speak naturally for up to 15 seconds (the recording stops automatically at 15 seconds).
3. Click **Stop recording**. If browser speech recognition is supported, its transcript appears in the text box; check or edit it. Otherwise type the words yourself.
4. Click **Analyze conversation**. The voice panel shows an estimated vocal delivery plus pitch, pitch variation, audio energy and approximate speaking pace. If the browser cannot decode its MediaRecorder WebM/Opus blob, the app falls back to PCM samples captured live through Web Audio rather than failing feature extraction.
5. Repeat with a noticeably calm, excited, or stressed delivery to compare outputs. Use a quiet room and speak clearly.

### Gemini (speech + decision support)

Gemini is used for exactly two jobs: **speech-to-text** (the recording is sent to `/api/transcribe`, which returns only the words) and **text-to-speech** (the finished reply is read aloud). It does not analyse emotion, detect blind spots, or write or change the reply. Google receives the audio and the reply text for those two calls, so do not record private conversations without consent.

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (never share or upload `.env`).
3. Restart `run.bat` / `run.sh`. The key stays on the Python backend and is never sent to the browser.

Without a key you can still type text (or use the browser's speech recognition); replies still come from the datasets, and the voice reply falls back to the browser's voice.

## Demo flow (about 2–3 minutes)

1. Enter: `I have three deadlines this week and I don't know how I'll manage it.`
2. Record yourself saying the sentence with a stressed delivery, then stop recording. Check the transcript and click **Analyze conversation**.
3. Show the text emotion, acoustic voice-delivery estimate, fused emotion and modality weights.
4. Enter: `My friend did it and it worked out for him, so it will definitely work for me.`
5. Show the possible logical leap and the follow-up question.
6. Enter a message related to the first turn and show memory retrieval.
7. Click **Reset memory** to demonstrate session reset.

## What is integrated

- **Voice/text emotion work:** browser microphone recording, optional browser speech-to-text, and a prosody-based voice-delivery estimate using acoustic pitch, pitch variation, energy and approximate speech pace. The fused result combines this estimate with text-emotion cues.
- **Multimodal fusion:** confidence-weighted text/speech fusion with a transparent rule for when the tone suggests stress or sadness that the text alone misses.
- **Blind-spot reasoning:** lightweight rule-based cues for logical leaps, unsupported claims, missing context, contradictions, overgeneralization, ignored risk, emotional reasoning and all-or-nothing framing.
- **Personalized memory:** local in-memory storage and simple lexical-overlap retrieval from earlier turns.
- **Adaptive supportive response:** the fused state and detected cues shape the tone and follow-up question.
- **Review interface:** responsive browser UI with an explanation of prototype limitations.

## Important prototype boundaries

This is a **working architecture/demo prototype**, not the final trained multimodal model. The app launched by `app.py` deliberately uses a dependency-free baseline to make the review demo reliable.

- Voice recording and acoustic feature extraction are enabled in the browser. A live PCM capture fallback is included for browsers that cannot decode the MediaRecorder container with `decodeAudioData`. The delivery classifier is a transparent heuristic, not a trained neural voice-emotion model, so its labels are estimates and can be wrong.
- Speech-to-text uses the browser SpeechRecognition API when available; support varies and it may rely on the browser provider's speech service. Manual transcript editing is always available.
- Numeric acoustic features are sent to the local server; the raw recorded audio is not uploaded to it.
- Emotion and blind-spot outputs are heuristic cues, not clinical or definitive judgments.
- The Gemini path uses an audio-capable Gemini API model when configured; without a key, the app falls back to local heuristics. This launch path does not load the RoBERTa/Wav2Vec2/Whisper/DeBERTa checkpoints or a real TTS engine.
- Memory is held in RAM and disappears when reset or when the server stops. Do not enter sensitive personal information.
- The original member source files are preserved under `team_contributions/` for review and further integration. Those research scripts have their own dependencies and training/checkpoint requirements and are not needed to launch this demo.

## Architecture

```text
Recorded audio + editable transcript
              |
      +-------+--------+
      |                |
 Text emotion     Acoustic prosody
      |                |
      +------ fusion --+
              |
     Blind-spot cue rules
              |
     Retrieve prior turns
              |
 Adaptive supportive response
              |
        Browser results
```

## Tests

Run:

```powershell
python -m unittest discover -s tests -v
```

The tests cover the main processing path, cue detection, memory retrieval, invalid input, reset route, and HTTP health endpoint.

## Folder guide

- `app.py` — local HTTP server and integrated processing pipeline.
- `index.html` — review UI.
- `team_contributions/charan/` — speech/text emotion pipeline, response, intervention and memory source.
- `team_contributions/mahak/` — multimodal emotion modules and training/evaluation scripts.
- `team_contributions/sravya/` — end-to-end prototype pipeline and emotion/memory/reasoning modules.
- `team_contributions/blindspot_reasoning/` — blind-spot datasets/tools, reasoning engine, baseline metrics and training/evaluation scripts.
- `tests/` — smoke tests for the runnable integrated prototype.

## Suggested honest review wording

“Our integrated prototype now captures a real microphone recording and estimates vocal delivery from pitch variation, energy and speaking pace. The transcript can be supplied by browser speech recognition or edited manually. This is an explainable acoustic heuristic rather than a trained emotion model; our next step is to validate it and replace it with a trained audio-emotion classifier. Text emotion and blind-spot reasoning also use lightweight baselines in this review build.”


## Project responsibilities → what runs in this app

| Plan item | In the running app | Status |
|---|---|---|
| Speech-to-text + preprocessing | Browser mic → mono 16 kHz WAV; transcript by **Gemini audio** (server) with browser SpeechRecognition live | Working (needs `GEMINI_API_KEY` for Gemini STT) |
| Speech emotion | Acoustic prosody heuristic (pitch/energy/pace) | Working as a heuristic. Not a trained Wav2Vec2/WavLM model |
| Text emotion + fusion | **Trained** TF-IDF/LogReg on `data/emotion_train.csv` (+ optional GoEmotions), fused with speech emotion, confidence weights | Working |
| Blind-spot detection | **Trained** multi-label classifier on `data/blindspot_train.csv` ∪ rule layer | Working (small data) |
| Adaptive intervention | `vc/intervention.py` (confidence gating, softening when distressed) | Working |
| Supportive response + reflection loop | **Dataset retrieval** (`vc/responder.py` over `data/response_corpus.csv`): acknowledgement + observation + question (+ affectionate humor when not sad). No LLM | Working, offline |
| Voice output | **Gemini TTS** (`/api/tts`) with browser speech as fallback | Working with a key / browser |

`GET /api/status` shows model + Gemini state. Retrain with `python -m vc.ml`; rebuild data with `python scripts/build_datasets.py`.
Honest limits: the datasets are small (≈600 blind-spot rows, ≈450 emotion rows, mostly template-augmented). On the team's human-written rows the blind-spot model scores only ~0.38 micro-F1 when trained on synthetic data alone, so add real annotated data (and run `scripts/download_public_datasets.py`) to improve it.
