# Integration notes and team contribution map

## Workstreams identified from the submitted ZIPs

- **Charan:** speech-to-text and multimodal emotion pipeline; downstream reasoning/classifier, intervention, response generation, conversation memory and TTS integration.
- **Mahak:** text/speech emotion recognition, fusion, training and evaluation paths for a five-class emotion schema.
- **Sravya:** end-to-end prototype orchestrator with text emotion, simulated speech tone, fusion, memory, reasoning/response and a TTS placeholder.
- **Blind-spot reasoning (`proj.zip`):** multi-label reasoning taxonomy, dataset preparation, baseline training/evaluation, logical-leap rule layer, evidence cues and supportive follow-up questions.

## Integration decisions

The submitted work contains multiple overlapping versions of the emotion/fusion/memory pipeline, different label schemas and optional heavy dependencies/checkpoints. Several README files also explicitly state that transformer classifiers are untrained or that audio tone is simulated. For a review-ready launch path, the root `app.py` is a single, dependency-free adapter implementing the shared end-to-end flow. The original Python source and documentation are preserved under `team_contributions/` so the team's individual work remains available.

The browser prototype does not silently import one of the conflicting pipelines or pretend that absent model checkpoints are trained. It captures microphone audio and can send the recording to Gemini for transcription and multimodal vocal-delivery/emotion analysis when `GEMINI_API_KEY` is configured. The backend keeps the key server-side and uses a task-specific prompt requiring cautious, non-diagnostic, nonjudgmental output. If Gemini is unavailable or not configured, the app falls back to local transcript + acoustic prosody heuristics (pitch, pitch variation, RMS energy and approximate speech pace). The raw recording is only forwarded to Google when the Gemini path is enabled; otherwise it stays in the browser.

## Known integration boundaries

- Research scripts retained under `team_contributions/` are source snapshots, not all wired into the root demo. Their dependency lists and model/dataset paths differ.
- Large model weights, audio samples, full training datasets, bytecode caches, `.env` files and PowerPoint source files were intentionally excluded from the combined ZIP to keep it portable and avoid bundling secrets or unnecessary bulk.
- The unified demo includes acoustic prosody-based vocal delivery estimates. This is not a trained neural emotion classifier and may be inaccurate across speakers, languages, microphones and rooms.
- Browser speech recognition support varies and may use the browser provider’s speech service. Without Gemini, the browser sends only the transcript and extracted numeric features to the local app. With Gemini enabled, the recording is sent to the local backend and then to Google Gemini; the API key is never sent to the browser.
- The updated tests cover acoustic feature handling, Gemini-result merging, invalid audio payloads, and a mocked audio-only Gemini HTTP flow. The live Gemini API itself requires the user’s own key and internet access, so it cannot be validated without that credential. Run them with `python -m unittest discover -s tests -v`; then launch `run.bat` and test microphone permission on the review laptop.
- Do not describe the heuristic outputs as clinical assessments or measured model accuracy.

## v4 update
* Gemini is restricted to speech-to-text and text-to-speech; all reply text is retrieved from `data/response_corpus.csv`.
* Added: Twilio phone channel (`vc/phone.py`), live conversation mode (UI), GoEmotions training data, RAVDESS speech-emotion training script, opt-in persistent memory.
* See `DATASETS.md` for what was tested, what helped, and what did not.
