# Call the Voice Companion from a real phone (free route)

Everything below is free: a **Twilio trial** account (free number + trial credit) and a free tunnel.
On the phone path Twilio does the speech-to-text and reads the reply; **the reply text itself comes only from our trained models + `data/response_corpus.csv`** (no LLM).

1. Create a free account at twilio.com. In the Console get a trial **phone number** and verify **your own mobile number** (trial accounts can only call/receive verified numbers).
2. Start the app: `python app.py` (port 8000).
3. Expose it with a free tunnel, e.g. `ngrok http 8000` or `cloudflared tunnel --url http://localhost:8000`. Copy the public `https://...` URL.
4. In `.env` set:
   ```
   PUBLIC_BASE_URL=https://<your-tunnel-url>
   TWILIO_AUTH_TOKEN=<from Twilio console>      # enables request-signature validation (recommended)
   TWILIO_VOICE=Polly.Aditi                      # optional, Indian-English/Hindi voice
   TWILIO_LANGUAGE=en-IN                         # optional; e.g. hi-IN for Hindi speech recognition
   ```
   then restart the app.
5. Twilio Console -> Phone Numbers -> your number -> Voice -> **A call comes in: Webhook, `POST`, `https://<your-tunnel-url>/voice/incoming`**.
6. Call the Twilio number from your verified mobile (or run `python scripts/call_me.py +91XXXXXXXXXX` to make Twilio ring you; needs `TWILIO_ACCOUNT_SID` and `TWILIO_PHONE_NUMBER` in `.env`). You hear: *"Welcome to Voice Companion call. How is your day?"* Say something like *"My friend did it once, so it will definitely work for me."* Say "bye" to end.

Notes
* Each call has its own memory (no mixing between callers); it is dropped when the call ends.
* Default (`PHONE_MODE=gather`): Twilio transcribes you, emotion comes from your words only.
* `PHONE_MODE=record`: each turn is recorded, downloaded with your Twilio token, transcribed by Gemini, and your voice tone (pitch, energy, pace; or the trained speech model if present) is fused with the text emotion. The recording is deleted from Twilio afterwards. Slightly slower per turn (about 2-4 s). Needs `TWILIO_AUTH_TOKEN` and `GEMINI_API_KEY`. Tone is a heuristic estimate on 8 kHz phone audio, not a measured accuracy.
* The answer to "How is your day?" is treated as small talk (no reasoning challenge); later turns use the full pipeline.
* See what it understood: console prints `[call .. turn ..] "what you said" -> text=.. voice=.. => fused`, and `GET /api/calls` (in memory only) lists each turn's transcript, emotions and reply.
* Verified by simulated Twilio requests in `tests/` (greeting, speech turns, silence/hang-up, goodbye, signature check). A real call needs your Twilio account, which could not be tested here.
* Twilio trial calls start with a short trial announcement; upgrading removes it. Do not use for emergencies or sensitive/clinical situations.
