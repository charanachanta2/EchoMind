"""Gemini: speech-to-text, text-to-speech, and DECISION support (review + row selection).
Gemini never writes the companion's words: it only judges emotion / blind spots from the transcript AND the voice
measurements, and picks WHICH rows of data/response_corpus.csv to use. API key stays server-side."""
import base64, json, os, struct, urllib.request, urllib.error

def _key(): return os.environ.get("GEMINI_API_KEY", "").strip()
def _model(): return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
def _post(model, payload, timeout=45):
    url = "https://generativelanguage.googleapis.com/v1beta/models/%s:generateContent" % model
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": _key()})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())

def _err(e):
    if isinstance(e, urllib.error.HTTPError):
        return {401: "Gemini rejected the API key.", 403: "Gemini rejected the API key or permissions.", 413: "Gemini says the request is too large.", 429: "Gemini rate limit or quota reached."}.get(e.code, "Gemini HTTP %s" % e.code)
    return "Could not reach Gemini: %s" % e

TRANSCRIBE_PROMPT = ("Transcribe the speech in this audio exactly as spoken, in the language spoken (English, Hindi, Telugu or mixed; "
 "keep the original script/words, do not translate). Output ONLY the transcript text. Do not answer, summarize, explain, "
 "add labels, or comment on emotion. If there is no intelligible speech, output an empty string.")

def transcribe(audio_b64, mime="audio/wav"):
    """Speech-to-text ONLY. Gemini never sees the dataset results and never writes the companion's reply. -> (text, err)"""
    if not _key(): return None, "Gemini is not configured."
    payload = {"systemInstruction": {"parts": [{"text": TRANSCRIBE_PROMPT}]},
               "contents": [{"role": "user", "parts": [{"text": "Transcribe this audio."}, {"inline_data": {"mime_type": mime.split(";")[0], "data": audio_b64}}]}],
               "generationConfig": {"temperature": 0.0}}
    try:
        r = _post(_model(), payload)
        txt = "".join(p.get("text", "") for p in r.get("candidates", [{}])[0].get("content", {}).get("parts", [])).strip()
        return txt, None
    except (ValueError, KeyError, IndexError, TypeError) as e: return None, "Gemini returned an unexpected response: %s" % e
    except Exception as e: return None, _err(e)

def _wav(pcm, rate=24000):
    return b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16) + b"data" + struct.pack("<I", len(pcm)) + pcm

def tts(text, voice="Kore"):
    """Gemini text-to-speech -> (base64 wav, err)."""
    if not _key(): return None, "Gemini is not configured."
    model = os.environ.get("GEMINI_TTS_MODEL", "gemini-2.5-flash-preview-tts")
    payload = {"contents": [{"parts": [{"text": "Read the following text aloud exactly as written, in a warm, calm, friendly voice. Do not add or change any words: " + text[:900]}]}],
               "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
    try:
        r = _post(model, payload, timeout=60)
        part = r["candidates"][0]["content"]["parts"][0]["inlineData"]
        pcm = base64.b64decode(part["data"])
        return base64.b64encode(_wav(pcm)).decode("ascii"), None
    except (KeyError, IndexError, TypeError, ValueError) as e: return None, "Gemini TTS returned no audio: %s" % e
    except Exception as e: return None, _err(e)


# ---------------------------------------------------------------- decision support (no free-text replies)
EMOTIONS = ("stressed", "sad", "frustrated", "happy", "neutral")
LABELS = ("logical_leap", "unsupported_claim", "missing_context", "contradiction", "overgeneralization",
          "ignored_risk", "emotional_reasoning", "all_or_nothing")

def enabled(): return bool(_key()) and os.environ.get("GEMINI_DECIDE", "1").strip() != "0"

def _json_call(system, user, timeout=40):
    payload = {"systemInstruction": {"parts": [{"text": system}]},
               "contents": [{"role": "user", "parts": [{"text": user}]}],
               "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}}
    try:
        r = _post(_model(), payload, timeout=timeout)
        txt = "".join(p.get("text", "") for p in r.get("candidates", [{}])[0].get("content", {}).get("parts", [])).strip()
        txt = txt.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        return json.loads(txt), None
    except (ValueError, KeyError, IndexError, TypeError) as e: return None, "Gemini returned an unexpected response: %s" % e
    except Exception as e: return None, _err(e)

REVIEW_PROMPT = (
 "You are the judgement layer of a supportive voice companion that spots reasoning blind spots (not a therapist). "
 "You receive the user's transcript, the text-emotion model output, MEASURED voice features (pitch, pitch variation, energy, "
 "speaking pace) with a heuristic voice label, and the blind spots found by a weak classifier + regex rules. The classifier is "
 "often wrong, and the voice label is only a heuristic. Decide using BOTH the way the person spoke and what they wrote.\n"
 "Rules: (1) emotion must be one of stressed, sad, frustrated, happy, neutral; weigh the words first, use the voice to break ties "
 "or reveal hidden distress; if pace is under 60 wpm, the audio is very short, or the transcript is only a few words, treat the voice "
 "as unreliable. (2) For each detected blind spot say whether the transcript itself supports it; unsupported ones must be dropped. "
 "A fragment, a neutral statement, a question or small talk has NO blind spot. (3) You may add a blind spot only if clearly present, "
 "using one of the 8 allowed labels. (4) Never write advice or replies. "
 "Return ONLY JSON: {\"emotion\":str,\"emotion_reason\":str(max 20 words),\"keep\":[labels],\"add\":[{\"label\":str,\"confidence\":0-1}],\"note\":str(max 20 words)}")

def review(ctx):
    """ctx: transcript, text_emotion, voice, detected blind spots, memories. -> (clean dict | None, err)"""
    if not enabled(): return None, "Gemini is not configured."
    raw, err = _json_call(REVIEW_PROMPT, json.dumps(ctx, ensure_ascii=False))
    if raw is None: return None, err
    if not isinstance(raw, dict): return None, "Gemini review was not a JSON object."
    emo = raw.get("emotion"); emo = emo.strip().lower() if isinstance(emo, str) else None
    detected = {f["label"] for f in ctx.get("detected_blind_spots", [])}
    keep = [l for l in raw.get("keep", []) if l in detected] if isinstance(raw.get("keep"), list) else []
    add = []
    for a in raw.get("add", []) if isinstance(raw.get("add"), list) else []:
        if isinstance(a, dict) and a.get("label") in LABELS and a["label"] not in detected:
            try: add.append({"label": a["label"], "confidence": max(0.0, min(1.0, float(a.get("confidence", .6))))})
            except (TypeError, ValueError): pass
    return {"emotion": emo if emo in EMOTIONS else None, "emotion_reason": str(raw.get("emotion_reason", ""))[:160],
            "keep": keep, "add": add[:2], "dropped": sorted(detected - set(keep)), "note": str(raw.get("note", ""))[:160]}, None

CHOOSE_PROMPT = (
 "You choose which pre-written lines a supportive voice companion will say. You are given the user's transcript, their emotion, "
 "how their voice sounded, any earlier turn, and numbered candidate lines for each slot. For EVERY slot pick the single candidate id "
 "that best fits this person's wording, emotional state and delivery (e.g. calmer and shorter for a stressed, fast, high-energy voice; "
 "gentler for sad or flat). Never invent or edit text; only return ids that exist in that slot. "
 "Return ONLY JSON mapping slot name to id, e.g. {\"ack\":12,\"question\":47}")

def choose(ctx, pools):
    """pools: {slot: [(id, text), ...]} -> ({slot: id}, err). Ids are validated against the pools."""
    if not enabled(): return None, "Gemini is not configured."
    shown = {k: [{"id": i, "text": t} for i, t in v] for k, v in pools.items() if v}
    if not shown: return {}, None
    raw, err = _json_call(CHOOSE_PROMPT, json.dumps({"context": ctx, "slots": shown}, ensure_ascii=False))
    if raw is None: return None, err
    if not isinstance(raw, dict): return None, "Gemini selection was not a JSON object."
    out = {}
    for slot, cands in pools.items():
        ids = {i for i, _ in cands}
        try: v = int(raw.get(slot))
        except (TypeError, ValueError): continue
        if v in ids: out[slot] = v
    return out, None
