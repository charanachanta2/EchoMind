"""Phone-call channel (Twilio webhooks, standard library only).

Flow per call:  caller speaks -> Twilio <Gather input="speech"> transcribes it -> text goes through the SAME pipeline
as the web app (trained emotion + blind-spot models -> intervention policy -> reply retrieved from data/response_corpus.csv)
-> Twilio <Say> reads the reply -> listens again.  No LLM writes anything.

Free route: a Twilio TRIAL account gives a free phone number + trial credit (calls can only reach verified numbers).
Expose your laptop with a free tunnel (ngrok / cloudflared) and set the number's "A call comes in" webhook to
    POST  https://<your-tunnel>/voice/incoming
See PHONE_SETUP.md.
"""
import base64, hashlib, hmac, os, time
from xml.sax.saxutils import escape

GREETING = "Welcome to Voice Companion call. How is your day?"
REPROMPT_FIRST = "Sorry, I didn't catch that. How is your day?"
REPROMPT = "I didn't catch that. Take your time, what's on your mind?"
GOODBYE = "Thank you for talking with me. Take care, and call anytime. Bye for now."
END_WORDS = ("bye", "goodbye", "good bye", "end call", "hang up", "that's all", "that is all", "stop the call")
MAX_SILENCE, MAX_TURNS, SESSION_TTL = 2, 25, 3600
CALL_LOG = []   # last 20 finished/ongoing calls: [{"call", "started", "turns": [...]}]  (in memory only)
SESSIONS = {}   # CallSid -> {"memories": [], "history": [], "silent": 0, "turns": 0, "t": time}

def cfg():
    return {"voice": os.environ.get("TWILIO_VOICE", "Polly.Aditi"), "language": os.environ.get("TWILIO_LANGUAGE", "en-IN"),
            "base_url": os.environ.get("PUBLIC_BASE_URL", "").rstrip("/"), "token": os.environ.get("TWILIO_AUTH_TOKEN", "").strip(),
            "mode": os.environ.get("PHONE_MODE", "gather").strip().lower(),            # gather = Twilio speech-to-text, text emotion
            "speech_model": os.environ.get("TWILIO_SPEECH_MODEL", "").strip(),         # optional, e.g. phone_call
            "silence": os.environ.get("PHONE_SILENCE_SECONDS", "2").strip() or "2"}  # record mode: end-of-speech pause

def valid_signature(url, params, signature, token):
    """Twilio request validation: base64(HMAC-SHA1(token, url + sorted(key+value)))."""
    data = url + "".join(k + params[k] for k in sorted(params))
    mac = base64.b64encode(hmac.new(token.encode(), data.encode("utf-8"), hashlib.sha1).digest()).decode()
    return hmac.compare_digest(mac, signature or "")

def _new_log(sid, now):
    entry = {"call": sid[-6:] if len(sid) > 6 else sid, "started": int(now), "turns": []}
    CALL_LOG.append(entry); del CALL_LOG[:-20]
    return entry

def session(sid):
    now = time.time()
    for k in [k for k, v in SESSIONS.items() if now - v["t"] > SESSION_TTL]: del SESSIONS[k]
    s = SESSIONS.get(sid)
    if s is None: s = SESSIONS[sid] = {"memories": [], "history": [], "silent": 0, "turns": 0, "t": now, "log": _new_log(sid, now)}
    s["t"] = now
    return s

def _say(text):
    c = cfg(); return '<Say voice="%s" language="%s">%s</Say>' % (escape(c["voice"]), escape(c["language"]), escape(text))

def _gather(inner):
    c = cfg()
    model = (' speechModel="%s"' % escape(c["speech_model"])) if c["speech_model"] else ""
    return ('<Gather input="speech" action="/voice/turn" method="POST" language="%s" speechTimeout="auto" '
            'timeout="6" actionOnEmptyResult="true"%s>%s</Gather>') % (escape(c["language"]), model, inner)

def _listen(prompt):
    """Prompt, then listen. gather mode: Twilio transcribes. record mode: we get the audio (voice tone + Gemini transcription)."""
    c = cfg()
    if c["mode"] == "record":
        return twiml(_say(prompt), '<Record action="/voice/turn" method="POST" timeout="%s" maxLength="30" playBeep="false" '
                     'trim="trim-silence" finishOnKey="#"/>' % escape(c["silence"]), _say(REPROMPT), '<Redirect method="POST">/voice/turn</Redirect>')
    return twiml(_gather(_say(prompt)), _say(REPROMPT), '<Redirect method="POST">/voice/turn</Redirect>')

def twiml(*parts):
    return '<?xml version="1.0" encoding="UTF-8"?><Response>' + "".join(parts) + "</Response>"

def incoming(params):
    session(params.get("CallSid", "local"))
    return _listen(GREETING)

def turn(params, reply_fn, text=None, voice=None):
    """reply_fn(session, text, voice) -> pipeline result dict (has "companion_reply"). Returns TwiML.
    text/voice are supplied by the server in record mode (Gemini transcript + voice-tone info); otherwise Twilio's SpeechResult is used."""
    sid = params.get("CallSid", "local")
    if params.get("CallStatus") in ("completed", "canceled", "failed", "busy", "no-answer"):   # caller hung up mid-turn
        SESSIONS.pop(sid, None); return twiml("<Hangup/>")
    s = session(sid); text = (text if text is not None else params.get("SpeechResult") or "").strip()
    if not text:
        s["silent"] += 1
        if s["silent"] > MAX_SILENCE: SESSIONS.pop(sid, None); return twiml(_say(GOODBYE), "<Hangup/>")
        return _listen(REPROMPT_FIRST if s["turns"] == 0 else REPROMPT)
    s["silent"] = 0; s["turns"] += 1
    low = text.lower()
    if any(w in low for w in END_WORDS) or s["turns"] > MAX_TURNS:
        SESSIONS.pop(sid, None); return twiml(_say(GOODBYE), "<Hangup/>")
    r = reply_fn(s, text, voice)
    s["log"]["turns"].append({"you_said": text, "text_emotion": r["text_emotion"]["label"], "voice_emotion": r["speech_emotion"]["label"] if voice else None,
                              "fused_emotion": r["fused_emotion"]["label"], "blind_spots": r["blind_spots"], "companion_reply": r["companion_reply"]})
    print("[call %s turn %d] \"%s\" -> text=%s voice=%s => %s" % (s["log"]["call"], s["turns"], text[:80], r["text_emotion"]["label"],
          r["speech_emotion"]["label"] if voice else "n/a", r["fused_emotion"]["label"]))
    return _listen(r["companion_reply"])
