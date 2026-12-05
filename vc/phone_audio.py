"""Phone-call audio helpers (record mode): download a Twilio recording, decode it, measure voice prosody.

Twilio call recordings are 8 kHz mono WAV (PCM16 or mu-law); both are handled here. numpy only.
"""
import base64, io, struct, time, urllib.request, urllib.error, wave
import numpy as np


def fetch_recording(url, account_sid, auth_token, tries=4, delay=0.6, timeout=10):
    """Download a recording as WAV bytes (HTTP basic auth). Retries briefly because the media can lag the webhook."""
    if not (url and account_sid and auth_token): return None
    auth = base64.b64encode(("%s:%s" % (account_sid, auth_token)).encode()).decode()
    for i in range(tries):
        try:
            req = urllib.request.Request(url + ".wav", headers={"Authorization": "Basic " + auth})
            with urllib.request.urlopen(req, timeout=timeout) as r: return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (404, 409) or i == tries - 1: return None
        except Exception:
            if i == tries - 1: return None
        time.sleep(delay)
    return None


def delete_recording(url, account_sid, auth_token):
    """Best effort: remove the recording from Twilio after use (privacy)."""
    if not (url and account_sid and auth_token): return
    auth = base64.b64encode(("%s:%s" % (account_sid, auth_token)).encode()).decode()
    try:
        urllib.request.urlopen(urllib.request.Request(url + ".json", method="DELETE", headers={"Authorization": "Basic " + auth}), timeout=8)
    except Exception: pass


_ULAW = None
def _ulaw_table():
    global _ULAW
    if _ULAW is None:
        t = np.zeros(256, dtype=np.int16)
        for i in range(256):
            u = ~i & 0xFF; sign = u & 0x80; exp = (u >> 4) & 7; man = u & 15
            s = (((man << 3) + 0x84) << exp) - 0x84
            t[i] = -s if sign else s
        _ULAW = t
    return _ULAW


def decode_wav(data):
    """WAV bytes (PCM16 or mu-law) -> (float32 mono samples in [-1,1], sample_rate). Raises ValueError if unreadable."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE": raise ValueError("not a WAV file")
    pos, fmt, pcm = 12, None, None
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + size]
        if cid == b"fmt ": fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data": pcm = body; break
        pos += 8 + size + (size & 1)
    if fmt is None or pcm is None: raise ValueError("incomplete WAV")
    tag, ch, sr, _, _, bits = fmt
    if tag == 1 and bits == 16: y = np.frombuffer(pcm[:len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    elif tag == 7 and bits == 8: y = _ulaw_table()[np.frombuffer(pcm, dtype=np.uint8)].astype(np.float32) / 32768.0
    else: raise ValueError("unsupported WAV format tag %s / %s bits" % (tag, bits))
    if ch > 1: y = y[:len(y) // ch * ch].reshape(-1, ch).mean(axis=1)
    return y, int(sr)


def to_pcm16_wav(y, sr):
    pcm = (np.clip(y, -1, 1) * 32767).astype("<i2").tobytes(); buf = io.BytesIO()
    with wave.open(buf, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm)
    return buf.getvalue()


def prosody(y, sr, transcript=""):
    """Same measurements the browser makes (median pitch, pitch variation, mean active RMS, words/min) -> dict for classify_voice()."""
    dur = len(y) / float(sr) if sr else 0.0
    frame, hop = max(512, int(sr * .046)), int(sr * .10)
    rms_all, pitches = [], []
    lo, hi = max(20, int(sr / 350)), min(int(sr / 70), frame // 2)
    for s in range(0, len(y) - frame, hop):
        f = y[s:s + frame]; r = float(np.sqrt((f ** 2).mean())); rms_all.append(r)
        if r < .008 or hi <= lo: continue
        f = f - f.mean(); ac = np.correlate(f, f, "full")[len(f) - 1:]
        if ac[0] <= 0: continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > .3: pitches.append(sr / lag)
    active = [r for r in rms_all if r > .006]
    rms = float(np.mean(active)) if active else 0.0
    med = float(np.median(pitches)) if pitches else 0.0
    var = float(np.sqrt(np.mean((np.array(pitches) - med) ** 2))) if pitches else 0.0
    speech_s = max(.5, len(active) * hop / float(sr))                      # speaking time, pauses excluded
    wpm = len(transcript.split()) / (speech_s / 60.0) if transcript.strip() else 0.0
    return {"pitch_median_hz": med, "pitch_variation_hz": var, "rms": rms, "speaking_rate_wpm": wpm, "duration_seconds": dur}
