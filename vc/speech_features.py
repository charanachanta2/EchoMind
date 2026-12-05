"""Pure-numpy acoustic features for speech-emotion (no librosa needed). Used identically for training and inference."""
import io, wave
import numpy as np
SR = 16000

def read_wav(data):
    """bytes -> mono float32 at 16 kHz (linear resample). Raises ValueError for non-PCM16 WAV."""
    try:
        with wave.open(io.BytesIO(data)) as w:
            ch, sw, sr, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes(); raw = w.readframes(n)
    except wave.Error as e:
        raise ValueError("not a PCM WAV: %s" % e)
    if sw != 2: raise ValueError("only 16-bit WAV supported")
    y = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1: y = y.reshape(-1, ch).mean(axis=1)
    if sr != SR and len(y): y = np.interp(np.linspace(0, len(y) - 1, int(len(y) * SR / sr)), np.arange(len(y)), y).astype(np.float32)
    return y

def _mel_fb(n_mels=26, n_fft=512, sr=SR):
    mel = lambda f: 2595 * np.log10(1 + f / 700.0); inv = lambda m: 700 * (10 ** (m / 2595.0) - 1)
    pts = inv(np.linspace(mel(0), mel(sr / 2), n_mels + 2)); b = np.floor((n_fft + 1) * pts / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        l, c, r = b[m - 1], b[m], b[m + 1]
        for k in range(l, c): fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, r): fb[m - 1, k] = (r - k) / max(1, r - c)
    return fb
_FB = _mel_fb()
_DCT = np.cos(np.pi / 26 * (np.arange(26) + .5)[None, :] * np.arange(13)[:, None])

def extract(y):
    """float32 mono 16 kHz -> fixed 50-dim vector (MFCC mean/std/delta, energy, ZCR, spectral stats, pitch proxy)."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) < 800: raise ValueError("audio too short")
    y = np.append(y[0], y[1:] - 0.97 * y[:-1]); fl, hop = 400, 160
    n = 1 + (len(y) - fl) // hop; idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    fr = y[idx] * np.hamming(fl); spec = np.abs(np.fft.rfft(fr, 512)) ** 2
    rms = np.sqrt((fr ** 2).mean(1)); keep = rms > 0.15 * rms.max()
    if keep.sum() < 3: keep[:] = True
    mfcc = (np.log(spec @ _FB.T + 1e-10) @ _DCT.T)[keep]
    delta = np.abs(np.diff(mfcc, axis=0)).mean(0) if len(mfcc) > 1 else np.zeros(13)
    zcr = (np.diff(np.sign(fr), axis=1) != 0).mean(1)[keep]
    f = np.linspace(0, SR / 2, spec.shape[1]); s = spec[keep]; tot = s.sum(1) + 1e-10
    cent = (s * f).sum(1) / tot; roll = f[np.argmax(np.cumsum(s, 1) >= 0.85 * tot[:, None], axis=1)]
    flat = np.exp(np.log(s + 1e-10).mean(1)) / (s.mean(1) + 1e-10)
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr[keep], 1024)) ** 2)[:, :400]   # autocorrelation pitch proxy
    lag = 20 + np.argmax(ac[:, 20:320], axis=1); pitch = SR / lag
    r = rms[keep]
    return np.concatenate([mfcc.mean(0), mfcc.std(0), delta, [r.mean(), r.std(), zcr.mean(), zcr.std(), cent.mean(), cent.std(),
                           roll.mean(), flat.mean(), np.median(pitch), pitch.std(), len(y) / SR]]).astype(np.float32)
