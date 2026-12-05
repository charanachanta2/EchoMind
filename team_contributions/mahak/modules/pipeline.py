"""Inference for text-only, speech-only, or text+speech.
Uses trained checkpoints in models/ if all exist; otherwise prototype fallback."""
import os
from ._torch import torch, HAS_TORCH
from .labels import CLASSES
from .fusion import confidence_fusion
from .text_emotion import TextPrototype
from .speech_emotion import SpeechPrototype, load_audio


def _top(p):
    i = max(range(5), key=lambda k: p[k]); return CLASSES[i], p[i]


class EmotionPipeline:
    def __init__(self, models_dir="models", device="cpu"):
        self.dev, self.deep = device, False
        paths = [os.path.join(models_dir, f) for f in ("text.pt", "speech.pt", "fusion.pt")]
        if HAS_TORCH and all(os.path.exists(f) for f in paths):
            from .text_emotion import TextEmotionModel
            from .speech_emotion import SpeechEmotionModel
            from .fusion import AttentionFusion
            self.t, self.s, self.f = TextEmotionModel().to(device), SpeechEmotionModel().to(device), AttentionFusion().to(device)
            for m, p in zip((self.t, self.s, self.f), paths):
                m.load_state_dict(torch.load(p, map_location=device)); m.eval()
            self.deep = True
        else:
            self.t, self.s = TextPrototype(), SpeechPrototype()
        self.mode = "trained models" if self.deep else "prototype (untrained)"

    def predict(self, text=None, audio_path=None):
        """Give text, audio_path, or both. Returns dict with text/speech/final as (label, conf)."""
        if not text and not audio_path:
            raise ValueError("Provide text, audio, or both.")
        out = dict(text=None, speech=None, final=None, mismatch=False, modality_attention=None)
        y = load_audio(audio_path) if audio_path else None
        if self.deep:
            with torch.no_grad():
                lt = et = ls = es = None
                if text: lt, et = self.t([text], self.dev)
                if y is not None: ls, es = self.s([y], self.dev)
                pt = lt.softmax(-1)[0].tolist() if lt is not None else None
                ps = ls.softmax(-1)[0].tolist() if ls is not None else None
                if pt and ps:
                    lf, w = self.f(et, es); pf = lf.softmax(-1)[0].tolist(); out["modality_attention"] = w[0].tolist()
                else:
                    pf = pt or ps
        else:
            pt = self.t.predict(text)[0] if text else None
            ps = self.s.predict(y)[0] if y is not None else None
            pf = confidence_fusion(pt, ps)[0] if (pt and ps) else (pt or ps)
        if pt: out["text"] = _top(pt)
        if ps: out["speech"] = _top(ps)
        out["final"] = _top(pf)
        out["mismatch"] = bool(pt and ps and pt.index(max(pt)) != ps.index(max(ps)))
        return out
