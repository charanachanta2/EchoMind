"""Fusion: confidence-weighted (prototype) and attention-based neural fusion."""
from ._torch import torch, nn
from .labels import CLASSES


def confidence_fusion(p_text, p_speech):
    """Weights each modality's probs by its max confidence. Returns (probs, label, conf, mismatch)."""
    wt, ws = max(p_text), max(p_speech)
    p = [(wt * a + ws * b) / (wt + ws) for a, b in zip(p_text, p_speech)]
    i = max(range(5), key=lambda k: p[k])
    mismatch = p_text.index(wt) != p_speech.index(ws)
    return p, CLASSES[i], p[i], mismatch


class AttentionFusion(nn.Module):
    """Projects text/speech embeddings to a shared space, learns modality attention
    weights, then classifies the weighted sum (+ cross-modal product)."""
    def __init__(self, dt=768, ds=768, d=256, n=5):
        super().__init__()
        self.pt, self.ps = nn.Linear(dt, d), nn.Linear(ds, d)
        self.att = nn.Linear(d, 1)
        self.cls = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Dropout(0.2), nn.Linear(d, n))

    def forward(self, et, es):
        h = torch.stack([torch.tanh(self.pt(et)), torch.tanh(self.ps(es))], 1)  # B,2,d
        w = torch.softmax(self.att(h), 1)                                          # B,2,1
        fused = (w * h).sum(1)
        return self.cls(torch.cat([fused, h[:, 0] * h[:, 1]], -1)), w.squeeze(-1)
