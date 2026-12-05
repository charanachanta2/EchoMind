"""Text branch. Prototype (VADER+keywords) and RoBERTa classifier."""
from ._torch import torch, nn
from .labels import CLASSES

KEYWORDS = {
    "stressed": ["deadline", "overwhelmed", "anxious", "worried", "panic", "pressure", "manage", "nervous"],
    "frustrated": ["annoying", "hate", "angry", "fed up", "ridiculous", "irritated", "furious"],
    "sad": ["sad", "lonely", "depressed", "cry", "miss", "hopeless", "tired of"],
    "happy": ["happy", "great", "awesome", "love", "excited", "glad", "wonderful"],
}


class TextPrototype:
    """VADER + keyword rules -> (probs[5], label, conf)."""
    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.v = SentimentIntensityAnalyzer()

    def predict(self, text):
        t = text.lower()
        s = {c: 0.1 + sum(k in t for k in ks) for c, ks in KEYWORDS.items()}
        s["neutral"] = 0.5
        comp = self.v.polarity_scores(text)["compound"]
        if comp > 0.4: s["happy"] += comp
        elif comp < -0.4: s["sad"] += -comp / 2; s["frustrated"] += -comp / 2
        tot = sum(s.values())
        p = [s[c] / tot for c in CLASSES]
        i = max(range(5), key=lambda k: p[k])
        return p, CLASSES[i], p[i]


class TextEmotionModel(nn.Module):
    """RoBERTa (or DeBERTa) encoder + linear head. forward -> (logits, embedding)."""
    def __init__(self, name="roberta-base", n=5):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.enc = AutoModel.from_pretrained(name)
        self.dim = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.dim, n))

    def embed(self, texts, device):
        b = self.tok(list(texts), padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        return self.enc(**b).last_hidden_state[:, 0]

    def forward(self, texts, device="cpu"):
        e = self.embed(texts, device)
        return self.head(e), e
