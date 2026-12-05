"""Train: python scripts/train.py text|speech|fusion [--epochs N] [--limit N]
text   -> GoEmotions (RoBERTa)   speech -> MELD audio (WavLM)   fusion -> MELD text+audio (frozen encoders)"""
import argparse, os, sys, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from modules.dataset_loader import load_goemotions, load_meld
from modules.text_emotion import TextEmotionModel
from modules.speech_emotion import SpeechEmotionModel, load_audio
from modules.fusion import AttentionFusion

ap = argparse.ArgumentParser()
ap.add_argument("branch", choices=["text", "speech", "fusion"])
ap.add_argument("--epochs", type=int, default=3); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--lr", type=float, default=2e-5); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs("models", exist_ok=True)
lossf = nn.CrossEntropyLoss()


def batches(df, bs):
    df = df.sample(frac=1).reset_index(drop=True)
    for i in range(0, len(df), bs): yield df.iloc[i:i + bs]


def prep(df):
    if a.limit: df = df.head(a.limit)
    return df


if a.branch == "text":
    df = prep(load_goemotions(split="train")); m = TextEmotionModel().to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
    for ep in range(a.epochs):
        for b in batches(df, a.bs):
            lg, _ = m(b.text.tolist(), dev)
            loss = lossf(lg, torch.tensor(b.label.values).to(dev)); opt.zero_grad(); loss.backward(); opt.step()
        print("epoch", ep, "loss", float(loss))
    torch.save(m.state_dict(), "models/text.pt")

else:
    df = prep(load_meld(split="train")); df = df[df.audio_path.map(os.path.exists)]
    print("usable rows:", len(df))
    if a.branch == "speech":
        m = SpeechEmotionModel().to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr)
        for ep in range(a.epochs):
            for b in batches(df, a.bs):
                lg, _ = m([load_audio(p) for p in b.audio_path], dev)
                loss = lossf(lg, torch.tensor(b.label.values).to(dev)); opt.zero_grad(); loss.backward(); opt.step()
            print("epoch", ep, "loss", float(loss))
        torch.save(m.state_dict(), "models/speech.pt")
    else:
        t = TextEmotionModel().to(dev); t.load_state_dict(torch.load("models/text.pt", map_location=dev)); t.eval()
        s = SpeechEmotionModel().to(dev); s.load_state_dict(torch.load("models/speech.pt", map_location=dev)); s.eval()
        f = AttentionFusion().to(dev); opt = torch.optim.AdamW(f.parameters(), lr=1e-3)
        for ep in range(a.epochs):
            for b in batches(df, a.bs):
                with torch.no_grad():
                    _, et = t(b.text.tolist(), dev); _, es = s([load_audio(p) for p in b.audio_path], dev)
                lg, _ = f(et, es)
                loss = lossf(lg, torch.tensor(b.label.values).to(dev)); opt.zero_grad(); loss.backward(); opt.step()
            print("epoch", ep, "loss", float(loss))
        torch.save(f.state_dict(), "models/fusion.pt")
