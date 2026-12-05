"""Compare text-only vs speech-only vs fusion on MELD test. python scripts/evaluate.py [--limit N]"""
import argparse, os, sys, torch, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from modules.dataset_loader import load_meld
from modules.labels import CLASSES
from modules.text_emotion import TextEmotionModel
from modules.speech_emotion import SpeechEmotionModel, load_audio
from modules.fusion import AttentionFusion

ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
df = load_meld(split="test"); df = df[df.audio_path.map(os.path.exists)]
if a.limit: df = df.head(a.limit)
t = TextEmotionModel().to(dev); t.load_state_dict(torch.load("models/text.pt", map_location=dev)); t.eval()
s = SpeechEmotionModel().to(dev); s.load_state_dict(torch.load("models/speech.pt", map_location=dev)); s.eval()
f = AttentionFusion().to(dev); f.load_state_dict(torch.load("models/fusion.pt", map_location=dev)); f.eval()
P = {"text": [], "speech": [], "fusion": []}; Y = []
with torch.no_grad():
    for i in range(0, len(df), 16):
        b = df.iloc[i:i + 16]
        lt, et = t(b.text.tolist(), dev); ls, es = s([load_audio(p) for p in b.audio_path], dev); lf, _ = f(et, es)
        for k, l in zip(P, (lt, ls, lf)): P[k] += l.argmax(-1).tolist()
        Y += b.label.tolist()
for k, p in P.items():
    pr, rc, f1, _ = precision_recall_fscore_support(Y, p, average="macro", zero_division=0)
    print(f"{k:7s} acc={accuracy_score(Y, p):.3f} P={pr:.3f} R={rc:.3f} F1={f1:.3f}")
    print(confusion_matrix(Y, p, labels=range(5)))
print("classes:", CLASSES)
