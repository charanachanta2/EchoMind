#!/usr/bin/env python3
"""Train the speech-emotion model on RAVDESS (free, CC BY-NC-SA 4.0, acted speech from 24 actors) and save models/speech_emotion.pkl.

    python scripts/train_speech_emotion.py                 # downloads ~215 MB from Zenodo (needs internet), trains, evaluates
    python scripts/train_speech_emotion.py --dir PATH      # use an already-extracted RAVDESS folder (Actor_01 ... Actor_24)

Labels -> app classes: neutral,calm->neutral | happy,surprised->happy | sad->sad | angry,disgust->frustrated | fearful->stressed
Evaluation is SPEAKER-INDEPENDENT (held-out actors). Acted studio speech is not phone/mic speech, so expect a drop in real use.
"""
import argparse, io, json, pickle, sys, urllib.request, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import numpy as np
from vc import speech_features as SF
URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip"
EMO = {"01": "neutral", "02": "neutral", "03": "happy", "04": "sad", "05": "frustrated", "06": "stressed", "07": "frustrated", "08": "happy"}
ap = argparse.ArgumentParser(); ap.add_argument("--dir"); a = ap.parse_args()
folder = Path(a.dir) if a.dir else ROOT / "data" / "ravdess"
if not a.dir and not any(folder.rglob("*.wav")):
    folder.mkdir(parents=True, exist_ok=True); print("Downloading RAVDESS speech (~215 MB)..."); z = urllib.request.urlopen(URL, timeout=600).read()
    zipfile.ZipFile(io.BytesIO(z)).extractall(folder)
X, y, actors = [], [], []
for p in sorted(folder.rglob("*.wav")):
    parts = p.stem.split("-")
    if len(parts) != 7 or parts[2] not in EMO: continue
    try: X.append(SF.extract(SF.read_wav(p.read_bytes()))); y.append(EMO[parts[2]]); actors.append(int(parts[6]))
    except ValueError: continue
if not X: sys.exit("No usable RAVDESS wav files found in %s" % folder)
X, y, actors = np.array(X), np.array(y), np.array(actors)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
ua = sorted(set(actors)); test_actors = set(ua[-max(1, len(ua) // 6):]); te = np.array([a_ in test_actors for a_ in actors])
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000, class_weight="balanced"))
m = mk().fit(X[~te], y[~te]); p = m.predict(X[te]) if te.any() else []
metrics = {"dataset": "RAVDESS speech", "n_clips": int(len(y)), "held_out_actors": sorted(int(a_) for a_ in test_actors),
           "accuracy": round(float(accuracy_score(y[te], p)), 3) if te.any() else None, "macro_f1": round(float(f1_score(y[te], p, average="macro")), 3) if te.any() else None,
           "note": "Speaker-independent. Acted studio speech; real phone/laptop mic audio will score lower."}
final = mk().fit(X, y); out = ROOT / "models"; out.mkdir(exist_ok=True)
pickle.dump(final, open(out / "speech_emotion.pkl", "wb")); (out / "speech_emotion_metrics.json").write_text(json.dumps(metrics, indent=2)); print(json.dumps(metrics, indent=2))
