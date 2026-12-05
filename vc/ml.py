"""Trained text models: 5-class emotion + 8-label blind-spot detector.

TF-IDF (word + char n-grams) + logistic regression. Trained from ./data/*.csv, cached in ./models.
This is the offline, CPU-only stand-in for the RoBERTa/DeBERTa heads in the project plan; the same
interface (predict_emotion / predict_blindspots) is what a fine-tuned transformer would plug into
(see scripts/train_transformer.py). If scikit-learn is missing, callers fall back to the rules.
"""
import csv, json, pickle, threading
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
LABELS = ["logical_leap","unsupported_claim","missing_context","contradiction","overgeneralization","ignored_risk","emotional_reasoning","all_or_nothing"]
EMOTIONS = ["stressed","sad","frustrated","happy","neutral"]
_lock = threading.Lock()
_state = {"emotion": None, "blind": None, "metrics": {}, "error": None}

try:
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import make_pipeline, make_union
    from sklearn.metrics import f1_score, accuracy_score
    HAVE_SK = True
except Exception as e:  # pragma: no cover
    HAVE_SK = False; _state["error"] = "scikit-learn not installed: %s" % e

def _vec():
    return make_union(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
                      TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2))

def _read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))

def _emotion_rows():
    rows = [(r["text"], r["label"]) for r in _read(DATA / "emotion_train.csv")]
    pub = DATA / "emotion_public.csv"          # optional: GoEmotions mapped to 5 classes
    if pub.exists():
        rows += [(r["text"], r["label"]) for r in _read(pub)]
    return rows

def train(force=True):
    """Train both models, evaluate honestly, persist. Returns metrics dict."""
    if not HAVE_SK:
        return {"error": _state["error"]}
    MODELS.mkdir(exist_ok=True)
    metrics = {}
    # ---- emotion: train on templates + GoEmotions train/dev; evaluate on the OFFICIAL GoEmotions test split (real, unseen text)
    rows = _emotion_rows(); X = [t for t, _ in rows]; y = [l for _, l in rows]
    emo = make_pipeline(_vec(), LogisticRegression(max_iter=2000, C=8, class_weight="balanced")); emo.fit(X, y)
    tp = DATA / "emotion_public_test.csv"
    if tp.exists():
        te = _read(tp); yt = [r["label"] for r in te]; pr = emo.predict([r["text"] for r in te])
        metrics["emotion"] = {"n_train_rows": len(rows), "eval_set": "GoEmotions official test split (real Reddit text, held out)", "n_eval_rows": len(te),
                              "accuracy": round(accuracy_score(yt, pr), 3), "macro_f1": round(f1_score(yt, pr, average="macro"), 3),
                              "note": "5-class chance level = 0.20. Template-only training scored ~0.25 on this same real test set."}
    else:
        metrics["emotion"] = {"n_train_rows": len(rows), "note": "No public data found: run scripts/download_public_datasets.py. Template-only models do NOT transfer to real text (~0.25 accuracy)."}
    # ---- blind spots: train on synthetic augmentation, test on HUMAN-written team rows (honest transfer test)
    br = _read(DATA / "blindspot_train.csv")
    def Y(rs): return [[int(r[l]) for l in LABELS] for r in rs]
    human = [r for r in br if r["source"].startswith("team_")]; synth = [r for r in br if not r["source"].startswith("team_")]
    def mk(): return make_pipeline(_vec(), OneVsRestClassifier(LogisticRegression(max_iter=2000, C=8, class_weight="balanced")))
    ev = mk(); ev.fit([r["text"] for r in synth], np.array(Y(synth)))
    pr = ev.predict_proba([r["text"] for r in human]); yt = np.array(Y(human)); yp = (pr >= .4).astype(int)
    metrics["blind_spots"] = {"n_train_rows": len(br), "n_human_eval_rows": len(human),
        "human_eval_micro_f1": round(float(f1_score(yt, yp, average="micro", zero_division=0)), 3),
        "human_eval_macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 3),
        "note": "Trained on synthetic rows only, scored on the team's hand-written rows (does it transfer?). Production model is refit on everything."}
    bs = mk(); bs.fit([r["text"] for r in br], np.array(Y(br)))
    with open(MODELS / "emotion.pkl", "wb") as f: pickle.dump(emo, f)
    with open(MODELS / "blindspot.pkl", "wb") as f: pickle.dump(bs, f)
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    import sklearn; (MODELS / "sklearn_version.txt").write_text(sklearn.__version__)
    _state.update(emotion=emo, blind=bs, metrics=metrics)
    return metrics

def load():
    with _lock:
        if _state["emotion"] is not None: return True
        if not HAVE_SK: return False
        try:
            import sklearn, warnings
            e, b, v = MODELS / "emotion.pkl", MODELS / "blindspot.pkl", MODELS / "sklearn_version.txt"
            # Pickles only load safely on the scikit-learn version that wrote them; otherwise retrain locally (~2 s).
            fresh = e.exists() and b.exists() and v.exists() and v.read_text().strip() == sklearn.__version__
            if fresh:
                with open(e, "rb") as f1: _state["emotion"] = pickle.load(f1)
                with open(b, "rb") as f2: _state["blind"] = pickle.load(f2)
                mp = MODELS / "metrics.json"; _state["metrics"] = json.loads(mp.read_text()) if mp.exists() else {}
            else:
                train()
            return _state["emotion"] is not None
        except Exception as ex:
            _state["error"] = str(ex); return False

def status():
    return {"sklearn": HAVE_SK, "loaded": _state["emotion"] is not None, "metrics": _state["metrics"], "error": _state["error"]}

def predict_emotion(text):
    if not load(): return None
    m = _state["emotion"]; pr = m.predict_proba([text])[0]; cls = list(m.classes_)
    order = sorted(zip(cls, pr), key=lambda x: -x[1])
    return {"label": order[0][0], "confidence": round(float(order[0][1]), 2), "evidence": [], "probabilities": {c: round(float(p), 2) for c, p in order}, "source": "trained_tfidf_logreg"}

def predict_blindspots(text, threshold=.42):
    """Returns [(label, prob)] above threshold, highest first (max 4), plus the full prob map."""
    if not load(): return None
    pr = _state["blind"].predict_proba([text])[0]
    allp = {l: round(float(p), 2) for l, p in zip(LABELS, pr)}
    hits = sorted([(l, p) for l, p in allp.items() if p >= threshold], key=lambda x: -x[1])[:4]
    return hits, allp

if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
