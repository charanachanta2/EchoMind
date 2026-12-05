"""Dataset-driven reply generator. NO LLM is used here.

Every word the companion says is a row of data/response_corpus.csv. Selection:
  * the intervention policy (vc/intervention.py) decides WHAT to do (none / question / alternative view),
  * the trained blind-spot + emotion classifiers decide WHICH label and emotion apply,
  * this module retrieves the best-matching corpus rows (TF-IDF similarity to the user's words, human-written
    statement->response pairs first) and assembles: acknowledgement + observation + question (+ humor).
Rows are rotated so the same line is not repeated back to back.
"""
import csv, random, re
from pathlib import Path
DATA = Path(__file__).resolve().parents[1] / "data" / "response_corpus.csv"
PAIR_MIN_SIM = 0.42
HUMOR_EMOTIONS = {"happy", "neutral", "frustrated", "stressed"}   # never joke when sad
HUMOR_MAX_CONF_STRESS = 0.9

_rows, _vec, _mat, _used = [], None, None, []
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    HAVE_SK = True
except Exception:
    HAVE_SK = False

def load():
    global _rows, _vec, _mat
    if _rows: return True
    if not DATA.exists(): return False
    with open(DATA, encoding="utf-8") as fh: _rows = list(csv.DictReader(fh))
    if HAVE_SK:
        _vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        _mat = _vec.fit_transform([r["cue"] or r["text"] for r in _rows])
    return True

_PRON=[(r"\bI'm\b","you're"),(r"\bI am\b","you are"),(r"\bI was\b","you were"),(r"\bI've\b","you've"),(r"\bI'll\b","you'll"),
       (r"\bI'd\b","you'd"),(r"\bI\b","you"),(r"\bmyself\b","yourself"),(r"\bmine\b","yours"),(r"\bmy\b","your"),(r"\bme\b","you")]
def _recall(text, limit=110):
    """Turn a stored first-person message into a short second-person phrase for 'Earlier you mentioned that ...'."""
    t = re.split(r"(?<=[.!?])\s", text.strip())[0].rstrip(".!? ")
    for pat, rep in _PRON: t = re.sub(pat, rep, t, flags=re.I)
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(",;:- ")
    return t[:1].lower() + t[1:] if t[:1].isalpha() and not t.startswith("you") or t.startswith("you") else t

def _sim(text):
    if not HAVE_SK or _vec is None: return [0.0] * len(_rows)
    return cosine_similarity(_vec.transform([text]), _mat)[0]

def _pick(cands, sims, rng, key=None):
    """Highest-similarity candidate not used recently; ties broken randomly."""
    if not cands: return None
    fresh = [c for c in cands if c["text"] not in _used] or cands
    best = max(sims[_rows.index(c)] if key is None else 0 for c in fresh) if key is None else 0
    top = [c for c in fresh if key is not None or sims[_rows.index(c)] >= best - 1e-9]
    c = rng.choice(top)
    _used.append(c["text"]); del _used[:-12]
    return c

def generate(text, emotion, findings, decision, memories=None, seed=None, chooser=None):
    """Returns {"reply": str, "parts": [{kind, text, source_row}], "source": "response_corpus.csv"}.
    chooser(pools) -> {slot: row_index}: optional (Gemini) selector over the candidate rows; any slot it
    does not answer validly falls back to the local similarity pick, so the reply is always a corpus row."""
    if not load(): return None
    rng = random.Random(seed); sims = _sim(text)
    def rows(kind, **kw): return [r for r in _rows if r["kind"] == kind and all(r[k] == v for k, v in kw.items())]
    t = decision.get("type", "none"); cat = decision.get("category", "none")
    plan = [("ack", rows("ack", emotion=emotion) or rows("ack", emotion="neutral"))]          # (slot, candidates) in speaking order
    if memories and memories[0]["relevance"] >= .12: plan.append(("memory", rows("memory")))
    if t == "none" or cat == "none":
        plan.append(("none", rows("none", emotion=emotion) or rows("none", emotion="neutral")))
    else:
        pair = [r for r in rows("pair", blind_spot=cat) if sims[_rows.index(r)] >= PAIR_MIN_SIM]
        if pair: plan.append(("pair", pair))                                                    # human-written response to a near-identical statement
        elif t == "alternative_perspective": plan.append(("alt", rows("alt", blind_spot=cat)))  # already ends in a question
        else: plan += [("explain", rows("explain", blind_spot=cat)), ("question", rows("question", blind_spot=cat))]
        if emotion in HUMOR_EMOTIONS and not decision.get("softened_for_emotion") and emotion != "stressed":
            plan.append(("humor", rows("humor", blind_spot=cat)))
    plan = [(k, c) for k, c in plan if c]
    chosen, selection = {}, {"by": "local_similarity", "error": None}
    if chooser:
        pools = {}
        for k, c in plan:
            fresh = [r for r in c if r["text"] not in _used] or c
            pools[k] = [(_rows.index(r), r["text"]) for r in sorted(fresh, key=lambda r: -sims[_rows.index(r)])[:8]]
        try: res = chooser(pools)
        except Exception as e: res = {"error": str(e)}
        if isinstance(res, dict) and "error" in res and len(res) == 1: selection["error"] = res["error"]
        elif isinstance(res, dict) and res:
            chosen = {k: v for k, v in res.items() if k in pools and any(v == i for i, _ in pools[k])}
            if chosen: selection["by"] = "gemini"
    parts = []
    for k, c in plan:
        r = _rows[chosen[k]] if k in chosen else _pick(c, sims, rng, key=1) if k != "pair" else max(c, key=lambda r: sims[_rows.index(r)])
        if k in chosen: _used.append(r["text"]); del _used[:-12]
        txt = r["text"].replace("{memory}", _recall(memories[0]["text"])) if k == "memory" else r["text"]
        parts.append({"kind": k, "text": txt, "source_row": _rows.index(r) + 2, "chosen_by": "gemini" if k in chosen else "local"})
    reply = " ".join(p["text"] for p in parts)
    q = next((p["text"] for p in parts if p["kind"] in ("question", "pair", "none")), None)
    return {"reply": reply, "parts": parts, "follow_up_question": q, "source": "response_corpus.csv", "selection": selection}
