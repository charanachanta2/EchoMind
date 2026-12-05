#!/usr/bin/env python3
"""Download FREE public datasets (stdlib only, no 'datasets' package) and convert them for this project.

  1. GoEmotions (Google Research, CC BY 4.0, ~54k Reddit comments, human labelled, 27 emotions)
        -> data/emotion_public.csv  (mapped to stressed/sad/frustrated/happy/neutral, class-balanced)
        -> data/emotion_public_test.csv (official test split, held out from training for honest evaluation)
  2. (optional, --with-fallacy) Logical Fallacy dataset (Jin et al. 2022)
        -> data/blindspot_public.csv (fallacy types mapped onto our blind-spot labels, short sentences only)
Then retrains the models:  python scripts/download_public_datasets.py [--no-train]
"""
import csv, random, re, sys, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"; rng = random.Random(11)
GE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
LF = "https://raw.githubusercontent.com/causalNLP/logical-fallacy/main/data/"
def get(url): return urllib.request.urlopen(url, timeout=90).read().decode("utf-8")

# ---------- GoEmotions ----------
names = get(GE + "emotions.txt").split()
M = {"nervousness":"stressed","fear":"stressed","embarrassment":"stressed","confusion":"stressed",
     "sadness":"sad","grief":"sad","disappointment":"sad","remorse":"sad",
     "anger":"frustrated","annoyance":"frustrated","disapproval":"frustrated","disgust":"frustrated",
     "joy":"happy","excitement":"happy","gratitude":"happy","pride":"happy","amusement":"happy","love":"happy","optimism":"happy","relief":"happy","admiration":"happy",
     "neutral":"neutral"}
def ge_rows(split):
    out = []
    for line in get(GE + split + ".tsv").splitlines():
        p = line.split("\t")
        if len(p) < 2: continue
        labs = {M[names[int(i)]] for i in p[1].split(",") if names[int(i)] in M}
        t = p[0].strip()
        if len(labs) == 1 and 3 <= len(t.split()) <= 40: out.append((t, labs.pop()))
    return out
def balance(rows, cap):
    by = {}
    for t, l in rows: by.setdefault(l, []).append((t, l))
    res = []
    for l, rs in by.items(): rng.shuffle(rs); res += rs[:cap]
    rng.shuffle(res); return res
tr = balance(ge_rows("train") + ge_rows("dev"), 1500); te = balance(ge_rows("test"), 300)
for fn, rs in (("emotion_public.csv", tr), ("emotion_public_test.csv", te)):
    with open(DATA / fn, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text", "label"]); w.writerows(rs)
print("GoEmotions: train", len(tr), "test", len(te))

# ---------- Logical fallacies -> blind-spot labels (OPTIONAL: --with-fallacy) ----------
# Measured on the team's human-written rows this LOWERS accuracy (news-article text != first-person speech), so it is off by default.
if "--with-fallacy" in sys.argv:
    FM = {"faulty generalization":"overgeneralization","false dilemma":"all_or_nothing","appeal to emotion":"emotional_reasoning",
          "false causality":"logical_leap","ad populum":"unsupported_claim","fallacy of credibility":"unsupported_claim"}
    LABELS = ["logical_leap","unsupported_claim","missing_context","contradiction","overgeneralization","ignored_risk","emotional_reasoning","all_or_nothing"]
    rows = []
    for split in ("edu_train", "edu_dev"):
        for r in csv.DictReader(get(LF + split + ".csv").splitlines()):
            lab = FM.get(r.get("updated_label", "")); t = re.sub(r"\s+", " ", r.get("source_article", "")).strip()
            if lab and 6 <= len(t.split()) <= 35: rows.append((t, lab))
    by = {}
    for t, l in rows: by.setdefault(l, []).append(t)
    with open(DATA / "blindspot_public.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["text"] + LABELS + ["source", "domain"]); n = 0
        for l, ts in by.items():
            for t in ts[:120]:
                w.writerow([t] + [int(l == x) for x in LABELS] + ["public_logical_fallacy", "article"]); n += 1
    print("Logical fallacy rows:", n, {l: min(len(t), 120) for l, t in by.items()})
if "--no-train" not in sys.argv:
    from vc import ml; import json; print(json.dumps(ml.train(), indent=2))
