"""
prepare_dataset.py  --  Build the multi-label Blind-Spot dataset.

WHY THIS REPLACES THE OLD VERSION
---------------------------------
The old script mapped LIAR truthfulness ratings and DailyDialog keyword rules
to 4 single-label classes. That teaches a model to re-discover the keyword
rules, and "false statement" is not the same thing as "reasoning blind spot".

The new dataset targets what the voice companion actually hears: a person
talking through a DECISION. Each utterance can have 0..N blind spots at once
(multi-label):

    unsupported_claim   assertion with no evidence ("I just have a feeling")
    logical_leap        conclusion does not follow from the stated premise
    missing_context     key information was never checked / shared
    contradiction       the speaker's own statements conflict
    overgeneralization  always / never / everyone / nothing ever
    ignored_risk        dismisses risks or alternatives (false dichotomy, "what could go wrong")

Data sources (column `source`)
    synthetic      compositional generator below (templates x decision domains)
    liar_weak      real political claims from LIAR with WEAK labels (optional)

Evaluation splits (column `split`)
    train / val / test_id        same templates + same domains
    test_ood_template            template wordings never seen in training
    test_ood_domain              decision domains never seen in training
    test_liar                    weakly-labelled real text (sanity check only)

Usage
    python prepare_dataset.py                       # full build
    python prepare_dataset.py --liar_tsv data/train.tsv   # use raw LIAR file
    python prepare_dataset.py --no_liar
"""
import argparse
import json
import os
import random
import re

import pandas as pd

LABELS = [
    "unsupported_claim",
    "logical_leap",
    "missing_context",
    "contradiction",
    "overgeneralization",
    "ignored_risk",
]

# ---------------------------------------------------------------------------
# Decision domains.  Last 3 are HELD OUT of training (test_ood_domain).
# ---------------------------------------------------------------------------
DOMAINS = [
    dict(name="job", act="quit my job and freelance full time", alt="freelancing on weekends first",
         risk="having no steady income for months", fact="I landed two clients last month",
         thing="freelancing", person="my wife", grp="people who quit to freelance"),
    dict(name="car", act="buy a brand new car", alt="a certified used car",
         risk="the monthly payments", fact="the dealer offered me a nice discount",
         thing="the new car", person="my dad", grp="people who buy brand new cars"),
    dict(name="crypto", act="put all my savings into crypto", alt="a diversified index fund",
         risk="losing most of my savings", fact="the coin went up twenty percent this week",
         thing="crypto", person="my brother", grp="people who go all in on crypto"),
    dict(name="move", act="move to a new city next month", alt="visiting for a few weeks first",
         risk="being far from my family", fact="rent looks cheaper over there",
         thing="the move", person="my mom", grp="people who move to a new city"),
    dict(name="dropout", act="drop out of college", alt="taking a semester off",
         risk="not having a degree later", fact="a few of my friends are already earning money",
         thing="dropping out", person="my parents", grp="people who drop out of college"),
    dict(name="laptop", act="buy the most expensive laptop", alt="a mid-range model",
         risk="running short on money for rent", fact="the reviews say it is really fast",
         thing="the laptop", person="my roommate", grp="people who buy expensive laptops"),
    dict(name="restaurant", act="open a restaurant", alt="a small food stall first",
         risk="high rent and thin margins", fact="my friends loved my cooking at the party",
         thing="the restaurant", person="my business partner", grp="people who open restaurants"),
    dict(name="mortgage", act="take a large loan for a house", alt="renting for another year",
         risk="not being able to repay the loan", fact="the bank pre-approved me",
         thing="the house", person="my spouse", grp="people who take big home loans"),
    dict(name="major", act="switch my major to design", alt="taking one design course first",
         risk="losing a year of credits", fact="I enjoyed one design class",
         thing="design", person="my advisor", grp="people who switch majors"),
    dict(name="manager", act="confront my manager in front of everyone", alt="asking for a private meeting",
         risk="damaging my reputation at work", fact="he ignored my email once",
         thing="the confrontation", person="my coworker", grp="people who confront their managers"),
    # ---- held-out domains ----
    dict(name="app", act="launch my app with all my savings", alt="a small beta release",
         risk="spending money before I have any users", fact="my cousin said it is a nice idea",
         thing="the app", person="my cofounder", grp="people who launch apps"),
    dict(name="trip", act="book a six month trip abroad", alt="a two week trip first",
         risk="running out of money abroad", fact="flights are on sale right now",
         thing="the trip", person="my girlfriend", grp="people who travel for months"),
    dict(name="bike", act="buy a cheap second-hand motorbike", alt="taking the bus for a bit longer",
         risk="repair costs I have not counted", fact="the seller said it runs perfectly",
         thing="the bike", person="my neighbor", grp="people who buy used motorbikes"),
]
N_HELD_DOMAINS = 3

# ---------------------------------------------------------------------------
# Templates per label.  Last 2 of each list are HELD OUT of training
# (test_ood_template).  Slots: act alt risk fact thing person grp
# plus capitalised variants Fact Risk Alt Person Grp Thing.
# ---------------------------------------------------------------------------
TEMPLATES = {
    "unsupported_claim": [
        "I'm pretty sure {thing} will work out, I just have a feeling about it.",
        "People say {thing} is basically a guaranteed win.",
        "Trust me, I'm certain I should {act}, I don't need any numbers for that.",
        "It's obvious that {thing} is going to be great.",
        "I heard from someone that {thing} is totally safe.",
        "Honestly {thing} is just better, no question about it.",
        "I know it'll be fine, I can feel it.",
        "{Thing} is going to pay off, that's just how it is.",
        # held out
        "There's no need to check anything, {thing} is simply the right choice.",
        "I've decided {thing} is a sure thing and that's all there is to it.",
    ],
    "logical_leap": [
        "{Fact}, so it's obviously time to {act}.",
        "My friend did something similar and it worked out for him, so it will definitely work for me.",
        "{Fact}, which means I should {act}.",
        "I had one good day with {thing}, so I'm clearly ready to {act}.",
        "Since {person} liked the idea, that proves I should {act}.",
        "It went well once, so it's going to go well every time.",
        "I'm bored right now, so {act} must be what I'm meant to do.",
        "{Fact}, so that tells me {thing} is guaranteed to work.",
        # held out
        "A stranger online said it worked for them, therefore I can't lose.",
        "{Fact}, and that alone proves {act} is the right call.",
    ],
    "missing_context": [
        "I want to {act}, but I haven't checked what it would actually cost.",
        "I haven't talked to {person} about it yet, but I'm going to {act}.",
        "I don't know the details of the terms, I'll just figure it out as I go.",
        "I'm planning to {act} soon, no idea what the timeline looks like.",
        "I haven't looked at the numbers at all, I just want to {act}.",
        "I didn't read the fine print, but {thing} sounds good.",
        "No clue how long {thing} takes, but I'm planning to {act}.",
        "{Person} doesn't know yet, and I haven't thought about how this affects them.",
        # held out
        "I'm missing a lot of information about {thing}, but I want to {act} anyway.",
        "I haven't asked anyone who has been through {thing}, I'm just going with it.",
    ],
    "contradiction": [
        "I need to cut my spending this year, but I'm going to {act} anyway.",
        "I said I wanted stability, yet I'm about to {act}.",
        "I'm in no hurry, but I need to {act} by Friday.",
        "I trust {person}, but I don't believe anything they say about {thing}.",
        "I can't afford any risk, so I'm going to {act} with everything I have.",
        "I'm totally calm about {thing}, I just can't sleep because of it.",
        "I told {person} I would never {act}, and now I'm planning to do it.",
        "I want to be fully independent, but I won't decide anything without {person}'s approval.",
        # held out
        "I want to take it slow, but I'm doing it tomorrow.",
        "I don't care what anyone thinks about {thing}, I just need {person} to approve.",
    ],
    "overgeneralization": [
        "{Grp} always end up regretting it.",
        "{Grp} never succeed.",
        "All {grp} are the same, you can't trust any of them.",
        "Nothing ever works out for me.",
        "Every time I try something new it goes wrong.",
        "Banks always cheat people, they're all the same.",
        "{Person} never listens to me, not once, about anything.",
        "Everyone I know thinks {thing} is a mistake.",
        # held out
        "Nobody ever gets a fair deal, it's always rigged.",
        "{Grp} never learn.",
    ],
    "ignored_risk": [
        "I'll just {act}, what could go wrong?",
        "I don't need a backup plan, I'm going to {act}.",
        "{Alt} is a waste of time, I'm doing it the big way right now.",
        "I'm not worried about {risk}, I'm going to {act}.",
        "Why consider anything else? I'm just going to {act}.",
        "{Risk} won't matter, I'm doing this no matter what.",
        "It's either {act} or doing nothing at all, those are my only two choices.",
        "I won't think about {risk}, it'll sort itself out.",
        # held out
        "There's no point looking at {alt}, my mind is made up.",
        "Plan B is for people who doubt themselves, so I'm going to {act}.",
    ],
}

# Label-free (all zeros) sentences.  Many contain cue words ("always", "my friend did",
# "so", "but") on purpose -> HARD NEGATIVES that stop the model keying on single words.
NONE_TEMPLATES = [
    "I always double-check the numbers before I decide anything.",
    "My friend did something similar and it worked, but that's only one case, so I'm not assuming it'll work for me.",
    "I'm thinking about whether to {act}. {Fact}, but I know {risk} would be a real concern, so I'm going to compare it with {alt} first.",
    "Before I {act}, I want to check the numbers and talk to {person}.",
    "I could {act}, or I could go with {alt}. I'll write out pros and cons and decide this weekend.",
    "{Fact}. That's encouraging, but it's a small sample, so I'm going to keep testing.",
    "Can you help me think through whether to {act}?",
    "I'm not sure yet. I'll look at {alt} and see how {risk} would affect me.",
    # held out
    "I've talked with {person}, read some reviews, and compared options, and {act} looks reasonable given that {fact}.",
    "I never decide on impulse, so I'm going to sleep on {thing} and ask {person} what they think.",
]

OPENERS = [
    "Hi, so I've got a decision to make.",
    "Okay so, quick question.",
    "Um, so I've been thinking about {thing}.",
    "So I'm calling because I need to talk something through.",
    "Hey, got a minute?",
]
FILLERS = ["um,", "uh,", "like,", "you know,", "I mean,"]
N_HELD_TPL = 2


def _fmt(tpl, dom):
    d = dict(dom)
    for k in ("fact", "risk", "alt", "person", "grp", "thing"):
        d[k.capitalize()] = dom[k][0].upper() + dom[k][1:]
    return tpl.format(**d)


def _pick_template(rng, pool, held_ok, force_held):
    n = len(pool)
    held_idx = list(range(n - N_HELD_TPL, n))
    seen_idx = list(range(0, n - N_HELD_TPL))
    if force_held:
        i = rng.choice(held_idx)
    elif held_ok:
        i = rng.randrange(n)
    else:
        i = rng.choice(seen_idx)
    return i


def make_sample(rng, dom, mode):
    """mode: 'seen' (train/val/test_id/test_ood_domain) or 'ood_template'."""
    k = rng.choices([0, 1, 2, 3], [0.20, 0.40, 0.28, 0.12])[0]
    labs = rng.sample(LABELS, k)
    held_ok = mode == "ood_template"
    n_seg = max(k, 1) if k else rng.choice([1, 2])
    force_idx = rng.randrange(n_seg) if held_ok else -1  # which segment must be held-out

    segs, tpl_ids = [], []
    if k == 0:
        for s in range(n_seg):
            i = _pick_template(rng, NONE_TEMPLATES, held_ok, s == force_idx)
            segs.append(_fmt(NONE_TEMPLATES[i], dom))
            tpl_ids.append(f"none:{i}")
    else:
        for s, lab in enumerate(labs):
            i = _pick_template(rng, TEMPLATES[lab], held_ok, s == force_idx)
            segs.append(_fmt(TEMPLATES[lab][i], dom))
            tpl_ids.append(f"{lab}:{i}")
    rng.shuffle(segs)

    # voice-style decoration
    if rng.random() < 0.5:
        segs.insert(0, _fmt(rng.choice(OPENERS), dom))
    if rng.random() < 0.3 and segs:
        j = rng.randrange(len(segs))
        segs[j] = rng.choice(FILLERS) + " " + segs[j][0].lower() + segs[j][1:]
    text = " ".join(segs)
    if rng.random() < 0.25:  # ASR-like transcript: lowercase, no punctuation
        text = re.sub(r"[.,?!]", "", text).lower()
    vec = [1 if l in labs else 0 for l in LABELS]
    return text, vec, ";".join(tpl_ids)


def build_synthetic(rng, n_id, n_ood_t, n_ood_d):
    seen_doms = DOMAINS[:-N_HELD_DOMAINS]
    held_doms = DOMAINS[-N_HELD_DOMAINS:]
    rows, seen_texts = [], set()

    def add(mode, doms, split, n):
        tries = 0
        c = 0
        while c < n and tries < n * 30:
            tries += 1
            dom = rng.choice(doms)
            text, vec, tpl = make_sample(rng, dom, mode)
            if text in seen_texts:
                continue
            seen_texts.add(text)
            rows.append([text, *vec, "synthetic", split, dom["name"], tpl])
            c += 1

    add("seen", seen_doms, "id_pool", n_id)
    add("ood_template", seen_doms, "test_ood_template", n_ood_t)
    add("seen", held_doms, "test_ood_domain", n_ood_d)
    cols = ["text", *LABELS, "source", "split", "domain", "templates"]
    df = pd.DataFrame(rows, columns=cols)
    # split the in-distribution pool 70/15/15
    idx = df.index[df.split == "id_pool"].tolist()
    rng.shuffle(idx)
    a, b = int(0.7 * len(idx)), int(0.85 * len(idx))
    df.loc[idx[:a], "split"] = "train"
    df.loc[idx[a:b], "split"] = "val"
    df.loc[idx[b:], "split"] = "test_id"
    return df


# ---------------------------------------------------------------------------
# Weakly-labelled real text (LIAR).  LABELS ARE NOISY: they are derived from the
# truthfulness rating + cue words, NOT annotated by humans.  Used only to add
# real-world phrasing; reported separately and never mixed into the headline numbers.
# ---------------------------------------------------------------------------
OG_CUES = re.compile(r"\b(all|every|everyone|everybody|never|always|nobody|no one|none|nothing)\b", re.I)


def load_liar(tsv_path, legacy_csv):
    """Return DataFrame[text, rating]. Prefers raw LIAR TSV; falls back to the old
    blind_spot_dataset.csv (LIAR rows are the ones that are not DailyDialog lists)."""
    if tsv_path and os.path.exists(tsv_path):
        df = pd.read_csv(tsv_path, sep="\t", header=None)
        return pd.DataFrame({"text": df[2].astype(str), "rating": df[1].astype(str)})
    if legacy_csv and os.path.exists(legacy_csv):
        old = pd.read_csv(legacy_csv)
        t = old["text"].astype(str)
        is_dialog = t.str.startswith(("['", '["'))
        old = old[~is_dialog].copy()
        # invert the old mapping; NaN was 'barely-true' (it was missing from the old dict)
        inv = {"unsupported claim": "false", "contradiction": "pants-fire",
               "missing context": "half-true", "other": "true"}
        old["rating"] = old["blind_spot"].map(inv).fillna("barely-true")
        return pd.DataFrame({"text": old["text"].astype(str), "rating": old["rating"]})
    return None


def weak_liar_labels(text, rating):
    v = {l: 0 for l in LABELS}
    if rating in ("false", "pants-fire", "barely-true"):
        v["unsupported_claim"] = 1
    if rating == "half-true":
        v["missing_context"] = 1
    if OG_CUES.search(text):
        v["overgeneralization"] = 1
    return [v[l] for l in LABELS]


def build_liar(rng_seed, tsv_path, legacy_csv, n):
    liar = load_liar(tsv_path, legacy_csv)
    if liar is None:
        print("LIAR source not found -> skipping liar_weak")
        return None
    liar = liar.dropna().drop_duplicates("text")
    liar = liar[liar.text.str.len().between(20, 400)]
    liar = liar.sample(n=min(n, len(liar)), random_state=rng_seed).reset_index(drop=True)
    vecs = [weak_liar_labels(t, r) for t, r in zip(liar.text, liar.rating)]
    df = pd.DataFrame(vecs, columns=LABELS)
    df.insert(0, "text", liar.text.values)
    df["source"] = "liar_weak"
    r = random.Random(rng_seed).random
    df["split"] = ["train" if x < 0.7 else "val" if x < 0.85 else "test_liar" for x in [r() for _ in range(len(df))]]
    df["domain"] = "politics"
    df["templates"] = liar.rating.values
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/blind_spot_multilabel.csv")
    ap.add_argument("--n_id", type=int, default=7000)
    ap.add_argument("--n_ood_template", type=int, default=700)
    ap.add_argument("--n_ood_domain", type=int, default=700)
    ap.add_argument("--liar_tsv", default="data/train.tsv")
    ap.add_argument("--legacy_csv", default="data/blind_spot_dataset.csv")
    ap.add_argument("--n_liar", type=int, default=3000)
    ap.add_argument("--no_liar", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    parts = [build_synthetic(rng, args.n_id, args.n_ood_template, args.n_ood_domain)]
    if not args.no_liar:
        liar = build_liar(args.seed, args.liar_tsv, args.legacy_csv, args.n_liar)
        if liar is not None:
            parts.append(liar)
    df = pd.concat(parts, ignore_index=True)
    df["n_labels"] = df[LABELS].sum(axis=1)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False)
    df.head(60).to_csv(args.out.replace(".csv", "_small.csv"), index=False)

    stats = {
        "labels": LABELS,
        "rows": len(df),
        "by_split": df.split.value_counts().to_dict(),
        "by_source": df.source.value_counts().to_dict(),
        "label_positive_counts": {s: df[df.split == s][LABELS].sum().to_dict() for s in df.split.unique()},
        "labels_per_sample_synthetic": df[df.source == "synthetic"].n_labels.value_counts().sort_index().to_dict(),
    }
    with open(args.out.replace(".csv", "_stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=int)
    print(json.dumps(stats, indent=2, default=int))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
