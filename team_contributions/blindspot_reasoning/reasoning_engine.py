"""
reasoning_engine.py -- Blind-Spot & Reasoning Engine (Member 3 deliverable)

Pipeline for one utterance coming from the speech-to-text layer:

    transcript text
        -> multi-label blind-spot classifier   (DeBERTa/RoBERTa, or TF-IDF baseline fallback)
        -> logical-leap detector               (premise -> conclusion rule layer, fused with the classifier)
        -> evidence highlighter                (which sentence triggered each label)
        -> explanation + supportive follow-up  (short, TTS-friendly)
        -> JSON for the voice / dialogue layer

Usage
    python reasoning_engine.py --demo                              # baseline model, writes results/demo_outputs.*
    python reasoning_engine.py --text "..." --baseline models/baseline.joblib
    python reasoning_engine.py --text "..." --model_dir models/deberta_cls
    python reasoning_engine.py --interactive

From code
    engine = BlindSpotEngine(baseline="models/baseline.joblib")      # or model_dir="models/deberta_cls"
    out = engine.analyze("My friend did it and it worked, so it will definitely work for me.")
    out["companion_reply"]
"""
import argparse
import json
import os
import re

import numpy as np

LABELS = ["unsupported_claim", "logical_leap", "missing_context",
          "contradiction", "overgeneralization", "ignored_risk"]


# ----------------------------------------------------------------------------
# Predictors (same interface: predict_proba(list[str]) -> [N, 6] array)
# ----------------------------------------------------------------------------
class BaselinePredictor:
    def __init__(self, path):
        import joblib
        blob = joblib.load(path)
        self.model, self.labels, self.thresholds = blob["model"], blob["labels"], blob["thresholds"]
        self.name = "tfidf-logreg-baseline"

    def predict_proba(self, texts):
        return self.model.predict_proba(list(texts))


class TransformerPredictor:
    def __init__(self, model_dir, device=None, batch=32):
        import torch
        from transformers import AutoTokenizer
        from train_model import BlindSpotModel
        cfg = json.load(open(os.path.join(model_dir, "config.json")))
        self.labels, self.thresholds, self.max_len = cfg["labels"], cfg["thresholds"], cfg["max_len"]
        self.name = f"{cfg['model_name']}+{cfg['head']}"
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = BlindSpotModel(cfg["model_name"], len(self.labels), cfg["head"])
        self.model.load_state_dict(torch.load(os.path.join(model_dir, "model.pt"), map_location="cpu"))
        self.model.to(self.device).eval()
        self.batch = batch

    def predict_proba(self, texts):
        torch, out = self.torch, []
        texts = list(texts)
        with torch.no_grad():
            for i in range(0, len(texts), self.batch):
                enc = self.tok(texts[i:i + self.batch], truncation=True, padding=True,
                               max_length=self.max_len, return_tensors="pt").to(self.device)
                logits = self.model(enc["input_ids"], enc["attention_mask"])
                out.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(out)


# ----------------------------------------------------------------------------
# Logical-leap detector (rule layer)
# ----------------------------------------------------------------------------
CONNECTOR = re.compile(r"\b(so|therefore|thus|hence|which means|that means|that proves|this proves|"
                       r"that tells me|and that alone proves)\b", re.I)
WEAK_PREMISE = re.compile(r"\b(once|one time|one good|one day|a friend|my friend|a stranger|someone said|"
                          r"this week|today|right now|a few|liked the idea|bored|online said|cousin said)\b", re.I)
CERTAINTY = re.compile(r"\b(definitely|obviously|clearly|for sure|guaranteed|must|can't lose|"
                       r"every time|proves?)\b", re.I)
HEDGE = re.compile(r"\b(not assuming|only one|one case|small sample|might|maybe|could|not sure|"
                   r"don't know|keep testing|compare)\b", re.I)


def detect_logical_leap(text):
    """Find 'premise -> conclusion' and score how big the jump looks.

    score = 0.4 (explicit inference connector)
          + 0.3 (premise is thin: one case, anecdote, today, someone said ...)
          + 0.3 (conclusion is stated with certainty: definitely / proves / guaranteed ...)
          - 0.4 (speaker hedges: 'only one case', 'might', 'compare' ...)
    Returns dict or None.
    """
    m = CONNECTOR.search(text)
    if not m:
        return None
    premise, conclusion = text[:m.start()].strip(" ,;.-"), text[m.end():].strip(" ,;.-")
    if len(premise.split()) < 3 or len(conclusion.split()) < 2:
        return None
    score = 0.4
    if WEAK_PREMISE.search(premise):
        score += 0.3
    if CERTAINTY.search(m.group(0) + " " + conclusion):
        score += 0.3
    if HEDGE.search(text):
        score -= 0.4
    return {"premise": premise, "conclusion": conclusion, "connector": m.group(0).lower(),
            "rule_score": round(max(score, 0.0), 2)}


# ----------------------------------------------------------------------------
# Evidence highlighter: sentence that most plausibly triggered a label (heuristic)
# ----------------------------------------------------------------------------
CUES = {
    "unsupported_claim": r"sure|obvious|trust me|i heard|people say|guaranteed|feeling|can feel|no question|sure thing|no need to check",
    "logical_leap": r"\bso\b|therefore|which means|proves|tells me",
    "missing_context": r"haven't|didn't|no idea|no clue|don't know|missing|doesn't know",
    "contradiction": r"\bbut\b|\byet\b|anyway|never .* now|no hurry",
    "overgeneralization": r"always|never|\ball\b|every|nobody|everyone|nothing ever",
    "ignored_risk": r"what could go wrong|backup|waste of time|not worried|no other|either|no point|won't matter|won't think|plan b",
}


def split_sentences(text):
    parts = re.split(r"(?<=[.?!])\s+", text.strip())
    return [p for p in parts if p]


def best_sentence(text, label):
    sents = split_sentences(text)
    if not sents:
        return text
    scores = [len(re.findall(CUES.get(label, r"(?!x)x"), s, re.I)) for s in sents]
    return sents[int(np.argmax(scores))] if max(scores) > 0 else sents[0]


# ----------------------------------------------------------------------------
# Explanations (supportive, non-judgemental, short enough for text-to-speech)
# ----------------------------------------------------------------------------
EXPLAIN = {
    "unsupported_claim": (
        "Unsupported claim",
        "You sound confident here, but I did not hear what that confidence rests on.",
        "What is one fact or example that makes you feel this way?"),
    "logical_leap": (
        "Logical leap",
        "The conclusion goes a bit further than the reason you gave for it.",
        "What else would need to be true for that conclusion to hold?"),
    "missing_context": (
        "Missing context",
        "There is some information that would change this decision and it has not come up yet.",
        "What do you still need to find out, and who could help you check it?"),
    "contradiction": (
        "Contradiction",
        "Two things you said pull in opposite directions.",
        "Which of the two matters more to you right now?"),
    "overgeneralization": (
        "Overgeneralization",
        "Words like always, never or everyone turn a few experiences into a rule.",
        "Can you think of one time it went differently?"),
    "ignored_risk": (
        "Ignored risk or alternatives",
        "The downside and the other options have not been weighed yet.",
        "If this did not work out, what would you do next?"),
}
EXPLAIN.update({
    "emotional_reasoning": (
        "Emotional reasoning",
        "It sounds like a strong feeling is being treated as proof that something is true.",
        "Apart from how it feels, what facts point the same way?"),
    "all_or_nothing": (
        "All-or-nothing thinking",
        "It sounds like only two extreme outcomes are on the table.",
        "What would a middle option look like?"),
    "mental_filter": (
        "Mental filter",
        "The negative details are standing out and the rest may be getting skipped.",
        "What has gone well that we have not talked about yet?"),
    "other_distortion": (
        "Rigid or harsh thinking",
        "This sounds like a strict rule, a harsh label, taking all the blame, or making things bigger than they may be.",
        "How would you describe this to a friend in the same situation?"),
})
CUES.update({
    "emotional_reasoning": r"i feel|feels like|i just feel|feel like",
    "all_or_nothing": r"always|never|completely|totally|either|all or nothing|perfect|failure|nothing",
    "mental_filter": r"only|nothing good|can't see|ruined|all i can think",
    "other_distortion": r"should|must|have to|my fault|terrible|worst|disaster",
})
PRIORITY = ["logical_leap", "contradiction", "missing_context", "ignored_risk",
            "unsupported_claim", "overgeneralization", "all_or_nothing", "emotional_reasoning",
            "mental_filter", "other_distortion"]
GENERIC = ("Possible blind spot", "Something in this may be worth a second look.",
           "What would help you feel more certain about this?")


class BlindSpotEngine:
    def __init__(self, model_dir=None, baseline=None, leap_rule_threshold=0.7):
        if model_dir:
            self.predictor = TransformerPredictor(model_dir)
        elif baseline:
            self.predictor = BaselinePredictor(baseline)
        else:
            raise ValueError("give model_dir or baseline")
        self.labels = self.predictor.labels
        self.thresholds = np.asarray(self.predictor.thresholds)
        self.leap_rule_threshold = leap_rule_threshold

    # -- single utterance ---------------------------------------------------
    def _from_probs(self, text, probs):
        leap = detect_logical_leap(text)
        li = self.labels.index("logical_leap")
        flagged = {l: bool(probs[i] >= self.thresholds[i]) for i, l in enumerate(self.labels)}
        leap_source = "model" if flagged["logical_leap"] else None
        if leap and leap["rule_score"] >= self.leap_rule_threshold:
            if not flagged["logical_leap"]:
                leap_source = "rule"
            flagged["logical_leap"] = True
            probs = probs.copy()
            probs[li] = max(probs[li], leap["rule_score"])
        elif leap and leap["rule_score"] <= 0.3 and probs[li] < 0.6:
            flagged["logical_leap"] = False          # hedged inference: rule vetoes a weak model signal
            leap_source = None

        findings = []
        for i, l in enumerate(self.labels):
            if flagged[l]:
                title, why, question = EXPLAIN.get(l, GENERIC)
                f = {"label": l, "title": title, "confidence": round(float(probs[i]), 3),
                     "evidence": best_sentence(text, l), "explanation": why, "question": question}
                if l == "logical_leap":
                    f["source"] = leap_source
                    if leap:
                        f["premise"], f["conclusion"] = leap["premise"], leap["conclusion"]
                findings.append(f)
        findings.sort(key=lambda f: PRIORITY.index(f["label"]) if f["label"] in PRIORITY else 99)
        return {
            "text": text,
            "blind_spots": [f["label"] for f in findings],
            "scores": {l: round(float(probs[i]), 3) for i, l in enumerate(self.labels)},
            "findings": findings,
            "companion_reply": self.compose_reply(findings),
        }

    def analyze(self, text):
        return self._from_probs(text, self.predictor.predict_proba([text])[0])

    # -- conversation (context-aware) -----------------------------------------
    def analyze_conversation(self, turns, window=3):
        """turns: [{'speaker': 'user'|'companion', 'text': str}, ...].
        Each user turn is scored alone AND together with the previous (window-1) user turns;
        the element-wise max is used, so a contradiction or gap that spans turns is still caught."""
        user = [t["text"] for t in turns if t["speaker"] == "user"]
        results, counts = [], {l: 0 for l in self.labels}
        for i, t in enumerate(user):
            ctx = " ".join(user[max(0, i - window + 1): i + 1])
            p = self.predictor.predict_proba([t, ctx])
            r = self._from_probs(t, np.maximum(p[0], p[1]))
            r["turn"] = i
            results.append(r)
            for l in r["blind_spots"]:
                counts[l] += 1
        recurring = [l for l, c in counts.items() if c >= 2]
        summary = ("Recurring pattern across the call: " +
                   ", ".join(EXPLAIN.get(l, GENERIC)[0].lower() for l in recurring)) if recurring else \
            "No blind spot repeated across turns."
        return {"turns": results, "label_counts": counts, "recurring": recurring, "summary": summary}

    # -- response composer -----------------------------------------------------
    @staticmethod
    def compose_reply(findings, max_items=2):
        if not findings:
            return "That sounds well thought through. Is there anything you are still unsure about?"
        top = findings[:max_items]
        parts = ["I may be missing something, but " +
                 ("there is one thing" if len(top) == 1 else "there are a couple of things") + " I want to check with you."]
        for f in top:
            parts.append(f"{f['explanation']} {f['question']}")
        if len(findings) > max_items:
            parts.append("We can come back to the rest afterwards.")
        return " ".join(parts)


# ----------------------------------------------------------------------------
DEMO = [
    "My friend did it and it worked out for him, so it will definitely work for me.",
    "I landed two clients last month, so it's obviously time to quit my job and freelance full time.",
    "I want to take out a big loan for a house but I haven't checked what the monthly payments would be.",
    "I need to cut my spending this year, but I'm going to buy the most expensive laptop anyway.",
    "Nothing ever works out for me and everyone I know thinks it's a mistake.",
    "I'll just put all my savings into crypto, what could go wrong? I don't need a backup plan.",
    "Before I switch my major, I want to take one design course and talk to my advisor.",
    "My friend did something similar and it worked, but that's only one case, so I'm not assuming it'll work for me.",
]
DEMO_CALL = [
    {"speaker": "user", "text": "Hi, I'm thinking about quitting my job to freelance."},
    {"speaker": "companion", "text": "Tell me more about what's behind that."},
    {"speaker": "user", "text": "Freelancers always make way more money, I'm sure of it."},
    {"speaker": "user", "text": "I don't need a backup plan, I'm just going to quit on Friday."},
    {"speaker": "user", "text": "I haven't talked to my wife about it yet, but I'm sure it'll be fine."},
]


def run_demo(engine, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    singles = [engine.analyze(t) for t in DEMO]
    convo = engine.analyze_conversation(DEMO_CALL)
    with open(os.path.join(out_dir, "demo_outputs.json"), "w") as f:
        json.dump({"model": engine.predictor.name, "single_utterances": singles, "conversation": convo}, f, indent=2)
    lines = [f"# Demo outputs ({engine.predictor.name})", ""]
    for r in singles:
        lines += [f"**User:** {r['text']}", f"- blind spots: {', '.join(r['blind_spots']) or 'none'}",
                  f"- companion: {r['companion_reply']}", ""]
    lines += ["## Conversation-level analysis", f"- {convo['summary']}", f"- label counts: {convo['label_counts']}"]
    with open(os.path.join(out_dir, "demo_outputs.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="models/baseline.joblib")
    ap.add_argument("--model_dir", default=None)
    ap.add_argument("--text", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    engine = BlindSpotEngine(model_dir=args.model_dir, baseline=None if args.model_dir else args.baseline)
    if args.demo:
        run_demo(engine, args.out_dir)
    elif args.text:
        print(json.dumps(engine.analyze(args.text), indent=2))
    elif args.interactive:
        print("Type what the caller says (empty line to quit).")
        while True:
            t = input("> ").strip()
            if not t:
                break
            print(engine.analyze(t)["companion_reply"])
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
