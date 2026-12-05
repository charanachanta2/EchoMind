#!/usr/bin/env python3
"""Build the training datasets in ./data.

 data/blindspot_train.csv  multi-label, 8 labels  (team seed sets + clearly-marked synthetic augmentation)
 data/emotion_train.csv    5 classes: stressed/sad/frustrated/happy/neutral

Sources merged:
  * team_contributions/charan/reasoning_blindspot_dataset.csv   (hand written, single-label)
  * team_contributions/blindspot_reasoning/data/blind_spot_multilabel_small.csv
  * template-generated augmentation (source=synthetic_aug) so rare labels have enough rows
Optional public data: run scripts/download_public_datasets.py (needs internet) to add
GoEmotions -> data/emotion_public.csv, picked up automatically by vc/ml.py.
"""
import csv, random, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TC = ROOT / "team_contributions"
OUT = ROOT / "data"; OUT.mkdir(exist_ok=True)
LABELS = ["logical_leap","unsupported_claim","missing_context","contradiction","overgeneralization","ignored_risk","emotional_reasoning","all_or_nothing"]
rng = random.Random(7)

# ---------------- blind spots ----------------
SUBJ = ["the new job","this course","my startup idea","the apartment","the trip","my diet plan","the exam","the group project","my presentation","the investment","moving cities","the interview","my thesis","the new phone","joining the gym"]
PEOPLE = ["my friend","my manager","my sister","my roommate","my professor","my teammate","my mentor"]
T = {
"logical_leap": ["{p} didn't reply to my message, so {p2} must be angry with me.","I failed one quiz, which means I'm going to fail {s}.","{p} looked away while I spoke, therefore {p2} doesn't respect my ideas.","It rained on the day I started {s}, so it was clearly a bad idea.","I got one bad review on {s}, that proves I'm not good at this.","They were quiet in the meeting, that means they hated {s}.","My friend tried {s} once and it worked, so it will definitely work for me."],
"unsupported_claim": ["I'm sure {s} will work out, I just know it.","Everyone knows {s} is a waste of time.","Trust me, {s} is guaranteed to succeed.","Obviously {p} is wrong about {s}, no doubt about it.","{s} is definitely the best option, I don't need to look at anything else.","I have a feeling {s} will be perfect, no need to check the details.","It's a fact that {s} never fails, for sure."],
"missing_context": ["I haven't checked the cost of {s} but I'm going to commit anyway.","I don't know what {p} actually wants, but I'll decide about {s} today.","I never asked anyone about {s}, I'll just go ahead.","Without knowing the deadline for {s} I'm going to pick one option now.","I have no idea how long {s} takes but I'll sign up.","I didn't read the details about {s}, it should be fine.","I haven't talked to {p} about {s} yet and I'm making the call."],
"contradiction": ["I need to save money, but I'm buying the expensive option for {s} anyway.","I want to sleep early, however I'll keep working on {s} till 3 am.","I say I trust {p}, but I check everything {p2} does on {s}.","I want a calm life but I keep taking on {s} and more projects.","Even though I said I'm exhausted, I'm signing up for {s} too.","I want to be healthy, but I'm skipping meals again because of {s}.","I'm not worried about {s} but I can't stop thinking about it all night."],
"overgeneralization": ["I always mess up {s}.","Nobody ever listens to me when I talk about {s}.","Everyone at work is against me on {s}.","It never works out when I try {s}.","Nothing ever goes right with {s}, every time it's the same.","No one in my class cares about {s}.","I never get anything right on {s}."],
"ignored_risk": ["I'm putting all my savings into {s}, there's no plan B and I'm not worried about the risk.","I won't bother with a backup for {s}, what could go wrong?","I'm quitting my job for {s} with nothing else lined up, it won't matter.","I don't need insurance for {s}, no way that fails.","I'll skip testing {s}, it'll be fine and I have no fallback.","All my money is going into {s} and I haven't thought about what happens if it fails."],
"emotional_reasoning": ["I feel like {s} is going to fail, so it must be true.","It feels like {p} dislikes me, because I feel it in my gut.","I feel that I'm a burden to everyone, so I probably am.","Because I feel so anxious about {s}, it has to be dangerous.","It feels as if {s} is hopeless, which is why I'm giving up.","I feel like I'm stupid, so that's what I am."],
"all_or_nothing": ["If I don't ace {s} it's a complete failure.","It's all or nothing with {s}, either perfect or I quit.","I made one mistake on {s}, I ruined everything.","Nothing matters now that {s} went badly.","If {s} isn't flawless then it's a total failure.","Either {s} works completely or my whole year is wasted."],
"none": ["I'm thinking about {s}, so I'll compare a few options and talk to {p} first.","I'm not sure about {s}, so I'm going to gather more information before deciding.","{s} went okay today, and I want to see what I can improve next time.","I have some savings set aside, and I'm trying {s} with a small budget and a backup plan.","I was nervous about {s}, but I prepared and asked {p} for feedback.","Maybe {s} will work, maybe not, so I'll test it on a small scale first.","I'm excited about {s}, and I've checked the costs and the risks."],
}
def fill(t):
    s=t.format(s=rng.choice(SUBJ), p=rng.choice(PEOPLE), p2=rng.choice(["they","she","he"]))
    return s[0].upper()+s[1:]
PREF = ["", "", "", "Honestly, ", "Okay so ", "I keep thinking: ", "Well, "]
rows = []
def add(text, labels, source, domain="general"):
    rows.append({"text": text, **{l: int(l in labels) for l in LABELS}, "source": source, "domain": domain})

# team seed 1 (single label, remapped)
MAP1 = {"unsupported_assumption":"unsupported_claim","one_sided_reasoning":"missing_context","none":None}
f = TC/"charan/reasoning_blindspot_dataset.csv"
for r in csv.DictReader(open(f, encoding="utf-8")):
    c = r["blind_spot_category"]; lab = MAP1.get(c, c)
    add(r["statement"], [lab] if lab else [], "team_charan_seed", "context:"+r["context"][:30])
# team seed 2 (multi-label, drop its duplicated-text synthetic oddities by de-duping later)
f = TC/"blindspot_reasoning/data/blind_spot_multilabel_small.csv"
for r in csv.DictReader(open(f, encoding="utf-8")):
    txt = r["text"]; half = len(txt)//2
    if txt[:half].strip() == txt[half:].strip(): txt = txt[:half].strip()   # fix doubled sentences
    add(txt, [l for l in LABELS if r.get(l) == "1"], "team_blindspot_reasoning", r.get("domain","general"))
# augmentation
for lab, temps in T.items():
    for _ in range(45 if lab != "none" else 140):
        add(rng.choice(PREF)+fill(rng.choice(temps)), [] if lab=="none" else [lab], "synthetic_aug")
# a few multi-label combos
for _ in range(40):
    a,b = rng.sample([l for l in T if l!="none"], 2)
    add(fill(rng.choice(T[a]))+" "+fill(rng.choice(T[b])), [a,b], "synthetic_aug_multi")
seen=set(); uniq=[]
for r in rows:
    k=r["text"].lower()
    if k in seen: continue
    seen.add(k); uniq.append(r)
cols = ["text"]+LABELS+["source","domain"]
with open(OUT/"blindspot_train.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.DictWriter(fh,fieldnames=cols); w.writeheader(); w.writerows(uniq)
print("blindspot_train.csv rows:", len(uniq))

# ---------------- emotion ----------------
E = {
"stressed": ["I have three deadlines this week and I don't know how I'll manage.","I'm so overwhelmed with {x} right now.","My heart is racing, I'm so nervous about {x}.","There's too much pressure and I can't keep up with {x}.","I'm anxious about {x} and I can't switch my mind off.","I'm panicking, {x} is due tomorrow and I'm not ready.","Everything is piling up and I'm worried I'll fail at {x}.","I can't sleep because I keep worrying about {x}."],
"sad": ["I feel really down about {x}.","I'm so lonely lately and {x} makes it worse.","I'm hurt that nobody noticed how hard {x} has been.","I feel hopeless about {x}.","I've been crying all evening because of {x}.","I'm disappointed in myself over {x}.","I miss how things used to be before {x}.","Everything feels empty since {x}."],
"frustrated": ["I'm so annoyed that {x} keeps getting delayed.","I'm fed up with how {x} is being handled.","This is infuriating, {x} fails again every single time.","I'm sick of explaining {x} to people who don't listen.","I'm angry that {x} was cancelled at the last minute.","Why does {x} always have to be so difficult, it's maddening.","I'm irritated and I've had enough of {x}.","I snapped at everyone today because of {x}."],
"happy": ["I'm so happy, {x} went really well!","I got great news about {x} today!","I'm thrilled and proud of how {x} turned out.","What a wonderful day, {x} finally worked out.","I'm excited about {x}, I can't wait!","I feel grateful and glad about {x}.","I passed {x} and I'm over the moon.","Everything about {x} feels awesome right now."],
"neutral": ["I'm thinking about {x} today.","I have a meeting about {x} at three o'clock.","Can you help me plan {x}?","I went to the store and then worked on {x}.","I'm trying to decide how to approach {x}.","Today I did some reading on {x}.","I'll start {x} after lunch.","What is the best way to organise {x}?"],
}
X = ["my project","the exam","my job interview","the presentation","my thesis","the trip","a family matter","the rent","my assignment","the new course","my internship","the team meeting","a friend's wedding","my budget","the lab report"]
erows=[]
for lab,ts in E.items():
    for _ in range(90):
        t=rng.choice(ts).format(x=rng.choice(X)); erows.append((rng.choice(PREF)+t, lab))
# fold in the team's own labelled seed emotions
MAPE={"anxious":"stressed"}
for r in csv.DictReader(open(TC/"charan/reasoning_blindspot_dataset.csv", encoding="utf-8")):
    erows.append((r["statement"], MAPE.get(r["emotion_tag"], r["emotion_tag"])))
seen=set(); out=[]
for t,l in erows:
    if t.lower() in seen: continue
    seen.add(t.lower()); out.append((t,l))
with open(OUT/"emotion_train.csv","w",newline="",encoding="utf-8") as fh:
    w=csv.writer(fh); w.writerow(["text","label"]); w.writerows(out)
print("emotion_train.csv rows:", len(out))
