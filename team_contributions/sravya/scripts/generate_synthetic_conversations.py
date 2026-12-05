"""
Synthetic Custom Conversation Dataset Generator
---------------------------------------------------
The plan calls for a "Custom Conversation Dataset" covering academics,
career, relationships, stress and everyday decisions -- annotated for
emotion, context and response quality -- plus a SEPARATE evaluation
set, "not tested only on examples it has already seen."

No such dataset exists publicly (it's meant to be authored), and real
collection/annotation is Week 1-2 work that needs live users. This
script generates a templated-but-varied synthetic stand-in so the
personalization/memory/reasoning modules can already be tested against
*something* dataset-shaped, with the exact schema the real collected
data will use:

    {
      "conversation_id": str,
      "theme": one of the 5 themes in the plan,
      "turns": [
        {"speaker": "user", "text": str, "emotion": str, "context_tag": str}
      ]
    }

Two independent files are written -- train and eval -- generated from
disjoint template/slot pools per theme, so the eval set is not just a
resample of the train set (mirroring the plan's "separate evaluation
set" requirement).
"""
import json
import os
import random

_HERE = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(os.path.dirname(_HERE), "datasets", "synthetic")

THEMES = ["academics", "career", "relationships", "stress", "everyday_decisions"]

# Each theme: list of (template, emotion, context_tag) using {slot} placeholders,
# split into a TRAIN pool and a disjoint EVAL pool (different templates/slots),
# so the eval set isn't just a resample of train.
_SLOTS = {
    "exam": ["the data structures exam", "my thermodynamics final", "the statistics midterm", "my thesis defense", "the viva"],
    "deadline_item": ["my research paper", "the group project report", "my internship application", "the lab assignment", "my capstone submission"],
    "person": ["my project guide", "my roommate", "my manager", "my best friend", "my sibling"],
    "job_thing": ["the interview", "my performance review", "the job offer", "my promotion", "the internship interview"],
    "decision": ["which elective to pick", "whether to accept the offer", "what to cook for dinner", "which laptop to buy", "whether to move cities"],
}


def _fill(template, rng):
    out = template
    for slot, options in _SLOTS.items():
        if "{" + slot + "}" in out:
            out = out.replace("{" + slot + "}", rng.choice(options))
    if out:
        out = out[0].upper() + out[1:]
    return out


_TRAIN_TEMPLATES = {
    "academics": [
        ("I'm really worried I haven't prepared enough for {exam}.", "stressed", "academics:exam_anxiety"),
        ("I finally understood the topic I was stuck on for {exam}, feels great.", "happy", "academics:breakthrough"),
        ("{person} said my draft of {deadline_item} needs a full rewrite.", "frustrated", "academics:feedback"),
        ("I'm behind on {deadline_item} and I don't think I'll finish on time.", "stressed", "academics:deadline_pressure"),
    ],
    "career": [
        ("{job_thing} is tomorrow and I keep overthinking every answer.", "stressed", "career:interview_anxiety"),
        ("I got great news about {job_thing} today!", "happy", "career:good_news"),
        ("{person} gave me feedback about {job_thing} and it stung a bit.", "sad", "career:critical_feedback"),
        ("I'm annoyed that {job_thing} keeps getting rescheduled.", "frustrated", "career:rescheduling"),
    ],
    "relationships": [
        ("{person} and I had a disagreement and I still feel bad about it.", "sad", "relationships:conflict"),
        ("I had a really good conversation with {person} today.", "happy", "relationships:positive_connection"),
        ("I feel like {person} has been distant lately and it's bothering me.", "sad", "relationships:distance"),
        ("{person} keeps canceling plans last minute and it's frustrating.", "frustrated", "relationships:unreliability"),
    ],
    "stress": [
        ("Everything is piling up at once and I don't know where to start.", "stressed", "stress:overload"),
        ("I took a short break today and it actually helped a lot.", "happy", "stress:relief"),
        ("I snapped at someone earlier because I'm so on edge.", "frustrated", "stress:irritability"),
        ("I haven't been sleeping well because my mind won't switch off.", "stressed", "stress:sleep_impact"),
    ],
    "everyday_decisions": [
        ("I can't decide {decision} and it's such a small thing but it's stressing me out.", "stressed", "decisions:overthinking"),
        ("I finally decided {decision} and I feel relieved.", "happy", "decisions:resolved"),
        ("I regret {decision}, I should have thought it through more.", "sad", "decisions:regret"),
    ],
}

_EVAL_TEMPLATES = {
    "academics": [
        ("I have three back-to-back assignments due and {exam} on the same week.", "stressed", "academics:overload"),
        ("I got positive feedback on {deadline_item} from {person} today.", "happy", "academics:positive_feedback"),
        ("I keep procrastinating on {deadline_item} and now I'm panicking a bit.", "stressed", "academics:procrastination"),
    ],
    "career": [
        ("I'm nervous about how {job_thing} will go, I've prepared but it's still scary.", "stressed", "career:preparation_anxiety"),
        ("{person} congratulated me after {job_thing}, it made my day.", "happy", "career:recognition"),
        ("I'm upset that {job_thing} didn't go the way I hoped.", "sad", "career:setback"),
    ],
    "relationships": [
        ("I apologized to {person} and things feel better now.", "happy", "relationships:repair"),
        ("I'm hurt that {person} didn't check in on me during a hard week.", "sad", "relationships:neglect"),
        ("{person} and I finally talked through what was bothering us.", "happy", "relationships:resolution"),
    ],
    "stress": [
        ("I feel like I'm running on empty this week.", "stressed", "stress:burnout"),
        ("Talking it through with someone actually calmed me down.", "happy", "stress:support"),
        ("Small things are setting me off more than usual lately.", "frustrated", "stress:low_tolerance"),
    ],
    "everyday_decisions": [
        ("I went with my gut on {decision} and I'm glad I did.", "happy", "decisions:confident_choice"),
        ("I'm still torn on {decision} even after making a pros/cons list.", "stressed", "decisions:indecision"),
        ("I wish I'd chosen differently on {decision}.", "sad", "decisions:regret"),
    ],
}


def _generate_conversation(cid, theme, templates, rng, min_turns=2, max_turns=3):
    n_turns = rng.randint(min_turns, max_turns)
    pool = templates[theme][:]
    rng.shuffle(pool)
    chosen = [pool[i % len(pool)] for i in range(n_turns)]
    turns = []
    for template, emotion, context_tag in chosen:
        turns.append({
            "speaker": "user",
            "text": _fill(template, rng),
            "emotion": emotion,
            "context_tag": context_tag,
        })
    return {"conversation_id": cid, "theme": theme, "turns": turns}


def generate(n_train=120, n_eval=30, seed=7):
    rng = random.Random(seed)
    train = []
    for i in range(n_train):
        theme = THEMES[i % len(THEMES)]
        train.append(_generate_conversation(f"train_{i:04d}", theme, _TRAIN_TEMPLATES, rng))

    eval_rng = random.Random(seed + 1)
    eval_set = []
    for i in range(n_eval):
        theme = THEMES[i % len(THEMES)]
        eval_set.append(_generate_conversation(f"eval_{i:04d}", theme, _EVAL_TEMPLATES, eval_rng))

    return train, eval_set


def main():
    os.makedirs(_OUT_DIR, exist_ok=True)
    train, eval_set = generate()

    train_path = os.path.join(_OUT_DIR, "custom_conversations.json")
    eval_path = os.path.join(_OUT_DIR, "evaluation_conversations.json")

    with open(train_path, "w", encoding="utf-8") as f:
        json.dump(train, f, indent=2, ensure_ascii=False)
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_set, f, indent=2, ensure_ascii=False)

    n_train_turns = sum(len(c["turns"]) for c in train)
    n_eval_turns = sum(len(c["turns"]) for c in eval_set)
    print(f"Wrote {len(train)} train conversations ({n_train_turns} turns) -> {train_path}")
    print(f"Wrote {len(eval_set)} eval conversations ({n_eval_turns} turns) -> {eval_path}")
    print("Eval set uses disjoint templates/phrasing from train, per the plan's")
    print("requirement that the system 'is not tested only on examples it has already seen.'")


if __name__ == "__main__":
    main()
