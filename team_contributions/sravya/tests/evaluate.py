"""
Evaluation harness.

Three tiers, from smallest/fastest to largest/most realistic:

1. A tiny hand-labeled sanity set (15 examples) -- fast smoke test that
   the module's interface and obvious cases behave correctly.
2. Real, dataset-grounded evaluation on GoEmotions and MELD samples
   (see modules/dataset_loader.py for the label mapping), which is a
   genuine, if still prototype-stage, benchmark rather than a toy set.
3. The synthetic custom-conversation evaluation split (held out,
   disjoint templates from the training split), which stands in for
   the plan's "Evaluation Dataset" until real user conversations are
   collected.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import classification_report, accuracy_score
from modules.text_emotion import analyze
from modules import dataset_loader

LABELED_SET = [
    ("I have three deadlines this week and I don't know how I'll manage it.", "stressed"),
    ("I'm so overwhelmed with everything going on right now.", "stressed"),
    ("I just got the internship offer, I'm so excited!", "happy"),
    ("This is the best news I've had all semester!", "happy"),
    ("I'm really sad about how things turned out.", "sad"),
    ("I feel so lonely lately, nobody checks in on me.", "sad"),
    ("I'm so annoyed, my group project partner never replies.", "frustrated"),
    ("I'm fed up with how this is going.", "frustrated"),
    ("Just a regular day, nothing much happening.", "neutral"),
    ("I went to class and then came home.", "neutral"),
    ("I have a review deadline tomorrow and I'm anxious about it.", "stressed"),
    ("I'm thrilled about the results of my last experiment!", "happy"),
    ("I've been feeling down since the exam results came out.", "sad"),
    ("I'm sick of redoing this same section over and over.", "frustrated"),
    ("The weather today is fine, nothing special.", "neutral"),
]


def _run(name, pairs, show_mismatches=0):
    y_true = [label for _, label in pairs]
    y_pred = [analyze(text).label for text, _ in pairs]
    acc = accuracy_score(y_true, y_pred)
    print(f"\n{'=' * 70}\n{name} -- {len(pairs)} samples\n{'=' * 70}")
    print(f"Accuracy: {acc:.3f}\n")
    print(classification_report(y_true, y_pred, zero_division=0))
    if show_mismatches:
        mismatches = [(t, e, p) for (t, e), p in zip(pairs, y_pred) if e != p][:show_mismatches]
        if mismatches:
            print(f"Sample misclassifications (showing up to {show_mismatches}):")
            for text, exp, got in mismatches:
                print(f"  \"{text}\"  [{exp} -> {got}]")
    return acc


def run_sanity_check():
    return _run("Tier 1: hand-labeled sanity set", LABELED_SET)


def run_goemotions_eval(n_samples=300):
    pairs = dataset_loader.load_goemotions("dev", limit=n_samples)
    return _run(f"Tier 2a: GoEmotions dev split (real dataset, mapped to 5 classes)", pairs, show_mismatches=8)


def run_meld_eval(n_samples=300):
    pairs = dataset_loader.load_meld("dev", limit=n_samples)
    return _run(f"Tier 2b: MELD dev split (real dataset, mapped to 5 classes)", pairs, show_mismatches=8)


def run_synthetic_eval():
    convs = dataset_loader.load_synthetic_conversations(
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "datasets", "synthetic", "evaluation_conversations.json"))
    pairs = [(turn["text"], turn["emotion"]) for c in convs for turn in c["turns"]]
    return _run("Tier 3: synthetic custom-conversation eval split (held out)", pairs, show_mismatches=8)


def run_evaluation():
    """Kept for backward compatibility with earlier Review-2 draft: runs
    just the quick hand-labeled sanity check."""
    return run_sanity_check()


if __name__ == "__main__":
    run_sanity_check()
    run_goemotions_eval(n_samples=300)
    run_meld_eval(n_samples=300)
    run_synthetic_eval()

