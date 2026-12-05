"""Adaptive intervention policy (ported from team_contributions/charan/intervention/adaptive.py).

Confidence-gated: none -> reflective question -> alternative perspective, softened one level when the
user sounds distressed. Plus a tiny reflection-loop tracker that checks whether the user's next turn
engages with the previous question.
"""
import re
LOW, HIGH = 0.45, 0.75
DISTRESS = {"sad", "stressed", "frustrated"}

def decide(findings, emotion):
    """findings: [{label, confidence,...}] -> decision dict."""
    if not findings:
        return {"type": "none", "category": "none", "confidence": 0.0, "softened_for_emotion": False, "reason": "no blind spot detected"}
    top = max(findings, key=lambda f: f["confidence"]); c = top["confidence"]
    if c < LOW: t, why = "none", "confidence %.2f below %.2f" % (c, LOW)
    elif c < HIGH: t, why = "reflective_question", "confidence %.2f in medium band" % c
    else: t, why = "alternative_perspective", "confidence %.2f >= %.2f" % (c, HIGH)
    soft = False
    if t == "alternative_perspective" and emotion in DISTRESS:
        t, soft = "reflective_question", True; why += "; softened because the user sounds %s" % emotion
    return {"type": t, "category": top["label"], "confidence": round(c, 2), "softened_for_emotion": soft, "reason": why}

_ENGAGE = re.compile(r"\b(maybe|perhaps|you're right|you are right|i guess|i hadn't|didn't think|another (way|reason|possibility)|could be|might be|i realize|i realise|on second thought|actually|good point|fair point)\b", re.I)
_DEFLECT = re.compile(r"\b(no[, ]|nope|whatever|doesn't matter|i don't care|shut up|stop)\b", re.I)

def reflection_status(prev, text):
    """prev: previous HISTORY item (may carry 'intervention' & 'question'). Returns reflection-loop info or None."""
    if not prev or not prev.get("question"): return None
    if _ENGAGE.search(text): state = "reconsidering"
    elif _DEFLECT.search(text): state = "resisting"
    else: state = "unclear"
    return {"previous_question": prev["question"], "previous_blind_spot": prev.get("category"), "state": state}
