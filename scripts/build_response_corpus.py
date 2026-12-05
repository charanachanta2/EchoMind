#!/usr/bin/env python3
"""Build data/response_corpus.csv - the dataset the companion's replies are generated from.

Columns: kind, emotion, blind_spot, text
  ack      emotion-specific acknowledgement (opener)
  explain  gentle, tentative observation about a blind spot
  question ONE open reflective question for a blind spot
  alt      an alternative perspective for a blind spot (high-confidence cases)
  humor    affectionate, never-mocking light touch (only used when the person is not distressed)
  none     follow-up when no blind spot was found, per emotion
  memory   bridge line that links to an earlier turn ({memory} is filled in)
  pair     human-written statement -> response pairs from the team seed set (text = response, cue = statement)
"""
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "response_corpus.csv"
rows = []
def add(kind, text, emotion="", blind_spot="", cue=""):
    rows.append({"kind": kind, "emotion": emotion, "blind_spot": blind_spot, "text": text, "cue": cue})

ACK = {
"stressed": ["That sounds like a lot to carry right now.", "I can hear the pressure in that. Let's slow it down together.", "Deep breath with me. That is a heavy load.", "It makes sense that this feels like too much at once.", "That sounds really stressful, and I'm glad you said it out loud."],
"sad": ["I'm sorry this is weighing on you.", "That sounds really heavy. Thank you for trusting me with it.", "I can hear how much this hurts.", "That sounds like a tough stretch, and you don't have to rush through it.", "I'm here with you on this one."],
"frustrated": ["I can hear how frustrating this is.", "That would get under anyone's skin.", "Okay, that sounds properly annoying.", "Your frustration makes sense. Let's untangle it.", "I hear you, that is irritating."],
"happy": ["That's lovely to hear!", "Oh, that's wonderful, I'm smiling at this.", "Good news deserves a proper celebration.", "I love hearing this from you.", "That's a bright spot, enjoy it."],
"neutral": ["Thanks for sharing that.", "I'm listening.", "Okay, I'm with you.", "Got it, tell me more as you go.", "Thanks for talking this through with me."]}
for e, ts in ACK.items():
    for t in ts: add("ack", t, emotion=e)

BS = {
"logical_leap": {
 "explain": ["That feels like a big jump from what actually happened to where you ended up.", "I notice the conclusion travels a long way from the starting point.", "The reason and the conclusion may be a few steps apart.", "It sounds like one event is being asked to prove something much bigger."],
 "question": ["What else would need to be true for that conclusion to hold?", "If you take just the facts, what do they actually show?", "Is there a smaller, simpler explanation that also fits?", "What is the step in the middle that connects those two things?"],
 "alt": ["Another way to read it is that one event is just one event. What would change if you looked at it that way?", "It could be that the conclusion is a guess dressed up as a fact. What would a more modest version sound like?"],
 "humor": ["Your brain just took the express train to Conclusion Town, and I'd like to check the tickets.", "That's quite a leap. Your imagination deserves a gold medal in long jump."]},
"unsupported_claim": {
 "explain": ["That sounds very sure, and I'm not yet seeing what it rests on.", "You sound certain, but the evidence is still a little hidden from me.", "It's a confident statement, and I'd like to see the support behind it."],
 "question": ["What fact or example makes you feel sure about that?", "How would you know if you were wrong about this?", "What have you actually seen or heard that points that way?", "If a friend said this to you, what would you ask them for?"],
 "alt": ["It might be a strong hunch rather than a known fact. What would turn the hunch into something you can check?", "Maybe there's another explanation that fits just as well. What might it be?"],
 "humor": ["Your gut is very confident today. Let's see if it brought any receipts.", "That certainty is impressive. Let's go find its paperwork."]},
"missing_context": {
 "explain": ["It sounds like a piece of the picture might still be missing.", "There may be something you haven't found out yet that could change things.", "I wonder if a key fact is still waiting to be discovered."],
 "question": ["What is the most important thing to find out before you decide?", "Who could fill in the part you don't know yet?", "What would you want to know if you had one free question to ask?", "What do you know for sure, and what are you filling in?"],
 "alt": ["Deciding with half the facts is hard on anyone. What's one fact you could gather this week?", "It may be worth pausing until the missing piece shows up. What would that piece be?"],
 "humor": ["Deciding without the facts is like cooking without tasting. Brave, but risky.", "Let's send a tiny detective out to find the missing piece first."]},
"contradiction": {
 "explain": ["Two parts of what you said seem to be pulling in different directions.", "I notice you want two things that might not fit together neatly.", "Part of you wants one thing and another part wants the opposite."],
 "question": ["Which of those two matters more to you right now?", "How do those two things fit together for you?", "If you could only keep one of them, which would it be?", "What would it take for both to be true at once?"],
 "alt": ["It might be that both wishes are real and they need a trade-off. What would a fair trade look like?", "Maybe each side is protecting something important. What is each one protecting?"],
 "humor": ["It sounds like two of you are arguing in there. Shall I referee?", "Your head and your plan seem to be in a friendly disagreement."]},
"overgeneralization": {
 "explain": ["Words like always and never might be turning a few moments into a rule.", "A broad word seems to be covering a lot of ground there.", "It sounds like a few hard experiences are being stretched into a general rule."],
 "question": ["Can you think of a time when it was different?", "Is it every single time, or does it feel that way right now?", "What would a fair, more specific version of that sentence be?", "Who or what is the exception to this?"],
 "alt": ["It could be that a few real moments are speaking louder than all the others. What do the quieter moments say?", "Maybe it's more often than you'd like rather than always. How does that version feel?"],
 "humor": ["Always is a very big word. Even my favourite chai isn't always perfect.", "Never and always are drama queens. Let's invite some in-betweens."]},
"ignored_risk": {
 "explain": ["The exciting part is clear, and I'm wondering about what happens if it doesn't go as planned.", "I hear the confidence, and I'd also like to give the downside a seat at the table.", "A backup plan might be missing from the picture."],
 "question": ["If this does not work out, what is your backup plan?", "What is the worst realistic outcome, and could you handle it?", "What small step could you test before committing everything?", "Who could you ask for a second opinion?"],
 "alt": ["Taking a chance can be brave, and a safety net can make it braver. What would yours be?", "You could keep the dream and still protect yourself a little. What would that look like?"],
 "humor": ["Bold plan! Even trapeze artists like having a net, though.", "Let's give Plan B a chair, it's feeling left out."]},
"emotional_reasoning": {
 "explain": ["A strong feeling seems to be acting like proof here.", "It feels very true, and feelings can be loud without being facts.", "I notice the feeling and the conclusion are holding hands."],
 "question": ["Apart from how it feels, what facts point in the same direction?", "If a friend felt this way, what would you tell them?", "What would you think about this on a calmer day?", "What evidence would you look at if the feeling were quieter?"],
 "alt": ["Feelings are real, and they are not always a map of what's happening. What does the map say without the feeling?", "Maybe it feels true because it hurts, not because it's accurate. What do you think?"],
 "humor": ["Your feelings are talking really loudly. Let's give the facts a microphone too.", "Feelings are great storytellers, just not always the best fact-checkers."]},
"all_or_nothing": {
 "explain": ["It sounds like the choices are being squeezed into two extremes.", "Everything seems to be either perfect or ruined, and real life usually lives in between.", "I notice there's no middle ground in how you're describing it."],
 "question": ["What would a realistic middle option look like?", "On a scale instead of yes or no, where does this really land?", "What part of it is going fine, even if part is not?", "What would good enough look like here?"],
 "alt": ["There may be a version that is not perfect and also not a disaster. What does that version look like?", "One slip rarely cancels everything else. What is still standing?"],
 "humor": ["Perfect or disaster? What about a pleasant, slightly wobbly in-between?", "Even a dosa that tears a bit still tastes amazing. Let's find your in-between."]}}
for b, d in BS.items():
    for k, ts in d.items():
        for t in ts: add(k, t, blind_spot=b)

NONE = {
"stressed": ["Let's break it into one small next step. What feels most urgent?", "What is one thing you could do in the next ten minutes to feel lighter?", "If you could drop one item from the list, which one would it be?"],
"sad": ["We can take this one step at a time. What would feel helpful right now?", "Would it help to talk about it, or to think about something small and kind for yourself?", "Is there someone who makes you feel a little better that you could reach out to?"],
"frustrated": ["Let's separate what you can control from what you can't. What happened first?", "What would a small win look like for this situation?", "What do you wish had gone differently?"],
"happy": ["What part of this feels most exciting to you?", "Who is the first person you want to tell?", "What made this possible, and how can you do more of it?"],
"neutral": ["Would you like to explore it, compare options, or just talk it through?", "What's on your mind about it?", "What would be most useful for us to look at together?"]}
for e, ts in NONE.items():
    for t in ts: add("none", t, emotion=e)
for t in ["Earlier you mentioned that {memory}. Does that connect with this?", "This reminds me of something you said before: {memory}. Do you see a link?", "I'm remembering that {memory}. Is it related?"]:
    add("memory", t)
for t in ["I'm saying this with a smile, because I'm on your side.", "I ask because I care, not because I'm judging."]:
    add("humor", t, emotion="neutral")

# team human-written statement -> response pairs
MAP = {"unsupported_assumption": "unsupported_claim", "one_sided_reasoning": "missing_context"}
src = ROOT / "team_contributions/charan/reasoning_blindspot_dataset.csv"
for r in csv.DictReader(open(src, encoding="utf-8")):
    lab = MAP.get(r["blind_spot_category"], r["blind_spot_category"])
    if lab == "none" or not r["suggested_response"].strip(): continue
    add("pair", r["suggested_response"].strip(), blind_spot=lab, cue=r["statement"].strip())

with open(OUT, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["kind", "emotion", "blind_spot", "text", "cue"]); w.writeheader(); w.writerows(rows)
import collections; print(len(rows), "rows", dict(collections.Counter(r["kind"] for r in rows)))
