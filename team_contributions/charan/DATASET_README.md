# Custom Reasoning Blind-Spot Dataset — Seed Set

This is the starter version of the **Custom Reasoning Dataset** called for
in Section 3 of the research plan ("Blind-spot and logical-leap
detection... Examples can be manually created and annotated, with
synthetic examples used carefully to increase coverage"). It's the
dataset the classifier in Section 4/5 ("Blind-Spot Detection" /
"Reasoning Blind-Spot Algorithm") is trained and evaluated on.

## File

`reasoning_blindspot_dataset.csv` — 31 hand-written rows.

## Schema

| Column | Description |
|---|---|
| `id` | Row identifier (`R001`, `R002`, ...) |
| `statement` | The user's spoken/text statement, as the reasoning module would receive it |
| `context` | Short scene-setting for the statement (stands in for "recent conversation history" from Section 2, Step 3) |
| `blind_spot_category` | One of the 5 categories from Section 3, or `none` |
| `confidence_tier` | `low` / `medium` / `high`, matching the 3-tier table in Section 5 |
| `emotion_tag` | The emotional state accompanying the statement (feeds the "emotional state" input to the reasoning module). Written as everyday words (`frustrated`, `sad`, `anxious`, `stressed`, `neutral`), **not** the model's raw `EMOTION_LABELS` — use `stt_emotion.config.DATASET_EMOTION_TAG_TO_LABEL` to map it onto `EMOTION_LABELS` before combining it with the STT+emotion pipeline's output. Run `scripts/validate_dataset.py` to check this mapping stays complete as the CSV grows. |
| `suggested_response` | A reflective question or alternative-perspective response, matching the "Medium → ask a reflective question" / "High → give a supportive alternative perspective" behavior from Section 5 |

## Label taxonomy (5 blind-spot categories + `none`)

- **unsupported_assumption** — treating a guess about someone else's intent/state as fact
- **overgeneralization** — extending one instance into an "always" or "everyone" claim
- **contradiction** — two statements in the same conversation that don't logically fit together
- **logical_leap** — jumping from a small, specific fact to a large, disproportionate conclusion
- **one_sided_reasoning** — assigning all responsibility/blame to one side of a situation
- **none** — sound reasoning; no blind spot present (negative class, needed so the classifier doesn't over-fire)

## Current distribution

- 5 examples per blind-spot category (25 total) + 6 `none` examples = 31 rows
- Confidence tiers: 11 high, 13 medium, 7 low

This is intentionally small and balanced for a first pass — enough to
sanity-check the classifier and reasoning-LLM prompt end-to-end. It is
**not** yet large enough for real training; treat it as the seed batch
described as "Planned next (Week 1–2)" work, to be expanded through:

1. More manually written examples per category (target: 40–60 each)
2. Careful synthetic augmentation (paraphrases of existing examples,
   generated and then human-reviewed — not auto-accepted, per the plan's
   caution about synthetic data)
3. A genuinely held-out evaluation split (different authors/sources from
   the training examples, not a random shuffle of the same batch)
4. An inter-annotator agreement pass if a second annotator is available,
   since blind-spot labels are more subjective than emotion labels

## How it plugs into the codebase

Row-level fields map directly onto training data for a future
`reasoning_blindspot` classifier (not yet built — this dataset comes
first): `statement` + `context` as input text, `blind_spot_category` as
the label, `confidence_tier` as an auxiliary target if you train
confidence estimation jointly with classification, and `emotion_tag` as
an optional auxiliary input alongside the fused emotion output from the
STT+emotion pipeline already built.
