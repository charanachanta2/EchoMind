# Blind-Spot & Reasoning Engine (Member 3)

Part of: *A call-based, multimodal voice-based AI companion for context-aware blind-spot detection and supportive decision making.*

**Role of this module:** take the transcript of what the caller says, detect reasoning blind spots (multi-label),
find logical leaps, and return a short, supportive explanation + follow-up question that the voice layer can speak.

## Pipeline

```
prepare_dataset.py -> preprocess.py -> train_model.py -> evaluate.py -> reasoning_engine.py
                                  \-> train_baseline.py (CPU baseline / fallback) /
```

| File | What it does |
|---|---|
| `prepare_dataset.py` | Builds `data/blind_spot_multilabel.csv` (6 labels, multi-label) with train/val/test_id and two held-out test sets |
| `preprocess.py` | Tokenises for RoBERTa/DeBERTa, saves `input_ids` + `attention_mask` + multi-hot labels |
| `train_model.py` | Fine-tunes DeBERTa-v3 / RoBERTa (`--head cls` or your original `--head cnn`) with BCE loss, AdamW, warm-up, threshold tuning |
| `train_baseline.py` / `baseline_model.py` | TF-IDF + logistic regression baseline (floor to beat; CPU fallback for the engine) |
| `evaluate.py` | Per-label P/R/F1, macro/micro/samples-F1, exact match, plots, error CSV, for all test splits |
| `reasoning_engine.py` | Classifier + rule-based logical-leap detector + evidence sentence + explanation + conversation-level analysis |
| `metrics_utils.py` | Shared metrics / plots |

## Labels
`unsupported_claim`, `logical_leap`, `missing_context`, `contradiction`, `overgeneralization`, `ignored_risk`
(an utterance can have none, one, or several).

## Run it
```bash
pip install -r requirements.txt
python run_cpu.py            # CPU: trains baseline, evaluates, demo, makes data/gold_sheet.csv from your Kaggle file
python run_colab.py          # GPU (Colab): DeBERTa-v3 on data/blind_spot_multilabel.csv, evaluate, demo
# manual equivalents:
python preprocess.py --model_name microsoft/deberta-v3-base
python train_model.py --model_name microsoft/deberta-v3-base --head cls --epochs 4 --out models/deberta_cls
python evaluate.py --model_dir models/deberta_cls
python reasoning_engine.py --demo --model_dir models/deberta_cls
```

## Real-data evaluation (Kaggle therapist-qa / Psych_data.csv)
The Kaggle file has only Question / Answer / Therapist / time -- **no blind-spot labels**, so it cannot be used for
supervised training without inventing labels. Keyword-rule labels (e.g. "always" -> overgeneralization) are not valid:
the model would just re-learn the rule and the scores would be meaningless. Instead:
```bash
python make_gold_sheet.py                       # samples 150 real patient Questions -> data/gold_sheet.csv
# open data/gold_sheet.csv in Excel, label by data/gold_labeling_guide.md, put 1 in 'reviewed', save as CSV
python evaluate_gold.py --baseline models/baseline.joblib
python evaluate_gold.py --model_dir models/deberta-v3-base_cls
```
This gives a small but genuine real-text test set annotated by you (report its size and that it has a single annotator).

## Engine output (JSON, for the dialogue/voice layer)
```json
{"text": "...", "blind_spots": ["logical_leap"],
 "scores": {"logical_leap": 0.84, "...": 0.02},
 "findings": [{"label": "logical_leap", "confidence": 0.84, "evidence": "<sentence>",
               "premise": "...", "conclusion": "...", "explanation": "...", "question": "..."}],
 "companion_reply": "I may be missing something, but there is one thing I want to check with you. ..."}
```
`analyze_conversation(turns)` scores each user turn alone and together with the previous turns, and reports patterns that recur across the call.

## Results actually produced here (TF-IDF baseline, `results/baseline/`)

| Split | n | micro-F1 | macro-F1 | exact match |
|---|---|---|---|---|
| test_id (same templates & domains) | 1050 | 1.000 | 1.000 | 0.999 |
| test_ood_template (unseen wordings) | 700 | 0.665 | 0.660 | 0.257 |
| test_ood_domain (unseen topics) | 700 | 0.991 | 0.992 | 0.974 |
| test_liar (weak labels, real text) | 442 | 0.531 | 0.470 | 0.450 |

How to read this honestly:
* The in-distribution score is ~1.0 because the data is template-generated, so it says almost nothing. **The held-out-wording split is the meaningful benchmark**: the bag-of-words baseline drops to 0.66 macro-F1. That is the number the DeBERTa/RoBERTa model has to beat.
* Topic shift is easy (labels are driven by phrasing, not topic).
* `test_liar` labels are weak (derived from truthfulness ratings + cue words, not human-annotated), so it is a sanity check only. Do not present it as accuracy.
* **The RoBERTa/DeBERTa models were NOT trained here** (no GPU / no internet in my environment). `train_model.py` and `preprocess.py` are written and syntax-checked but not executed. Run them and put your numbers next to the baseline table.

## Known limitations (put these in your report)
1. The main dataset is synthetic; real spoken decision-making is messier. Mitigations: held-out wording/domain splits, ASR-style lowercase/no-punctuation variants, filler words, hard negatives that contain cue words but are fine. Best next step: hand-label 200-500 real or role-played call transcripts as the final test set.
2. Labels are definitional (what the generator intends), not crowd-annotated; no inter-annotator agreement.
3. The logical-leap rule layer is heuristic (connector + thin premise + certainty - hedging) and English-only.
4. Evidence highlighting is a cue-word heuristic over sentences, not a model attribution method.
5. The old `cnn_model.pth`, `train_data.pt`, `test_data.pt` and `blind_spot_dataset*.csv` belong to the previous 4-class setup and are superseded.
