# Datasets, sources and honest numbers

| Data | Source / licence | Used for | Where |
|---|---|---|---|
| GoEmotions (Demszky et al., Google Research) - 7,500 balanced rows for training + 1,400 held-out test rows, mapped from 27 emotions to 5 | github.com/google-research/google-research/tree/master/goemotions - CC BY 4.0 | text emotion (real human text) | `data/emotion_public*.csv`, refresh with `scripts/download_public_datasets.py` |
| Team seed + template-augmented emotion rows (458) | team + synthetic | text emotion (in-domain phrasing) | `data/emotion_train.csv` |
| Team hand-written blind-spot rows (113) + synthetic augmentation (~500) | team + synthetic | blind-spot classifier | `data/blindspot_train.csv` |
| Response corpus: acknowledgements, observations, questions, alternative views, affectionate humor, plus the team's statement->response pairs | written for this project | **all companion replies** | `data/response_corpus.csv` (`scripts/build_response_corpus.py`) |
| Logical Fallacy dataset (Jin et al. 2022) | github.com/causalNLP/logical-fallacy | **tested and NOT used**: lowered blind-spot F1 (0.378 -> 0.303) because it is news-article text. Optional: `--with-fallacy` | - |
| RAVDESS speech audio (Livingstone & Russo 2018) | Zenodo 1188976 - CC BY-NC-SA 4.0 (non-commercial) | speech emotion | `scripts/train_speech_emotion.py` (needs internet; **not run in the delivered zip**) |

## Measured results (run `python -m vc.ml` to reproduce)
* **Text emotion:** 63.7% accuracy / 0.638 macro-F1 on the 1,400-row official GoEmotions test split (chance = 20%). Training on templates alone scored only 24.6% on this same real text - the earlier "92%" figure only measured template sentences.
* **Blind spots:** micro-F1 0.378 on the team's 113 human-written rows when trained on synthetic data only. Still weak; the biggest remaining gap is real annotated first-person examples.
* **Speech emotion:** no trained model ships in this zip. Until you run `scripts/train_speech_emotion.py`, a transparent pitch/energy/pace heuristic is used. RAVDESS is acted studio speech, so expect lower accuracy on real microphones/phones.
