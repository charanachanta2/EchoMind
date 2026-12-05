# Multimodal Emotion Fusion (Member 2)
Text (RoBERTa) + Speech (WavLM) -> attention fusion -> 5 classes: stressed, frustrated, sad, happy, neutral.

## Setup
    pip install -r requirements.txt
Put GoEmotions (train/dev/test.tsv, emotions.txt) in datasets/goemotions and MELD csvs in datasets/meld.
Extract MELD audio to datasets/meld/audio_{train,test}/dia{D}_utt{U}.wav (ffmpeg).

## Run
    python demo.py                 # interactive: choose Text / Speech / Text+Speech
    python scripts/train.py text      # GoEmotions -> models/text.pt
    python scripts/train.py speech    # MELD audio -> models/speech.pt
    python scripts/train.py fusion    # needs both above -> models/fusion.pt
    python scripts/evaluate.py        # text vs speech vs fusion: Acc/P/R/F1/confusion matrix
Use --limit 200 --epochs 1 for a quick smoke test.

## Status (be honest in the review)
Prototype (VADER+keywords, acoustic features, confidence fusion) and deep code (RoBERTa, WavLM, attention fusion) are written.
Do not claim fine-tuned results until train + evaluate have actually been run.
