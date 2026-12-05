CLASSES = ["stressed", "frustrated", "sad", "happy", "neutral"]
C2I = {c: i for i, c in enumerate(CLASSES)}

GOEMO_MAP = {
    "fear": "stressed", "nervousness": "stressed", "confusion": "stressed",
    "anger": "frustrated", "annoyance": "frustrated", "disapproval": "frustrated", "disgust": "frustrated",
    "sadness": "sad", "grief": "sad", "disappointment": "sad", "remorse": "sad",
    "joy": "happy", "excitement": "happy", "amusement": "happy", "love": "happy",
    "gratitude": "happy", "optimism": "happy", "pride": "happy", "admiration": "happy", "relief": "happy",
}
MELD_MAP = {"anger": "frustrated", "disgust": "frustrated", "fear": "stressed",
            "joy": "happy", "neutral": "neutral", "sadness": "sad", "surprise": "neutral"}
