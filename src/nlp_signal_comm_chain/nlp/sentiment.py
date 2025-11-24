"""A tiny rule-based sentiment scorer.

This is intentionally simple and lightweight so the project has
no heavy ML/NLP runtime requirements by default.
"""

from typing import Dict
from .preprocessing import clean_text

# Very small toy lexicon (you can replace this with something serious)
POSITIVE_WORDS = {
    "good",
    "great",
    "excellent",
    "happy",
    "love",
    "nice",
    "awesome",
    "satisfied",
    "clear",
    "stable",
}

NEGATIVE_WORDS = {
    "bad",
    "terrible",
    "awful",
    "sad",
    "hate",
    "angry",
    "annoyed",
    "noisy",
    "broken",
    "lag",
    "delay",
    "problem",
}

def rule_based_sentiment(text: str) -> float:
    """Return a sentiment score in [-1, 1].

    Very naive:
    - count positive and negative words
    - normalize difference by total count
    """
    tokens = clean_text(text).split()
    if not tokens:
        return 0.0

    pos = sum(1 for t in tokens if t in POSITIVE_WORDS)
    neg = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    total = pos + neg
    if total == 0:
        return 0.0
    score = (pos - neg) / total
    # Clip just to be safe
    return max(-1.0, min(1.0, float(score)))
