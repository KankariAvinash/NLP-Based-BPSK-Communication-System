import re
from typing import List
from ..config import nlp_cfg

# Clean, safe punctuation regex (triple-quoted raw string)
PUNCT_RE = re.compile(
    r"""[.,;:!?'"()\[\]{}<>/@#$%^&*_+=~`\\|\-]"""
)

def clean_text(text: str) -> str:
    """Clean text according to configuration: lowercase, remove punctuation, etc."""
    t = text
    if nlp_cfg.lowercase:
        t = t.lower()
    if nlp_cfg.remove_punct:
        t = PUNCT_RE.sub(" ", t)
    if nlp_cfg.strip_numbers:
        t = re.sub(r"\d+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def simple_tokenize(text: str) -> List[str]:
    """Very simple whitespace tokenizer after cleaning."""
    cleaned = clean_text(text)
    return cleaned.split()
