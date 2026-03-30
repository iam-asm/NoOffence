"""
preprocessor.py
───────────────
Light text cleaning before passing to the models.
"""

import re


def clean_text(text: str) -> str:
    """
    Basic cleaning:
    - Strip leading/trailing whitespace
    - Collapse multiple spaces
    - Remove URLs
    - Remove excessive punctuation repetition (e.g. '!!!!!!' → '!')
    Does NOT lowercase — the BERT emotion model is uncased, but T5 works
    better with original casing.
    """
    text = text.strip()
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    # Collapse multiple spaces
    text = re.sub(r" {2,}", " ", text)
    # Collapse repeated punctuation (keep max 2)
    text = re.sub(r"([!?.]){3,}", r"\1\1", text)
    return text.strip()


def word_count(text: str) -> int:
    return len(text.split())


def sentence_split(text: str) -> list[str]:
    """Rough sentence splitter — good enough for our needs."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]
