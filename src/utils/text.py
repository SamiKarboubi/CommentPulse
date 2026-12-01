"""Text cleaning shared by the training pipeline and the inference API.

Keeping a single implementation guarantees that comments are cleaned exactly the
same way at training time and at serving time.
"""

from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Negations and contrast words carry sentiment, so they are kept.
SENTIMENT_WORDS = {"not", "but", "however", "no", "yet"}

_NLTK_RESOURCES = {"stopwords": "corpora/stopwords", "wordnet": "corpora/wordnet"}
_NON_ALLOWED_CHARS = re.compile(r"[^a-z0-9\s!?.,]")
_WHITESPACE = re.compile(r"\s+")


def ensure_nltk_data() -> None:
    """Download the NLTK corpora used for cleaning if they are missing."""
    for package, resource in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


@lru_cache(maxsize=1)
def _stop_words() -> frozenset[str]:
    ensure_nltk_data()
    return frozenset(stopwords.words("english")) - SENTIMENT_WORDS


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    ensure_nltk_data()
    return WordNetLemmatizer()


def preprocess_comment(comment: str) -> str:
    """Lowercase, strip symbols, drop stop words and lemmatize a comment."""
    if not isinstance(comment, str):
        return ""

    text = comment.lower().strip()
    text = _WHITESPACE.sub(" ", text)
    text = _NON_ALLOWED_CHARS.sub("", text)

    stop_words = _stop_words()
    lemmatizer = _lemmatizer()
    return " ".join(lemmatizer.lemmatize(word) for word in text.split() if word not in stop_words)
