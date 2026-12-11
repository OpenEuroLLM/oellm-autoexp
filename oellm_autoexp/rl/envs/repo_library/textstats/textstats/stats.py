"""Counts over tokenized text."""

import re
from collections import Counter

from .tokenize import tokenize


def word_counts(text, stopwords=()):
    """Counter of the words, without stopwords (compared lower-case)."""
    stop = {w.lower() for w in stopwords}
    return Counter(w for w in tokenize(text) if w not in stop)


def top_words(text, k=3, stopwords=()):
    """The k most frequent words as (word, count), ties broken alphabetically."""
    if k <= 0:
        return []
    counts = word_counts(text, stopwords)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:k]


def sentence_count(text):
    """Number of sentences ending in '.', '!' or '?' (runs like '?!' count once)."""
    parts = re.split(r"[.!?]+", text)
    return len([p for p in parts if p.strip()])


def average_word_length(text):
    """Mean number of characters per word, 0.0 for text without words."""
    words = tokenize(text)
    if not words:
        return 0.0
    return sum(len(w) for w in words) / len(words)


def ngrams(text, n=2):
    """List of word n-grams as tuples, in order."""
    if n < 1:
        raise ValueError("n must be >= 1")
    words = tokenize(text)
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
