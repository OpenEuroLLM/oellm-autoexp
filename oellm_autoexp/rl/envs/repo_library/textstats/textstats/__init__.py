"""Simple text statistics."""

from .stats import average_word_length, ngrams, sentence_count, top_words, word_counts
from .tokenize import tokenize

__all__ = ["average_word_length", "ngrams", "sentence_count", "tokenize", "top_words",
           "word_counts"]
