"""Lower-case word tokenizer."""

import re

WORD = re.compile(r"[a-z0-9']+")


def tokenize(text, keep_case=False):
    """Words of the text (letters, digits, apostrophes), lower-cased unless keep_case."""
    if not keep_case:
        text = text.lower()
        return WORD.findall(text)
    return re.findall(r"[A-Za-z0-9']+", text)
