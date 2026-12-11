"""Text helpers."""

import re


def is_palindrome(text):
    """Palindrome check ignoring case and anything that is not a letter or digit."""
    cleaned = [ch.lower() for ch in text if ch.isalnum()]
    return cleaned == cleaned[::-1]


def slugify(text, max_length=None):
    """Lower-case words joined by '-'; optionally cut to max_length without a trailing '-'."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    slug = "-".join(words)
    if max_length is not None and len(slug) > max_length:
        slug = slug[:max_length].rstrip("-")
    return slug
