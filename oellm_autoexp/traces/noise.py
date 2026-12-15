"""User-prompt noise: typos and surface variation, so the student is robust to real user input.

Real users mistype. Training only on clean prompts teaches a model that fails on ``teh``, ``recieve`` or a
missing capital. This module injects small, human-like surface errors into USER turns only:

- ``transpose``: swap two adjacent interior letters (``teh`` for ``the``);
- ``delete``: drop one interior letter (``recieve`` for ``receive``);
- ``duplicate``: double one interior letter (``lettter``);
- ``keyboard``: substitute a letter with its QWERTY neighbour (``w`` -> ``e``);
- ``case``: flip the case of the first letter;
- ``space``: double the following space;
- ``punct``: drop or swap a trailing punctuation mark.

Never touched: system turns, assistant turns, tool results, code (fenced or inline), URLs, e-mail addresses,
paths, numbers, acronyms and CamelCase identifiers. ``rate`` is the probability that a given eligible word
receives one edit; ``share`` is the probability that a sample receives any noise at all (so a mix of clean and
noisy prompts is possible). Everything is deterministic for a given ``random.Random`` state, so a record can be
regenerated exactly.
"""

from __future__ import annotations

import random
import re
from typing import Iterable, Mapping, Sequence

NOISE_KINDS = ("transpose", "delete", "duplicate", "keyboard", "case", "space", "punct")

# QWERTY neighbours, lowercase; the upper-case form is derived by preserving the original case.
_KEYBOARD = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok", "o": "ipl",
    "p": "ol", "a": "qsz", "s": "awdx", "d": "sefc", "f": "drgv", "g": "fthb", "h": "gyjn", "j": "hukm",
    "k": "jil", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn", "n": "bhjm",
    "m": "njk",
}

# Spans that must survive verbatim: fenced code, inline code, URLs, e-mail addresses, paths, numbers, tokens
# that look like identifiers (snake_case, CamelCase, ALLCAPS, dunder).
_PROTECTED_RE = re.compile(
    r"\$\$.*?\$\$"                                # display math $$
    r"|\$[^$\n]*\$"                                # inline math $...$
    r"|\\\(.*?\\\)"                            # LaTeX inline \( ... \)
    r"|\\\[.*?\\\]"                            # LaTeX display \[ ... \]
    r"|\\[a-zA-Z]+\*?(?:\{[^{}]*\})*"           # LaTeX command with arguments
    r"|```.*?```"                                    # fenced code block
    r"|`[^`\n]*`"                                   # inline code
    r"|https?://\S+|ftp://\S+"                       # URL
    r"|www\.\S+"
    r"|[\w.+-]+@[\w-]+\.[\w.]+"                      # e-mail
    r"|(?:~|\.{1,2})?/[\w./-]+"                      # absolute / relative path
    r"|\b[\w-]+\.(?:py|json|ya?ml|txt|csv|md|sh|log|safetensors|sif|jsonl|tsv|zip|gz|tar)\b"  # file name
    r"|\b\d[\d.,_:/%-]*\b",                          # numbers, dates, versions
    re.S,
)
_IDENT_RE = re.compile(r"^(?:[A-Z]{2,}|[a-z]+(?:_[a-z]+)+|\w*[a-z][A-Z]\w*|__\w+__)$")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def protected_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of ``text`` that noise must not touch."""
    spans = [(m.start(), m.end()) for m in _PROTECTED_RE.finditer(text)]
    for m in re.finditer(r"\S+", text):
        tok = m.group(0).strip(".,;:!?\"'()[]{}")
        if _IDENT_RE.match(tok):
            spans.append((m.start(), m.end()))
    return spans


def _overlaps(start: int, end: int, spans: Sequence[tuple[int, int]]) -> bool:
    return any(start < se and end > ss for ss, se in spans)


def _pick_letter(word: str, rng: random.Random, interior: bool = True) -> int:
    lo, hi = (1, len(word) - 1) if interior and len(word) > 2 else (0, len(word))
    return rng.randrange(lo, hi)


def _edit(word: str, kind: str, rng: random.Random) -> str | None:
    """One edit of ``word``, or None when the kind cannot be applied to it."""
    letters = [i for i, ch in enumerate(word) if ch.isalpha()]
    if not letters:
        return None
    if kind == "transpose":
        if len(word) < 4:
            return None
        i = _pick_letter(word, rng)
        if i + 1 >= len(word) or not (word[i].isalpha() and word[i + 1].isalpha()):
            return None
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "delete":
        if len(word) < 3:
            return None
        i = _pick_letter(word, rng)
        return word[:i] + word[i + 1:]
    if kind == "duplicate":
        if len(word) < 3:
            return None
        i = _pick_letter(word, rng)
        return word[: i + 1] + word[i] + word[i + 1:]
    if kind == "keyboard":
        cands = [i for i, ch in enumerate(word) if ch.lower() in _KEYBOARD]
        if not cands:
            return None
        i = rng.choice(cands)
        nb = rng.choice(_KEYBOARD[word[i].lower()])
        return word[:i] + (nb.upper() if word[i].isupper() else nb) + word[i + 1:]
    if kind == "case":
        return word[0].swapcase() + word[1:]
    return None


def noise_text(text: str, rate: float = 0.03, rng: random.Random | None = None,
               kinds: Iterable[str] | None = None) -> tuple[str, list[str]]:
    """Add surface noise to ``text``. Returns the new text and the kinds that were applied."""
    if not text or rate <= 0:
        return text, []
    rng = rng or random.Random()
    kinds = tuple(kinds or NOISE_KINDS)
    spans = protected_spans(text)
    out: list[str] = []
    applied: list[str] = []
    pos = 0
    for m in re.finditer(r"\S+|\s+", text):
        chunk = m.group(0)
        start, end = m.start(), m.end()
        if chunk.isspace() or _overlaps(start, end, spans):
            out.append(chunk)
            pos = end
            continue
        core = chunk.strip(".,;:!?\"'()[]{}")
        lead = chunk[: len(chunk) - len(chunk.lstrip(".,;:!?\"'()[]{}"))]
        trail = chunk[len(chunk.rstrip(".,;:!?\"'()[]{}")):]
        if not _WORD_RE.fullmatch(core) or rng.random() >= rate:
            out.append(chunk)
            pos = end
            continue
        kind = rng.choice(kinds)
        if kind == "space":
            out.append(chunk)
            applied.append("space")
            pos = end
            # double the following space, if any
            if text[end:end + 1] == " " and not text[end + 1:end + 2].isspace():
                out.append(" ")
            continue
        if kind == "punct":
            # drop a trailing mark, never insert one mid-sentence (it reads as a different question)
            if trail:
                out.append(lead + core)
                applied.append("punct")
            else:
                out.append(chunk)
            pos = end
            continue
        new = _edit(core, kind, rng)
        if new is None or new == core:
            out.append(chunk)
        else:
            out.append(lead + new + trail)
            applied.append(kind)
        pos = end
    return "".join(out), applied


def noise_messages(messages: Sequence[Mapping], rate: float = 0.03, share: float = 0.3,
                   rng: random.Random | None = None, roles: Sequence[str] = ("user",),
                   kinds: Iterable[str] | None = None) -> tuple[list[dict], dict]:
    """Noise the user turns of a conversation. Returns the new messages and a record of what changed.

    ``share`` decides whether this conversation gets noise at all; ``rate`` is per-word. A system turn and every
    assistant or tool turn are returned unchanged.
    """
    rng = rng or random.Random()
    msgs = [dict(m) for m in messages]
    info = {"rate": rate, "share": share, "applied": False, "kinds": [], "words": 0}
    if rate <= 0 or share <= 0 or rng.random() >= share:
        return msgs, info
    for m in msgs:
        if m.get("role") not in roles:
            continue
        content = m.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        new, applied = noise_text(content, rate=rate, rng=rng, kinds=kinds)
        if applied:
            m["content"] = new
            info["applied"] = True
            info["kinds"].extend(applied)
            info["words"] += len(content.split())
    return msgs, info


def noise_conversation(messages: Sequence[Mapping], *, rate: float = 0.03, share: float = 0.3, seed: int = 0,
                       roles: Sequence[str] = ("user",), kinds: Iterable[str] | None = None
                       ) -> tuple[list[dict], dict]:
    """Deterministic noise for a conversation: the same text always gets the same noise.

    ``share`` is drawn once per conversation (from its first user message), so every turn of a multi-turn
    conversation agrees, and repeated requests that carry the same user text stay consistent. Returns the new
    messages and a record of what changed (for the trace record).
    """
    from .schema import stable_hash

    msgs = [dict(m) for m in messages]
    idx = [i for i, m in enumerate(msgs) if m.get("role") in roles]
    info = {"rate": rate, "share": share, "applied": False, "kinds": [], "seed": seed}
    if not idx or rate <= 0 or share <= 0:
        return msgs, info
    first = str(msgs[idx[0]].get("content") or "")
    if random.Random(stable_hash(seed, "gate", first)).random() >= share:
        return msgs, info
    for i in idx:
        content = msgs[i].get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        new, applied = noise_text(content, rate=rate, rng=random.Random(stable_hash(seed, "text", content)),
                                  kinds=kinds)
        if applied:
            msgs[i]["content"] = new
            info["applied"] = True
            info["kinds"].extend(applied)
    return msgs, info


def noise_item(item, *, rate: float = 0.03, share: float = 0.3, seed: int = 0,
               kinds: Iterable[str] | None = None) -> tuple[object, dict]:
    """Noise a pool item in place-safe form: its prompt or its user turns (a new item is returned).

    Applied when items are loaded, so every generator sends the noisy text to the teacher AND records the same
    text. ``item.meta["noise"]`` keeps the record of what changed.
    """
    import dataclasses

    msgs = list(item.messages or [])
    if item.prompt is not None:
        msgs = [{"role": "user", "content": item.prompt}]
    if not msgs:
        return item, {"applied": False, "rate": rate, "share": share, "seed": seed}
    new_msgs, info = noise_conversation(msgs, rate=rate, share=share, seed=seed, kinds=kinds)
    if not info.get("applied"):
        return item, info
    if item.prompt is not None:
        new = dataclasses.replace(item, prompt=new_msgs[0]["content"])
    else:
        new = dataclasses.replace(item, messages=new_msgs)
    meta = dict(new.meta)
    meta["noise"] = info
    return dataclasses.replace(new, meta=meta), info
