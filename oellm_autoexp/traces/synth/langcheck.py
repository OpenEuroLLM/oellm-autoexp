"""Language checks that resolve the languages fastText confuses (bridge reasoning-language policy, synthetic_data.md §1.4).

fastText lid.176 confuses close pairs on short or informal text: Norwegian is read as Danish (0.50), Croatian as
Serbo-Croatian / Bosnian / Slovenian (0.40), Slovak as Czech (0.46), Maltese at low confidence (0.60) -- the
12-17 bridge probe lost 5 / 48 written prompts as ``lang_unchecked`` that way (cool2t_items.md §8.1). The generic
check (:func:`common.lang_problems`) accepts any member of a group (``LID_GROUPS``); this module decides WHICH
member it is:

1. **markers** (:func:`refine`): distinctive letters + function words per member (no: av / hva / mye / blir;
   da: af / hvad / meget / bliver; sk: ä ľ ĺ ŕ ô + som / nie / ako; cs: ě ř ů + jsem / není / jako; sl: no ć / đ +
   ki / tudi / zelo / lahko; hr: ć đ + što / će / također / vrlo; sr (Latin): šta / takođe / uopšte; mt: ħ ġ ċ għ
   + il- / ta' / huwa). A member wins with a margin of >= 2 marker hits; else "unsure".
2. **judge fallback** (:func:`check_lang` with ``judge``): an aux-teacher request (thinking off, one ISO code) when
   the markers are unsure. Without a judge an unsure text is ``unsure`` -- the caller decides (the bridge drops an
   instructed row as ``reasoning_lang_unchecked``, and keeps a group-level answer match).

Decision (documented in synthetic_data.md §1.4): hr / mt / no / sk stay in the input languages (free and
instructed-English rows), checked by markers + judge; they are NOT drawn as an instructed OTHER reasoning language
unless they are the input language (``bridge.OTHER_LANGS`` holds only languages fastText separates reliably).
"""

from __future__ import annotations

import re
from typing import Any

from ..lid import detect

# fastText codes that belong to one of our EU languages' confusable group
GROUPS = {
    "no": ("no", "da"), "nb": ("no", "da"), "nn": ("no", "da"), "da": ("no", "da"),
    "cs": ("cs", "sk"), "sk": ("cs", "sk"),
    "hr": ("hr", "sl", "sr"), "sl": ("hr", "sl", "sr"), "sh": ("hr", "sl", "sr"), "bs": ("hr", "sl", "sr"),
    "sr": ("hr", "sl", "sr"),
    "mt": ("mt",),
}
GROUP_LANGS = frozenset({"no", "da", "cs", "sk", "hr", "sl", "mt"})

_W = r"(?<![\w'])({})(?![\w'])"


def _words(*ws: str) -> re.Pattern:
    return re.compile(_W.format("|".join(re.escape(w) for w in ws)), re.I)


# (letter pattern, word pattern) per member; each hit counts 1 (letters: per word containing one)
MARKERS: dict[str, tuple[re.Pattern | None, re.Pattern]] = {
    "no": (None, _words("av", "hva", "mye", "blir", "ble", "noe", "veldig", "litt", "dere", "sånn", "ennå",
                        "fortsatt", "ikkje", "eg", "kva", "hvorfor", "nå", "mens", "gjøre", "gjør", "skrive",
                        "trenger", "være", "fikse", "hjelpe", "spørsmål", "takk")),
    "da": (None, _words("af", "hvad", "meget", "bliver", "blev", "noget", "lidt", "jer", "sådan", "endnu",
                        "stadig", "hvorfor", "nu", "mens", "gøre", "gør", "skrive", "brug", "bruger", "være",
                        "hjælpe", "spørgsmål", "tak", "derfor")),
    "sk": (re.compile(r"[äľĺŕô]", re.I), _words("som", "nie", "ako", "aj", "ktorý", "ktorá", "ktoré", "pre",
                                                "sa", "keď", "alebo", "tiež", "veľmi", "môžem", "mi", "potrebujem")),
    "cs": (re.compile(r"[ěřů]", re.I), _words("jsem", "není", "jako", "který", "která", "které", "pro", "se",
                                             "když", "nebo", "také", "velmi", "můžu", "mohu", "potřebuji")),
    "sl": (None, _words("ki", "tudi", "zelo", "lahko", "kaj", "sem", "pa", "kot", "vendar", "zato", "ampak",
                        "prosim", "hvala", "želim", "moram", "bom", "bo", "smo")),
    "hr": (re.compile(r"[ćđ]", re.I), _words("što", "će", "također", "vrlo", "jako", "kako", "koji", "koja",
                                            "biti", "sam", "trebam", "molim", "hvala", "je li", "mlijeko",
                                            "vrijeme", "gdje", "dijete", "djeca")),
    "sr": (None, _words("šta", "takođe", "uopšte", "da li", "vreme", "gde", "deca", "dete", "lepo", "hleb",
                        "mleko", "beše")),
    "mt": (re.compile(r"[ħġċ]|għ", re.I), _words("il", "ta", "huwa", "hija", "għal", "minn", "biex", "dan", "din",
                                                  "kien", "jew", "aktar", "li", "fil")),
}
# letter hits weigh more than single function words (ě / ř never occur in Slovak, ä / ľ never in Czech)
LETTER_WEIGHT = 3


def marker_scores(text: str, members: tuple[str, ...]) -> dict[str, int]:
    out = {}
    for m in members:
        letters, words = MARKERS[m]
        s = len(words.findall(text))
        if letters is not None:
            s += LETTER_WEIGHT * sum(1 for w in re.findall(r"\w+", text) if letters.search(w))
        out[m] = s
    if "hr" in members and "sl" in members:
        # Slovenian has no ć / đ: their presence is evidence against sl (and for hr / sr)
        if MARKERS["hr"][0].search(text):
            out["sl"] -= LETTER_WEIGHT
    return out


def refine(text: str, want: str, margin: int = 2) -> str | None:
    """Which member of ``want``'s confusable group ``text`` is in, by markers; None = unsure."""
    members = GROUPS.get(want)
    if not members:
        return None
    if members == ("mt",):
        s = marker_scores(text, members)["mt"]
        return "mt" if s >= 2 * LETTER_WEIGHT else None
    sc = marker_scores(text, members)
    ranked = sorted(sc.items(), key=lambda kv: -kv[1])
    if ranked[0][1] <= 0 or ranked[0][1] - ranked[1][1] < margin:
        return None
    return ranked[0][0]


JUDGE = ("Which language is the following text written in? Answer with its ISO 639-1 code only (e.g. no, da, sk, cs, "
         "hr, sl, sr, bs, mt, en).\n\nText:\n{text}")


async def judge_lang(judge, text: str, key: tuple = (), usage=None) -> str | None:
    rep = await judge.ask([{"role": "user", "content": JUDGE.format(text=text[:2500])}], think=False,
                          key=("langjudge", *key), usage=usage, role="lang_judge", max_tokens=8)
    m = re.search(r"\b([a-z]{2})\b", (rep.content or "").strip().lower())
    if rep.error or not m:
        return None
    code = m.group(1)
    return {"nb": "no", "nn": "no", "bs": "hr"}.get(code, code)


def _same(got: str, want: str) -> bool:
    got = {"nb": "no", "nn": "no"}.get(got, got)
    return got == want


async def check_lang(text: str, want: str, judge=None, key: tuple = (), usage=None,
                     min_words: int = 4) -> tuple[str, str, str]:
    """(verdict, detected, method): verdict "ok" / "wrong" / "unsure" for ``text`` being in ``want``.

    fastText decides alone outside the confusable groups; inside one, the markers (then the judge) pick the member.
    Texts under ``min_words`` words are "ok" (too short to judge, as lang_problems)."""
    from .common import _STRIP_FOR_LID

    prose = _STRIP_FOR_LID.sub(" ", text or "")
    if len(prose.split()) < min_words:
        return "ok", want, "short"
    got, conf, backend = detect(prose)
    got = {"nb": "no", "nn": "no"}.get(got, got)
    grp_w, grp_g = GROUPS.get(want), GROUPS.get(got)
    if grp_w is None:                                   # want is a reliably detected language
        return ("ok" if got == want else "wrong"), got, backend
    if got != want and (grp_g is None or set(grp_g) != set(grp_w)) and not (want == "mt" and conf < 0.5):
        return "wrong", got, backend                    # another language altogether
    r = refine(prose, want)
    if r is not None:
        return ("ok" if r == want else "wrong"), r, "markers"
    if got == want and conf >= 0.85 and backend == "fasttext":
        return "ok", got, backend
    if judge is not None:
        j = await judge_lang(judge, prose, key, usage)
        if j is not None:
            return ("ok" if _same(j, want) else "wrong"), j, "judge"
    return "unsure", got, backend


def reasoning_language(text: str) -> tuple[str, float]:
    """The dominant language of a reasoning trace (fastText / stop words), "und" when too short."""
    from .common import _STRIP_FOR_LID

    prose = _STRIP_FOR_LID.sub(" ", text or "")
    if len(prose.split()) < 20:
        return "und", 0.0
    got, conf, _ = detect(prose)
    return {"nb": "no", "nn": "no"}.get(got, got), conf


__all__ = ["check_lang", "refine", "marker_scores", "judge_lang", "reasoning_language", "GROUPS", "GROUP_LANGS"]
_ = Any
