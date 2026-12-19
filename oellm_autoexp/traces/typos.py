"""Realistic, language-aware typo noise for USER turns, with severity levels (mt_noise_intent.md §2).

``noise.py`` (QWERTY letter edits, one rate) stays as it is: the ``chat`` / synth-adapter path of wave 1 uses it and
its outputs must not change. This module is the richer model used by the synthgen user-noise layer
(``synthgen.usernoise``: generation-time noise in the native generators, the export-time ``NoiseStep``):

* **keyboard layouts per language**: QWERTY (en, nl, it, pt, pl, ro, ga, mt, lt, lv, et), Spanish QWERTY with ñ,
  QWERTZ (de; cs / sk / hu / sl / hr with their letters), AZERTY (fr), Nordic QWERTY (sv / fi with å ä ö,
  da / no with æ ø å), Greek, Bulgarian (BDS Cyrillic). A substitution hits a key next to the intended one;
  transpositions, dropped and doubled letters as in ``noise.py``;
* **writing habits**: dropped diacritics (``ä`` -> ``a``) or the German ``ae / oe / ue / ss`` spelling, missing
  capitals (sentence starts, all lower case, English ``i``), dropped final / sentence punctuation and commas
  (run-on), missing apostrophes (``dont``), doubled or missing spaces, ``??`` / ``!!``;
* **chat register**: per-language abbreviations (``pls``, ``u``, ``thx``, ``vllt``, ``stp``, ``xq``, ``cmq`` ...),
  rare phone-autocorrect real-word swaps (``their`` / ``there``, ``das`` / ``dass``, ``a`` / ``à``), rare English
  words in non-English text (``thanks``, ``sorry``, ``meeting``);
* **severity**: ``light`` (a few letter slips), ``medium`` (sloppy chat typing), ``heavy`` (rushed phone typing);
  a calibrated mix is drawn per conversation by the caller (:data:`DEFAULT_MIX`: 0.6 / 0.3 / 0.1).

Never touched (``noise.protected_spans`` plus more): code (fenced / inline), URLs, e-mail addresses, paths, file
names, numbers, math, identifiers, codes that mix letters and digits (``TP-90112``: the 12-19 probe's one misread
was a slip inside such a code), all-caps acronyms, quoted strings (``"..."``, ``'...'``, ``“...”``, ``«...»``, ``„...“``), XML-like
tags (``<answer></answer>``), and any span the caller passes in ``protect`` (constraint sentences, must-keep strings,
text the answer quotes). Every operation is deterministic for a given ``random.Random``.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter
from typing import Iterable, Mapping, Sequence

from .noise import protected_spans

SEVERITIES = ("light", "medium", "heavy")
DEFAULT_MIX = {"light": 0.6, "medium": 0.3, "heavy": 0.1}

# --------------------------------------------------------------------------------------------- keyboard layouts

LAYOUT_ROWS: dict[str, tuple[str, ...]] = {
    "qwerty": ("qwertyuiop", "asdfghjkl", "zxcvbnm"),
    "qwerty_es": ("qwertyuiop", "asdfghjklñ", "zxcvbnm"),
    "qwertz": ("qwertzuiopü", "asdfghjklöä", "yxcvbnm"),
    "qwertz_cs": ("ěščřžýáíé", "qwertzuiopú", "asdfghjklů", "yxcvbnm"),
    "qwertz_sk": ("ľščťžýáíé", "qwertzuiopú", "asdfghjklôň", "yxcvbnm"),
    "qwertz_hu": ("öüó", "qwertzuiopőú", "asdfghjkléáű", "íyxcvbnm"),
    "qwertz_sl": ("qwertzuiopšđ", "asdfghjklčćž", "yxcvbnm"),
    "azerty": ("azertyuiop", "qsdfghjklm", "wxcvbn"),
    "nordic_sv": ("qwertyuiopå", "asdfghjklöä", "zxcvbnm"),
    "nordic_da": ("qwertyuiopå", "asdfghjklæø", "zxcvbnm"),
    "greek": ("ςερτυθιοπ", "ασδφγηξκλ", "ζχψωβνμ"),
    "bulgarian": ("уеишщксдзц", "ьяаожгтнвм", "юйъэфхпрл"),
}
LANG_LAYOUT = {
    "en": "qwerty", "nl": "qwerty", "it": "qwerty", "pt": "qwerty", "pl": "qwerty", "ro": "qwerty", "ga": "qwerty",
    "mt": "qwerty", "lt": "qwerty", "lv": "qwerty", "et": "nordic_sv", "es": "qwerty_es", "de": "qwertz",
    "cs": "qwertz_cs", "sk": "qwertz_sk", "hu": "qwertz_hu", "sl": "qwertz_sl", "hr": "qwertz_sl", "fr": "azerty",
    "sv": "nordic_sv", "fi": "nordic_sv", "da": "nordic_da", "no": "nordic_da", "el": "greek", "bg": "bulgarian",
}


def _neighbours(rows: Sequence[str]) -> dict[str, str]:
    """Key -> adjacent keys (same row left / right, the rows above / below at about the same position)."""
    out: dict[str, set] = {}
    for r, row in enumerate(rows):
        for i, ch in enumerate(row):
            nb = out.setdefault(ch, set())
            for j in (i - 1, i + 1):
                if 0 <= j < len(row):
                    nb.add(row[j])
            for rr in (r - 1, r + 1):
                if 0 <= rr < len(rows):
                    other = rows[rr]
                    for j in (i - 1, i, i + 1):
                        if 0 <= j < len(other):
                            nb.add(other[j])
    return {k: "".join(sorted(v - {k})) for k, v in out.items()}


KEYBOARDS = {name: _neighbours(rows) for name, rows in LAYOUT_ROWS.items()}


def layout_of(lang: str) -> str:
    return LANG_LAYOUT.get((lang or "en").split("-")[0].lower(), "qwerty")


# --------------------------------------------------------------------------------------------- word lists

ABBREVIATIONS: dict[str, dict[str, str]] = {
    "en": {"please": "pls", "you": "u", "your": "ur", "thanks": "thx", "thank you": "ty", "because": "bc",
           "people": "ppl", "something": "smth", "tomorrow": "tmrw", "okay": "ok", "by the way": "btw",
           "to be honest": "tbh", "i don't know": "idk", "as soon as possible": "asap", "probably": "prob",
           "are": "r", "really": "rly", "message": "msg", "information": "info", "before": "b4"},
    "de": {"vielleicht": "vllt", "zum Beispiel": "zB", "und so weiter": "usw", "bitte": "bitte", "danke": "thx",
           "nicht": "nich", "habe": "hab", "eigentlich": "eig", "irgendwie": "irgendwie", "ich weiß nicht": "kp",
           "wahrscheinlich": "wahrsch", "Nachricht": "Nachr", "morgen": "morgn"},
    "fr": {"s'il vous plaît": "svp", "s'il te plaît": "stp", "beaucoup": "bcp", "aujourd'hui": "auj",
           "quelque chose": "qqch", "pourquoi": "pq", "parce que": "pcq", "je ne sais pas": "jsp", "merci": "mrc",
           "c'est": "c", "rendez-vous": "rdv", "toujours": "tjrs", "vous": "vs", "quelqu'un": "qqn"},
    "es": {"por favor": "porfa", "porque": "xq", "por qué": "xq", "también": "tb", "gracias": "grax", "que": "q",
           "de acuerdo": "dacuerdo", "mensaje": "msj", "fin de semana": "finde", "muy": "mui", "para": "pa"},
    "it": {"perché": "xké", "comunque": "cmq", "non": "nn", "che": "ke", "grazie": "grz", "per favore": "pf",
           "messaggio": "msg", "tutto": "tt", "sempre": "sempre", "qualcosa": "qlcs", "domani": "dmn"},
    "pt": {"você": "vc", "porque": "pq", "também": "tb", "obrigado": "obg", "obrigada": "obg", "por favor": "pfv",
           "beleza": "blz", "não": "n", "mensagem": "msg", "tudo": "td", "que": "q"},
    "nl": {"alsjeblieft": "aub", "bedankt": "thx", "ik weet het niet": "idk", "eigenlijk": "eig",
           "misschien": "miss", "trouwens": "btw", "even": "ff", "ongeveer": "ong"},
    "pl": {"proszę": "pls", "dzięki": "dzk", "nie wiem": "nw", "może": "moze", "wiadomość": "wiad",
           "w ogóle": "wgl", "przez": "prz", "jakby": "jakby", "chyba": "chyba"},
    "cs": {"prosím": "pls", "díky": "dik", "nevím": "nvm", "zprávu": "zpravu", "protože": "protoze",
           "taky": "tky", "teda": "teda"},
    "sv": {"tack": "tack", "kanske": "kanske", "förresten": "btw", "meddelande": "medd", "till exempel": "tex"},
    "da": {"tak": "tak", "måske": "mske", "for eksempel": "fx", "i øvrigt": "btw"},
    "no": {"takk": "tkk", "kanskje": "kanskje", "for eksempel": "f.eks", "forresten": "btw"},
    "fi": {"kiitos": "kiitti", "esimerkiksi": "esim", "ehkä": "ehk", "muuten": "btw"},
    "ro": {"mulțumesc": "mersi", "te rog": "pls", "poate": "poate", "pentru": "pt", "mesaj": "msj"},
    "hu": {"köszönöm": "köszi", "szerintem": "szerintem", "talán": "talan", "például": "pl", "mert": "mer"},
    "hr": {"hvala": "hvala", "molim te": "pls", "možda": "mozda", "zapravo": "zapravo"},
    "el": {"ευχαριστώ": "ευχαριστω", "παρακαλώ": "παρακαλω", "τίποτα": "τπτ"},
}

# phone-autocorrect real-word swaps (rare: they change the words, not the request)
AUTOCORRECT: dict[str, dict[str, str]] = {
    "en": {"their": "there", "there": "their", "your": "you're", "its": "it's", "it's": "its", "then": "than",
           "than": "then", "to": "too", "lose": "loose", "affect": "effect", "were": "where", "quiet": "quite",
           "advice": "advise", "accept": "except", "weather": "whether"},
    "de": {"dass": "das", "das": "dass", "seit": "seid", "seid": "seit", "wieder": "wider", "wird": "wirt",
           "Ende": "Enge"},
    "fr": {"à": "a", "où": "ou", "ces": "ses", "ses": "ces", "est": "et", "son": "sont", "on": "ont"},
    "es": {"sí": "si", "está": "esta", "él": "el", "tú": "tu", "más": "mas", "qué": "que", "haber": "a ver"},
    "it": {"è": "e", "sì": "si", "dà": "da", "c'è": "ce", "perché": "perche"},
    "nl": {"wordt": "word", "hun": "hen", "dat": "wat"},
    "pt": {"mas": "mais", "mais": "mas", "à": "a", "há": "a"},
}

# English words that leak into non-English chat (code switching, rare)
MIXED_EN: dict[str, dict[str, str]] = {
    "de": {"danke": "thanks", "Besprechung": "Meeting", "Entschuldigung": "sorry", "Rückmeldung": "Feedback",
           "okay": "ok", "Frist": "Deadline", "Aktualisierung": "Update"},
    "fr": {"merci": "thanks", "réunion": "meeting", "désolé": "sorry", "courriel": "mail", "retour": "feedback",
           "échéance": "deadline"},
    "es": {"gracias": "thanks", "reunión": "meeting", "perdón": "sorry", "correo": "email", "plazo": "deadline"},
    "it": {"grazie": "thanks", "riunione": "meeting", "scusa": "sorry", "scadenza": "deadline"},
    "nl": {"bedankt": "thanks", "vergadering": "meeting", "sorry": "sorry", "terugkoppeling": "feedback"},
    "pl": {"dzięki": "thx", "spotkanie": "meeting", "przepraszam": "sorry", "termin": "deadline"},
    "pt": {"obrigado": "thanks", "reunião": "meeting", "desculpa": "sorry", "prazo": "deadline"},
    "sv": {"tack": "thanks", "möte": "meeting", "förlåt": "sorry"},
    "cs": {"díky": "thx", "schůzka": "meeting", "promiň": "sorry"},
}

GERMAN_ASCII = {"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"}
_FOLD_SPECIAL = {"ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "æ": "ae", "Æ": "Ae", "đ": "d", "Đ": "D", "ß": "ss",
                 "ħ": "h", "Ħ": "H", "ı": "i"}
APOSTROPHE_EN = re.compile(r"\b(\w+)'(t|s|re|ve|ll|d|m)\b", re.I)

# --------------------------------------------------------------------------------------------- severities

# per-word letter-slip rate, and the probability of each text-level habit
SEVERITY: dict[str, dict[str, float]] = {
    "light": {"word_rate": 0.025, "lower_starts": 0.25, "all_lower": 0.03, "fold_diacritics": 0.10,
              "drop_final_punct": 0.35, "run_on": 0.05, "drop_commas": 0.10, "apostrophes": 0.15,
              "abbrev_rate": 0.0, "autocorrect_rate": 0.0, "mixed_rate": 0.0, "space_rate": 0.01,
              "glued_rate": 0.0, "double_marks": 0.03},
    "medium": {"word_rate": 0.06, "lower_starts": 0.6, "all_lower": 0.25, "fold_diacritics": 0.35,
               "drop_final_punct": 0.6, "run_on": 0.3, "drop_commas": 0.35, "apostrophes": 0.5,
               "abbrev_rate": 0.3, "autocorrect_rate": 0.03, "mixed_rate": 0.03, "space_rate": 0.03,
               "glued_rate": 0.005, "double_marks": 0.1},
    "heavy": {"word_rate": 0.12, "lower_starts": 0.9, "all_lower": 0.6, "fold_diacritics": 0.7,
              "drop_final_punct": 0.85, "run_on": 0.6, "drop_commas": 0.7, "apostrophes": 0.8,
              "abbrev_rate": 0.7, "autocorrect_rate": 0.08, "mixed_rate": 0.08, "space_rate": 0.05,
              "glued_rate": 0.015, "double_marks": 0.2},
}
LETTER_KINDS = ("keyboard", "keyboard", "transpose", "delete", "duplicate")

# --------------------------------------------------------------------------------------------- protection

_EXTRA_PROTECT = re.compile(
    r"\"[^\"\n]{1,200}\""                       # "double quoted"
    r"|“[^”\n]{1,200}”|„[^“”\n]{1,200}[“”]|«[^»\n]{1,200}»|‘[^’\n]{1,200}’"
    r"|(?<![\w])'[^'\n]{1,120}'(?![\w])"         # 'single quoted' (not apostrophes inside words)
    r"|</?[A-Za-z_][\w:-]*(?:\s[^<>]*)?/?>"      # <answer>, </answer>, <<title>> parts
    r"|<<[^<>\n]{1,120}>>"                       # <<title>>
    r"|\[[A-Z][A-Z_ ]{2,}\]"                     # [DONE] / [END USER REQUEST]
    r"|\b(?:P\.S\.|e\.g\.|i\.e\.)"               # markers checkers look for
    r"|\b(?=[\w-]*\d)(?=[\w-]*[^\W\d_])[\w-]+\b"   # codes mixing letters and digits (TP-90112, A4, COVID-19)
)
_LETTERS = re.compile(r"[^\W\d_]{2,}", re.UNICODE)


def merge_spans(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def protect_spans(text: str, protect: Sequence[str] = ()) -> list[tuple[int, int]]:
    """Spans of ``text`` no operation may touch: ``noise.protected_spans`` + quotes / tags / markers + every
    occurrence of each string in ``protect``."""
    spans = list(protected_spans(text))
    spans += [(m.start(), m.end()) for m in _EXTRA_PROTECT.finditer(text)]
    # all-caps acronyms, also inside a token (EU, TP in TP-90112); str.isupper is Unicode-aware
    spans += [(m.start(), m.end()) for m in _LETTERS.finditer(text) if m.group(0).isupper()]
    for p in protect:
        p = str(p or "")
        if len(p.strip()) < 1:
            continue
        start = 0
        while True:
            i = text.find(p, start)
            if i < 0:
                break
            spans.append((i, i + len(p)))
            start = i + max(1, len(p))
    return merge_spans(spans)


def _chunks(text: str, spans: Sequence[tuple[int, int]]) -> list[tuple[str, bool]]:
    """(piece, editable) pieces in order."""
    out, pos = [], 0
    for s, e in spans:
        if s > pos:
            out.append((text[pos:s], True))
        out.append((text[s:e], False))
        pos = max(pos, e)
    if pos < len(text):
        out.append((text[pos:], True))
    return out


# --------------------------------------------------------------------------------------------- operations


def fold_diacritics(text: str, lang: str = "en", german_ascii: bool = False) -> str:
    """Drop accents (``é`` -> ``e``, ``ł`` -> ``l``); German with ``german_ascii``: ``ä`` -> ``ae``, ``ß`` -> ``ss``.
    Greek / Cyrillic letters lose their accents but stay in their script."""
    if german_ascii:
        text = "".join(GERMAN_ASCII.get(ch, ch) for ch in text)
    out = []
    for ch in text:
        if ch in _FOLD_SPECIAL:
            out.append(_FOLD_SPECIAL[ch])
            continue
        d = unicodedata.normalize("NFD", ch)
        base = "".join(c for c in d if not unicodedata.combining(c))
        out.append(base if base else ch)
    return "".join(out)


def _letter_edit(word: str, kind: str, rng: random.Random, kb: Mapping[str, str]) -> str | None:
    n = len(word)
    if kind == "keyboard":
        cands = [i for i, ch in enumerate(word) if ch.lower() in kb]
        if not cands:
            return None
        i = rng.choice(cands)
        nb = rng.choice(kb[word[i].lower()])
        return word[:i] + (nb.upper() if word[i].isupper() else nb) + word[i + 1:]
    if n < 4 and kind != "duplicate":
        return None
    lo, hi = (1, n - 1) if n > 2 else (0, n)
    if hi <= lo:
        return None
    i = rng.randrange(lo, hi)
    if kind == "transpose":
        if i + 1 >= n or not (word[i].isalpha() and word[i + 1].isalpha()) or word[i] == word[i + 1]:
            return None
        return word[:i] + word[i + 1] + word[i] + word[i + 2:]
    if kind == "delete":
        return word[:i] + word[i + 1:]
    if kind == "duplicate":
        if n < 3:
            return None
        return word[: i + 1] + word[i] + word[i + 1:]
    return None


_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?", re.UNICODE)


def _phrase_sub(text: str, table: Mapping[str, str], rate: float, rng: random.Random, ops: Counter,
                name: str) -> str:
    """Replace whole words / phrases of ``table`` (case-insensitive, word boundaries) with probability ``rate``."""
    if rate <= 0 or not table:
        return text
    for src in sorted(table, key=len, reverse=True):
        dst = table[src]
        if dst == src:
            continue
        pat = re.compile(rf"(?<![\w']){re.escape(src)}(?![\w'])", re.I)

        def rep(m, dst=dst):
            if rng.random() >= rate:
                return m.group(0)
            ops[name] += 1
            g = m.group(0)
            keep_cap = name != "abbrev" and g[:1].isupper() and g[1:2].islower()
            return dst[:1].upper() + dst[1:] if keep_cap else dst
        text = pat.sub(rep, text)
    return text


def _free_ops(piece: str, lang: str, sev: Mapping[str, float], flags: Mapping[str, bool], rng: random.Random,
              kb: Mapping[str, str], ops: Counter, at_text_end: bool) -> str:
    """Every operation on one editable piece (no protected span inside)."""
    lg = (lang or "en").split("-")[0].lower()
    t = piece
    # chat register first (they match whole clean words)
    t = _phrase_sub(t, ABBREVIATIONS.get(lg, {}), sev["abbrev_rate"], rng, ops, "abbrev")
    t = _phrase_sub(t, AUTOCORRECT.get(lg, {}), sev["autocorrect_rate"], rng, ops, "autocorrect")
    t = _phrase_sub(t, MIXED_EN.get(lg, {}), sev["mixed_rate"], rng, ops, "mixed_lang")
    if flags.get("fold"):
        new = fold_diacritics(t, lg, german_ascii=flags.get("german_ascii", False))
        if new != t:
            ops["fold_diacritics"] += 1
            t = new
    if flags.get("apostrophes") and lg == "en":
        new = APOSTROPHE_EN.sub(lambda m: m.group(1) + m.group(2), t)
        if new != t:
            ops["apostrophes"] += 1
            t = new
    if flags.get("drop_commas"):
        new = re.sub(r",(?=\s)", "", t)
        if new != t:
            ops["drop_commas"] += 1
            t = new
    if flags.get("run_on"):
        # sentence ends inside the piece -> a run-on (". " -> " " or ", "), the next word lower-cased
        def ro(m):
            ops["run_on"] += 1
            return (", " if rng.random() < 0.5 else " ") + m.group(1).lower()
        t = re.sub(r"(?<=\w)[.;](?:\s+)([A-ZÀ-ÖØ-Þ])(?=[a-zß-ÿ])", ro, t)
    if flags.get("double_marks"):
        new = re.sub(r"([?!])(?=\s|$)", lambda m: m.group(1) * 2, t, count=1)
        if new != t:
            ops["double_marks"] += 1
            t = new
    # letter slips, spaces
    out, pos = [], 0
    for m in _WORD.finditer(t):
        out.append(t[pos:m.start()])
        w = m.group(0)
        if len(w) >= 2 and rng.random() < sev["word_rate"]:
            new = _letter_edit(w, rng.choice(LETTER_KINDS), rng, kb)
            if new and new != w:
                ops["letter"] += 1
                w = new
        out.append(w)
        pos = m.end()
    out.append(t[pos:])
    t = "".join(out)
    if sev["space_rate"] > 0:
        def sp(m):
            r = rng.random()
            if r < sev["space_rate"]:
                ops["double_space"] += 1
                return "  "
            if r < sev["space_rate"] + sev["glued_rate"] and m.start() > 0:
                ops["glued"] += 1
                return ""
            return m.group(0)
        t = re.sub(r"(?<=[^\W\d_]) (?=[^\W\d_])", sp, t)
        t = re.sub(r"(?<=[,.]) (?=[a-z])", lambda m: (ops.update(["missing_space"]) or "")
                   if rng.random() < sev["space_rate"] else m.group(0), t)
    if flags.get("all_lower"):
        new = t.lower()
        if new != t:
            ops["all_lower"] += 1
            t = new
    elif flags.get("lower_starts"):
        def ls(m):
            ops["lower_start"] += 1
            return m.group(1) + m.group(2).lower()
        t = re.sub(r"((?:^|[.!?]\s+))([A-ZÀ-ÖØ-ÞΑ-ΩА-Я])(?=[a-zß-ÿα-ωа-я])", ls, t)
        if lg == "en":
            new = re.sub(r"\bI\b(?!\.)", "i", t)
            if new != t:
                ops["lower_i"] += 1
                t = new
    if at_text_end and flags.get("drop_final_punct"):
        new = re.sub(r"[.!]\s*$", "", t) if rng.random() < 0.85 else re.sub(r"[.!?]\s*$", "", t)
        if new != t:
            ops["drop_final_punct"] += 1
            t = new
    return t


def typo_text(text: str, lang: str = "en", severity: str = "light", rng: random.Random | None = None,
              protect: Sequence[str] = ()) -> tuple[str, dict]:
    """Noise ``text`` as a user of ``lang`` typing at ``severity``. Returns (text, info) with ``info`` =
    ``{"severity", "lang", "layout", "ops": {op: count}, "changed"}``."""
    if severity not in SEVERITY:
        raise ValueError(f"severity must be one of {SEVERITIES}, got {severity!r}")
    rng = rng or random.Random()
    sev = SEVERITY[severity]
    lg = (lang or "en").split("-")[0].lower()
    layout = layout_of(lg)
    kb = KEYBOARDS[layout]
    info = {"severity": severity, "lang": lg, "layout": layout, "ops": {}, "changed": False}
    if not text or not text.strip():
        return text, info
    # text-level habits are drawn once (a user's style is consistent within a message)
    flags = {
        "all_lower": rng.random() < sev["all_lower"],
        "lower_starts": rng.random() < sev["lower_starts"],
        "fold": rng.random() < sev["fold_diacritics"],
        "german_ascii": lg == "de" and rng.random() < 0.5,
        "apostrophes": rng.random() < sev["apostrophes"],
        "drop_commas": rng.random() < sev["drop_commas"],
        "run_on": rng.random() < sev["run_on"],
        "double_marks": rng.random() < sev["double_marks"],
        "drop_final_punct": rng.random() < sev["drop_final_punct"],
    }
    ops: Counter = Counter()
    pieces = _chunks(text, protect_spans(text, protect))
    last_free = max((i for i, (_p, ok) in enumerate(pieces) if ok), default=-1)
    out = []
    for i, (p, ok) in enumerate(pieces):
        if not ok:
            out.append(p)
            continue
        at_end = i == last_free and i == len(pieces) - 1
        out.append(_free_ops(p, lg, sev, flags, rng, kb, ops, at_end))
    new = "".join(out)
    info["ops"] = dict(ops)
    info["changed"] = new != text
    return new, info


def pick_severity(mix: Mapping[str, float] | None, rng: random.Random) -> str:
    mix = {k: float(v) for k, v in dict(mix or DEFAULT_MIX).items() if float(v) > 0}
    if not mix:
        return "light"
    bad = sorted(set(mix) - set(SEVERITIES))
    if bad:
        raise ValueError(f"unknown severities {bad}; known {SEVERITIES}")
    x = rng.random() * sum(mix.values())
    for k in SEVERITIES:
        if k in mix:
            x -= mix[k]
            if x < 0:
                return k
    return [k for k in SEVERITIES if k in mix][-1]


__all__ = ["typo_text", "pick_severity", "fold_diacritics", "protect_spans", "layout_of", "SEVERITIES",
           "SEVERITY", "DEFAULT_MIX", "KEYBOARDS", "LANG_LAYOUT", "ABBREVIATIONS", "AUTOCORRECT", "MIXED_EN"]
