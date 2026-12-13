"""Post-translation of selected English traces into target languages.

What is translated (``TranslateConfig``):
* always: the user prompt(s) and the final answer(s) (assistant ``content``);
* reasoning: ``reasoning: keep`` (the think block stays English), ``translate``, or ``fraction``
  (default; translate the reasoning of a seeded ``reasoning_fraction`` of the traces, default 0.05:
  the hub review, docs/nucleus_hybrid_posttraining/posttraining_hub_review.md §4.6, found English
  reasoning + native answers best and translated reasoning its worst source -> 0-10 %, ablate 0 / 25 %).
  A row with English reasoning is a BRIDGE row (EU prompt -> English <think> -> EU answer), the format
  that taught the hub's model to answer in the prompt language; ``meta.translation.format`` records
  ``bridge`` / ``native`` (translated reasoning) / ``no_think`` (no reasoning). ``bridge_note`` (off by
  default) appends one English sentence naming the answer language to the English reasoning.
* never: system prompts with tool schemas, tool calls, tool results (real tool output).

Protected spans are replaced by placeholders ``⟦P<n>⟧`` before translation and restored
afterwards, so they come back byte-identical: fenced code blocks, inline code, LaTeX
(``$$..$$``, ``\\[..\\]``, ``\\(..\\)``, ``$..$``, ``\\begin{..}..\\end{..}``, ``\\boxed{..}``),
``<tool_call>`` / ``<tool_response>`` / ``<answer>`` blocks, URLs, e-mail addresses, file
paths, and numbers (``protect_numbers``). Long texts are translated in paragraph chunks.

Validation per translated trace (all must pass, else the translation is dropped and counted):
1. every placeholder comes back exactly once (=> protected spans identical);
2. the verifier still accepts the translated final answer (math / answer / code specs; IF
   constraints are language-specific -> ``if`` is not in the default domains);
3. language ID of the translated prose (placeholders removed) == the target language;
4. length ratio translated / source prose within ``length_ratio`` (per-language bounds can be
   given), catching truncation and run-on output;
4b. per-language Unicode script whitelist (``script_check``, outside protected spans): every letter
   of the translated prose is in the target language's script (Latin / Greek / Cyrillic) or in a script
   the source prose already had; no word mixes two scripts unless the source has that word (the
   mid-word slips document-level LID misses); Latin letters with diacritics outside the language's
   alphabet and absent from the source are allowed up to ``max_foreign_letters``;
5. optional back-translation: the text translated back into English, chrF (character 6-gram
   F-score) against the source prose; ``min_backtranslation_chrf`` to filter, recorded always.
Manual spot check: rows in ``spot_check_languages`` (default ga, mt, is, et: the hub found Irish
synthetic data gibberish) get ``meta.translation.spot_check = true`` for a seeded
``spot_check_fraction`` (default 0.02, at least the first row per language and run), to be read by a
native speaker before the set enters a mix.
"""

from __future__ import annotations

import asyncio
import dataclasses
import random
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from .lid import detect
from .schema import stable_hash

LANG_NAMES = {
    "bg": "Bulgarian", "cs": "Czech", "da": "Danish", "de": "German", "el": "Greek", "en": "English",
    "es": "Spanish", "et": "Estonian", "fi": "Finnish", "fr": "French", "ga": "Irish", "hr": "Croatian",
    "hu": "Hungarian", "it": "Italian", "lt": "Lithuanian", "lv": "Latvian", "mt": "Maltese",
    "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "sk": "Slovak",
    "sl": "Slovenian", "sv": "Swedish", "no": "Norwegian", "ca": "Catalan", "eu": "Basque",
    "gl": "Galician", "uk": "Ukrainian", "tr": "Turkish", "is": "Icelandic",
}

# Script whitelist: the script(s) of each language; Latin-script languages also list the letters with
# diacritics of their alphabet (lowercase). Greek / Cyrillic text may contain Latin (names, acronyms).
NON_LATIN = {"el": {"GREEK"}, "bg": {"CYRILLIC"}, "uk": {"CYRILLIC"}}
LATIN_LETTERS = {
    "de": "äöüß", "fr": "àâæçéèêëîïôœùûüÿ", "es": "áéíñóúü", "it": "àèéìíîòóùú", "pt": "áâãàçéêíóôõú",
    "nl": "áàéèëïíóöúü", "pl": "ąćęłńóśźż", "cs": "áčďéěíňóřšťúůýž", "sk": "áäčďéíĺľňóôŕšťúýž",
    "sv": "åäöé", "da": "æøåé", "no": "æøåéèóòâô", "fi": "äöåšž", "ro": "ăâîșțşţ", "hu": "áéíóöőúüű",
    "hr": "čćđšž", "sl": "čšžćđ", "lt": "ąčęėįšųūž", "lv": "āčēģīķļņšūž", "et": "äöõüšž",
    "ga": "áéíóú", "mt": "ċġħżàèìòù", "is": "áðéíóúýþæö", "ca": "àçèéíïòóúü", "eu": "ñ",
    "gl": "áéíñóú", "tr": "çğıöşü", "en": "",
}


def _script(ch: str) -> str:
    name = unicodedata.name(ch, "")
    return name.split(" ")[0] if name else "UNKNOWN"


def script_problems(text: str, lang: str, source: str = "", max_foreign_letters: int = 2) -> list[str]:
    """Script-whitelist violations of translated prose ``text`` in ``lang`` (relative to ``source``)."""
    allowed = set(NON_LATIN.get(lang, {"LATIN"})) | {"LATIN"}
    src_scripts = {_script(c) for c in source if c.isalpha()}
    src_words = set(re.findall(r"\w+", source))
    src_letters = {c.lower() for c in source if c.isalpha()}
    problems, foreign = [], Counter()
    for w in re.findall(r"\w+", text):
        scripts = {_script(c) for c in w if c.isalpha()}
        bad = scripts - allowed - src_scripts
        if bad:
            problems.append(f"script {sorted(bad)[0]} in {w[:20]!r}")
        elif len(scripts) > 1 and w not in src_words:
            problems.append(f"mixed scripts in {w[:20]!r}")
        if lang in LATIN_LETTERS:
            for c in w.lower():
                if c.isalpha() and not c.isascii() and _script(c) == "LATIN" and c not in LATIN_LETTERS[lang] \
                        and c not in src_letters:
                    foreign[c] += 1
    if sum(foreign.values()) > max_foreign_letters:
        problems.append("foreign letters " + "".join(sorted(foreign)))
    return problems

_PROTECT = [
    ("code_fence", r"```.*?```"),
    ("tool_call", r"<tool_call>.*?</tool_call>"),
    ("tool_response", r"<tool_response>.*?</tool_response>"),
    ("answer_tag", r"<answer>.*?</answer>"),
    ("latex_env", r"\\begin\{([a-zA-Z*]+)\}.*?\\end\{\1\}"),
    ("display_math", r"\$\$.*?\$\$|\\\[.*?\\\]"),
    ("inline_paren", r"\\\(.*?\\\)"),
    ("inline_math", r"(?<![\\$\w])\$(?=\S)(?:[^$\n]|\\\$){1,400}?(?<=\S)\$(?!\d)"),
    ("inline_code", r"`[^`\n]{1,300}`"),
    ("url", r"(?:https?|ftp)://[^\s<>()\"']+[^\s<>()\"'.,;:!?]"),
    ("email", r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    ("path", r"(?<![\w/])(?:\.{0,2}/)?(?:[\w.-]+/)+[\w.-]+\.\w{1,8}\b"),
]
_NUMBER = r"(?<![\w⟦])[-+]?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?%?(?![\w⟧])"
_PH = re.compile(r"⟦P(\d+)⟧")


def _boxed_spans(text: str) -> list[tuple[int, int]]:
    out = []
    for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text):
        depth, i = 0, m.end() - 1
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    out.append((m.start(), i + 1))
                    break
            i += 1
    return out


def protect(text: str, protect_numbers: bool = True) -> tuple[str, list[str]]:
    """Replace protected spans by ⟦P<n>⟧; returns (masked text, spans)."""
    spans: list[tuple[int, int]] = []

    def free(a, b):
        return all(b <= s or a >= e for s, e in spans)
    for a, b in _boxed_spans(text):
        if free(a, b):
            spans.append((a, b))
    pats = list(_PROTECT) + ([("number", _NUMBER)] if protect_numbers else [])
    for _name, pat in pats:
        for m in re.finditer(pat, text, re.S):
            if free(m.start(), m.end()):
                spans.append((m.start(), m.end()))
    spans.sort()
    out, saved, pos = [], [], 0
    for a, b in spans:
        out.append(text[pos:a])
        out.append(f"⟦P{len(saved)}⟧")
        saved.append(text[a:b])
        pos = b
    out.append(text[pos:])
    return "".join(out), saved


def restore(text: str, saved: Sequence[str]) -> tuple[str, list[str]]:
    """Put the spans back; returns (text, problems)."""
    found = Counter(int(m.group(1)) for m in _PH.finditer(text))
    problems = []
    for i in range(len(saved)):
        if found.get(i, 0) != 1:
            problems.append(f"placeholder P{i} x{found.get(i, 0)}")
    extra = [i for i in found if i >= len(saved)]
    if extra:
        problems.append(f"unknown placeholders {extra[:3]}")
    return _PH.sub(lambda m: saved[int(m.group(1))] if int(m.group(1)) < len(saved) else m.group(0), text), problems


def prose(text: str) -> str:
    """Text with placeholders removed (for LID, ratios, chrF)."""
    return re.sub(r"\s+", " ", _PH.sub(" ", text)).strip()


def chunks(text: str, max_chars: int = 6000) -> list[str]:
    """Split at blank lines into pieces of at most max_chars (placeholders never split)."""
    if len(text) <= max_chars:
        return [text]
    paras = re.split(r"(\n\s*\n)", text)
    out, cur = [], ""
    for p in paras:
        if len(cur) + len(p) > max_chars and cur.strip():
            out.append(cur)
            cur = ""
        cur += p
    if cur:
        out.append(cur)
    return out


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    """Character n-gram F-score (chrF, whitespace removed), 0..100."""
    h, r = re.sub(r"\s+", "", hyp), re.sub(r"\s+", "", ref)
    if not h or not r:
        return 0.0
    precs, recs = [], []
    for k in range(1, n + 1):
        hc = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        if not hc or not rc:
            continue
        overlap = sum((hc & rc).values())
        precs.append(overlap / sum(hc.values()))
        recs.append(overlap / sum(rc.values()))
    if not precs:
        return 0.0
    p, rr = sum(precs) / len(precs), sum(recs) / len(recs)
    if p + rr == 0:
        return 0.0
    return 100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr)


SYSTEM_PROMPT = (
    "You are a professional translator. Translate the user's text from English into {lang}. "
    "Rules: translate faithfully and completely, keep the meaning, tone and formatting (Markdown, "
    "line breaks, lists); keep every placeholder of the form ⟦P0⟧, ⟦P1⟧, ... exactly as it is, "
    "unchanged and in a sensible position; do not translate code, formulas or names inside them; "
    "do not add explanations or notes. Output only the translation."
)


@dataclasses.dataclass
class TranslateConfig:
    languages: list[str] = dataclasses.field(default_factory=lambda: ["de", "fr", "es", "it", "pl", "nl"])
    domains: list[str] = dataclasses.field(default_factory=lambda: ["math", "code", "science", "chat", "qa", "tool"])
    reasoning: str = "fraction"  # keep | translate | fraction
    reasoning_fraction: float = 0.05  # 0-10 % in-language reasoning (hub review §4.6); ablate 0 / 0.25
    bridge_note: bool = False  # append "The user wrote in <lang>, so I answer in <lang>." to English reasoning
    script_check: bool = True
    max_foreign_letters: int = 2
    spot_check_languages: list[str] = dataclasses.field(default_factory=lambda: ["ga", "mt", "is", "et"])
    spot_check_fraction: float = 0.02
    protect_numbers: bool = True
    max_chunk_chars: int = 6000
    length_ratio: tuple[float, float] = (0.5, 2.2)
    min_lid_conf: float = 0.3
    backtranslate: bool = False
    min_backtranslation_chrf: float | None = None
    sampling: dict = dataclasses.field(default_factory=lambda: {"temperature": 0.0, "max_tokens": 8192})
    extra_body: dict = dataclasses.field(default_factory=dict)
    max_retries: int = 1
    seed: int = 0

    @classmethod
    def from_dict(cls, d: Mapping | None) -> "TranslateConfig":
        d = dict(d or {})
        if "length_ratio" in d:
            d["length_ratio"] = tuple(d["length_ratio"])
        return cls(**d)


class TranslationError(ValueError):
    pass


async def translate_text(client, text: str, lang: str, cfg: TranslateConfig, src_lang: str = "en") -> tuple[str, dict]:
    """Masked chunked translation of one text; returns (translated text, info). Raises
    TranslationError when placeholders do not survive (after retries)."""
    if not text.strip():
        return text, {}
    masked, saved = protect(text, cfg.protect_numbers)
    if not prose(masked):  # nothing to translate (all code / math)
        return text, {"spans": len(saved), "skipped": "no prose"}
    sys_prompt = SYSTEM_PROMPT.format(lang=LANG_NAMES.get(lang, lang))
    if src_lang != "en":
        sys_prompt = sys_prompt.replace("from English", f"from {LANG_NAMES.get(src_lang, src_lang)}")
    pieces = []
    for ch in chunks(masked, cfg.max_chunk_chars):
        lead = ch[: len(ch) - len(ch.lstrip())]
        trail = ch[len(ch.rstrip()):]
        body = ch.strip()
        if not body:
            pieces.append(ch)
            continue
        want = Counter(_PH.findall(body))
        for attempt in range(cfg.max_retries + 1):
            res = await client.chat([{"role": "system", "content": sys_prompt}, {"role": "user", "content": body}],
                                    n=1, sampling=cfg.sampling, extra_body=cfg.extra_body)
            ch_out = res.choices[0]
            out = ch_out.content.strip()
            if ch_out.finish_reason == "length":
                out = ""
            if Counter(_PH.findall(out)) == want and out:
                break
        else:
            raise TranslationError("placeholders lost in translation")
        pieces.append(lead + out + trail)
    joined = "".join(pieces)
    restored, problems = restore(joined, saved)
    if problems:
        raise TranslationError("; ".join(problems[:3]))
    return restored, {"spans": len(saved), "chunks": len(pieces), "src_prose": prose(masked),
                      "out_prose": prose(_PH.sub(" ", joined))}


async def _verify_translated(trace_meta: Mapping, verifier: Mapping | None, answer: str) -> bool | None:
    if not verifier or verifier.get("type") in ("ifeval", "calls", "fs_state", "command", "composite"):
        return None
    if verifier.get("type") == "code":
        from oellm_autoexp.rl.rewards.code_tests import extract_code

        return None if extract_code(answer) is None else True  # code blocks are protected spans
    from oellm_autoexp.rl.rewards import compute_reward

    r, _ = await compute_reward(verifier, visible=answer, finish_reason="stop", think_closed=True)
    return float(r) >= float(verifier.get("correct_threshold", 1.0)) - 1e-9


async def translate_row(row: Mapping[str, Any], lang: str, client, cfg: TranslateConfig,
                        verifier: Mapping | None = None) -> dict:
    """Translate one SFT row (convert.to_sft_row output). Returns the new row with
    ``meta.translation`` = {lang, reasoning_translated, checks}; raises TranslationError."""
    msgs = [dict(m) for m in row["messages"]]
    do_reasoning = cfg.reasoning == "translate" or (
        cfg.reasoning == "fraction"
        and random.Random(stable_hash(cfg.seed, row["id"], lang)).random() < cfg.reasoning_fraction)
    src_prose, out_prose = [], []
    info_all = []
    for m in msgs:
        if m["role"] == "user" or (m["role"] == "assistant" and m.get("content")):
            new, info = await translate_text(client, m["content"], lang, cfg)
            m["content"] = new
            info_all.append(info)
        if m["role"] == "assistant" and do_reasoning and m.get("reasoning_content"):
            new, info = await translate_text(client, m["reasoning_content"], lang, cfg)
            m["reasoning_content"] = new
            info_all.append(info)
    has_reasoning = any(m["role"] == "assistant" and m.get("reasoning_content") for m in msgs)
    fmt = "no_think" if not has_reasoning else ("native" if do_reasoning else "bridge")
    if fmt == "bridge" and cfg.bridge_note:
        name = LANG_NAMES.get(lang, lang)
        for m in msgs:
            if m["role"] == "assistant" and m.get("reasoning_content"):
                m["reasoning_content"] = (m["reasoning_content"].rstrip()
                                          + f"\n\nThe user wrote in {name}, so I will answer in {name}.")
    for info in info_all:
        src_prose.append(info.get("src_prose", ""))
        out_prose.append(info.get("out_prose", ""))
    src_p, out_p = " ".join(p for p in src_prose if p), " ".join(p for p in out_prose if p)
    checks: dict[str, Any] = {}
    final = next((m["content"] for m in reversed(msgs) if m["role"] == "assistant"), "")
    ok_v = await _verify_translated(row.get("meta", {}), verifier, final)
    checks["verifier"] = ok_v
    if ok_v is False:
        raise TranslationError("verifier rejects the translated answer")
    if out_p:
        lid, conf, backend = detect(out_p)
        checks["lid"] = {"lang": lid, "conf": conf, "backend": backend}
        if lid != lang and not (lang == "no" and lid in ("nb", "nn", "da")) or conf < cfg.min_lid_conf:
            raise TranslationError(f"language id {lid} ({conf:.2f}) != {lang}")
        ratio = len(out_p) / max(1, len(src_p))
        checks["length_ratio"] = round(ratio, 3)
        lo, hi = cfg.length_ratio
        if not lo <= ratio <= hi:
            raise TranslationError(f"length ratio {ratio:.2f} outside [{lo}, {hi}]")
        if cfg.script_check:
            bad = script_problems(out_p, lang, src_p, cfg.max_foreign_letters)
            checks["script"] = bad[:3]
            if bad:
                raise TranslationError(f"script whitelist: {bad[0]}")
    if cfg.backtranslate and out_p:
        back, _ = await translate_text(client, out_p, "en", dataclasses.replace(cfg, protect_numbers=True), src_lang=lang)
        score = chrf(back, src_p)
        checks["backtranslation_chrf"] = round(score, 1)
        if cfg.min_backtranslation_chrf is not None and score < cfg.min_backtranslation_chrf:
            raise TranslationError(f"back-translation chrF {score:.1f} < {cfg.min_backtranslation_chrf}")
    meta = dict(row.get("meta", {}))
    spot = lang in cfg.spot_check_languages and \
        random.Random(stable_hash(cfg.seed, row["id"], lang, "spot")).random() < cfg.spot_check_fraction
    meta["translation"] = {"lang": lang, "from": "en", "reasoning_translated": do_reasoning, "format": fmt,
                           "spot_check": spot, "checks": checks}
    meta["language"] = lang
    return {"id": f"{row['id']}:{lang}", "source": f"{row.get('source', 'traces')}_{lang}", "messages": msgs,
            "meta": meta}


async def translate_rows(rows: Sequence[Mapping], client, cfg: TranslateConfig,
                         verifiers: Mapping[str, Mapping] | None = None, concurrency: int = 64
                         ) -> tuple[list[dict], dict]:
    """All rows x languages (rows whose domain is not in cfg.domains are skipped)."""
    sem = asyncio.Semaphore(concurrency)
    stats: dict[str, Any] = defaultdict(int)
    reasons: Counter = Counter()

    async def one(row, lang):
        async with sem:
            try:
                return await translate_row(row, lang, client, cfg, (verifiers or {}).get(row.get("meta", {}).get("item_id")))
            except TranslationError as e:
                reasons[str(e).split(" (")[0][:60]] += 1
                stats[f"failed_{lang}"] += 1
                return None
            except Exception as e:  # server errors: count, keep going
                reasons[f"error {type(e).__name__}"] += 1
                stats[f"failed_{lang}"] += 1
                return None
    jobs = []
    for row in rows:
        if row.get("meta", {}).get("domain") not in cfg.domains:
            stats["skipped_domain"] += 1
            continue
        for lang in cfg.languages:
            jobs.append(one(row, lang))
    out = [r for r in await asyncio.gather(*jobs) if r is not None]
    first_spot: set = set()
    for r in out:
        lang = r["meta"]["language"]
        stats[f"ok_{lang}"] += 1
        tr = r["meta"]["translation"]
        stats[f"format_{tr['format']}"] += 1
        if lang in cfg.spot_check_languages and lang not in first_spot:  # at least one per language and run
            first_spot.add(lang)
            tr["spot_check"] = True
        if tr["spot_check"]:
            stats[f"spot_check_{lang}"] += 1
    stats["reasons"] = dict(reasons)
    return out, dict(stats)
