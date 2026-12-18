"""Shared pieces of the synthetic-data generators (docs/nucleus_hybrid_posttraining/synthetic_data.md).

* :class:`Teacher`: one OpenAI-compatible endpoint (``client.OpenAIClient``) with think on / off, a per-request
  seed (the test endpoint is deterministic without one and returns one choice per request), an optional
  reasoning effort, and token accounting per role (``Usage``).
* Records: every generator returns one record per attempted conversation, kept or not:
  ``{"id", "gen", "keep", "drop": [reasons], "rows": [conversation rows], "usage": {role: {prompt,
  completion}}, "meta": {...}}``. ``rows`` are in our conversation jsonl format (``{"id", "source", "messages",
  "meta"}``, assistant turns with ``reasoning_content``), the input of scripts/posttrain/anneal/
  build_chat_mask_data.py. Generated tokens per kept token = sum(usage) over ALL records / kept tokens.
* Filters shared by all generators: :func:`assistant_turn` (convert.normalize_assistant: unclosed reasoning,
  stray specials, model / lab names), :func:`loop_problems` (n-gram loops and repeated sentences in the VISIBLE
  answer only -- the hub's repetition filter on reasoning traces clipped STEM traces), :func:`lang_problems`
  (LID + the translate stage's per-language script whitelist), :func:`reasoning_lang_problems` (English
  reasoning: LID + no CJK / Cyrillic leak).
"""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import re
from typing import Any, Mapping, Sequence

from ..client import OpenAIClient, item_scope
from ..convert import Rejected, normalize_assistant, split_inline_reasoning
from ..lid import detect
from ..schema import stable_hash
from ..translate import LANG_NAMES, script_problems

# EU languages the stop-word LID covers (lid.STOPWORDS), used by the multilingual generators. Icelandic / Catalan
# etc. need the fastText model ($OELLM_LID_MODEL) before they can be checked.
EU_LANGS = ["bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "ga", "hr", "hu", "it", "lt", "lv", "mt", "nl",
            "no", "pl", "pt", "ro", "sk", "sl", "sv"]
# pairs the stop-word heuristic cannot tell apart on short texts (identical / near-identical function words)
LID_GROUPS = [{"da", "no", "nb", "nn"}, {"cs", "sk"}, {"hr", "sl", "sh", "bs", "sr"}]  # fastText "sh" = Serbo-Croatian


def lang_name(code: str) -> str:
    return {**LANG_NAMES, "en": "English", "no": "Norwegian", "is": "Icelandic"}.get(code, code)


# ------------------------------------------------------------------------------------------------ teacher

@dataclasses.dataclass
class Reply:
    content: str
    reasoning: str
    finish_reason: str
    usage: dict
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.finish_reason in ("stop", "eos", "end_turn", None, "")


class Usage:
    """Prompt / completion tokens per role of one conversation."""

    def __init__(self):
        self.d: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"prompt": 0, "completion": 0,
                                                                             "cached": 0})

    def add(self, role: str, usage: Mapping | None):
        u = usage or {}
        self.d[role]["prompt"] += int(u.get("prompt_tokens") or 0)
        self.d[role]["completion"] += int(u.get("completion_tokens") or 0)
        self.d[role]["cached"] += int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)

    def to_dict(self) -> dict:
        return {k: dict(v) for k, v in self.d.items()}


class Teacher:
    """A teacher endpoint. ``think_off`` / ``effort_key`` describe how the server switches thinking off and
    takes an effort level (test endpoint: chat_template_kwargs {"thinking": false}, top-level
    ``reasoning_effort``)."""

    def __init__(self, client: OpenAIClient, name: str = "teacher", sampling: Mapping | None = None,
                 extra_body: Mapping | None = None, think_off: Mapping | None = None,
                 effort_key: str = "reasoning_effort", seed_salt: int = 0, noise: Mapping | None = None):
        self.client = client
        self.name = name
        # typo noise on the user turns (noise.noise_conversation); empty = clean prompts
        self.noise = dict(noise or {})
        self.sampling = dict(sampling or {"temperature": 1.0, "top_p": 0.95, "max_tokens": 16384})
        self.extra_body = dict(extra_body or {})
        self.think_off = dict(think_off if think_off is not None else {"chat_template_kwargs": {"thinking": False}})
        self.effort_key = effort_key
        self.seed_salt = seed_salt

    @classmethod
    def from_config(cls, tcfg, **kw) -> "Teacher":
        """From a generate.TeacherConfig (synth_v0.yaml ``teachers:``)."""
        client = OpenAIClient(tcfg.base_urls, tcfg.model, max_concurrency=tcfg.max_concurrency,
                              timeout_s=tcfg.timeout_s, message_format=tcfg.message_format)
        extra = dict(tcfg.extra_body or {})
        return cls(client, tcfg.name, tcfg.sampling, extra, **kw)

    def seed(self, *key) -> int:
        return stable_hash(self.seed_salt, *key) % (2 ** 31 - 1)

    async def ask(self, messages: Sequence[Mapping], *, think: bool = True, key: Sequence = (),
                  effort: str | None = None, usage: Usage | None = None, role: str = "assistant",
                  **sampling) -> Reply:
        body = dict(self.extra_body)
        if not think:
            for k, v in self.think_off.items():
                body[k] = {**body.get(k, {}), **v} if isinstance(v, dict) else v
        if effort:
            body[self.effort_key] = effort
        samp = {**self.sampling, **{k: v for k, v in sampling.items() if v is not None}}
        samp["seed"] = self.seed(role, *key)
        msgs = [{"role": m["role"], "content": m.get("content") or ""} for m in messages]
        try:
            res = await self.client.chat(msgs, n=1, sampling=samp, extra_body=body)
        except Exception as e:  # noqa: BLE001 - a failed request is a dropped sample, not a crash
            return Reply("", "", "error", {}, error=f"{type(e).__name__}: {str(e)[:200]}")
        ch = res.choices[0] if res.choices else None
        if ch is None:
            return Reply("", "", "error", res.usage, error="no choice")
        content, reasoning = ch.content or "", ch.reasoning or ""
        if not reasoning and ("<think>" in content or "[THINK]" in content):
            reasoning, content, _closed = split_inline_reasoning(content)
        if usage is not None:
            usage.add(role, res.usage)
        return Reply(content, reasoning or "", ch.finish_reason or "", res.usage)

    async def ask_json(self, messages: Sequence[Mapping], *, key: Sequence = (), usage: Usage | None = None,
                       role: str = "aux", tries: int = 2, **kw) -> tuple[Any, Reply]:
        """A no-think request whose answer must contain one JSON value (object or list)."""
        rep = None
        for t in range(tries):
            rep = await self.ask(messages, think=False, key=(*key, "json", t), usage=usage, role=role, **kw)
            val = parse_json(rep.content)
            if val is not None:
                return val, rep
        return None, rep


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json(text: str) -> Any:
    """The first JSON object / list in ``text`` (fenced or bare), else None."""
    if not text:
        return None
    cands = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for c in cands:
        c = c.strip()
        pairs = sorted((("{", "}"), ("[", "]")), key=lambda p: c.find(p[0]) if c.find(p[0]) != -1 else len(c))
        for open_, close in pairs:
            i, j = c.find(open_), c.rfind(close)
            if i != -1 and j > i:
                try:
                    return json.loads(c[i:j + 1])
                except json.JSONDecodeError:
                    continue
    return None


async def gather_limited(coros, limit: int):
    """asyncio.gather with at most ``limit`` coroutines in flight (keeps order)."""
    sem = asyncio.Semaphore(limit)

    async def one(c):
        async with sem:
            item_scope()          # per coroutine (= item): transport failures taint its record (TransportGuard)
            return await c

    return await asyncio.gather(*(one(c) for c in coros))


# ------------------------------------------------------------------------------------------------ rows

def message(role: str, content: str, reasoning: str | None = None) -> dict:
    return {"role": role, "content": content, "reasoning_content": reasoning or None, "tool_calls": None,
            "tools": None}


def assistant_turn(rep: Reply, prompt_text: str = "", think: bool = True, stats: dict | None = None) -> dict:
    """Reply -> normalized assistant message; raises Rejected (convert.normalize_assistant + mode checks)."""
    if rep.error:
        raise Rejected("request_error")
    if rep.finish_reason == "length":
        raise Rejected("length")
    m = normalize_assistant(rep.content, rep.reasoning or None, None, prompt_text,
                            mode="think" if think else "nothink", identity="drop", stats=stats)
    if think and not (m.get("reasoning_content") or "").strip():
        raise Rejected("no_reasoning")
    return m


def record(gen: str, rid: str, rows: Sequence[dict] | dict | None, drop: Sequence[str], usage: Usage,
           **meta) -> dict:
    """One attempted item -> record. ``rows``: the conversation row(s) it yields (several for the level
    generator). A dropped record keeps the rows it built (``keep: false``: the REJECTED rows, the same schema as a
    record a post-generation step dropped) and its usage (it counts in the cost). Every consumer reads rows of kept
    records only (export, stats, mask build); the rejected rows feed ``synthgen.revise.ReviseStep`` and the
    preference pairs (``synthgen.pairs``, revise_and_pairs.md §3)."""
    drop = sorted(set(drop))
    rows = [rows] if isinstance(rows, dict) else list(rows or [])
    keep = (bool(rows) or meta.get("task") is not None) and not drop   # problem synthesis: RL task, maybe no row
    return {"id": rid, "gen": gen, "keep": keep, "drop": drop, "rows": rows,
            "usage": usage.to_dict(), "meta": meta}


def conv_row(rid: str, source: str, messages: list[dict], group_id: str | None = None, **meta) -> dict:
    """A conversation row. ``group_id`` (top level, read by build_chat_mask_data.py -> .docgroup.npz): genuinely
    related conversations only (follow-up sessions, one workspace / persona, several chats on one document) --
    never variants of the same prompt or answer (level variants, regenerations): with attention across a group
    the model could copy the answer from a neighbour (anneal_packing.md)."""
    row = {"id": rid, "source": source, "messages": messages, "meta": meta}
    if group_id is not None:
        row["group_id"] = group_id
    return row


# ------------------------------------------------------------------------------------------------ filters

_WORDS = re.compile(r"\w+", re.UNICODE)


def ngram_loop(text: str, n: int = 24, max_repeats: int = 2) -> bool:
    """Some n-word sequence occurs more than ``max_repeats`` times (a Rep24-style loop)."""
    w = [x.lower() for x in _WORDS.findall(text)]
    if len(w) < n * (max_repeats + 1):
        return False
    c = collections.Counter(tuple(w[i:i + n]) for i in range(0, len(w) - n + 1))
    return max(c.values()) > max_repeats


def repeated_units(text: str, min_chars: int = 20) -> int:
    units = [u.strip() for u in re.split(r"\n|(?<=[.!?])\s+", text) if len(u.strip()) >= min_chars]
    return max(collections.Counter(units).values()) if units else 0


def loop_problems(answer: str, n: int = 24, max_repeats: int = 2, max_unit_repeats: int = 3) -> list[str]:
    p = []
    if ngram_loop(answer, n, max_repeats):
        p.append("loop")
    if repeated_units(answer) > max_unit_repeats:
        p.append("repeated_text")
    return p


def same_lang(got: str, want: str) -> bool:
    return got == want or any({got, want} <= g for g in LID_GROUPS)


_STRIP_FOR_LID = re.compile(r"```.*?```|`[^`]*`|\$\$.*?\$\$|\$[^$]*\$|https?://\S+", re.S)


def lang_problems(text: str, lang: str, source: str = "", min_conf: float = 0.0, check_script: bool = True
                  ) -> list[str]:
    """The answer is not in ``lang`` (LID on prose without code / math / URLs) or breaks the script whitelist."""
    prose = _STRIP_FOR_LID.sub(" ", text)
    if len(prose.split()) < 4:
        return []                                       # too short to judge (a number, a name)
    got, conf, _ = detect(prose)
    p = []
    if not same_lang(got, lang) or conf < min_conf:
        p.append(f"lang:{got}")
    if check_script and lang != "en":
        p += [f"script:{x}" for x in script_problems(prose, lang, source)[:1]]
    return p


_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")
_CYR = re.compile(r"[Ѐ-ӿ]")


def reasoning_lang_problems(reasoning: str, allow_cyrillic: bool = False) -> list[str]:
    """English reasoning expected: LID en and no CJK (and no Cyrillic unless the prompt has it)."""
    p = []
    if _CJK.search(reasoning):
        p.append("reasoning_cjk")
    if not allow_cyrillic and len(_CYR.findall(reasoning)) > 20:
        p.append("reasoning_cyrillic")
    prose = _STRIP_FOR_LID.sub(" ", reasoning)
    if len(prose.split()) >= 20:
        got, _conf, _ = detect(prose)
        if got != "en":
            p.append(f"reasoning_lang:{got}")
    return p


def visible(m: Mapping) -> str:
    return m.get("content") or ""


def check_assistant(rep: Reply, prompt_text: str, think: bool, lang: str | None = None,
                    source_text: str = "") -> tuple[dict | None, list[str]]:
    """assistant_turn + loop + language checks -> (message or None, problems)."""
    try:
        m = assistant_turn(rep, prompt_text, think)
    except Rejected as e:
        return None, [str(e).split(":")[0].replace(" ", "_")]
    p = loop_problems(visible(m))
    if lang:
        p += lang_problems(visible(m), lang, source_text)
    return m, p


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4) if text else 0


def conversation_text(messages: Sequence[Mapping]) -> str:
    return "\n".join((m.get("reasoning_content") or "") + (m.get("content") or "") for m in messages)


# ------------------------------------------------------------------------------------------------ items

def prompt_of(item: Mapping) -> str:
    """The first user message of an item (``prompt`` or ``messages``)."""
    if item.get("prompt"):
        return str(item["prompt"])
    for m in item.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def prompt_lang(text: str, allowed: Sequence[str] = ("en", *EU_LANGS), min_conf: float = 0.3) -> str | None:
    """The prompt's language if the LID can check it (en + EU_LANGS at confidence >= min_conf), else None."""
    prose = _STRIP_FOR_LID.sub(" ", text)
    if len(prose.split()) < 3:
        return None
    got, conf, backend = detect(prose)
    if backend != "fasttext":
        min_conf = 0.0          # the stop-word heuristic's confidence is not a probability (weak on short text)
    return got if got in allowed and conf >= min_conf else None


async def run_items(items: Sequence[Mapping], n: int | None, skip: set, concurrency: int, on_record, fn,
                    id_of=lambda it: it["id"]) -> list[dict]:
    """fn(item) -> record for the first ``n`` items whose id is not in ``skip``; on_record(rec) as each ends."""
    todo = [it for it in items if id_of(it) not in skip][: n or None]

    async def one(it):
        try:
            rec = await fn(it)
        except Exception as e:  # noqa: BLE001 - one broken item (a checker crash) must not lose the run
            rec = record("error", str(id_of(it)), None, [f"exception:{type(e).__name__}"], Usage(),
                         error=str(e)[:300])
        if on_record and rec is not None:
            on_record(rec)
        return rec

    return [r for r in await gather_limited([one(it) for it in todo], max(1, concurrency)) if r is not None]


# a steering note given to the teacher must not leak into the trained reasoning (the row has no such note)
_NOTE_LEAK = re.compile(
    r"system (?:prompt|message|note|instruction)|(?:the|my) (?:instructions?|note|guidelines?|polic(?:y|ies)) "
    r"(?:say|says|said|tell|tells|ask|asks|require|requires|state|states)|reasoning budget|budget is (?:low|high)|"
    r"(?:asked|told|instructed) to think in english|(?:must|should|need to|have to) think in english|"
    r"think(?:ing)? (?:in|entirely in) english as (?:instructed|requested)", re.I)


def note_leak_problems(reasoning: str) -> list[str]:
    return ["note_leak"] if _NOTE_LEAK.search(reasoning or "") else []
