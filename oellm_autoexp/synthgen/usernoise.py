"""Typo noise on USER turns for synthgen: generation-time (wave 2+) and export-time (wave 1) (mt_noise_intent.md §2).

The noise model is ``traces/typos.py`` (language-aware keyboard slips, missing diacritics / capitals /
punctuation, chat abbreviations, rare autocorrect swaps, severity light / medium / heavy).

* **Generation time** (:class:`UserNoiseConfig` on a task, ``TaskConfig.user_noise``; default off): a native
  generator that writes or plays user turns (spec prompts after writing, session-family user turns, mtif follow-ups,
  the behaviour and intent families) noises them BEFORE the teacher sees them, so the teacher's answer handles the
  typos itself. The clean text is kept in ``meta.user_noise.clean`` for :class:`MisreadCheckStep`.
* **Export time** (:class:`NoiseStep`, records scope, in ``task.steps``): noises the user turns of rows that were
  generated clean. The ideal answer to a typo'd prompt is the same answer, so the rows stay valid, except where the
  answer depends on the exact user text; those spans are protected or the row is skipped:
  - strings that IF checkers compare verbatim (keywords, phrases, markers) and quoted strings;
  - word n-grams the assistant's answer or reasoning repeats from the user turn (quotes, rewrites, extractions);
  - code, numbers, paths, URLs, identifiers, math, tags (``typos.protect_spans``);
  - skipped rows: constraint types that re-read the prompt (``repeat_prompt``, official ids with ``prompt``), spec
    tasks whose answer IS the user's text corrected or transformed (proofread / rewrite / translate ...), user turns
    under ``min_words`` words, rows already noised (the wave-1 ``chat`` path, ``meta.noise.applied``).

Both are deterministic: the gate (share), the severity and every edit are hashes of (salt, record key, turn).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from compoconf import ConfigInterface, register

from oellm_autoexp.traces.schema import stable_hash
from oellm_autoexp.traces.typos import DEFAULT_MIX, SEVERITIES, pick_severity, typo_text

from .record import DropReason, Record
from .steps import BaseStep, _judge_by_family

# spec tasks (spec_taxonomy_v1 ``tasks``) whose answer is the user's own text corrected / transformed: typos would
# change the right answer
SKIP_SPEC_TASKS = ("proofread", "rewrite", "translate_explain", "extract", "data_table", "fact_check")
# constraint types whose check depends on the exact prompt text
SKIP_CONSTRAINTS = ("repeat_prompt",)
# constraint fields whose values a checker compares verbatim
VERBATIM_FIELDS = ("keywords", "keyword", "phrase", "marker", "keyword1", "keyword2", "forbidden_words", "end_phrase",
                   "first_word", "letter", "word")


@dataclass(kw_only=True)
class UserNoiseConfig(ConfigInterface):
    """``enabled``: off by default (existing tasks unchanged). ``share``: conversations noised at all (hash of the
    record key); ``severity``: the mix drawn per conversation (one user, one style); ``turn_share``: later user
    turns of a noised conversation are noised with this probability (the first is always). ``answer_ngram``: protect
    user-text word n-grams of this length that the assistant repeats (0 = off). ``min_words``: shorter user turns stay
    clean. ``langs``: noise only these languages (empty = all). ``salt``: change it to draw a new noise pattern."""

    enabled: bool = False
    share: float = 0.3
    severity: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_MIX))
    turn_share: float = 0.8
    answer_ngram: int = 4
    min_words: int = 3
    langs: list[str] = field(default_factory=list)
    skip_spec_tasks: list[str] = field(default_factory=lambda: list(SKIP_SPEC_TASKS))
    skip_constraints: list[str] = field(default_factory=lambda: list(SKIP_CONSTRAINTS))
    # spec styles whose written prompts already carry typos (the writer was asked for them): left as written
    skip_spec_styles: list[str] = field(default_factory=lambda: ["informal with a small typo"])
    salt: str = "user_noise_v1"

    def check(self) -> None:
        if not 0.0 <= float(self.share) <= 1.0 or not 0.0 <= float(self.turn_share) <= 1.0:
            raise ValueError("user_noise: share / turn_share must be in [0, 1]")
        bad = sorted(set(self.severity) - set(SEVERITIES))
        if bad or not any(float(v) > 0 for v in self.severity.values()):
            raise ValueError(f"user_noise.severity: keys must be {SEVERITIES} with one weight > 0, got {self.severity}")


def _cfg(cfg: Any) -> UserNoiseConfig | None:
    if cfg is None:
        return None
    if isinstance(cfg, Mapping):
        cfg = UserNoiseConfig(**{k: v for k, v in cfg.items() if k != "class_name"})
    return cfg if getattr(cfg, "enabled", False) else None


def _variant(key: str, variant: int) -> tuple:
    """Hash parts including the optional sample variant (0 = the plain key, existing outputs unchanged)."""
    return (key,) if not variant else (key, int(variant))


def gate(cfg: UserNoiseConfig | Mapping | None, key: str, lang: str = "en", *, variant: int = 0) -> str | None:
    """The severity of conversation ``key``, or None when it stays clean. ``variant`` (sample index of an item)
    draws an independent noise style for each sample; the default 0 keeps the plain key."""
    c = _cfg(cfg)
    if c is None:
        return None
    lg = (lang or "en").split("-")[0].lower()
    if c.langs and lg not in set(c.langs):
        return None
    kp = _variant(key, variant)
    if random.Random(stable_hash(c.salt, "gate", *kp)).random() >= float(c.share):
        return None
    return pick_severity(c.severity, random.Random(stable_hash(c.salt, "severity", *kp)))


def noise_turn(cfg: UserNoiseConfig | Mapping, text: str, *, key: str, turn: int, severity: str, lang: str = "en",
               protect: Sequence[str] = (), variant: int = 0) -> tuple[str, dict]:
    """One user turn of a gated conversation. Turn 0 is always noised, later turns with ``turn_share``."""
    c = _cfg(cfg)
    if c is None or not isinstance(text, str) or len(text.split()) < int(c.min_words):
        return text, {"changed": False}
    kp = _variant(key, variant)
    if turn > 0 and random.Random(stable_hash(c.salt, "turn", *kp, turn)).random() >= float(c.turn_share):
        return text, {"changed": False}
    return typo_text(text, lang, severity, random.Random(stable_hash(c.salt, "text", *kp, turn)), protect=protect)


def noise_user_text(cfg: UserNoiseConfig | Mapping | None, text: str, *, key: str, lang: str = "en", turn: int = 0,
                    protect: Sequence[str] = (), variant: int = 0) -> tuple[str, dict | None]:
    """Generation-time helper of the native generators: (text, meta) where meta is None when nothing changed, else
    ``{"severity", "lang", "ops", "turns": [turn], "clean": {turn: clean text}, "stage": "generation"}``.
    ``variant``: sample index when several rows come from one item; each variant gets its own gate and edits."""
    sev = gate(cfg, key, lang, variant=variant)
    if sev is None:
        return text, None
    new, info = noise_turn(cfg, text, key=key, turn=turn, severity=sev, lang=lang, protect=protect, variant=variant)
    if not info.get("changed"):
        return text, None
    return new, {"severity": sev, "lang": info.get("lang", lang), "ops": info.get("ops", {}), "turns": [turn],
                 "clean": {str(turn): text}, "sent": {str(turn): new}, "stage": "generation"}


def trim_turns(meta: Mapping | None, keep: int) -> dict | None:
    """Drop the noise records of turns >= ``keep`` (a generator truncated the conversation to its kept prefix)."""
    if not isinstance(meta, Mapping):
        return None
    clean = {k: v for k, v in (meta.get("clean") or {}).items() if int(k) < int(keep)}
    sent = {k: v for k, v in (meta.get("sent") or {}).items() if int(k) < int(keep)}
    if not clean and not sent:
        return None
    out = dict(meta)
    out["clean"], out["sent"] = clean, sent
    out["turns"] = [t for t in (meta.get("turns") or []) if int(t) < int(keep)]
    return out


def merge_meta(acc: dict | None, more: dict | None) -> dict | None:
    """Accumulate the per-turn generation-time records of one conversation."""
    if more is None:
        return acc
    if acc is None:
        return {**more, "ops": dict(more.get("ops") or {}), "turns": list(more["turns"]), "clean": dict(more["clean"]),
                "sent": dict(more.get("sent") or {})}
    for k, v in (more.get("ops") or {}).items():
        acc["ops"][k] = acc["ops"].get(k, 0) + v
    acc["turns"] += [t for t in more["turns"] if t not in acc["turns"]]
    acc["clean"].update(more["clean"])
    acc.setdefault("sent", {}).update(more.get("sent") or {})
    return acc


# --------------------------------------------------------------------------------------------- export-time helpers

_W = re.compile(r"\w+", re.UNICODE)


def shared_ngrams(user: str, other: str, n: int = 4) -> list[str]:
    """Substrings of ``user`` (exact, original spacing) covering word ``n``-grams that also occur in ``other``."""
    if n <= 0 or not user or not other:
        return []
    uw = list(_W.finditer(user))
    ow = [w.lower() for w in _W.findall(other)]
    grams = {tuple(ow[i:i + n]) for i in range(len(ow) - n + 1)}
    out, i = [], 0
    while i <= len(uw) - n:
        if tuple(w.group(0).lower() for w in uw[i:i + n]) in grams:
            j = i + n
            while j < len(uw) and tuple(w.group(0).lower() for w in uw[j - n + 1:j + 1]) in grams:
                j += 1
            out.append(user[uw[i].start():uw[j - 1].end()])
            i = j
        else:
            i += 1
    return out


def constraint_dicts(meta: Mapping | None) -> list[dict]:
    meta = meta or {}
    out = []
    for key in ("constraint_specs", "constraints"):
        for c in meta.get(key) or []:
            if isinstance(c, Mapping):
                out.append(dict(c))
    ver = meta.get("verifier") if isinstance(meta.get("verifier"), Mapping) else {}
    out += [dict(c) for c in ver.get("constraints") or [] if isinstance(c, Mapping)]
    return out


def verbatim_strings(constraints: Sequence[Mapping]) -> list[str]:
    out: list[str] = []

    def add(v):
        if isinstance(v, str) and v.strip():
            out.append(v)
        elif isinstance(v, (list, tuple)):
            for x in v:
                add(x)

    for c in constraints:
        for k in VERBATIM_FIELDS:
            add(c.get(k))
        kw = c.get("kwargs") if isinstance(c.get("kwargs"), Mapping) else {}
        for v in kw.values():
            add(v)
    return out


def skip_reason(cfg: UserNoiseConfig, constraints: Sequence[Mapping], spec_task: str | None) -> str | None:
    for c in constraints:
        t = str(c.get("type") or "")
        if t in set(cfg.skip_constraints):
            return f"constraint:{t}"
        if t == "official" and (c.get("prompt") or str(c.get("id") or "").startswith("combination:repeat_prompt")):
            return f"constraint:{c.get('id')}"
    if spec_task and spec_task in set(cfg.skip_spec_tasks):
        return f"spec_task:{spec_task}"
    return None


def noise_messages_export(cfg: UserNoiseConfig, messages: list[dict], *, key: str, lang: str,
                          protect: Sequence[str] = (), variant: int = 0) -> tuple[list[dict], dict | None]:
    """Export-time noise of one conversation (tool or chat messages). Returns (messages, meta | None)."""
    sev = gate(cfg, key, lang, variant=variant)
    if sev is None:
        return messages, None
    assistant = "\n".join(str(m.get("content") or "") + "\n" + str(m.get("reasoning_content") or "")
                          for m in messages if m.get("role") in ("assistant", "tool"))
    out = [dict(m) for m in messages]
    meta: dict | None = None
    turn = -1
    for m in out:
        if m.get("role") != "user" or not isinstance(m.get("content"), str):
            continue
        turn += 1
        text = m["content"]
        prot = list(protect) + shared_ngrams(text, assistant, int(cfg.answer_ngram))
        new, info = noise_turn(cfg, text, key=key, turn=turn, severity=sev, lang=lang, protect=prot, variant=variant)
        if info.get("changed"):
            m["content"] = new
            meta = merge_meta(meta, {"severity": sev, "lang": info.get("lang", lang), "ops": info.get("ops", {}),
                                     "turns": [turn], "clean": {str(turn): text}, "sent": {str(turn): new},
                                     "stage": "export"})
    return out, meta


def _already_noised(rec: Record, row: Mapping | None = None) -> bool:
    for m in [rec.meta, (row or {}).get("meta") or {}]:
        n = m.get("noise")
        if isinstance(n, Mapping) and n.get("applied"):
            return True
        if m.get("user_noise"):
            return True
    return False


def _lang_of(rec: Record, row: Mapping | None) -> str:
    for m in [(row or {}).get("meta") or {}, rec.meta]:
        for k in ("language", "lang"):
            if m.get(k):
                return str(m[k])
        spec = m.get("spec") if isinstance(m.get("spec"), Mapping) else None
        if spec and spec.get("lang"):
            return str(spec["lang"])
    return "en"


def _spec_field(rec: Record, row: Mapping | None, key: str) -> str | None:
    for m in [(row or {}).get("meta") or {}, rec.meta]:
        spec = m.get("spec") if isinstance(m.get("spec"), Mapping) else None
        if spec and spec.get(key):
            return str(spec[key])
    return None


def _spec_task(rec: Record, row: Mapping | None) -> str | None:
    return _spec_field(rec, row, "task")


@dataclass(kw_only=True)
class NoiseStepConfig(ConfigInterface):
    """Export-time user-turn noise (module docstring). ``noise``: the typed noise config (its ``enabled`` is ignored:
    the step in ``task.steps`` is the switch; drop it with ``-o`` to export clean). ``keep_clean``: keep every clean
    user turn in ``meta.user_noise.clean`` (default: the first only, for the written-prompt near-dup step).
    ``keep_clean``: store the clean user turns in ``meta.user_noise.clean`` (bytes; needed by MisreadCheckStep only
    for generation-time noise, so off by default)."""

    class_name: str = "NoiseStep"
    noise: UserNoiseConfig = field(default_factory=lambda: UserNoiseConfig(enabled=True))
    keep_clean: bool = False


@register
class NoiseStep(BaseStep):
    config: NoiseStepConfig

    def validate(self) -> None:
        self.config.noise.check()

    def apply(self, records: list, *, task, plan) -> list:
        import dataclasses

        c = dataclasses.replace(self.config.noise, enabled=True)        # the step itself is the switch
        stats = {"rows": 0, "noised": 0, "skipped": 0, "already": 0}
        for rec in records:
            if not rec.keep:
                continue
            trace = rec.meta.get("trace") if isinstance(rec.meta.get("trace"), Mapping) else None
            if trace is not None and isinstance(trace.get("conversation"), list):     # tool record (v0 trace)
                stats["rows"] += 1
                if _already_noised(rec):
                    stats["already"] += 1
                    continue
                msgs, meta = noise_messages_export(c, list(trace["conversation"]), key=f"{task.name}/{rec.id}",
                                                   lang=_lang_of(rec, None))
                if meta is not None:
                    rec.meta["trace"] = {**trace, "conversation": msgs}
                    rec.meta["user_noise"] = self._meta(meta)
                    stats["noised"] += 1
                continue
            rec_noise_meta = None
            for i, row in enumerate(rec.rows):
                stats["rows"] += 1
                if _already_noised(rec, row):
                    stats["already"] += 1
                    continue
                rmeta = row.get("meta") or {}
                cons = constraint_dicts(rmeta)
                why = skip_reason(c, cons, _spec_task(rec, row))
                if not why and _spec_field(rec, row, "style") in set(c.skip_spec_styles):
                    why = "spec_style"
                if why:
                    stats["skipped"] += 1
                    continue
                msgs, meta = noise_messages_export(c, list(row.get("messages") or []),
                                                   key=f"{task.name}/{rec.id}/{row.get('id', i)}",
                                                   lang=_lang_of(rec, row), protect=verbatim_strings(cons))
                if meta is not None:
                    row["messages"] = msgs
                    row["meta"] = {**rmeta, "user_noise": self._meta(meta)}
                    if rec_noise_meta is None:
                        rec_noise_meta = {k: v for k, v in meta.items() if k not in ("clean", "sent")}
                    stats["noised"] += 1
            if rec_noise_meta is not None:      # after the rows: a sibling row must not look already noised
                rec.meta["user_noise"] = rec_noise_meta
        print(f"[steps] {task.name}: user noise {stats}", flush=True)
        return records

    def _meta(self, meta: dict) -> dict:
        """Without ``keep_clean`` only the clean FIRST user turn stays (NearDupStep dedups written prompts on it)."""
        if self.config.keep_clean:
            return meta
        out = {k: v for k, v in meta.items() if k not in ("clean", "sent")}
        if "0" in (meta.get("clean") or {}):
            out["clean"] = {"0": meta["clean"]["0"]}
        return out


# --------------------------------------------------------------------------------------------- misread check

MISREAD_TEMPLATE = "noise_misread_v1"


@dataclass(kw_only=True)
class MisreadCheckStepConfig(ConfigInterface):
    """Generation-time noise only: did the teacher misread a typo'd request? A cross-family judge gets the CLEAN user
    turn, the typo'd one and the answer -> ``{"same_request", "misread", "reason"}``; a misread drops the record
    (``judge``) or flags it. Checked: rows whose ``meta.user_noise`` (stage generation) has a severity in
    ``severities``, a ``sample`` share of them (hash). ``judge`` / ``judge_for``: typed judge entries (registry
    ``noise_misread``); not served -> run without this step (``-o`` the task's steps)."""

    class_name: str = "MisreadCheckStep"
    template: str = MISREAD_TEMPLATE
    judge: str = "noise_misread"
    judge_for: dict[str, str] = field(default_factory=lambda: {"inkling": "noise_misread_for_inkling"})
    url: str | None = None
    severities: list[str] = field(default_factory=lambda: ["medium", "heavy"])
    sample: float = 1.0
    max_chars: int = 8000
    action: str = "drop"
    on_error: str = "keep"
    concurrency: int = 32
    cache: str | None = None


def misread_requests(items: Sequence[tuple[str, str, str]], template: str = MISREAD_TEMPLATE, max_chars: int = 8000):
    from oellm_autoexp.judges.templates import load_template

    tpl = load_template(template)
    return [(tpl.messages(clean=c[:max_chars], noisy=n[:max_chars], answer=(a or "")[:max_chars]), dict(tpl.sampling))
            for c, n, a in items]


def parse_misread(text: str) -> dict | None:
    from oellm_autoexp.judges.content_safety import parse_json_object

    v = parse_json_object(text or "")
    if not isinstance(v, Mapping) or "misread" not in v:
        return None

    def b(x):
        return x if isinstance(x, bool) else str(x).strip().lower() == "true"

    return {"misread": b(v.get("misread")), "same_request": b(v.get("same_request", not b(v.get("misread")))),
            "comments_on_typos": b(v.get("comments_on_typos", False)), "reason": str(v.get("reason") or "")[:300]}


def clean_turn(un: Mapping, i: int, content: str) -> str:
    """The clean form of user turn ``i``: the noised span (``sent``) replaced by its clean text, so text a generator
    appended after the noise (IF constraints) stays; the turn itself when it was not noised."""
    clean = (un.get("clean") or {}).get(str(i))
    if clean is None:
        return content
    sent = (un.get("sent") or {}).get(str(i))
    if sent and sent in content:
        return content.replace(sent, clean, 1)
    return clean


@register
class MisreadCheckStep(BaseStep):
    config: MisreadCheckStepConfig

    def __init__(self, config, client=None, **kw) -> None:
        super().__init__(config)
        self.client = client

    def validate(self) -> None:
        if self.config.action not in ("drop", "flag") or self.config.on_error not in ("drop", "keep"):
            raise ValueError("MisreadCheckStep: action drop | flag, on_error drop | keep")

    def apply(self, records: list, *, task, plan) -> list:
        c = self.config
        todo = []
        for rec in records:
            if not rec.keep:
                continue
            for row in rec.rows or [{"messages": (rec.meta.get("trace") or {}).get("conversation") or [],
                                     "meta": rec.meta}]:
                un = (row.get("meta") or {}).get("user_noise") or rec.meta.get("user_noise")
                if not isinstance(un, Mapping) or un.get("stage") != "generation" or un.get("severity") not in \
                        set(c.severities) or not un.get("clean"):
                    continue
                if random.Random(stable_hash("misread", rec.id)).random() >= float(c.sample):
                    continue
                users = [m for m in row.get("messages") or [] if m.get("role") == "user"]
                noisy = "\n\n".join(str(m.get("content") or "") for m in users)
                clean = "\n\n".join(clean_turn(un, i, str(users[i].get("content") or "")) for i in range(len(users)))
                answer = next((str(m.get("content") or "") for m in reversed(row.get("messages") or [])
                               if m.get("role") == "assistant"), "")
                todo.append((rec, clean, noisy, answer))
                break
        if not todo:
            return records

        def run(client, sub):
            reqs = misread_requests([(cl, no, an) for _, cl, no, an in sub], c.template, c.max_chars)
            return [None if isinstance(r, Exception) else parse_misread(r.get("text") or "")
                    for r in client.map(reqs)]

        verdicts = run(self.client, todo) if self.client is not None else _judge_by_family(todo, c, run)
        flagged = 0
        for (rec, *_), v in zip(todo, verdicts):
            bad = (v is None and c.on_error == "drop") or (v is not None and v["misread"])
            rec.meta["misread_check"] = v
            if bad:
                flagged += 1
                if c.action == "drop":
                    self.drop(rec, DropReason.judge)
        print(f"[steps] {task.name}: misread check {len(todo)} rows, flagged {flagged} ({c.action})", flush=True)
        return records


# --------------------------------------------------------------------------------------------- deterministic post-check


@dataclass(kw_only=True)
class NoiseVerifyConfig(ConfigInterface):
    """Deterministic post-check of ``meta.user_noise`` (both stages; no judge needed). For every noised row it checks
    the metadata (stage, severity, ops), that every ``sent`` turn is in the record's user messages, that the noisy
    turn differs from its clean form, and that every protected span of the clean turn (code, URLs, numbers, math,
    quotes, tags, verbatim constraint strings) is byte-identical in the noisy turn. Failing rows are flagged
    (``meta.noise_verify = {ok: False, problems}``) or dropped (``action: drop``). ``require_clean``: treat missing
    ``clean``/``sent`` as a failure (generation-stage records always carry them; export-stage rows need
    ``NoiseStep.keep_clean: true``). ``min_protected_len``: shorter protected strings are not checked."""

    class_name: str = "NoiseVerifyStep"
    action: str = "flag"
    check_protected: bool = True
    require_clean: bool = True
    min_protected_len: int = 2


def _row_messages(rec: Record, row: Mapping | None) -> list:
    if isinstance(row, Mapping) and isinstance(row.get("messages"), list):
        return list(row["messages"])
    tr = rec.meta.get("trace") if isinstance(rec.meta.get("trace"), Mapping) else None
    if tr is not None and isinstance(tr.get("conversation"), list):
        return list(tr["conversation"])
    return []


def verify_noise_meta(un: Mapping, messages: Sequence[Mapping], *, row_meta: Mapping | None = None,
                      check_protected: bool = True, require_clean: bool = True,
                      min_protected_len: int = 2) -> list[str]:
    """Problems of one ``meta.user_noise`` record against the actual messages (empty = verified)."""
    probs: list[str] = []
    if un.get("stage") not in ("generation", "export"):
        probs.append(f"stage:{un.get('stage')}")
    if un.get("severity") not in SEVERITIES:
        probs.append(f"severity:{un.get('severity')}")
    if not isinstance(un.get("ops"), Mapping) or not un.get("ops"):
        probs.append("ops_empty")
    clean, sent = un.get("clean"), un.get("sent")
    if not isinstance(clean, Mapping) or not isinstance(sent, Mapping) or not clean or not sent:
        if require_clean:
            probs.append("clean_or_sent_missing")
        return probs
    users = [str(m.get("content") or "") for m in messages if isinstance(m, Mapping) and m.get("role") == "user"]
    protect = verbatim_strings(constraint_dicts(row_meta))
    if check_protected:
        from oellm_autoexp.traces.typos import protect_spans
    for k in sorted(set(map(str, clean)) | set(map(str, sent))):
        c, st = clean.get(k), sent.get(k)
        if not isinstance(c, str) or not isinstance(st, str) or not c or not st:
            probs.append(f"turn{k}:empty")
            continue
        if c == st:
            probs.append(f"turn{k}:unchanged")
            continue
        if not any(st in u for u in users):
            probs.append(f"turn{k}:sent_not_in_messages")
        if check_protected:
            for a, b in protect_spans(c, protect):
                span = c[a:b]
                if len(span.strip()) < int(min_protected_len):
                    continue
                if span not in st:
                    probs.append(f"turn{k}:protected_changed:{span[:40]!r}")
                    break
    return probs


@register
class NoiseVerifyStep(BaseStep):
    config: NoiseVerifyConfig

    def validate(self) -> None:
        if self.config.action not in ("flag", "drop"):
            raise ValueError("NoiseVerifyStep: action flag | drop")
        if int(self.config.min_protected_len) < 1:
            raise ValueError("NoiseVerifyStep: min_protected_len must be >= 1")

    def apply(self, records: list, *, task, plan) -> list:
        c = self.config
        stats = {"rows": 0, "noised": 0, "verified": 0, "failed": 0, "skipped_no_meta": 0}
        failures: list[str] = []
        for rec in records:
            if not rec.keep:
                continue
            rows = rec.rows or [{"messages": _row_messages(rec, None), "meta": rec.meta}]
            bad_probs: list[str] = []
            seen_noised = False
            for row in rows:
                stats["rows"] += 1
                rmeta = row.get("meta") if isinstance(row, Mapping) else None
                un = (rmeta or {}).get("user_noise")
                if not (isinstance(un, Mapping) and un.get("clean") and un.get("sent")):
                    cand = rec.meta.get("user_noise")
                    if isinstance(cand, Mapping) and ((cand.get("clean") and cand.get("sent")) or not rec.rows):
                        un = cand
                if not isinstance(un, Mapping):
                    stats["skipped_no_meta"] += 1
                    continue
                stats["noised"] += 1
                seen_noised = True
                probs = verify_noise_meta(un, _row_messages(rec, row), row_meta=rmeta,
                                          check_protected=bool(c.check_protected),
                                          require_clean=bool(c.require_clean),
                                          min_protected_len=int(c.min_protected_len))
                if probs:
                    bad_probs.extend(probs)
                    stats["failed"] += 1
                    if len(failures) < 10:
                        failures.append(f"{rec.id}: {'; '.join(probs)}")
                else:
                    stats["verified"] += 1
            if bad_probs:
                rec.meta["noise_verify"] = {"ok": False, "problems": sorted(set(bad_probs))}
                if c.action == "drop":
                    self.drop(rec, DropReason.verifier)
            elif seen_noised:
                rec.meta["noise_verify"] = {"ok": True}
        print(f"[steps] {task.name}: noise verify {stats} ({c.action})", flush=True)
        if failures:
            print(f"[steps] {task.name}: noise verify examples: {failures[:3]}", flush=True)
        return records


__all__ = ["UserNoiseConfig", "NoiseStep", "NoiseStepConfig", "MisreadCheckStep", "MisreadCheckStepConfig",
           "NoiseVerifyStep", "NoiseVerifyConfig", "verify_noise_meta", "gate", "noise_turn", "noise_user_text",
           "merge_meta", "trim_turns", "noise_messages_export", "shared_ngrams", "constraint_dicts", "verbatim_strings",
           "skip_reason", "parse_misread", "misread_requests"]
