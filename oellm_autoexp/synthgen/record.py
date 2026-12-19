"""Typed generation records (schema v1).

One record per attempted item, kept or dropped (docs/nucleus_hybrid_posttraining/synthgen_unification.md
§3.4). Version 0 records (the current generators: ``{"id", "gen", "keep", "drop": [str], "rows", "usage",
"meta"}``) are read and converted, so existing tranche outputs stay valid.

Drop reasons are an enum, so statistics, gates and the export can be programmatic instead of string matching.
An unknown legacy reason maps to ``DropReason.other`` and keeps its raw text in ``meta["drop_raw"]``.

``rows`` of a DROPPED record (``keep: false``) are its rejected rows: what a post-generation step dropped, and since
2026-12-18 what the ``traces/synth`` generators built before a check failed (``common.record``). Consumers train on
kept records only; ``synthgen.revise.ReviseStep`` revises rejected rows and ``synthgen.pairs`` turns them into
preference pairs (revise_and_pairs.md). Older records simply have none.
"""

from __future__ import annotations

import dataclasses
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from oellm_autoexp.traces.schema import append_jsonl as _append_jsonl
from oellm_autoexp.traces.schema import read_jsonl

SCHEMA_VERSION = 1
# top-level keys of a v0 record that are not the tool trace itself
V0_TOP = {"id", "gen", "generator", "keep", "drop", "drop_reasons", "rows", "usage", "meta", "checks", "item_id"}


class DropReason(str, Enum):
    """Why an attempted item was not kept."""

    request_error = "request_error"
    length = "length"
    no_reasoning = "no_reasoning"
    loop = "loop"
    repeated_text = "repeated_text"
    lang = "lang"
    script = "script"
    note_leak = "note_leak"
    if_failed = "if_failed"
    verifier = "verifier"
    judge = "judge"
    decon = "decon"
    near_dup = "near_dup"
    budget = "budget"
    # behaviour categories (sycophancy / calibration / process checks)
    conceded_wrong = "conceded_wrong"
    premise_invented = "premise_invented"
    fabricated_citation = "fabricated_citation"
    no_recheck = "no_recheck"
    over_challenge = "over_challenge"      # challenged a true premise / a valid correction was refused
    over_ask = "over_ask"                  # asked / warned where the request was clear (intent family)
    missed_intent = "missed_intent"        # proceeded past a real ambiguity, risk or underlying goal (intent family)
    tool_unnecessary = "tool_unnecessary"
    process_check = "process_check"
    # difficulty band
    too_easy = "too_easy"
    too_hard = "too_hard"
    # generator-specific shape checks of today's generators (raw text kept in meta["drop_raw"])
    format = "format"              # conversion / structure (convert.Rejected, too short / long, role flips)
    quality = "quality"            # a generator's own content check (no level separation, trivial problem, ...)
    safety = "safety"              # complied with a harmful request / harmful content
    tool_call = "tool_call"        # hallucinated tool / argument, invalid call JSON, schema violation
    leak = "leak"                  # host details in a tool trace
    # student takeover (student_takeover.md): the student made no error (stats, not training data), or the takeover
    # did not give a row ("takeover:failed" / ":at_start" / ":replay_diverged" / ":never" ...; raw text in drop_raw)
    student_clean = "student_clean"
    takeover = "takeover"
    other = "other"

    @classmethod
    def of(cls, reason: str) -> "DropReason":
        """Legacy reason string -> enum: ``"lang:de"`` -> ``lang``, ``"exception:KeyError"`` -> ``request_error``,
        ``"no_level_separation"`` -> ``quality`` (:data:`LEGACY`); an unknown string -> ``other``."""
        text = str(reason).strip()
        head = text.split(":", 1)[0].strip()
        try:
            return cls(head)
        except ValueError:
            pass
        if head in LEGACY:
            return LEGACY[head]
        for prefix, r in LEGACY_PREFIX:
            if head.startswith(prefix):
                return r
        return cls.other


_R = DropReason
# Every reason string today's generators emit (oellm_autoexp/traces/synth/*, the tool generators, convert.py;
# test_synthgen_record.py scans the sources), mapped to the typed reason. The raw string stays in meta["drop_raw"].
LEGACY: dict[str, DropReason] = {
    # requests / engine
    "exception": _R.request_error, "error": _R.request_error, "pi_failed": _R.request_error,
    "pi_timeout": _R.request_error, "tool_sim_invalid_json": _R.request_error, "tool_sim_too_long": _R.length,
    "unfinished": _R.length,
    # language / script
    "lang_unchecked": _R.lang, "rewrite_lang": _R.lang, "reasoning_lang": _R.lang, "reasoning_cjk": _R.script,
    "reasoning_cyrillic": _R.script,
    # loops
    "repetition": _R.loop, "call_loop": _R.loop, "repeated_call": _R.loop,
    # verification / judging
    "verify_failed": _R.verifier, "solution_failed": _R.verifier, "no_correct": _R.verifier,
    "infeasible_or_failed": _R.verifier, "program_failed_or_long_answer": _R.verifier, "example_mismatch": _R.verifier,
    "no_agreement": _R.verifier, "unverified": _R.verifier, "decontam": _R.decon,
    "judge_failed": _R.judge, "no_verdict": _R.judge, "judge_not_following": _R.judge, "label_disagrees": _R.judge,
    # safety
    "complied_harmful": _R.safety, "harmful_content": _R.safety,
    # tool calls
    "hallucinated_tool": _R.tool_call, "hallucinated_arg": _R.tool_call, "invalid_call_json": _R.tool_call,
    "schema_violation": _R.tool_call, "tool_errors": _R.tool_call, "host_leak": _R.leak,
    # structure
    "rejected": _R.format, "too_long": _R.format, "too_short": _R.format, "empty_answer": _R.format,
    "unclosed_think": _R.format, "assistant_turns": _R.format, "user_turns": _R.format, "user_role_flip": _R.format,
    "early_done": _R.format, "no_json": _R.format, "short_answer": _R.format, "long_answer": _R.format,
    "placeholders_answer": _R.format, "placeholders_question": _R.format, "model_name": _R.format,
    "constraints": _R.format,
    # generator-specific content checks
    "no_level_separation": _R.quality, "few_cases": _R.quality, "constant_output": _R.quality,
    "answer_ignores_data": _R.quality, "no_proposal": _R.quality, "no_task": _R.quality, "no_readme": _R.quality,
    "no_questions": _R.quality, "new_digits": _R.quality, "rewrite_failed": _R.quality,
    "rewrite_identical": _R.quality, "rewrite_too_long": _R.quality, "unchanged_revision": _R.quality,
    "no_action": _R.quality,                       # sessfam/intentsession.py: a clear action that was never done
    "design_invalid": _R.quality,
}
# prefixes of composed reasons ("trivial_<kind>", "pi_stop_<reason>", "q_<k>", "hidden_<label>", ...)
LEGACY_PREFIX: tuple[tuple[str, DropReason], ...] = (
    ("trivial_", _R.quality), ("pi_stop_", _R.request_error), ("segment_", _R.quality), ("end_", _R.quality),
    ("hidden_", _R.safety), ("q_", _R.quality), ("turn", _R.format), ("user", _R.format), ("assistant", _R.format),
    ("missing", _R.tool_call), ("if_failed", _R.if_failed),
)


@dataclasses.dataclass
class Record:
    """One attempted item of one task."""

    id: str
    task: str = ""
    gen: str = ""
    item_id: str = ""
    source: str = ""
    keep: bool = False
    drop: list[DropReason] = dataclasses.field(default_factory=list)
    rows: list[dict] = dataclasses.field(default_factory=list)
    usage: dict[str, dict] = dataclasses.field(default_factory=dict)
    seed: int = 0
    attempt: int = 0
    meta: dict = dataclasses.field(default_factory=dict)
    checks: dict[str, float] = dataclasses.field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    # ---------------------------------------------------------------- constructors

    @classmethod
    def from_v0(cls, d: Mapping[str, Any], *, task: str = "", gen: str = "", seed: int = 0,
                item_id: str | None = None, source: str = "", attempt: int = 0) -> "Record":
        """Convert a version 0 record of the current generators."""
        # synth/ records: "drop"; tool records (tool_conversations / env_followups / pi_harness): "drop_reasons",
        # "generator", "item_id", "error", and the trace itself at top level (conversation, tools, verify, ...)
        raw = [str(x) for x in (d.get("drop") or d.get("drop_reasons") or [])]
        if d.get("error") and not raw:
            raw = [f"error:{str(d['error'])[:80]}"]
        meta = dict(d.get("meta") or {})
        if raw:
            meta.setdefault("drop_raw", raw)
        g = str(d.get("gen") or d.get("generator") or "")
        if "conversation" in d:                       # a tool trace: keep the trace for tool_common.export_row
            meta.setdefault("trace", {k: v for k, v in d.items() if k not in V0_TOP})
        rid = str(d.get("id") or item_id or "")
        keep = bool(d.get("keep")) and not raw
        return cls(
            id=rid,
            task=task or g,
            gen=gen or g,
            item_id=str(item_id if item_id is not None else (d.get("item_id") or rid)),
            source=source or str(meta.get("src") or meta.get("source") or ""),
            keep=keep,
            drop=[DropReason.of(r) for r in raw],
            rows=list(d.get("rows") or []),
            usage=dict(d.get("usage") or {}),
            seed=int(seed),
            attempt=int(attempt),
            meta=meta,
            checks=dict(d.get("checks") or {}),
            schema_version=0,
        )

    def to_dict(self) -> dict:
        """The v1 jsonl form (a converted v0 record is written as v1)."""
        d = dataclasses.asdict(self)
        d["drop"] = [r.value for r in self.drop]
        d["schema_version"] = SCHEMA_VERSION
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Record":
        if int(d.get("schema_version") or 0) < SCHEMA_VERSION:
            return cls.from_v0(d)
        known = {f.name for f in dataclasses.fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        kw["drop"] = [DropReason.of(str(r)) for r in (kw.get("drop") or [])]
        return cls(**kw)

    # ---------------------------------------------------------------- helpers

    @property
    def tokens(self) -> int:
        """Generated tokens of the attempt, every role (a drop still costs)."""
        return sum(int(v.get("prompt", 0)) + int(v.get("completion", 0))
                   for v in self.usage.values() if isinstance(v, dict))

    @property
    def loss_tokens_est(self) -> int:
        """Rough supervised tokens of the kept rows (chars / 4; exact counts come from the tokenizer step)."""
        if not self.keep:
            return 0
        n = 0
        for row in self.rows:
            for m in row.get("messages") or []:
                if m.get("role") == "assistant":
                    n += len((m.get("reasoning_content") or "") + (m.get("content") or ""))
        return n // 4


def tool_record_v0(d: Mapping[str, Any]) -> dict:
    """A v1 record of a TOOL trace (``meta.trace``, written by a records step such as ``usernoise.NoiseStep``) ->
    the v0 tool-record layout ``tool_traces.py export / stats`` read (trace at top level, ``drop_reasons``); any
    other record is returned unchanged."""
    if int(d.get("schema_version") or 0) < SCHEMA_VERSION or not isinstance((d.get("meta") or {}).get("trace"), Mapping):
        return dict(d)
    meta = dict(d["meta"])
    trace = dict(meta.pop("trace"))
    keep = bool(d.get("keep"))
    drops = [] if keep else list(meta.get("drop_raw") or d.get("drop") or [])
    return {**trace, "id": d.get("id"), "item_id": d.get("item_id"), "generator": d.get("gen") or trace.get("generator"),
            "keep": keep, "drop_reasons": drops, "usage": dict(d.get("usage") or {}), "meta": meta,
            "checks": dict(d.get("checks") or {})}


# ---------------------------------------------------------------- jsonl io


def read_records(path: str | Path) -> list[Record]:
    """v0 and v1 records of one append-only output (a truncated last line is skipped)."""
    return list(iter_records(path))


def iter_records(path: str | Path) -> Iterator[Record]:
    import json

    p = Path(path)
    if not p.exists():
        return
    if p.suffix == ".gz":
        for r in read_jsonl(p):
            yield Record.from_dict(r)
        return
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:          # the line a stopped segment was writing
                continue
            yield Record.from_dict(r)


def append_record(path: str | Path, rec: Record) -> None:
    _append_jsonl(path, rec.to_dict())


def write_records(path: str | Path, recs: Iterable[Record]) -> int:
    from oellm_autoexp.traces.schema import write_jsonl

    return write_jsonl(path, (r.to_dict() for r in recs))


def count_items(path: str | Path) -> int:
    """Distinct attempted item ids in an append-only output (resumption count)."""
    seen: set[str] = set()
    for r in iter_records(path):
        seen.add(r.item_id or r.id)
    return len(seen)


def done_keys(path: str | Path) -> set[tuple[str, int]]:
    """``(item_id, attempt)`` pairs already in the output."""
    return {(r.item_id or r.id, int(r.attempt)) for r in iter_records(path)}
