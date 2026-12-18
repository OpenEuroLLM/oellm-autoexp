"""Shared pieces of the three tool-trace generators (tool_traces.md): teacher clients, the assistant segment
(one user request -> rl.EpisodeRunner tool loop until the teacher answers without a call), the record layout,
export to SFT rows (convert.to_sft_row: the input of build_sft_jsonl.py / build_chat_mask_data.py) and stats.

Record (one jsonl line per conversation, all generators)::

    {"id", "generator": "fc_mock" | "fc_sim" | "fc_mockapi" | "env" | "pi", "item_id", "teacher", "repo",
     "revision", "engine", "sampling", "conversation": [our-format turns], "tools": [schemas],
     "verify": {"ok", "reward", "info", "segments": [...]}, "filter": {"ok", "reasons"}, "stats": {...},
     "usage": {"assistant": {...}, "user_sim": {...}, "tool_sim": {...}}, "meta": {...}, "domain": "tool",
     "source": <generator>, "error": null | "<exception>"}
"""

from __future__ import annotations

import collections
import dataclasses
import json
import statistics
import time
from typing import Any, Iterable, Mapping, Sequence

from oellm_autoexp.rl.chat import render_tools_block
from oellm_autoexp.rl.episode import EpisodeConfig, EpisodeRunner

from .agentic import TeacherInterface, _as_dict
from .client import OpenAIClient
from .convert import Rejected, to_sft_row
from .generate import TeacherConfig
from .schema import stable_hash
from .tool_filters import _split
from .tool_scrub import default_scrubber, scrub


class Seeds:
    """Per-request seeds: hash(record key..., role, call counter). A deterministic server returns the same sample
    for an identical request; every teacher call of a record (assistant turns, user / tool simulator, designer,
    judge, re-asks) gets its own seed, and the run's ``--seed`` (the attempt) is part of the key."""

    def __init__(self, *key):
        self.key = key
        self.n = 0

    def __call__(self, role: str) -> int:
        self.n += 1
        return stable_hash(*self.key, role, self.n) % (1 << 31)


def with_seed(sampling: Mapping | None, seed: int | None) -> dict:
    out = dict(sampling or {})
    if seed is not None:
        out["seed"] = int(seed)
    return out


class SeededInterface(TeacherInterface):
    """agentic.TeacherInterface with a fresh per-request seed for every assistant turn."""

    def __init__(self, *a, seeds: Seeds | None = None, **kw):
        super().__init__(*a, **kw)
        self.seeds = seeds
        self._base = dict(self.sampling)

    async def agenerate(self, request):
        if self.seeds is not None:
            self.sampling = with_seed(self._base, self.seeds("assistant"))
        return await super().agenerate(request)


def finalize(conv: Sequence[Mapping[str, Any]], workspace_paths: Mapping[str, str] | None = None
             ) -> tuple[list[dict], list[str]]:
    """Host-detail scrub (tool_scrub.py) of a finished conversation -> (conversation, leaks left)."""
    return scrub(conv, workspace_paths)


def make_client(tc: TeacherConfig, max_retries: int = 8) -> OpenAIClient:
    return OpenAIClient(tc.base_urls, tc.model, timeout_s=tc.timeout_s, max_retries=max_retries,
                        max_concurrency=tc.max_concurrency, message_format=tc.message_format)


def add_usage(acc: dict, usage: Mapping | None) -> None:
    for k in ("prompt_tokens", "completion_tokens"):
        acc[k] = acc.get(k, 0) + int((usage or {}).get(k) or 0)
    acc["requests"] = acc.get("requests", 0) + 1


@dataclasses.dataclass
class Segment:
    stop_reason: str
    turns: int
    tool_calls: int
    invalid_calls: int
    tool_errors: int
    final_text: str
    think_closed: bool
    finish: str


async def assistant_segment(iface: TeacherInterface, conv: list, toolset, ctx, ep: EpisodeConfig
                            ) -> tuple[list[dict], Segment]:
    """Run the teacher on ``conv`` (ending with a user turn) until it answers without a tool call."""
    trace = await EpisodeRunner(ep).run(iface, conv, toolset, ctx, {"max_tokens": ep.max_tokens_per_turn})
    last = trace.responses[-1] if trace.responses else None
    finish = last.finish_reason if last is not None else "length"
    return [_as_dict(m) for m in trace.conversation], Segment(
        trace.stop_reason, len(trace.responses), trace.n_tool_calls, trace.n_invalid_calls, trace.n_tool_errors,
        trace.final_text, trace.think_closed, finish)


def visible_texts(conv: Sequence[Mapping[str, Any]]) -> list[str]:
    return [_split(m.get("content") or "")[1] for m in conv if m["role"] == "assistant"]


def teacher_meta(tc: TeacherConfig) -> dict:
    return {"teacher": tc.name, "repo": tc.repo, "revision": tc.revision, "engine": tc.engine,
            "sampling": tc.sampling}


def export_row(rec: Mapping[str, Any], mode: str = "think", identity: str = "drop", stats: dict | None = None
               ) -> dict | None:
    """Kept record -> SFT row {"id", "source", "messages", "meta"}; None when convert rejects it (counted)."""
    stats = stats if stats is not None else {}
    conv = [dict(m) for m in rec["conversation"]]
    leaks = default_scrubber().leaks(conv)
    if leaks:  # hard reject: host details must never reach the training data
        key = "host_leak"
        stats[key] = stats.get(key, 0) + 1
        return None
    block = render_tools_block(rec["tools"]) if rec.get("tools") else None
    if block and conv and conv[0]["role"] == "system" and conv[0]["content"].endswith(block):
        # cut exactly our appended block (a pi system prompt has its own "<tools>" section, which convert's
        # trailing-block regex must not see); the renderer appends the block again from the tools field
        conv[0]["content"] = conv[0]["content"][: -len(block)].rstrip("\n")
    trace = {"id": rec["id"], "teacher": rec.get("teacher"), "conversation": conv,
             "tools": rec["tools"], "domain": "tool", "source": rec.get("generator"),
             "verify": rec.get("verify"), "agentic": True, "licence": rec.get("licence"),
             **{k: rec[k] for k in ("repo", "revision", "engine", "sampling") if k in rec}}
    try:
        row = to_sft_row(trace, mode=mode, identity=identity, stats=stats)
    except Rejected as exc:
        key = f"convert_rejected: {str(exc)[:60]}"
        stats[key] = stats.get(key, 0) + 1
        return None
    # Inline the <tools> block into the system content (exactly the template's rendering: content + "\n\n" + block):
    # build_sft_jsonl.norm_message drops a message-level "tools" field, and its row-level "tools" is skipped when the
    # system text already contains "<tools>" (pi's prose section) -- inline text survives both paths unchanged.
    m0 = row["messages"][0]
    if block and m0["role"] == "system":
        m0["content"] = f"{m0['content']}\n\n{block}" if m0["content"] else block
        m0["tools"] = None
    row["source"] = f"tooltraces_{rec.get('generator')}_{rec.get('teacher', 'unknown')}"
    row["meta"].update({"generator": rec.get("generator"), "item_id": rec.get("item_id"),
                        "stats": rec.get("stats"), "scenario": rec.get("meta", {}).get("scenario")})
    return row


def _q(xs: list[float]) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    pick = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]  # noqa: E731
    return {"mean": round(statistics.fmean(xs), 2), "p10": pick(0.1), "p50": pick(0.5), "p90": pick(0.9),
            "max": xs[-1]}


def summarize(records: Iterable[Mapping[str, Any]], tokenizer=None) -> dict:
    """Counts, success / keep rates, drop reasons, turn / call / token distributions per generator."""
    out: dict = {}
    by: dict[str, list] = collections.defaultdict(list)
    for r in records:
        by[r.get("generator", "?")].append(r)
    for gen, rs in by.items():
        kept = [r for r in rs if r.get("keep")]
        drop = collections.Counter()
        for r in rs:
            if r.get("error"):
                drop["error: " + str(r["error"])[:50]] += 1
            elif not r.get("keep"):
                for why in (r.get("drop_reasons") or ["?"]):
                    drop[why] += 1
        st = lambda key, sel=kept: _q([float((r.get("stats") or {}).get(key, 0)) for r in sel])  # noqa: E731
        tok = [sum((r.get("usage") or {}).get("assistant", {}).get(k, 0) for k in ("completion_tokens",))
               for r in kept]
        g = {"conversations": len(rs), "verified": sum(bool((r.get("verify") or {}).get("ok")) for r in rs),
             "kept": len(kept), "keep_rate": round(len(kept) / max(1, len(rs)), 3),
             "drop_reasons": dict(drop.most_common()),
             "kept_user_turns": st("user_turns"), "kept_assistant_turns": st("assistant_turns"),
             "kept_tool_calls": st("tool_calls"), "kept_parallel_turns": st("parallel_turns"),
             "kept_tool_errors": st("tool_errors"), "kept_chars": st("chars"),
             "kept_teacher_completion_tokens": _q([float(t) for t in tok]),
             "usage_total": {}}
        for r in rs:
            for role, u in (r.get("usage") or {}).items():
                acc = g["usage_total"].setdefault(role, {})
                for k, v in u.items():
                    acc[k] = acc.get(k, 0) + v
        if kept and tokenizer is not None:
            g["kept_conv_tokens"] = _q([float(len(tokenizer.encode(
                "".join(m.get("content") or "" for m in r["conversation"])))) for r in kept])
        kinds = collections.Counter((r.get("meta") or {}).get("kind") for r in rs)
        kinds_kept = collections.Counter((r.get("meta") or {}).get("kind") for r in kept)
        g["by_kind"] = {str(k): f"{kinds_kept.get(k, 0)}/{v}" for k, v in kinds.most_common()}
        out[gen] = g
    return out


def now() -> float:
    return time.time()


def jdump(o: Any) -> str:
    return json.dumps(o, ensure_ascii=False)
