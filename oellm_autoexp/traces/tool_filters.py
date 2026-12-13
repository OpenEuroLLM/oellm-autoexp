"""Quality filters for multi-turn tool conversations (all three tool-trace generators, tool_traces.md §4).

``check_conversation(conv, schemas, cfg)`` -> (reasons, stats) on our-format conversations (system turn with a
``<tools>`` block or the schemas given separately, assistant texts with ``<think>`` / ``<tool_call>`` JSON, one
``tool`` turn per result). A conversation is kept when ``reasons`` is empty. Reasons:

* ``invalid_call_json``   a ``<tool_call>`` block that is not ``{"name", "arguments"}`` JSON
* ``hallucinated_tool``   a call to a tool that is not in the schemas
* ``hallucinated_arg``    an argument the tool's schema does not declare
* ``schema_violation``    missing required argument / wrong JSON type / enum value (rl.tools.validate_arguments)
* ``unclosed_think``      an assistant turn whose reasoning never closes
* ``unfinished``          the last turn is not an assistant answer without tool calls
* ``empty_answer``        an assistant turn with neither visible text nor a tool call
* ``assistant_turns`` / ``user_turns``   outside [min, max]
* ``repeated_call``       the same (name, arguments) call more than ``max_same_call`` times
* ``call_loop``           the same call in ``max_consecutive_same`` consecutive assistant turns
* ``repeated_text``       two consecutive assistant answers with the same visible text
* ``repetition``          a line or sentence repeated more than ``max_line_repeats`` times inside one turn
* ``tool_errors``         more tool errors than ``max_tool_errors`` (error-recovery traces keep a few)
* ``too_long``            more than ``max_chars`` characters in total
* ``user_role_flip``      a (simulated) user turn that reads like the assistant ("Sure! Let me compute ...")
"""

from __future__ import annotations

import collections
import dataclasses
import json
import re
from typing import Any, Mapping, Sequence

from oellm_autoexp.rl.episode import parse_tool_calls
from oellm_autoexp.rl.tools import validate_arguments

from .user_sim import assistant_like as _assistant_like

_TOOLS_BLOCK = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)
_CALL_BLOCK = re.compile(r"<tool_call>.*?</tool_call>", re.S)


@dataclasses.dataclass
class FilterConfig:
    min_assistant_turns: int = 2
    max_assistant_turns: int = 15
    min_user_turns: int = 1
    max_user_turns: int = 8
    max_same_call: int = 3
    max_consecutive_same: int = 2
    max_line_repeats: int = 6
    max_tool_errors: int = 4
    max_chars: int = 200_000
    require_final_answer: bool = True

    @classmethod
    def from_dict(cls, d: Mapping | None) -> "FilterConfig":
        d = dict(d or {})
        known = {f.name for f in dataclasses.fields(cls)}
        bad = set(d) - known
        if bad:
            raise ValueError(f"unknown filter keys {sorted(bad)}")
        return cls(**d)


def schemas_from_system(system: str) -> list[dict]:
    """Schemas of the LAST <tools> block (a pi system prompt has its own prose <tools> section before ours)."""
    blocks = _TOOLS_BLOCK.findall(system or "")
    out = []
    for line in (blocks[-1].splitlines() if blocks else []):
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _fn(schema: Mapping) -> Mapping:
    return schema.get("function", schema)


def _split(content: str) -> tuple[str, str, bool]:
    """(reasoning, visible-without-calls, think_closed) of one assistant text."""
    text = content or ""
    closed = True
    reasoning = ""
    if "<think>" in text or "</think>" in text:
        if "</think>" in text:
            head, _, text = text.rpartition("</think>")
            reasoning = head.split("<think>", 1)[-1]
        else:
            closed = False
            reasoning, text = text.split("<think>", 1)[1], ""
    return reasoning.strip(), _CALL_BLOCK.sub("", text).strip(), closed


def _repeats(text: str) -> int:
    units = [u.strip() for u in re.split(r"\n|(?<=[.!?])\s+", text) if len(u.strip()) >= 20]
    if not units:
        return 0
    return max(collections.Counter(units).values())


def check_conversation(conv: Sequence[Mapping[str, Any]], schemas: Sequence[Mapping] | None = None,
                       cfg: FilterConfig | None = None, tool_error_flags: Sequence[bool] | None = None
                       ) -> tuple[list[str], dict]:
    cfg = cfg or FilterConfig()
    if schemas is None:
        schemas = schemas_from_system(conv[0]["content"]) if conv and conv[0]["role"] == "system" else []
    by_name = {_fn(s)["name"]: _fn(s).get("parameters") or {} for s in schemas}
    reasons: list[str] = []
    stats = collections.Counter()
    calls_seen: collections.Counter = collections.Counter()
    prev_calls: list[str] | None = None
    consecutive = 0
    prev_visible = None
    total_chars = 0
    last_role, last_had_calls = None, False
    for m in conv:
        role, content = m["role"], m.get("content") or ""
        total_chars += len(content)
        if role == "user":
            stats["user_turns"] += 1
            if stats["user_turns"] > 1 and _assistant_like(content):   # the first turn is the task template
                reasons.append("user_role_flip")
        elif role == "tool":
            stats["tool_results"] += 1
            c = content.strip()
            if c.startswith("<tool_response>"):
                c = c[len("<tool_response>"):].rsplit("</tool_response>", 1)[0].strip()
            if c.startswith("Error:") or c.startswith('{"error"'):
                stats["tool_errors"] += 1
        elif role == "assistant":
            stats["assistant_turns"] += 1
            reasoning, visible, closed = _split(content)
            if not closed:
                reasons.append("unclosed_think")
            stats["reasoning_chars"] += len(reasoning)
            calls, _vis, _closed = parse_tool_calls(content, max_calls=64)
            if len(calls) > 1:
                stats["parallel_turns"] += 1
            stats["tool_calls"] += len(calls)
            keys = []
            for c in calls:
                if not c.ok:
                    reasons.append("invalid_call_json")
                    continue
                params = by_name.get(c.name)
                if params is None:
                    reasons.append("hallucinated_tool")
                    continue
                props = params.get("properties") or {}
                if isinstance(c.arguments, Mapping) and any(k not in props for k in c.arguments) and \
                        params.get("additionalProperties", False) is not True:
                    reasons.append("hallucinated_arg")
                err = validate_arguments(params, c.arguments)
                if err:
                    reasons.append("schema_violation")
                key = c.name + json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)
                calls_seen[key] += 1
                keys.append(key)
            if not calls and not visible:
                reasons.append("empty_answer")
            if keys and keys == prev_calls:
                consecutive += 1
                if consecutive >= cfg.max_consecutive_same:
                    reasons.append("call_loop")
            else:
                consecutive = 0
            prev_calls = keys or None
            if not calls and visible:
                if prev_visible is not None and visible == prev_visible:
                    reasons.append("repeated_text")
                prev_visible = visible
            if _repeats(reasoning) > cfg.max_line_repeats or _repeats(visible) > cfg.max_line_repeats:
                reasons.append("repetition")
            last_had_calls = bool(calls)
        last_role = role
    if calls_seen and max(calls_seen.values()) > cfg.max_same_call:
        reasons.append("repeated_call")
    if cfg.require_final_answer and (last_role != "assistant" or last_had_calls):
        reasons.append("unfinished")
    if not cfg.min_assistant_turns <= stats["assistant_turns"] <= cfg.max_assistant_turns:
        reasons.append("assistant_turns")
    if not cfg.min_user_turns <= stats["user_turns"] <= cfg.max_user_turns:
        reasons.append("user_turns")
    n_err = stats["tool_errors"] if tool_error_flags is None else sum(map(bool, tool_error_flags))
    if n_err > cfg.max_tool_errors:
        reasons.append("tool_errors")
    if total_chars > cfg.max_chars:
        reasons.append("too_long")
    stats["chars"] = total_chars
    # unique, order kept
    seen: set = set()
    reasons = [r for r in reasons if not (r in seen or seen.add(r))]
    return reasons, dict(stats)
