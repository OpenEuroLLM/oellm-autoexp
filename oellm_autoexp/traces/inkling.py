"""Inkling 2 Small (thinkingmachines/Inkling-2-Small) request / response conversion for the teacher clients.

vLLM 0.35 serves Inkling 2 with a native renderer (``vllm/renderers/inkling.py`` + ``inkling_encoding.py``,
``tokenizer_mode`` auto-set to ``inkling``): chat messages are rendered straight to token ids, no Jinja template.
Read from the 0.35.0 wheel (teacher_inkling2small.md §5); what differs from the DeepSeek / GLM servers:

* **Thinking effort** is a number in [0, 0.99] written into a system block ("Thinking effort level: 0.7"). The
  renderer takes the top-level ``reasoning_effort`` (OpenAI names only: none 0.0, minimal 0.1, low 0.2, medium 0.7,
  high 0.9, xhigh / max 0.99) or a number in ``chat_template_kwargs.reasoning_effort``; omitted = 0.9 (high).
  It reads NO other template kwarg, so our think-off convention (``chat_template_kwargs: {thinking: false}``,
  DeepSeek's ``thinking_mode: chat``) would be ignored and the model would think at 0.9 -> :func:`adapt_body` maps
  think-off to effort ``none`` (0.0) and our levels with :data:`EFFORT_MAP` (low / medium / high = Inkling's own
  low 0.2 / medium 0.7 / high 0.9; max -> xhigh 0.99). DeepSeek's numeric efforts 1-100 become x / 100 (<= 0.99).
* **Earlier reasoning** is rendered as a thinking block from the assistant message's ``reasoning`` field (the
  request schema has ``reasoning``, not ``reasoning_content``, so the latter would be dropped by validation) ->
  :func:`adapt_messages` renames it.
* **Tool calls** in the history need the OpenAI form (``function.name`` / ``function.arguments``; a JSON string or
  an object both work). A ``tool`` message is attributed to its call by ``name`` or by ``tool_call_id`` -> our flat
  ``{"id", "name", "arguments"}`` calls are converted, missing ids filled and an id-less tool message gets the next
  unanswered call's id.
* Replies with ``--reasoning-parser inkling --tool-call-parser inkling`` are plain OpenAI (``message.reasoning``,
  ``message.tool_calls`` with JSON-string arguments). Without the parsers the special tokens are skipped, so the
  blocks run together; :func:`normalize_choice` only parses the tool calls' argument strings and, when the
  markers survive (``skip_special_tokens: false``), splits ``<|content_thinking|>`` / ``<|content_text|>`` /
  ``<|content_invoke_tool_json|>`` blocks (:func:`split_raw`).

Everything here is pure (no HTTP); ``client.OpenAIClient(message_format="inkling")`` applies it per request.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping, Sequence

# our effort levels (and the OpenAI names) -> the names the Inkling renderer accepts
EFFORT_MAP = {"none": "none", "off": "none", "minimal": "minimal", "low": "low", "medium": "medium", "high": "high",
              "xhigh": "xhigh", "max": "xhigh"}
# the renderer's numeric value of each name (vllm/renderers/inkling.py _NAMED_REASONING_EFFORT, the card's template)
EFFORT_VALUE = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99}
MAX_EFFORT = 0.99
DEFAULT_EFFORT = 0.9      # the renderer's value when no effort is sent

THINK_OFF_KEYS = ("thinking", "enable_thinking")
_DROP_CTK = ("thinking", "enable_thinking", "thinking_mode", "reasoning_effort")
_MSG_KEYS = {"role", "content", "name", "tool_calls", "tool_call_id", "reasoning"}

# output blocks (vllm/parser/inkling.py), visible only with skip_special_tokens: false
_BLOCK = re.compile(r"(?:<\|message_model\|>[^<]*)?<\|content_(thinking|text|tool_error|invoke_tool_text|"
                    r"invoke_tool_json)\|>(.*?)(<\|end_message\|>|<\|content_model_end_sampling\|>|$)", re.S)
_MARKERS = ("<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>")


def map_effort(effort: Any) -> str | float | None:
    """Our effort level / an OpenAI name -> an Inkling name; a number -> a float in [0, 0.99] (DeepSeek's 1-100 scale
    is divided by 100); None stays None."""
    if effort is None or effort == "":
        return None
    if isinstance(effort, bool):
        raise ValueError(f"reasoning effort {effort!r} is not a level")
    if isinstance(effort, (int, float)):
        x = float(effort)
        if x < 0 or x > 100:
            raise ValueError(f"reasoning effort {effort!r} out of range (0-1 or 1-100)")
        return min(x / 100.0 if x > 1 else x, MAX_EFFORT)
    e = str(effort).strip().lower()
    try:
        return map_effort(float(e))
    except ValueError:
        pass
    if e not in EFFORT_MAP:
        raise ValueError(f"reasoning effort {effort!r} has no Inkling value (known: {sorted(EFFORT_MAP)})")
    return EFFORT_MAP[e]


def effort_value(effort: Any) -> float:
    """The number the renderer writes for ``effort`` (None -> the server default 0.9)."""
    m = map_effort(effort)
    if m is None:
        return DEFAULT_EFFORT
    return EFFORT_VALUE[m] if isinstance(m, str) else float(m)


def is_think_off(chat_template_kwargs: Mapping[str, Any] | None) -> bool:
    ctk = chat_template_kwargs or {}
    return any(ctk.get(k) is False for k in THINK_OFF_KEYS) or ctk.get("thinking_mode") == "chat"


def adapt_body(body: Mapping[str, Any]) -> dict:
    """A request body for the Inkling server: think-off -> ``reasoning_effort: none``; a named effort stays top-level
    (mapped), a numeric one goes to ``chat_template_kwargs.reasoning_effort`` (the top-level field only takes names);
    the think-off / DeepSeek kwargs the renderer ignores are removed, other ``chat_template_kwargs`` are kept."""
    out = {k: v for k, v in body.items() if k not in ("chat_template", "chat_template_kwargs")}
    ctk = dict(body.get("chat_template_kwargs") or {})
    eff = body.get("reasoning_effort")
    if eff is None:
        eff = ctk.get("reasoning_effort")
    if is_think_off(ctk):
        eff = "none"
    for k in _DROP_CTK:
        ctk.pop(k, None)
    out.pop("reasoning_effort", None)
    m = map_effort(eff)
    if isinstance(m, str):
        out["reasoning_effort"] = m
    elif m is not None:
        ctk["reasoning_effort"] = m
    if ctk:
        out["chat_template_kwargs"] = ctk
    return out


def _arguments_str(args: Any) -> str:
    if isinstance(args, str):
        return args
    return json.dumps(args if args is not None else {}, ensure_ascii=False)


def adapt_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict]:
    """OpenAI-style messages as we build them -> messages the Inkling renderer reads.

    * ``reasoning_content`` -> ``reasoning`` on assistant turns (rendered as a thinking block; callers decide whether
      to send it at all, teachers.yaml ``send_reasoning``);
    * our flat ``{"id", "name", "arguments"}`` calls -> ``{"id", "type": "function", "function": {...}}`` with the
      arguments as a JSON string; a call without an id gets ``call_<turn>_<i>``;
    * a ``tool`` message without ``tool_call_id`` gets the id of the next unanswered call of the preceding turn;
    * ``content: None`` -> ``""`` except on an assistant turn with tool calls; unknown keys are dropped.
    """
    out: list[dict] = []
    pending: list[str] = []
    for m in messages:
        role = m.get("role")
        msg = {k: v for k, v in m.items() if k in _MSG_KEYS and v is not None}
        if role == "assistant":
            reasoning = m.get("reasoning")
            if reasoning is None:
                reasoning = m.get("reasoning_content")
            if reasoning:
                msg["reasoning"] = reasoning
            else:
                msg.pop("reasoning", None)
        else:
            msg.pop("reasoning", None)
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for i, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function") or {}
                name = fn.get("name") or tc.get("name")
                args = fn.get("arguments", tc.get("arguments"))
                cid = str(tc.get("id") or f"call_{len(out)}_{i}")
                calls.append({"id": cid, "type": "function",
                              "function": {"name": name, "arguments": _arguments_str(args)}})
            msg["tool_calls"] = calls
            pending = [c["id"] for c in calls]
            if m.get("content") is None:
                msg.pop("content", None)
        elif role == "tool":
            cid = m.get("tool_call_id") or (pending[0] if pending else f"call_{len(out)}")
            cid = str(cid)
            if cid in pending:
                pending.remove(cid)
            msg["tool_call_id"] = cid
            msg["content"] = m.get("content") if m.get("content") is not None else ""
        else:
            msg["content"] = m.get("content") if m.get("content") is not None else ""
            msg.pop("tool_calls", None)
        out.append(msg)
    return out


def adapt_request(messages: Sequence[Mapping[str, Any]], body: Mapping[str, Any]) -> tuple[list[dict], dict]:
    return adapt_messages(messages), adapt_body(body)


# --------------------------------------------------------------------------- responses

def _parse_args(args: Any) -> Any:
    if isinstance(args, str):
        try:
            return json.loads(args) if args.strip() else {}
        except ValueError:
            return args       # kept raw; convert.py records the trace as invalid
    return args


def split_raw(content: str) -> dict:
    """A raw Inkling completion with its block markers -> {"reasoning", "content", "tool_calls", "problems"}.

    Blocks may repeat in any order (``<|content_thinking|>`` reasoning, ``<|content_text|>`` / tool-error text,
    ``<|content_invoke_tool_json|>{"name", "args"}`` calls). An unterminated thinking block (cut by max_tokens) ->
    ``think_unclosed``; an unparsable call payload is kept raw with ``tool_call_unparsable``."""
    text = content or ""
    reasoning, parts, calls, problems = [], [], [], []
    for kind, body, end in (m.groups() for m in _BLOCK.finditer(text)):
        if kind == "thinking":
            reasoning.append(body)
            if not end:
                problems.append("think_unclosed")
        elif kind == "invoke_tool_json":
            try:
                val = json.loads(body)
                calls.append({"id": None, "name": val.get("name"), "arguments": val.get("args", {})})
            except (ValueError, AttributeError):
                calls.append({"id": None, "name": None, "arguments": body})
                problems.append("tool_call_unparsable")
        else:
            parts.append(body)
    return {"reasoning": "".join(reasoning).strip(), "content": "".join(parts).strip(), "tool_calls": calls,
            "problems": problems}


def normalize_choice(msg: Mapping[str, Any]) -> dict:
    """An OpenAI ``message`` from the Inkling server -> {"content", "reasoning", "tool_calls"} (flat calls with parsed
    arguments). Block markers left in the content (parsers off, skip_special_tokens false) are split."""
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        calls.append({"id": tc.get("id"), "name": fn.get("name") or tc.get("name"),
                      "arguments": _parse_args(fn.get("arguments", tc.get("arguments")))})
    if any(mk in content for mk in _MARKERS):
        raw = split_raw(content)
        content = raw["content"]
        if raw["reasoning"]:
            reasoning = (reasoning or "") + ("\n\n" if reasoning else "") + raw["reasoning"]
        calls += raw["tool_calls"]
    return {"content": content, "reasoning": reasoning, "tool_calls": calls}
