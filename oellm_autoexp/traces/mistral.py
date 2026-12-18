"""Mistral 5 (NemoChonk, tekken v15) request / response conversion for the teacher clients.

The Mistral-maintained vLLM fork serves Mistral 5 Flash with ``--tokenizer-mode mistral``. Its request path is
mistral-common, not a Jinja template, and it differs from the DeepSeek / GLM servers in four ways
(teacher_mistral5flash.md §3):

* ``chat_template`` / ``chat_template_kwargs`` are refused with HTTP 400 ("chat_template is not supported for
  Mistral tokenizers") -> :func:`adapt_body` removes them.
* ``reasoning_effort`` is a top-level field and only ``low`` | ``high`` | ``max`` are accepted (tekken.json
  ``model_settings_builder``); there is no thinking-off value, and an omitted effort means ``low`` on the server.
  Our levels map with :data:`EFFORT_MAP` (low -> low, medium -> high, high -> max).
* Tool-call ids must match ``^[a-zA-Z0-9]{9}$`` (mistral-common validator; the server only truncates ids longer
  than 9 characters, so our ``call_0_1`` ids are refused) -> :func:`adapt_messages` maps every id to a stable
  9-character id, the same one in the assistant's ``tool_calls`` and in the matching ``tool`` message.
* The raw output format is ``[THINK]...[/THINK]`` for reasoning and ``[TOOL_CALLS]name[ARGS]{json}`` (optionally
  ``[CALL_ID]id`` before ``[ARGS]``) for calls. With ``--reasoning-parser mistral --tool-call-parser mistral`` the
  server returns them as ``message.reasoning`` / ``message.tool_calls``; :func:`split_raw` is the fallback when
  they stay in the content (parser off, a malformed call the parser skipped, a recorded raw completion).

Everything here is pure (no HTTP); ``client.OpenAIClient(message_format="mistral")`` applies it per request.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

# our effort levels -> Mistral 5 values (tekken.json: low | high (default) | max)
EFFORT_MAP = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "max", "xhigh": "max",
              "max": "max"}
EFFORTS = ("low", "high", "max")

THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
TOOL_CALLS, ARGS, CALL_ID = "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]"
_ID_OK = re.compile(r"^[a-zA-Z0-9]{9}$")
_ALNUM = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
# request fields the mistral-common path refuses or ignores
_DROP_BODY = ("chat_template", "chat_template_kwargs")
_MSG_KEYS = {"role", "content", "name", "tool_calls", "tool_call_id"}


def map_effort(effort: Any) -> str | None:
    """Our effort level (or a Mistral value) -> ``low`` | ``high`` | ``max``; None stays None. DeepSeek's numeric
    efforts (1-100) map by thirds."""
    if effort is None or effort == "":
        return None
    if isinstance(effort, (int, float)) and not isinstance(effort, bool):
        return "low" if effort < 34 else ("high" if effort < 67 else "max")
    e = str(effort).strip().lower()
    if e.isdigit():
        return map_effort(int(e))
    if e not in EFFORT_MAP:
        raise ValueError(f"reasoning effort {effort!r} has no Mistral 5 value (known: {sorted(EFFORT_MAP)})")
    return EFFORT_MAP[e]


def tool_call_id(raw: Any) -> str:
    """A Mistral-valid id for ``raw``: kept when it already is one, else 9 characters of its sha256 (stable, so the
    same id in an assistant turn and in the matching tool message maps to the same value)."""
    s = "" if raw is None else str(raw)
    if _ID_OK.match(s):
        return s
    n = int.from_bytes(hashlib.sha256(s.encode()).digest()[:12], "big")
    out = []
    for _ in range(9):
        n, r = divmod(n, len(_ALNUM))
        out.append(_ALNUM[r])
    return "".join(out)


def _arguments_str(args: Any) -> str:
    if isinstance(args, str):
        return args
    return json.dumps(args if args is not None else {}, ensure_ascii=False)


def adapt_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict]:
    """OpenAI-style messages as we build them -> messages the mistral-common validator accepts.

    * tool-call ids -> :func:`tool_call_id` (assistant ``tool_calls[].id`` and ``tool.tool_call_id`` alike);
      a tool message without an id gets the id of the next unanswered call of the preceding assistant turn;
    * our flat ``{"id", "name", "arguments"}`` calls -> ``{"id", "type": "function", "function": {...}}`` with the
      arguments as a JSON string;
    * ``reasoning_content`` / ``reasoning`` and other non-OpenAI keys are dropped (the Mistral path has no field
      for earlier reasoning; teachers.yaml sets ``send_reasoning: false`` for it anyway);
    * ``content: None`` -> ``""`` except on an assistant turn that carries tool calls.
    """
    out: list[dict] = []
    pending: list[str] = []
    for m in messages:
        role = m.get("role")
        msg = {k: v for k, v in m.items() if k in _MSG_KEYS and v is not None}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for i, tc in enumerate(m["tool_calls"]):
                fn = tc.get("function") or {}
                name = fn.get("name") or tc.get("name")
                args = fn.get("arguments", tc.get("arguments"))
                cid = tool_call_id(tc.get("id") or f"{len(out)}_{i}")
                calls.append({"id": cid, "type": "function", "function": {"name": name,
                                                                          "arguments": _arguments_str(args)}})
            msg["tool_calls"] = calls
            pending = [c["id"] for c in calls]
            msg.setdefault("content", "")
        elif role == "tool":
            raw = m.get("tool_call_id")
            cid = tool_call_id(raw) if raw else (pending[0] if pending else tool_call_id(f"{len(out)}"))
            if cid in pending:
                pending.remove(cid)
            msg["tool_call_id"] = cid
            msg["content"] = m.get("content") if m.get("content") is not None else ""
        else:
            msg["content"] = m.get("content") if m.get("content") is not None else ""
            msg.pop("tool_calls", None)
        out.append(msg)
    return out


def adapt_body(body: Mapping[str, Any]) -> dict:
    """A request body for the Mistral server: chat-template fields dropped, the effort mapped to ``low|high|max``.
    A ``thinking: false`` / ``enable_thinking: false`` request (our think-off convention) becomes ``low``: the model
    always thinks, ``low`` is its shortest mode."""
    out = {k: v for k, v in body.items() if k not in _DROP_BODY}
    ctk = body.get("chat_template_kwargs") or {}
    eff = out.get("reasoning_effort", ctk.get("reasoning_effort"))
    if any(ctk.get(k) is False for k in ("thinking", "enable_thinking")) or ctk.get("thinking_mode") == "chat":
        eff = "low"
    if eff is not None:
        out["reasoning_effort"] = map_effort(eff)
    return out


def adapt_request(messages: Sequence[Mapping[str, Any]], body: Mapping[str, Any]) -> tuple[list[dict], dict]:
    return adapt_messages(messages), adapt_body(body)


# --------------------------------------------------------------------------- responses

def _scan_json(text: str, start: int) -> tuple[Any, int]:
    """One JSON value at ``text[start:]`` (leading spaces skipped) -> (value, end index); ValueError if none."""
    i = start
    while i < len(text) and text[i] in " \t\r\n":
        i += 1
    val, end = json.JSONDecoder().raw_decode(text, i)
    return val, end


def parse_tool_calls(text: str) -> tuple[str, list[dict], list[str]]:
    """``[TOOL_CALLS]name[ARGS]{...}`` (v11+; repeated, or several calls after one ``[TOOL_CALLS]``) and the legacy
    ``[TOOL_CALLS][{"name", "arguments"}, ...]`` -> (text before the first call, calls ``{"id", "name",
    "arguments"}``, problems). Unparsable arguments keep the raw string (convert.py then drops the trace)."""
    k = text.find(TOOL_CALLS)
    if k < 0:
        return text, [], []
    head, rest = text[:k], text[k:]
    calls: list[dict] = []
    problems: list[str] = []
    pos = 0
    while pos < len(rest):
        if rest.startswith(TOOL_CALLS, pos):
            pos += len(TOOL_CALLS)
        while pos < len(rest) and rest[pos] in " \t\r\n":
            pos += 1
        if pos >= len(rest):
            break
        if rest[pos] == "[" and not rest.startswith(ARGS, pos) and not rest.startswith(CALL_ID, pos):
            try:   # legacy: a JSON list of {"name", "arguments"}
                val, pos = _scan_json(rest, pos)
                for c in val if isinstance(val, list) else [val]:
                    calls.append({"id": c.get("id"), "name": c.get("name"), "arguments": c.get("arguments", {})})
            except (ValueError, AttributeError):
                problems.append("tool_calls_unparsable")
                break
            continue
        j = rest.find(ARGS, pos)
        if j < 0:
            problems.append("tool_call_without_args")
            break
        name, cid = rest[pos:j], None
        if CALL_ID in name:
            name, _, cid = name.partition(CALL_ID)
            cid = cid.strip() or None
        name = name.strip()
        try:
            args, pos = _scan_json(rest, j + len(ARGS))
        except ValueError:
            nxt = rest.find(TOOL_CALLS, j)
            raw = rest[j + len(ARGS): nxt if nxt >= 0 else len(rest)].strip()
            calls.append({"id": cid, "name": name, "arguments": raw})
            problems.append("tool_call_args_unparsable")
            if nxt < 0:
                break
            pos = nxt
            continue
        calls.append({"id": cid, "name": name, "arguments": args})
    return head, calls, problems


def split_raw(content: str) -> dict:
    """A raw Mistral completion (no server parsers) -> {"reasoning", "content", "tool_calls", "problems"}.

    ``[THINK]`` without ``[/THINK]`` (cut by max_tokens) -> everything is reasoning and ``problems`` has
    ``think_unclosed``. Leftover ``</s>`` is removed."""
    text = (content or "").replace("</s>", "")
    reasoning, problems = "", []
    if THINK_OPEN in text or THINK_CLOSE in text:
        if THINK_CLOSE in text:
            head, _, tail = text.partition(THINK_CLOSE)
            reasoning = head.split(THINK_OPEN, 1)[-1]
            text = head.split(THINK_OPEN, 1)[0] + tail
        else:
            pre, _, reasoning = text.partition(THINK_OPEN)
            text = pre
            problems.append("think_unclosed")
    text, calls, tp = parse_tool_calls(text)
    return {"reasoning": reasoning.strip(), "content": text.strip(), "tool_calls": calls, "problems": problems + tp}


def normalize_choice(msg: Mapping[str, Any]) -> dict:
    """An OpenAI ``message`` from the Mistral server -> {"content", "reasoning", "tool_calls"} with the raw-format
    fallback applied (parsed fields win; raw ``[THINK]`` / ``[TOOL_CALLS]`` left in the content are split)."""
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments", tc.get("arguments"))
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                pass
        calls.append({"id": tc.get("id"), "name": fn.get("name") or tc.get("name"), "arguments": args})
    if THINK_OPEN in content or THINK_CLOSE in content or TOOL_CALLS in content:
        raw = split_raw(content)
        content = raw["content"]
        if raw["reasoning"]:
            reasoning = ((reasoning or "") + ("\n\n" if reasoning else "") + raw["reasoning"])
        calls += raw["tool_calls"]
    return {"content": content, "reasoning": reasoning, "tool_calls": calls}
