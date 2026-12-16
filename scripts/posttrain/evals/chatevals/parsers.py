"""Harness-side output parsers: reasoning (``<think>…</think>``) and tool calls
(``<tool_call>{json}</tool_call>``), the formats of chat_template_oellm.jinja and of Qwen3 /
Qwen3.5. Servers run without --reasoning-parser / --tool-call-parser, and requests use
``skip_special_tokens: false`` so that tokens such as ``<tool_call>`` (id 11 in our tokenizer)
survive detokenization.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
from typing import Any

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# end-of-turn / end-of-text markers that may be left in the text with skip_special_tokens=false
END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<eos>", "</s>", "<|eot_id|>", "<|end|>")
START_MARKERS = ("<bos>", "<s>", "<|begin_of_text|>")


def strip_special(text: str) -> str:
    """Drop leading BOS markers and everything from the first end-of-turn marker on."""
    t = text
    for m in START_MARKERS:
        if t.startswith(m):
            t = t[len(m):]
    cut = len(t)
    for m in END_MARKERS:
        i = t.find(m)
        if i >= 0:
            cut = min(cut, i)
    return t[:cut]


@dataclasses.dataclass
class Parsed:
    answer: str  # visible answer (after </think>); "" when the thinking never closed
    reasoning: str | None  # thinking text, None when the model did not think
    think_closed: bool  # False: opened (or prefilled) thinking without </think>
    truncated: bool  # finish_reason == "length"

    @property
    def scorable(self) -> bool:
        return self.think_closed


def split_reasoning(text: str, finish_reason: str | None = "stop", thinking: bool = True,
                    reasoning_content: str | None = None) -> Parsed:
    """Split a completion into reasoning and answer.

    - ``</think>`` present: reasoning before the first one (a leading ``<think>`` dropped),
      answer after it. A template may prefill ``<think>\\n`` (Qwen3-Thinking-2507, Qwen3.5), so
      the completion can hold only the closing tag.
    - ``<think>`` without ``</think>``, or thinking requested and generation truncated with no
      closing tag: the thinking never closed; answer "" (scored as wrong, the standard rule).
    - otherwise the model answered without thinking: answer = text.
    ``reasoning_content``: a server-side reasoning parser already split the text.
    """
    truncated = finish_reason == "length"
    if reasoning_content is not None:
        return Parsed(strip_special(text).strip(), reasoning_content, True, truncated)
    t = strip_special(text)
    i = t.find(THINK_CLOSE)
    if i >= 0:
        reasoning = t[:i]
        j = reasoning.find(THINK_OPEN)
        if j >= 0:
            reasoning = reasoning[j + len(THINK_OPEN):]
        return Parsed(t[i + len(THINK_CLOSE):].strip(), reasoning.strip(), True, truncated)
    if THINK_OPEN in t or (thinking and truncated):
        j = t.find(THINK_OPEN)
        reasoning = t[j + len(THINK_OPEN):] if j >= 0 else t
        return Parsed("", reasoning.strip(), False, truncated)
    return Parsed(t.strip(), None, True, truncated)


# --------------------------------------------------------------------------- tool calls

_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|(?=<tool_call>)|\Z)", re.DOTALL)
_FENCED_JSON = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


@dataclasses.dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]


def _loads_lenient(s: str) -> Any:
    s = s.strip()
    m = _FENCED_JSON.match(s)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    try:  # python-literal dicts (single quotes, True/False/None)
        return ast.literal_eval(s)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        pass
    # trailing garbage after the object: decode the first JSON value only
    try:
        obj, _ = json.JSONDecoder().raw_decode(s)
        return obj
    except json.JSONDecodeError:
        return None


def _to_call(obj: Any) -> ToolCall | None:
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):  # OpenAI-style wrapper
        obj = obj["function"]
    name = obj.get("name")
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        parsed = _loads_lenient(args) if args.strip() else {}
        args = parsed
    if not isinstance(name, str) or not isinstance(args, dict):
        return None
    return ToolCall(name, args)


_XML_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*(?:</function>|\Z)", re.DOTALL)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _xml_call(block: str) -> Any:
    """Qwen3.5 / Qwen3-Coder / Qwen4 XML calls: <function=NAME><parameter=P>VALUE</parameter></function>.
    Values are JSON-decoded when they parse (numbers, lists, objects), else kept as strings."""
    m = _XML_FUNC.search(block)
    if not m:
        return None
    args: dict[str, Any] = {}
    for p in _XML_PARAM.finditer(m.group(2)):
        raw = p.group(2).strip()
        val = _loads_lenient(raw) if raw[:1] in "[{\"-0123456789tfn" else None
        args[p.group(1)] = raw if val is None and raw not in ("null",) else val
    return {"name": m.group(1), "arguments": args}


def parse_tool_calls(answer: str) -> tuple[list[ToolCall], int, str]:
    """Tool calls in a visible answer.

    Returns (calls, n_malformed, remaining content). A block may hold one JSON object or a JSON
    list of objects, or the XML form of Qwen3.5 / Qwen4 (``<function=..><parameter=..>``); a missing
    ``</tool_call>`` at the end of the text is tolerated.
    """
    calls: list[ToolCall] = []
    bad = 0
    for m in _TOOL_CALL.finditer(answer):
        body = m.group(1)
        obj = _xml_call(body) if body.lstrip().startswith("<function=") else _loads_lenient(body)
        objs = obj if isinstance(obj, list) else [obj]
        for o in objs:
            call = _to_call(o)
            if call is None:
                bad += 1
            else:
                calls.append(call)
    content = _TOOL_CALL.sub("", answer).strip()
    return calls, bad, content
