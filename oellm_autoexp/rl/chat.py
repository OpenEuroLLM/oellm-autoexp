"""ChatML + tool format helpers, matching our template
(``oellm_autoexp/hf_export/chat_template_oellm.jinja`` == Megatron SFT chatml == the
pretraining agent-data rendering):

    <bos><|im_start|>system
    {system prompt}

    <tools>
    {"type": "function", "function": {...}}
    </tools><|im_end|>
    <|im_start|>user
    {task}<|im_end|>
    <|im_start|>assistant
    <think>
    ...
    </think>

    <tool_call>
    {"name": "read_file", "arguments": {"path": "a.txt"}}
    </tool_call><|im_end|>
    <|im_start|>tool
    <tool_response>
    ...
    </tool_response><|im_end|>
    <|im_start|>assistant
    ...

Turns are joined by "\n"; one ``tool`` turn per tool result. The template prepends an
empty think block to assistant content that does not start with ``<think>``, so the
backend must return the raw generation (reasoning included) as the message content for the
history to stay append-only.

The inference backend applies the chat template; this module renders the pieces the
environment owns (the tool block in the system turn, the tool-response turns) and a
reference renderer used by the fake interface and for logging.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping, Sequence

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"


def render_tools_block(tool_schemas: Iterable[Mapping[str, Any]]) -> str:
    lines = ["<tools>"]
    lines += [json.dumps(schema, ensure_ascii=False) for schema in tool_schemas]
    lines.append("</tools>")
    return "\n".join(lines)


def system_with_tools(system: str | None, tool_schemas: Sequence[Mapping[str, Any]]) -> str:
    """System turn content with the <tools> block appended after a blank line."""
    if not tool_schemas:
        return system or ""
    block = render_tools_block(tool_schemas)
    return f"{system}\n\n{block}" if system else block


def wrap_tool_response(content: str) -> str:
    return f"<tool_response>\n{content}\n</tool_response>"


def render_tool_responses(contents: Sequence[str]) -> str:
    """All results of one assistant turn in a single turn (Qwen ``user`` layout)."""
    return "\n".join(wrap_tool_response(c) for c in contents)


def _role_content(m: Any) -> tuple[str, str]:
    if isinstance(m, Mapping):
        return m["role"], m["content"]
    return m.role, m.content


def render_chatml(messages: Sequence[Any], add_generation_prompt: bool = True,
                  bos: str = "") -> str:
    """Reference rendering (messages: objects or dicts with role/content). Assistant content
    is rendered verbatim (reasoning kept), so a multi-turn prompt extends the previous
    turn's prompt + generation exactly."""
    turns = [f"{IM_START}{role}\n{content}{IM_END}" for role, content in map(_role_content, messages)]
    text = bos + "\n".join(turns)
    if add_generation_prompt:
        text += ("\n" if turns else "") + f"{IM_START}assistant\n"
    return text


def split_thinking(text: str) -> tuple[str, str, bool]:
    """Return (thinking, visible_text, think_closed).

    An unclosed ``<think>`` means everything after it is reasoning (generation was cut or
    the model never finished thinking): visible text is empty and think_closed False.
    A response without any ``<think>`` is entirely visible.
    """
    if "</think>" in text:
        head, _, tail = text.rpartition("</think>")
        thinking = head.split("<think>", 1)[-1]
        return thinking.strip(), tail.strip(), True
    if "<think>" in text:
        before, _, after = text.partition("<think>")
        return after.strip(), before.strip(), False
    return "", text.strip(), True


def strip_thinking(text: str) -> str:
    return split_thinking(text)[1]
