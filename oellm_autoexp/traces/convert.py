"""Teacher output -> our ChatML conversation (the normalized message schema of
scripts/posttrain/sft/build_sft_jsonl.py: role, content, reasoning_content, tool_calls, tools),
with style normalization.

Normalization steps (each counted in the stats; ``action: drop`` rules drop the trace):

* reasoning: the server's separate reasoning field if present, else inline thinking blocks in
  the content -- ``<think>``, ``<thinking>``, ``◁think▷``, ``<seed:think>``, ``[THINK]``,
  ``<|begin_of_thought|>`` ... -- are moved out (a leading unclosed opener means the whole
  text is reasoning); empty reasoning -> no reasoning (the renderer then writes the empty think
  block, our no-think form); leftover delimiters inside the text are removed.
* teacher special tokens that leaked into text (``<|im_end|>``, ``<｜end▁of▁sentence｜>``,
  MiniMax ``]~b]``, ...) are removed.
* identity: sentences in which the model names itself or its maker (``I am Kimi``, ``As
  DeepSeek``, ``developed by Moonshot AI``, ...) are removed from the answer and the reasoning;
  a trace whose answer still names a model / lab that the prompt did not mention is dropped.
* tool calls: canonical ``{"name", "arguments"}`` JSON (arguments re-dumped from parsed JSON, as
  the SFT renderer and our HF template expect); unparsable arguments drop the trace.
* whitespace: trailing spaces stripped, 3+ newlines collapsed to 2 (outside code fences).
* ``mode: nothink`` drops the reasoning (instruct-style data from the same traces).

The output row ``{"id", "source", "messages", "meta"}`` is a valid input of
build_sft_jsonl.py (format ``messages``) and is checked with its own ``to_conversation``.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]

# opener, closer
THINK_TAGS = [
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<seed:think>", "</seed:think>"),
    ("◁think▷", "◁/think▷"),
    ("[THINK]", "[/THINK]"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("<reasoning>", "</reasoning>"),
]
_SPECIAL = re.compile(
    r"<\|(?:im_end|im_start|endoftext|end|eot_id|eom_id|end_of_text|assistant|user|system|observation|"
    r"return|call|start|message|channel|constrain)\|>"
    r"|<｜[^｜<>\n]{1,40}｜>|<\|[a-z_]{2,30}\|>|\]~b\]|\[e~\[|\]<\]|\[>\[|<\|tool_calls_section_(?:begin|end)\|>"
)
MODEL_NAMES = r"(?:DeepSeek|NemoChonk|Inkling|Thinking Machines(?: Lab)?|Kimi|Moonshot(?: AI)?|ChatGLM|GLM(?:-\d[\w.]*)?|Zhipu(?: AI)?|Z\.ai|MiniMax|Qwen|" \
              r"Tongyi|Alibaba Cloud|ChatGPT|GPT-\d[\w.]*|OpenAI|Claude|Anthropic|Gemini|Llama|Mistral)"
_IDENTITY = re.compile(
    r"[^.!?\n]*\b(?:I am|I'm|my name is|I was (?:developed|created|trained|made|built)|"
    r"(?:developed|created|trained|made|built) by)\b[^.!?\n]{0,60}?\b" + MODEL_NAMES + r"\b[^.!?\n]*[.!?]?",
    re.I)
_NAME = re.compile(r"\b" + MODEL_NAMES + r"\b")
# names distinctive enough to drop a trace for (not Claude Shannon, the Gemini constellation, ...)
# "Inkling" alone is an English word ("I had an inkling"): only the versioned name / the lab count as a leak
_LEAK = re.compile(r"\b(?:DeepSeek|Mistral AI|NemoChonk|Inkling[- ](?:2|Small|Mini)|Thinking Machines|Kimi|Moonshot AI|ChatGLM|GLM-\d[\w.]*|Zhipu|Z\.ai|MiniMax|Qwen|Tongyi|"
                   r"ChatGPT|GPT-\d[\w.]*|OpenAI|Anthropic)\b")
_FENCE = re.compile(r"(```.*?```)", re.S)


def _sft_builder():
    spec = importlib.util.spec_from_file_location(
        "oellm_build_sft_jsonl", ROOT / "scripts/posttrain/sft/build_sft_jsonl.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_BUILDER = None


def builder():
    global _BUILDER
    if _BUILDER is None:
        _BUILDER = _sft_builder()
    return _BUILDER


def split_inline_reasoning(text: str) -> tuple[str, str, bool]:
    """(reasoning, visible, closed) for any of THINK_TAGS. A closer without opener (DeepSeek /
    Qwen templates put the opener in the prompt) splits at the last closer."""
    for op, cl in THINK_TAGS:
        if cl in text:
            head, _, tail = text.rpartition(cl)
            reasoning = head.split(op, 1)[-1] if op in head else head
            return reasoning.strip(), tail.strip(), True
        stripped = text.lstrip()
        if stripped.startswith(op):
            return stripped[len(op):].strip(), "", False
    return "", text.strip(), True


def strip_specials(text: str) -> str:
    out = _SPECIAL.sub("", text)
    for op, cl in THINK_TAGS:
        out = out.replace(op, "").replace(cl, "")
    return out


def tidy_whitespace(text: str) -> str:
    parts = _FENCE.split(text)
    for i in range(0, len(parts), 2):  # outside code fences only
        p = re.sub(r"[ \t]+\n", "\n", parts[i])
        parts[i] = re.sub(r"\n{3,}", "\n\n", p)
    return "".join(parts).strip()


def remove_identity(text: str, allowed: set[str] | frozenset = frozenset()) -> tuple[str, int]:
    """Drop first-person identity sentences naming a model / lab, unless the prompt itself
    mentions every name in the sentence (a question about LLMs)."""
    n = 0

    def sub(m):
        nonlocal n
        if names_mentioned(m.group(0)) <= allowed:
            return m.group(0)
        n += 1
        return ""
    parts = _FENCE.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _IDENTITY.sub(sub, parts[i])
    return "".join(parts), n


def names_mentioned(text: str, pattern: re.Pattern = _NAME) -> set[str]:
    return {m.group(0).lower() for m in pattern.finditer(_FENCE.sub("", text))}


def canon_call(call: Mapping[str, Any]) -> dict:
    """{"name", "arguments"} (dict or JSON string) -> normalized tool_calls entry; raises
    ValueError on unparsable arguments."""
    name = call.get("name") or (call.get("function") or {}).get("name")
    args = call.get("arguments", (call.get("function") or {}).get("arguments"))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            raise ValueError(f"tool call {name}: arguments are not JSON") from None
    if not name or not isinstance(args, dict):
        raise ValueError(f"bad tool call {call}")
    return {"type": "function", "function": {"name": name,
                                             "arguments": json.dumps(args, ensure_ascii=False)}}


class Rejected(ValueError):
    pass


def normalize_assistant(content: str, reasoning: str | None, tool_calls: Sequence[Mapping] | None,
                        prompt_text: str = "", mode: str = "think", identity: str = "drop",
                        stats: dict | None = None) -> dict:
    """One assistant turn -> normalized message dict. Raises Rejected."""
    stats = stats if stats is not None else {}
    content = content or ""
    closed = True
    if not reasoning:
        reasoning, content, closed = split_inline_reasoning(content)
    else:
        r2, content, _ = split_inline_reasoning(content)  # stray inline block next to the field
        if r2:
            reasoning = reasoning.rstrip() + "\n\n" + r2
    if not closed:
        raise Rejected("unclosed reasoning (no answer)")
    reasoning = tidy_whitespace(strip_specials(reasoning or ""))
    content = tidy_whitespace(strip_specials(content))
    if identity != "keep":
        allowed = names_mentioned(prompt_text)
        content, n1 = remove_identity(content, allowed)
        reasoning, n2 = remove_identity(reasoning, allowed)
        if n1 or n2:
            stats["identity_sentences_removed"] = stats.get("identity_sentences_removed", 0) + n1 + n2
        content, reasoning = tidy_whitespace(content), tidy_whitespace(reasoning)
        leaked = names_mentioned(content, _LEAK) - allowed
        if leaked and identity == "drop":
            raise Rejected(f"model/lab name in answer: {sorted(leaked)[0]}")
    calls = [canon_call(c) for c in (tool_calls or [])]
    if mode == "nothink":
        reasoning = ""
    if not content and not calls:
        raise Rejected("empty answer")
    return {"role": "assistant", "content": content, "reasoning_content": reasoning or None,
            "tool_calls": calls or None, "tools": None}


def _msg(role: str, content: str, tools: Any = None) -> dict:
    return {"role": role, "content": content, "reasoning_content": None, "tool_calls": None,
            "tools": tools}


def record_to_conversation(rec: Mapping[str, Any], mode: str = "think", identity: str = "drop",
                           system: str | None = None, stats: dict | None = None) -> list[dict]:
    """Generation record -> normalized messages.

    Single-turn records carry ``messages`` (the prompt) + ``content`` / ``reasoning`` /
    ``tool_calls``; agentic records carry ``conversation`` (our-format turns from
    rl.EpisodeRunner: assistant texts with inline <think> / <tool_call>, tool turns) and
    ``tools`` (schemas)."""
    stats = stats if stats is not None else {}
    prompt_msgs = rec.get("messages") or []
    prompt_text = "\n".join(str(m.get("content") or "") for m in prompt_msgs)
    out: list[dict] = []
    if rec.get("conversation"):
        from oellm_autoexp.rl.episode import parse_tool_calls

        tools = rec.get("tools")
        for m in rec["conversation"]:
            role, content = m["role"], m.get("content") or ""
            if role == "system":
                content = re.sub(r"\n*<tools>\n.*?\n</tools>\s*$", "", content, flags=re.S)
                out.append(_msg("system", content))
            elif role == "user":
                prompt_text += "\n" + content
                out.append(_msg("user", content))
            elif role == "tool":
                c = content.strip()
                if c.startswith("<tool_response>") and c.endswith("</tool_response>"):
                    c = c[len("<tool_response>"):-len("</tool_response>")].strip("\n")
                out.append(_msg("tool", c))
            elif role == "assistant":
                calls, visible, _closed = parse_tool_calls(content, max_calls=64)
                if any(not c.ok for c in calls):
                    raise Rejected("malformed tool call in trace")
                reasoning, _vis, _ = split_inline_reasoning(content)
                vis = re.sub(r"<tool_call>.*?</tool_call>", "", visible, flags=re.S)
                out.append(normalize_assistant(vis, reasoning, [{"name": c.name, "arguments": c.arguments}
                                                                for c in calls],
                                               prompt_text, mode, identity, stats))
        if tools:
            if not out or out[0]["role"] != "system":
                out.insert(0, _msg("system", system or ""))
            out[0]["tools"] = json.dumps(list(tools), ensure_ascii=False)
    else:
        for m in prompt_msgs:
            out.append(_msg(m["role"], m.get("content") or ""))
        if system and not (out and out[0]["role"] == "system"):
            out.insert(0, _msg("system", system))
        out.append(normalize_assistant(rec.get("content") or "", rec.get("reasoning"),
                                       rec.get("tool_calls"), prompt_text, mode, identity, stats))
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if not out:
        raise Rejected("no assistant turn")
    return out


def to_sft_row(trace: Mapping[str, Any], mode: str = "think", identity: str = "drop",
               system: str | None = None, stats: dict | None = None, validate: bool = True) -> dict:
    """Selected trace -> {"id", "source", "messages", "meta"} (build_sft_jsonl input)."""
    msgs = record_to_conversation(trace, mode, identity, system, stats)
    if validate:  # the SFT builder's own normalization must accept it unchanged in structure
        norm = builder().to_conversation({"messages": msgs}, "messages")
        if len(norm) != len(msgs):
            raise Rejected("SFT normalization changed the turn structure")
    meta_keys = ("item_id", "teacher", "repo", "revision", "engine", "sampling", "domain", "source",
                 "finish_reason", "usage", "verify", "student_nll", "difficulty", "selection",
                 "agentic", "language", "licence", "pool_meta")
    meta = {k: trace[k] for k in meta_keys if k in trace}
    meta["mode"] = mode
    return {"id": f"{trace['id']}:{mode}", "source": f"traces_{trace.get('teacher', 'unknown')}",
            "messages": msgs, "meta": meta}
