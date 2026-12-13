"""The OELLM ChatML chat template (chat_template_oellm.jinja) for HF tokenizer directories.

The template renders exactly what Megatron's SFT format ``--sft-tokenizer-prompt-format chatml``
trains on (and what the pretraining chat / agent sets were rendered as): see the template's header
and tests/unit/test_chat_template_oellm.py. ``install_chat_template`` writes it into a tokenizer (or
export) directory: ``chat_template.jinja`` plus the ``chat_template`` field of
``tokenizer_config.json`` (older transformers / vLLM read only the latter).
"""

from __future__ import annotations

import json
from pathlib import Path

TEMPLATE_PATH = Path(__file__).resolve().parent / "chat_template_oellm.jinja"


def chat_template() -> str:
    return TEMPLATE_PATH.read_text(encoding="utf-8")


def install_chat_template(directory: str | Path, template: str | None = None) -> Path:
    """Write the template into ``directory`` (which must hold a tokenizer_config.json); returns the .jinja path."""
    directory = Path(directory)
    template = chat_template() if template is None else template
    cfg_path = directory / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["chat_template"] = template
    cfg_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out = directory / "chat_template.jinja"
    out.write_text(template, encoding="utf-8")
    return out


# ------------------------------------------------------------------------------------------------ mode flag
# Explicit thinking-mode control (docs/nucleus_hybrid_posttraining/anneal_hub_actions.md §2): "/think" or
# "/no_think" as the last line of the system turn (a system turn holding only the flag when there is none).
# Training data (build_chat_mask_data.py --mode-flag system) carries it on a fixed fraction of the
# single-mode conversations; the rest have no flag, so the no-flag behaviour is the data's default. At
# inference the template renders the same thing with ``mode_flag=True`` (+ ``enable_thinking``):
#     tok.apply_chat_template(msgs, mode_flag=True, enable_thinking=False, add_generation_prompt=True)
#  == tok.apply_chat_template(apply_mode_flag(msgs, False), enable_thinking=False, add_generation_prompt=True)
# Without ``mode_flag`` the template renders exactly as before (backward compatible).
MODE_FLAGS = {True: "/think", False: "/no_think"}


def _text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(p.get("text") or "" if isinstance(p, dict) else str(p) for p in content)


def reasoning_text(message: dict) -> str:
    """The reasoning of an assistant message: ``reasoning_content``, else an inline leading <think> block."""
    rc = message.get("reasoning_content") or ""
    if isinstance(rc, str) and rc.strip():
        return rc
    c = _text(message.get("content")).lstrip()
    if c.startswith("<think>"):
        return c[len("<think>"):].split("</think>", 1)[0]
    return ""


def conversation_mode(messages: list[dict]) -> bool | None:
    """True (every assistant turn reasons), False (none does: the empty think block), None (mixed / none)."""
    modes = {bool(reasoning_text(m).strip()) for m in messages if m.get("role") == "assistant"}
    return modes.pop() if len(modes) == 1 else None


THINKING_LEVELS = ("low", "medium", "high")  # "/think <level>"; a bare "/think" (or no flag) = medium


def apply_mode_flag(messages: list[dict], think: bool, level: str | None = None) -> list[dict]:
    """A copy of ``messages`` with the mode flag as the system turn's last line (what the template renders
    with ``mode_flag=True, enable_thinking=think[, thinking_level=level]``)."""
    flag = MODE_FLAGS[bool(think)]
    if think and level is not None:
        if level not in THINKING_LEVELS:
            raise ValueError(f"thinking level {level!r} not in {THINKING_LEVELS}")
        flag = f"{flag} {level}"
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        c = _text(out[0].get("content")).rstrip()
        out[0]["content"] = (c + "\n\n" + flag) if c.strip() else flag
    else:
        keys = out[0].keys() if out else ("role", "content")
        sys_msg = dict.fromkeys(keys)
        sys_msg.update(role="system", content=flag)
        out.insert(0, sys_msg)
    return out


def requested_mode(messages: list[dict]) -> bool | None:
    """The mode a conversation's system turn asks for (its last line "/think" / "/no_think"), else None."""
    if not messages or messages[0].get("role") != "system":
        return None
    lines = _text(messages[0].get("content")).rstrip().splitlines()
    last = lines[-1].strip() if lines else ""
    if last.startswith("/think ") and last[len("/think "):] in THINKING_LEVELS:
        return True
    return {"/think": True, "/no_think": False}.get(last)


def requested_level(messages: list[dict]) -> str | None:
    """The thinking level a conversation's flag asks for: "low" / "medium" / "high" ("/think" alone = "medium"),
    "no_think" for "/no_think", None without a flag."""
    mode = requested_mode(messages)
    if mode is None:
        return None
    if mode is False:
        return "no_think"
    last = _text(messages[0].get("content")).rstrip().splitlines()[-1].strip()
    return last[len("/think "):] if last.startswith("/think ") else "medium"
