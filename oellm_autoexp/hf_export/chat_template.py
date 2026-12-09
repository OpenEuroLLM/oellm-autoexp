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
