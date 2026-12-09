#!/usr/bin/env python3
"""Install the OELLM ChatML chat template (oellm_autoexp/hf_export/chat_template_oellm.jinja) into a
copy of a tokenizer directory: the same rendering as Megatron's SFT format
``--sft-tokenizer-prompt-format chatml`` (docs/nucleus_hybrid_posttraining/README.md §5.1).

    python scripts/posttrain/sft/install_chat_template.py \
        --src ~/.cache/oellm/tokenizers/tokenizer-256k-agent --dst /tmp/tokenizer-256k-agent-chat
    python scripts/posttrain/sft/install_chat_template.py --dst <hf export dir> --in-place

The source directory is never modified; --in-place writes into --dst itself (e.g. an existing HF
export). Writes chat_template.jinja and the chat_template field of tokenizer_config.json, then
renders one conversation with transformers as a check.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from oellm_autoexp.hf_export.chat_template import install_chat_template  # noqa: E402

CHECK = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!", "reasoning_content": "Greet back."},
    {"role": "user", "content": "Bye"},
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", help="tokenizer directory to copy (not modified)")
    ap.add_argument("--dst", required=True, help="output directory")
    ap.add_argument("--in-place", action="store_true", help="install into --dst as it is (no --src)")
    ap.add_argument("--force", action="store_true", help="replace an existing --dst")
    ap.add_argument("--no-check", action="store_true", help="skip the transformers rendering check")
    a = ap.parse_args()
    dst = Path(a.dst)
    if a.in_place:
        if a.src:
            ap.error("--in-place takes no --src")
    else:
        if not a.src:
            ap.error("--src is required (or --in-place)")
        if dst.exists():
            if not a.force:
                ap.error(f"{dst} exists (use --force to replace it)")
            shutil.rmtree(dst)
        shutil.copytree(a.src, dst)
    path = install_chat_template(dst)
    print(f"wrote {path} and {dst / 'tokenizer_config.json'}:chat_template")
    if not a.no_check:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(dst))
        print(repr(tok.apply_chat_template(CHECK, tokenize=False, add_generation_prompt=True)))


if __name__ == "__main__":
    main()
