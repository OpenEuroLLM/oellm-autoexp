"""Our episode messages render through the real template (chat_template_oellm.jinja) exactly
like the reference ChatML renderer, and tools-in-system == the template's ``tools`` kwarg."""

import json
import os
from pathlib import Path

import pytest

from oellm_autoexp.rl.chat import render_chatml, system_with_tools, wrap_tool_response
from oellm_autoexp.rl.tools import build_toolset, expand_tool_names

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / "oellm_autoexp/hf_export/chat_template_oellm.jinja"
_CANDIDATES = [os.environ.get("OELLM_AGENT_TOKENIZER", ""),
               os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent")]
TOKENIZER = next((p for p in _CANDIDATES if p and os.path.exists(os.path.join(p, "tokenizer.json"))),
                 None)


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    if TOKENIZER is None:
        pytest.skip("tokenizer-256k-agent not available")
    t = transformers.AutoTokenizer.from_pretrained(TOKENIZER)
    t.chat_template = TEMPLATE.read_text()
    return t


def _conversation(schemas):
    call = {"name": "read_file", "arguments": {"path": "a.txt"}}
    return [
        {"role": "system", "content": system_with_tools("Be helpful.", schemas)},
        {"role": "user", "content": "Read a.txt."},
        {"role": "assistant",
         "content": f"<think>\nI should read it.\n</think>\n\n<tool_call>\n{json.dumps(call)}\n</tool_call>"},
        {"role": "tool", "content": wrap_tool_response("     1\thello")},
        {"role": "tool", "content": wrap_tool_response("Error: unknown tool 'x'")},
        {"role": "assistant", "content": "<think>\ndone\n</think>\n\n<answer>hello</answer>"},
        {"role": "user", "content": "thanks"},
    ]


def test_runner_messages_match_template(tok):
    schemas = build_toolset(expand_tool_names(["fs", "exec", "web"])).schemas()
    conv = _conversation(schemas)
    rendered = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
    assert rendered == render_chatml(conv, bos=tok.bos_token or "")
    # tool schemas in the system turn == the template's own tools rendering
    plain = [dict(conv[0], content="Be helpful.")] + conv[1:]
    via_kwarg = tok.apply_chat_template(plain, tools=schemas, tokenize=False,
                                        add_generation_prompt=True)
    assert via_kwarg == rendered
    # token level: prompt of turn k+1 extends prompt+generation of turn k (append-only)
    turn1 = tok.apply_chat_template(conv[:2], tokenize=False, add_generation_prompt=True)
    turn1_full = turn1 + conv[2]["content"] + "<|im_end|>"
    turn2 = tok.apply_chat_template(conv[:5], tokenize=False, add_generation_prompt=True)
    assert turn2.startswith(turn1_full)
    ids1 = tok(turn1_full, add_special_tokens=False)["input_ids"]
    ids2 = tok(turn2, add_special_tokens=False)["input_ids"]
    assert ids2[: len(ids1)] == ids1
