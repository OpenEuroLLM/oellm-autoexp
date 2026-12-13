"""The HF chat template (oellm_autoexp/hf_export/chat_template_oellm.jinja) == Megatron's SFT ChatML
(--sft-tokenizer-prompt-format chatml, sft_tokenizer.py) == the pretraining chat rendering
(scripts/datamix_v8/tokenize_gt.py chatml()), as token ids of tokenizer-256k-agent.

Skipped when the tokenizer is not present ($OELLM_AGENT_TOKENIZER or ~/.cache/oellm/tokenizers/...).
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
from pathlib import Path

import pytest

transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parents[2]
_CANDIDATES = [
    os.environ.get("OELLM_AGENT_TOKENIZER", ""),
    os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"),
    "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent",
]
TOKENIZER = next((p for p in _CANDIDATES if p and os.path.exists(os.path.join(p, "tokenizer.json"))), None)
pytestmark = pytest.mark.skipif(TOKENIZER is None, reason="tokenizer-256k-agent not available")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# by path: the module needs only numpy / transformers, not an importable megatron package
SFT = _load("oellm_sft_tokenizer", ROOT / "submodules/Megatron-LM/megatron/core/tokenizers/text/libraries/sft_tokenizer.py")
TOKGT = _load("oellm_tokenize_gt", ROOT / "scripts/datamix_v8/tokenize_gt.py")
TEMPLATE = (ROOT / "oellm_autoexp/hf_export/chat_template_oellm.jinja").read_text()

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Wetter in einer Stadt (°C)",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    },
    {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {}}}},
]

CONVS = {
    "plain": [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}],
    "system_think": [
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": "Prove that √2 is irrational."},
        {"role": "assistant", "content": "  Assume p/q ...", "reasoning_content": "\nClassic proof.\n"},
    ],
    "multiturn_mixed": [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": [{"type": "text", "text": "Tell me "}, {"type": "text", "text": "a joke."}]},
        {"role": "assistant", "content": "Why did ...", "reasoning_content": "Pick a short one."},
    ],
    "tools_system": [
        {"role": "system", "content": "Use tools when needed."},
        {"role": "user", "content": "Weather in Zürich and news?"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Two calls.",
            "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Zürich"}'}},
                {"type": "function", "function": {"name": "search", "arguments": {"q": "news", "n": 3}}},
            ],
        },
        {"role": "tool", "content": '{"temp": 4}'},
        {"role": "tool", "content": "<tool_response>\nheadlines\n</tool_response>"},
        {"role": "assistant", "content": "4 °C; headlines.", "reasoning_content": "Summarize."},
    ],
    "tools_no_system": [
        {"role": "user", "content": "Search cats"},
        {"role": "assistant", "content": "Searching.", "tool_calls": [{"function": {"name": "search", "arguments": "{}"}}]},
        {"role": "tool", "content": "cats!"},
        {"role": "assistant", "content": "Found cats."},
    ],
    "inline_think": [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "<think>\nalready inline\n</think>\n\nanswer"},
    ],
}
WITH_TOOLS = {"tools_system", "tools_no_system"}


@pytest.fixture(scope="module")
def hf():
    return transformers.AutoTokenizer.from_pretrained(TOKENIZER)


@pytest.fixture(scope="module")
def sft():
    return SFT.SFTTokenizer(TOKENIZER, "chatml")


def _megatron_conv(name, conv):
    """Megatron reads the tool schemas from the first message (a JSON string in the jsonl)."""
    conv = copy.deepcopy(conv)
    if name in WITH_TOOLS:
        conv[0]["tools"] = json.dumps(TOOLS, ensure_ascii=False)
    return conv


def _hf_ids(hf, conv, tools, **kw):
    out = hf.apply_chat_template(conv, tools=tools, chat_template=TEMPLATE, tokenize=True, **kw)
    return list(out["input_ids"] if hasattr(out, "keys") else out)


@pytest.mark.parametrize("name", sorted(CONVS))
def test_template_equals_megatron(hf, sft, name):
    conv = CONVS[name]
    tools = TOOLS if name in WITH_TOOLS else None
    ref = sft.tokenize_conversation(_megatron_conv(name, conv), return_target=False, add_generation_prompt=False)
    assert _hf_ids(hf, conv, tools) == ref.tolist()


@pytest.mark.parametrize("name", sorted(CONVS))
@pytest.mark.parametrize("thinking", [True, False])
def test_generation_prompt_equals_megatron(hf, sft, name, thinking):
    conv = CONVS[name]
    prompt = conv[: max(i for i, m in enumerate(conv) if m["role"] != "assistant") + 1]
    tools = TOOLS if name in WITH_TOOLS else None
    ref = sft.tokenize_conversation(
        _megatron_conv(name, prompt), return_target=False, add_generation_prompt=True, enable_thinking=thinking
    )
    ids = _hf_ids(hf, prompt, tools, add_generation_prompt=True, enable_thinking=thinking)
    assert ids == ref.tolist()
    tail = "<|im_start|>assistant\n" + ("" if thinking else "<think>\n\n</think>\n\n")
    assert hf.decode(ids).endswith(tail)
    # without the kwarg = thinking on (the model opens <think> itself)
    if thinking:
        assert _hf_ids(hf, prompt, tools, add_generation_prompt=True) == ids


def test_tools_in_message_equals_kwarg(hf):
    conv = CONVS["tools_no_system"]
    in_msg = copy.deepcopy(conv)
    in_msg[0]["tools"] = TOOLS
    assert _hf_ids(hf, in_msg, None) == _hf_ids(hf, conv, TOOLS)


@pytest.mark.parametrize("name", sorted(CONVS))
def test_pretraining_rendering(hf, name):
    """With reasoning on every assistant turn (and the tool-call arguments as the canonical JSON the
    pretraining renderer re-dumps), the template is the pretraining text, <bos> first. A tool result
    that already carries <tool_response> (ShareGPT-style data) is not wrapped twice: there the
    pretraining's sharegpt() path kept the value as it was, so it is unwrapped here for chatml()."""
    conv = copy.deepcopy(CONVS[name])
    for m in conv:
        if m["role"] == "tool" and m["content"].startswith("<tool_response>\n"):
            m["content"] = m["content"].removeprefix("<tool_response>\n").removesuffix("\n</tool_response>")
        if m["role"] == "assistant" and not m.get("reasoning_content") and not m["content"].startswith("<think>"):
            m["reasoning_content"] = "r"
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc)
            if not isinstance(fn["arguments"], str):
                fn["arguments"] = json.dumps(fn["arguments"], ensure_ascii=False)
    tools = TOOLS if name in WITH_TOOLS else None
    text = hf.apply_chat_template(conv, tools=tools, chat_template=TEMPLATE, tokenize=False)
    assert text == "<bos>" + TOKGT.chatml(conv, tools)


def test_installed_template(tmp_path, hf):
    from oellm_autoexp.hf_export.chat_template import install_chat_template

    dst = tmp_path / "tok"
    shutil.copytree(TOKENIZER, dst)
    install_chat_template(dst)
    assert (dst / "chat_template.jinja").read_text() == TEMPLATE
    assert json.loads((dst / "tokenizer_config.json").read_text())["chat_template"] == TEMPLATE
    tok = transformers.AutoTokenizer.from_pretrained(str(dst))
    conv = CONVS["system_think"]
    assert list(tok.apply_chat_template(conv, tokenize=True)["input_ids"]) == _hf_ids(hf, conv, None)


def test_finish_export_writes_template(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from oellm_autoexp.hf_export import export_ambitious

    monkeypatch.setattr(export_ambitious, "write_config", lambda *a, **k: None)
    out = tmp_path / "export"
    out.mkdir()
    export_ambitious.finish_export(out, {}, Path(TOKENIZER), tmp_path / "ckpt", tmp_path / "cfg.yaml")
    assert (out / "chat_template.jinja").read_text() == TEMPLATE
    assert json.loads((out / "tokenizer_config.json").read_text())["chat_template"] == TEMPLATE


@pytest.mark.parametrize("name", sorted(CONVS))
@pytest.mark.parametrize("think", [True, False])
def test_mode_flag_equals_megatron_on_flagged_messages(hf, sft, name, think):
    """mode_flag=True renders what Megatron renders for apply_mode_flag(messages) (the training data)."""
    from oellm_autoexp.hf_export.chat_template import MODE_FLAGS, apply_mode_flag, requested_mode

    conv = CONVS[name]
    tools = TOOLS if name in WITH_TOOLS else None
    flagged = apply_mode_flag(conv, think)
    assert requested_mode(flagged) is think and requested_mode(conv) is None
    ref = sft.tokenize_conversation(_megatron_conv(name, flagged), return_target=False, add_generation_prompt=False)
    ids = _hf_ids(hf, conv, tools, mode_flag=True, enable_thinking=think)
    assert ids == ref.tolist()
    assert MODE_FLAGS[think] in hf.decode(ids)
    prompt = conv[: max(i for i, m in enumerate(conv) if m["role"] != "assistant") + 1]
    ref = sft.tokenize_conversation(_megatron_conv(name, apply_mode_flag(prompt, think)), return_target=False,
                                    add_generation_prompt=True, enable_thinking=think)
    assert _hf_ids(hf, prompt, tools, add_generation_prompt=True, mode_flag=True, enable_thinking=think) == ref.tolist()


def test_conversation_mode():
    from oellm_autoexp.hf_export.chat_template import conversation_mode

    assert conversation_mode(CONVS["plain"]) is False
    assert conversation_mode(CONVS["system_think"]) is True
    assert conversation_mode(CONVS["inline_think"]) is True
    assert conversation_mode(CONVS["multiturn_mixed"]) is None
