"""scripts/posttrain/sft/build_sft_jsonl.py: normalization of HF chat formats, weighting, packing, and the
decontamination export / drop hook, on tiny synthetic inputs. The packing / export checks that need
tokenizer-256k-agent are skipped without it."""

from __future__ import annotations

import importlib.util
import json
import os
import random
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load("build_sft_jsonl", ROOT / "scripts/posttrain/sft/build_sft_jsonl.py")
SFT = B.load_sft_module()
_CANDIDATES = [
    os.environ.get("OELLM_AGENT_TOKENIZER", ""),
    os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"),
    "/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent",
]
TOKENIZER = next((p for p in _CANDIDATES if p and os.path.exists(os.path.join(p, "tokenizer.json"))), None)
needs_tok = pytest.mark.skipif(TOKENIZER is None, reason="tokenizer-256k-agent not available")

TOOLS = [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object", "properties": {}}}}]


def _render(msgs):
    return SFT.render_oellm_chatml(msgs)[0]


# ---------------------------------------------------------------- normalization

def test_openai_messages_tools_reasoning():
    row = {
        "tools": TOOLS,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "2*3?"}]},
            {"role": "assistant", "content": None, "reasoning": "use calc",
             "tool_calls": [{"id": "x", "type": "function", "function": {"name": "calc", "arguments": {"e": "2*3"}}}]},
            {"role": "tool", "tool_call_id": "x", "content": "6"},
            {"role": "assistant", "content": "6"},
            {"role": "user", "content": "thanks"},          # trailing non-assistant turn: cut
        ],
    }
    msgs = B.to_conversation(row)
    assert [m["role"] for m in msgs] == ["user", "assistant", "tool", "assistant"]
    assert all(set(m) == set(B.KEYS) for m in msgs)
    assert msgs[0]["content"] == "2*3?" and json.loads(msgs[0]["tools"]) == TOOLS
    assert msgs[1]["reasoning_content"] == "use calc" and msgs[1]["content"] == ""
    assert msgs[1]["tool_calls"] == [{"type": "function", "function": {"name": "calc", "arguments": '{"e": "2*3"}'}}]
    text = _render(msgs)
    assert text.startswith("<|im_start|>system\n<tools>\n")
    assert '<tool_call>\n{"name": "calc", "arguments": {"e": "2*3"}}\n</tool_call>' in text
    assert "<|im_start|>tool\n<tool_response>\n6\n</tool_response><|im_end|>" in text


def test_message_level_tools_kept():
    """oellm_autoexp/traces/convert.py puts the tool schemas on the first message, as a JSON string."""
    row = {"messages": [
        {"role": "system", "content": "You can use tools.", "tools": json.dumps(TOOLS)},
        {"role": "user", "content": "2*3?"},
        {"role": "assistant", "content": "",
         "tool_calls": [{"type": "function", "function": {"name": "calc", "arguments": {"e": "2*3"}}}]},
        {"role": "tool", "content": "6"},
        {"role": "assistant", "content": "6"},
    ]}
    msgs = B.to_conversation(row)
    assert json.loads(msgs[0]["tools"]) == TOOLS
    assert "<tools>\n" in _render(msgs)


def test_sharegpt_inline_think_and_tool_call_equal_openai():
    """The inline forms normalize to the structured ones: identical rendering."""
    share = {
        "tools": json.dumps(TOOLS),
        "conversations": [
            {"from": "system", "value": "S"},
            {"from": "human", "value": "q"},
            {"from": "gpt", "value": '<think>\nplan\n</think>\n\nok\n<tool_call>\n{"name": "calc", "arguments": {"e": 1}}\n</tool_call>'},
            {"from": "observation", "value": "<tool_response>\n1\n</tool_response>"},
            {"from": "gpt", "value": "done"},
        ],
    }
    openai = {
        "tools": TOOLS,
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "ok", "reasoning_content": "plan",
             "tool_calls": [{"function": {"name": "calc", "arguments": '{"e": 1}'}}]},
            {"role": "tool", "content": "1"},
            {"role": "assistant", "content": "done"},
        ],
    }
    a, b = B.to_conversation(share), B.to_conversation(openai)
    assert a == b
    assert _render(a).count("<tool_response>") == 1


def test_function_call_forms():
    legacy = {"messages": [{"role": "user", "content": "q"},
                           {"role": "assistant", "content": "", "function_call": {"name": "f", "arguments": "{\"a\":1}"}},
                           {"role": "function", "content": "r"}, {"role": "assistant", "content": "a"}]}
    glaive = {"conversations": [{"from": "human", "value": "q"},
                                {"from": "function_call", "value": '{"name": "f", "arguments": {"a": 1}}'},
                                {"from": "function_response", "value": "r"}, {"from": "gpt", "value": "a"}]}
    a, b = B.to_conversation(legacy), B.to_conversation(glaive)
    assert a == b
    assert a[1]["tool_calls"][0]["function"] == {"name": "f", "arguments": '{"a": 1}'}


def test_arguments_canonical():
    assert B._canon_args('{"a":1,  "b": [1,2]}') == '{"a": 1, "b": [1, 2]}'
    assert B._canon_args({"ä": 1}) == '{"ä": 1}'
    assert B._canon_args("not json") == '"not json"'
    assert B._canon_args(None) == "{}"
    # Megatron re-dumps the stored text to itself
    msgs = [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [B._call("f", "not json")]}]
    assert '"arguments": "not json"' in _render(msgs)


def test_pairs_and_system():
    alpaca = B.to_conversation({"instruction": "Translate", "input": "Hallo", "output": "Hello"}, system="Be brief.")
    assert [m["role"] for m in alpaca] == ["system", "user", "assistant"]
    assert alpaca[1]["content"] == "Translate\n\nHallo"
    pair = B.to_conversation({"question": "q", "answer": "a", "reasoning": "r"}, fmt="pair")
    assert pair[1]["reasoning_content"] == "r"


def test_existing_tools_block_not_duplicated():
    row = {"tools": TOOLS, "conversations": [{"from": "system", "value": "S\n\n<tools>\n{}\n</tools>"},
                                             {"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]}
    msgs = B.to_conversation(row)
    assert msgs[0]["tools"] is None and _render(msgs).count("<tools>") == 1


@pytest.mark.parametrize("row", [
    {"messages": [{"role": "user", "content": "q"}]},
    {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}]},
    {"messages": [{"role": "narrator", "content": "q"}, {"role": "assistant", "content": "a"}]},
    {"text": "plain pretraining text"},
])
def test_unusable_rows_raise(row):
    with pytest.raises((ValueError, StopIteration)):
        B.to_conversation(row)


def test_parse_source():
    assert B.parse_source("a=/x/*.jsonl") == {"name": "a", "path": "/x/*.jsonl", "format": "auto", "weight": 1.0}
    assert B.parse_source("b=/x/y.parquet:sharegpt@2.5") == {"name": "b", "path": "/x/y.parquet", "format": "sharegpt",
                                                            "weight": 2.5}


# ---------------------------------------------------------------- weighting, packing

def test_weighted():
    rng = random.Random(0)
    items = list(range(10))
    assert len(B.weighted(items, 2.0, rng)) == 20
    half = B.weighted(items, 0.5, rng)
    assert len(half) == 5 and len(set(half)) == 5
    more = B.weighted(items, 1.3, rng)
    assert len(more) == 13 and set(more) == set(items)


def test_pack_capacity_and_coverage():
    rng = random.Random(1)
    lengths = [rng.randint(1, 900) for _ in range(5000)]
    packs = B.pack(lengths, 1000, window=64)
    flat = sorted(i for p in packs for i in p)
    assert flat == list(range(len(lengths)))
    assert all(sum(lengths[i] for i in p) <= 1000 for p in packs)
    fill = sum(lengths) / (len(packs) * 1000)
    assert fill > 0.9


# ---------------------------------------------------------------- end to end

def _write(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _inputs(tmp_path: Path):
    a = [{"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
         for i in range(40)]
    b = [{"conversations": [{"from": "human", "value": f"x{i}"}, {"from": "gpt", "value": f"<think>\nr\n</think>\n\ny{i}"}]}
         for i in range(20)] + [{"conversations": [{"from": "human", "value": "no answer"}]}]
    _write(tmp_path / "a.jsonl", a)
    _write(tmp_path / "b.jsonl", b)
    return [f"a={tmp_path}/a.jsonl@2.0", f"b={tmp_path}/b.jsonl:sharegpt@0.5"]


def test_main_no_pack(tmp_path):
    out = tmp_path / "out"
    srcs = _inputs(tmp_path)
    m = B.main(["--out-dir", str(out), "--source", srcs[0], "--source", srcs[1], "--pack-seq-length", "0",
                "--valid-fraction", "0.1"])
    sa, sb = m["sources"]["a"], m["sources"]["b"]
    assert sa["normalize"]["kept"] == 40 and sb["normalize"] == {"rows": 21, "kept": 20, "dropped": {"no assistant turn": 1}}
    assert sa["valid"] == 4 and sa["train_after_weight"] == 72
    assert sb["valid"] == 2 and sb["train_after_weight"] == 9
    train = [json.loads(line) for line in open(out / "train.jsonl")]
    valid = [json.loads(line) for line in open(out / "valid.jsonl")]
    assert len(train) == 81 and len(valid) == 6
    assert all(len(r["messages"]) == 1 and isinstance(r["messages"][0], list) for r in train)
    tids = {i for r in train for i in r["ids"]}
    vids = {i for r in valid for i in r["ids"]}
    assert not tids & vids
    assert m["megatron"]["train_data_path"] == [str((out / "train.jsonl").resolve())]


@needs_tok
def test_main_pack_fits_seq_length(tmp_path):
    out = tmp_path / "out"
    srcs = _inputs(tmp_path)
    L = 160
    m = B.main(["--out-dir", str(out), "--source", srcs[0], "--source", srcs[1], "--tokenizer", TOKENIZER,
                "--pack-seq-length", str(L), "--valid-fraction", "0"])
    tok = SFT.SFTTokenizer(TOKENIZER, "chatml")
    lines = [json.loads(line) for line in open(out / "train.jsonl")]
    total = 0
    for r in lines:
        n = sum(len(tok.tokenize_conversation(c, return_target=False, add_generation_prompt=False)) for c in r["messages"])
        assert n <= L
        total += n
    assert total == m["train"]["tokens"] and m["train"]["packs"] == len(lines) < m["train"]["conversations"]
    assert sum(len(r["ids"]) for r in lines) == m["train"]["conversations"] == 80 + 10
    assert not (out / "valid.jsonl").exists()


@needs_tok
def test_decon_export_and_drop(tmp_path):
    common = pytest.importorskip("torch") and _load("decon_common", ROOT / "scripts/flag_decontam/common.py")
    srcs = _inputs(tmp_path)
    exp, fin, out = tmp_path / "export", tmp_path / "final", tmp_path / "out"
    m = B.main(["--out-dir", str(out), "--source", srcs[0], "--source", srcs[1], "--tokenizer", TOKENIZER,
                "--decon-export", str(exp)])
    assert not (out / "train.jsonl").exists()          # export only
    assert (exp / "datamix.txt").read_text() == "1.0 a/sft_text_document\n1.0 b/sft_text_document\n"
    idx = common.Index(str(exp / "a" / "sft_text_document.idx"))
    assert idx.seq_count == 40 and idx.doc_count == 41
    toks = np.fromfile(exp / "a" / "sft_text_document.bin", dtype=np.int32)
    assert toks[idx.lengths[0] - 1] == 2 and len(toks) == idx.lengths.sum() == m["sources"]["a"]["decon_export"]["tokens"]
    first = json.loads((exp / "a" / "text.jsonl").read_text().splitlines()[0])
    assert first["id"] == "a:0" and first["text"].startswith("<|im_start|>user\nq0<|im_end|>")
    # finalize.py's output: documents 3 and 7 of a removed
    (fin / "a").mkdir(parents=True)
    np.savez(fin / "a" / "sft_text_document.removed.npz", doc=np.array([3, 7, 7]), seq=np.array([3, 7, 7]))
    m = B.main(["--out-dir", str(out), "--source", srcs[0], "--source", srcs[1], "--pack-seq-length", "0",
                "--valid-fraction", "0", "--decon-export", str(exp), "--decon-drop", str(fin)])
    assert m["sources"]["a"]["decon"] == {"flagged": 2} and m["sources"]["b"]["decon"] == {"flagged": 0}
    ids = {i for line in open(out / "train.jsonl") for i in json.loads(line)["ids"]}
    assert "a:3" not in ids and "a:7" not in ids and "a:4" in ids
    assert len([i for i in ids if i.startswith("a:")]) == 38
