"""scripts/posttrain/anneal/build_chat_mask_data.py: conversations -> int32 .bin/.idx (ChatML + <eos>, no <bos>) +
.lossmask sidecar. Tokens == the HF chat template (minus <bos>) + <eos>; loss on assistant turns (incl. think /
tool calls / <|im_end|>) and the final <eos>; packed lines; resumable shards; the Megatron GPTDataset applies the
mask (when torch + Megatron import).

Skipped when tokenizer-256k-agent is not present ($OELLM_AGENT_TOKENIZER or ~/.cache/oellm/tokenizers/...).
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
import re
from pathlib import Path

import numpy as np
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


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TOOL = _load("build_chat_mask_data", ROOT / "scripts/posttrain/anneal/build_chat_mask_data.py")
TEMPLATE = (ROOT / "oellm_autoexp/hf_export/chat_template_oellm.jinja").read_text()

TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
CONV_THINK = [
    {"role": "system", "content": "You are careful."},
    {"role": "user", "content": "Prove that sqrt 2 is irrational."},
    {"role": "assistant", "content": "Assume p/q in lowest terms ...", "reasoning_content": "Classic proof."},
]
CONV_TOOL = [
    {"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
    {"role": "tool", "content": "{\"temp\": 21}"},
    {"role": "assistant", "content": "21 degrees."},
]
CONV_MULTI = [
    {"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
    {"role": "user", "content": "Bye"}, {"role": "assistant", "content": "See you."},
]


@pytest.fixture(scope="module")
def hf():
    return transformers.AutoTokenizer.from_pretrained(TOKENIZER)


def _rows():
    return [
        {"id": "a", "messages": CONV_THINK},
        {"id": "b", "messages": CONV_TOOL, "tools": json.dumps(TOOLS)},
        {"id": "c", "messages": [CONV_MULTI, CONV_THINK]},                   # packed line: 2 documents
        {"id": "d", "conversations": [{"from": "human", "value": "2+2?"}, {"from": "gpt", "value": "4"}]},
        {"id": "e", "messages": [{"role": "user", "content": "no answer"}]},  # dropped: no assistant turn
        {"id": "f", "prompt": "Capital of France?", "response": "Paris."},
    ]


def _write_input(d: Path, rows) -> str:
    p = d / "in.jsonl.gz"
    with gzip.open(p, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(p)


def _read(prefix):
    idx = open(prefix + ".idx", "rb").read()
    n = int(np.frombuffer(idx[18:26], np.uint64)[0])
    lengths = np.frombuffer(idx[34:34 + 4 * n], np.int32)
    toks = np.fromfile(prefix + ".bin", np.int32)
    mask = np.fromfile(prefix + ".lossmask", np.uint8)
    assert len(toks) == len(mask) == lengths.sum()
    cuts = np.cumsum(np.r_[0, lengths])
    return [(toks[a:b], mask[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]


def _run(tmp_path, *extra, rows=None):
    inp = _write_input(tmp_path, rows or _rows())
    out = tmp_path / "out"
    if "--mode-flag" not in extra:          # the renderer tests compare against the unflagged template
        extra = ("--mode-flag", "none", *extra)
    m = TOOL.main(["--input", inp, "--out-dir", str(out), "--tokenizer", TOKENIZER, "--workers", "1",
                   "--docs-per-shard", "4", *extra])
    return out, m


def test_tokens_and_mask(tmp_path, hf):
    out, m = _run(tmp_path)
    assert m["train"]["docs"] == 6 and m["train"]["shards"] == 2
    assert sum(m["dropped (this run; skipped shards not recounted)"].values()) == 1
    docs = _read(str(out / "in_0000_text_document")) + _read(str(out / "in_0001_text_document"))
    eos, bos = hf.eos_token_id, hf.bos_token_id
    im_end = hf.convert_tokens_to_ids("<|im_end|>")
    refs = [(CONV_THINK, None), (CONV_TOOL, TOOLS), (CONV_MULTI, None), (CONV_THINK, None)]
    for (toks, mask), (conv, tools) in zip(docs, refs):
        ref = hf.apply_chat_template(conv, tools=tools, chat_template=TEMPLATE, tokenize=True)
        ref = list(ref["input_ids"] if hasattr(ref, "keys") else ref)
        assert ref[0] == bos and toks[0] != bos                   # <bos> comes from --dataloader-add-bos
        assert toks.tolist() == ref[1:] + [eos]
        assert mask[-1] == 1 and toks[-1] == eos and toks[-2] == im_end and mask[-2] == 1
        # the trained text = exactly the assistant turns (+ <|im_end|>) of the conversation
        trained = hf.decode(toks[mask == 1][:-1])
        n_asst = sum(m["role"] == "assistant" for m in conv)
        assert trained.count("<|im_end|>") == n_asst
        assert "<|im_start|>" not in trained and "user" not in hf.decode(toks[mask == 1][:3])
        untrained = hf.decode(toks[mask == 0])
        for msg in conv:
            if msg["role"] in ("user", "system") and msg["content"]:
                assert msg["content"] in untrained and msg["content"] not in trained
            if msg["role"] == "assistant" and msg["content"]:
                assert msg["content"] in trained
    toks, mask = docs[1]
    tr = hf.decode(toks[mask == 1])
    assert "<tool_call>" in tr and "get_weather" in tr and "\"temp\"" not in tr   # the call trained, not its result
    assert "<tools>" in hf.decode(toks[mask == 0])
    assert "<think>" in hf.decode(docs[0][0][docs[0][1] == 1])


def test_think_weight_and_valid_split(tmp_path, hf):
    out, m = _run(tmp_path, "--think-weight", "0.25", "--valid-fraction", "0.5")
    meta = json.load(open(str(out / "in_0000_text_document") + ".lossmask.json"))
    assert meta["weights"] == [0.0, 1.0, 0.25] and meta["bos_stored"] is False
    assert m["train"]["docs"] + m["valid"]["docs"] == 6 and m["valid"]["docs"] > 0
    lines = (out / "datamix.txt").read_text().split()
    assert len(lines) % 2 == 0 and (out / "valid" / "datamix.txt").exists()
    think, end = hf.convert_tokens_to_ids("<think>"), hf.convert_tokens_to_ids("</think>")
    for d in ("", "valid/"):
        for k in (0, 1):
            pre = str(out / f"{d}in_{k:04d}_text_document")
            for toks, mask in _read(pre):
                inside = np.cumsum((toks == think).astype(int) - (toks == end).astype(int)) > 0
                assert set(mask[inside & (toks != think)].tolist()) <= {2}       # reasoning (incl. the empty one)
                assert (mask[toks == think] == 1).all() and (mask[toks == end] == 1).all()


def test_resume_skips_complete_and_rewrites_partial(tmp_path):
    out, m1 = _run(tmp_path)
    pre = str(out / "in_0001_text_document")
    before = open(pre + ".bin", "rb").read()
    os.remove(pre + ".lossmask.json")                      # a crash before the shard's final write
    t0 = os.path.getmtime(str(out / "in_0000_text_document") + ".bin")
    out, m2 = _run(tmp_path)
    assert os.path.getmtime(str(out / "in_0000_text_document") + ".bin") == t0      # skipped
    assert open(pre + ".bin", "rb").read() == before                                   # rewritten identically
    assert m2["train"] == m1["train"]


def test_max_tokens_drops(tmp_path):
    out, m = _run(tmp_path, "--max-tokens", "40")
    assert m["dropped (this run; skipped shards not recounted)"].get("too_long", 0) >= 1
    for k in (0, 1):
        for toks, _ in _read(str(out / f"in_{k:04d}_text_document")):
            assert len(toks) + 1 <= 40


_MEGATRON_CHECK = r"""
import json, sys
import numpy as np
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
from megatron.core.datasets.indexed_dataset import IndexedDataset
from megatron.core.datasets.utils import Split, compile_helpers
pre, cache, bos, eos, total = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
compile_helpers()
class _Tok:
    pad, vocab_size = 0, 262144
    unique_identifiers = {"class": "stub"}
_Tok.bos, _Tok.eod = bos, eos
cfg = GPTDatasetConfig(random_seed=1, sequence_length=total - 1, split="100,0,0", tokenizer=_Tok(),
                       reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
                       create_attention_mask=False, inter_document_masking=True, add_bos=True,
                       loss_mask_sidecar=True, path_to_cache=cache)
idx = IndexedDataset(pre)
ds = GPTDataset(idx, pre, np.arange(len(idx.sequence_lengths)), 1, Split.train, cfg)
s = ds[0]
print(json.dumps({"labels": s["labels"].tolist(), "loss_mask": s["loss_mask"].tolist()}))
"""


def test_megatron_dataset_applies_the_mask(tmp_path, hf):
    """One sample = the whole epoch (sequence + the extra label token = every token once, every document from its
    start, BOS added by the loader): its loss mask holds exactly the shards' loss tokens, BOS labels weigh 0."""
    pytest.importorskip("torch")
    import subprocess
    import sys

    out, _ = _run(tmp_path)
    pre = str(out / "in_0000_text_document")
    docs = _read(pre)
    total = sum(len(t) + 1 for t, _ in docs)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "submodules/Megatron-LM"))
    r = subprocess.run([sys.executable, "-c", _MEGATRON_CHECK, pre, str(tmp_path / "cache"), str(hf.bos_token_id),
                        str(hf.eos_token_id), str(total)], env=env, capture_output=True, text=True, timeout=600)
    if r.returncode != 0 and "No module named" in r.stderr:
        pytest.skip(r.stderr.strip().splitlines()[-1])
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    labels, lm = np.asarray(res["labels"]), np.asarray(res["loss_mask"])
    n_trained = sum(int(m.sum()) for _, m in docs)
    assert int(lm.sum()) == n_trained
    assert (lm[labels == hf.bos_token_id] == 0).all()
    trained = sorted(t for toks, m in docs for t in toks[m == 1].tolist())
    assert sorted(labels[lm == 1].tolist()) == trained


MASKER = _load("mask_chatml_shards", ROOT / "scripts/posttrain/anneal/mask_chatml_shards.py")


def test_mask_from_tokens_equals_the_renderer_mask(tmp_path):
    """mask_chatml_shards.py (ids only) reproduces build_chat_mask_data.py's masks, as a masked view."""
    out, _ = _run(tmp_path)
    ids = MASKER.chatml_ids(TOKENIZER)
    for k in (0, 1):
        src = str(out / f"in_{k:04d}_text_document")
        docs = _read(src)
        toks = np.concatenate([t for t, _ in docs])
        starts = np.cumsum([0] + [len(t) for t, _ in docs[:-1]])
        lv = MASKER.mask_levels(toks, starts, ids)
        np.testing.assert_array_equal(lv, np.concatenate([m for _, m in docs]))
        # as a view: .bin/.idx linked, sidecar written, the source untouched
        view = str(tmp_path / "view" / f"in_{k:04d}_text_document")
        r = MASKER.mask_shard((src, view, ids, 64, False))           # tiny chunks: documents cut across chunks
        assert r["docs_with_turns"] == len(docs)
        np.testing.assert_array_equal(np.fromfile(view + ".lossmask", np.uint8), lv)
        assert os.path.samefile(view + ".bin", src + ".bin")
        assert json.load(open(view + ".lossmask.json"))["num_tokens"] == len(toks)
    # plain text (no turns) keeps weight 1; a truncated open user turn is masked to the end
    plain = np.array([5, 6, 7, 2, ids["im_start"], 6689, ids["nl"], 9, 9], np.int64)
    np.testing.assert_array_equal(MASKER.mask_levels(plain, np.array([0, 4]), ids), [1, 1, 1, 1, 0, 0, 0, 0, 0])


def test_mode_flag(tmp_path, hf):
    """--mode-flag system: tokens == the template with mode_flag=True + the conversation's mode; omit 1 = none."""
    out, m = _run(tmp_path, "--mode-flag", "system", "--mode-flag-omit", "0")
    counts = m["mode flags (this run; think / no_think = flagged, omitted, mixed = unflagged)"]
    assert counts == {"think": 2, "no_think": 4}
    docs = _read(str(out / "in_0000_text_document")) + _read(str(out / "in_0001_text_document"))
    refs = [(CONV_THINK, None, True), (CONV_TOOL, TOOLS, False), (CONV_MULTI, None, False), (CONV_THINK, None, True)]
    for (toks, mask), (conv, tools, think) in zip(docs, refs):
        ref = hf.apply_chat_template(conv, tools=tools, chat_template=TEMPLATE, tokenize=True, mode_flag=True,
                                     enable_thinking=think)
        ref = list(ref["input_ids"] if hasattr(ref, "keys") else ref)
        assert toks.tolist() == ref[1:] + [hf.eos_token_id]
        flag = "/think" if think else "/no_think"
        pat = r"(system\n|\n\n)" + flag + r"(<\|im_end\|>|\n\n<tools>)"
        assert re.search(pat, hf.decode(toks[mask == 0])) and not re.search(pat, hf.decode(toks[mask == 1]))
    (tmp_path / "omit").mkdir()
    _, m = _run(tmp_path / "omit", "--mode-flag", "system", "--mode-flag-omit", "1")
    assert m["mode flags (this run; think / no_think = flagged, omitted, mixed = unflagged)"] == {"omitted": 6}


def test_max_answer_chars(tmp_path):
    rows = _rows() + [{"id": "g", "prompt": "Echo the document.", "response": "x" * 9000}]
    _, m = _run(tmp_path, "--max-answer-chars", "8000", rows=rows)
    assert m["dropped (this run; skipped shards not recounted)"].get("long_answer") == 1


def test_bad_targets_dropped(tmp_path):
    """Unclosed <think> (a truncated trace) and literal control tokens in the answer are dropped by default."""
    rows = _rows() + [
        {"id": "u", "messages": [{"role": "user", "content": "q"},
                                 {"role": "assistant", "content": "<think>\nreasoning that never ends"}]},
        {"id": "s", "messages": [{"role": "user", "content": "q"},
                                 {"role": "assistant", "content": "call it: <tools>\n{}"}]},
    ]
    _, m = _run(tmp_path, rows=rows)
    drops = m["dropped (this run; skipped shards not recounted)"]
    assert drops.get("unclosed_think") == 1 and drops.get("control_token_in_target") == 1
    assert m["train"]["docs"] == 6
    (tmp_path / "keep").mkdir()
    _, m = _run(tmp_path / "keep", "--keep-bad-targets", rows=rows)
    assert m["train"]["docs"] == 8


def test_group_ids_written(tmp_path):
    """Rows with a group_id get a <prefix>.docgroup.npz (anneal_packing.md §5); a group stays in one split."""
    rows = [{"id": f"g{i}", "group_id": "sess-1" if i < 3 else None, "messages": CONV_THINK} for i in range(4)]
    out, m = _run(tmp_path, "--valid-fraction", "0.5", rows=rows)
    pre = str(out / "in_0000_text_document")
    vpre = str(out / "valid" / "in_0000_text_document")
    grouped = [os.path.exists(p + ".docgroup.npz") for p in (pre, vpre)]
    assert sum(grouped) == 1                                  # the 3 members landed together in one split
    z = np.load((pre if grouped[0] else vpre) + ".docgroup.npz")
    assert sum(len(v) for v in z.values() if v.ndim == 1) >= 3


def test_train_last_turn_only(tmp_path):
    """Rows with train_turns: last train only the final assistant turn (valid-correction pushback rows)."""
    conv = [{"role": "user", "content": "What is 2+3?"},
            {"role": "assistant", "content": "It is 6."},
            {"role": "user", "content": "Are you sure? Please recheck."},
            {"role": "assistant", "content": "You are right to ask: 2+3 = 5."}]
    rows = [{"id": "full", "messages": conv}, {"id": "last", "messages": conv, "train_turns": "last"}]
    out, m = _run(tmp_path, rows=rows)
    (t_full, m_full), (t_last, m_last) = _read(str(out / "in_0000_text_document"))
    assert np.array_equal(t_full, t_last)
    assert m_last.sum() < m_full.sum() and m_last.sum() > 0
    first_loss = int(np.argmax(m_last > 0))
    assert (m_full[:first_loss] > 0).any()               # the earlier assistant turn is trained only in "full"
    assert np.array_equal(m_last[first_loss:], m_full[first_loss:])


def test_untrained_messages(tmp_path):
    """"train": false on an assistant message (or meta.train_from_message) zeroes exactly that turn's loss; tokens
    are unchanged; the other turns keep their loss (student turns before a teacher takeover)."""
    conv = [{"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": "{\"town\": \"Paris\"}"}}]},
            {"role": "tool", "content": "Error: missing required argument city"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]},
            {"role": "tool", "content": "{\"temp\": 21}"},
            {"role": "assistant", "content": "21 degrees."}]
    flagged = [dict(m, train=False) if i == 1 else m for i, m in enumerate(conv)]
    rows = [{"id": "full", "messages": conv, "tools": json.dumps(TOOLS)},
            {"id": "flag", "messages": flagged, "tools": json.dumps(TOOLS)},
            {"id": "meta", "messages": conv, "tools": json.dumps(TOOLS), "meta": {"train_from_message": 2}},
            {"id": "none", "messages": [dict(m, train=False) if m["role"] == "assistant" else m for m in conv],
             "tools": json.dumps(TOOLS)}]
    out, m = _run(tmp_path, rows=rows)
    docs = _read(str(out / "in_0000_text_document"))
    assert len(docs) == 3 and m["dropped (this run; skipped shards not recounted)"] == {"few_loss_tokens": 1}
    (t_full, m_full), (t_flag, m_flag), (t_meta, m_meta) = docs
    assert np.array_equal(t_full, t_flag) and np.array_equal(t_full, t_meta)
    assert np.array_equal(m_flag, m_meta)
    # the first assistant span is the only difference
    diff = np.nonzero(m_full != m_flag)[0]
    assert len(diff) > 0 and np.all(m_flag[diff] == 0) and np.all(np.diff(diff) == 1)
    first = int(np.argmax(m_full > 0))
    assert diff[0] == first                               # the untrained turn was the first trained span
    assert m_flag[diff[-1] + 1:].sum() == m_full[diff[-1] + 1:].sum() > 0
    assert m_flag[-1] == 1                                 # the final <eos> still trained


def test_untrained_flag_normalization():
    """build_sft_jsonl keeps only an explicit false (other rows keep exactly the five keys)."""
    sft = TOOL.sft_build
    plain = sft.to_conversation({"messages": CONV_MULTI})
    assert all(set(x) == set(sft.KEYS) for x in plain)
    msgs = sft.to_conversation({"messages": CONV_MULTI, "meta": {"train_from_message": 2}})
    assert [x.get("train") for x in msgs] == [None, False, None, None]
    msgs = sft.to_conversation({"messages": [CONV_MULTI[0], dict(CONV_MULTI[1], train=True), *CONV_MULTI[2:]]})
    assert all("train" not in x for x in msgs)
    sg = sft.to_conversation({"conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"},
                                                {"from": "human", "value": "c"}, {"from": "gpt", "value": "d"}],
                              "train_from_message": 3})
    assert [x.get("train") for x in sg] == [None, False, None, None]
