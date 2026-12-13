"""scripts/posttrain/anneal/chat_shard_check.py: per-document hygiene stats and the packing simulation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("chat_shard_check",
                                               ROOT / "scripts/posttrain/anneal/chat_shard_check.py")
csc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(csc)


def _doc(prompt, target):
    return np.array(prompt + target, np.int32), np.array([0] * len(prompt) + [1] * len(target), bool)


def test_doc_stats():
    docs = [
        _doc([19, 500, 123, 9000, 20, 123, 19, 241506, 123], [18, 123, 123, 17, 123, 123, 700, 701, 20, 2]),  # no-think
        _doc([19, 500, 123, 9000, 20, 123], [18, 123, 900, 901, 17, 123, 123, 20, 2]),     # think, empty answer
        _doc([19, 500, 123], [18, 123, 900, 901, 702, 20, 2]),                            # unclosed think
        _doc([19, 500, 123], [18, 123, 17, 123, 50, 703, 20, 2]),                         # stray control id 50
        _doc([19, 500, 123], [18, 123, 17, 11, 800, 12, 20, 2, 7000]),                       # tool call, eos inside
    ]
    t = np.concatenate([d[0] for d in docs])
    lv = np.concatenate([d[1] for d in docs])
    st = csc.doc_stats(t, lv, np.array([len(d[0]) for d in docs]))
    assert st["loss"].tolist() == [10, 9, 7, 8, 9]
    assert st["answer"].tolist() == [2, 0, 0, 2, 4]
    assert st["reason"].tolist() == [0, 2, 5, 0, 0]  # "\n" not counted; unclosed: runs to the end
    assert st["unclosed"].tolist() == [0, 0, 1, 0, 0]
    assert st["stray"].tolist() == [0, 0, 0, 1, 0]
    assert st["first_stray"].tolist() == [-1, -1, -1, 50, -1]
    assert st["last_eos"].tolist() == [1, 1, 1, 1, 0]
    assert st["inner_eos"].tolist() == [0, 0, 0, 0, 1]
    assert st["tool_calls"].tolist() == [0, 0, 0, 0, 1]
    assert st["turns"].tolist() == [1, 1, 1, 1, 1]


def test_pack_drop_continued_and_upweight():
    rng = np.random.default_rng(0)
    seq = 100
    # full-loss docs of 49 tokens (+ bos = 50): two per sample, loss 98 per sample
    ps = csc.pack(np.full(10, 49), np.full(10, 49), seq, rng)
    assert ps.tolist() == [98] * 5
    # long prompt + 3-token answer of 150 tokens: the answer always lands outside the doc's first sample
    # (drop_continued) or inside -> per-sample loss counts are 0 or 3
    ps = csc.pack(np.full(20, 150), np.full(20, 3), seq, rng)
    assert set(ps.tolist()) <= {0, 3, 6}
    assert ps.sum() < 20 * 3
    st = {k: np.zeros(4, np.int64) for k in csc.FIELDS}
    st.update(length=np.full(4, 99), loss=np.full(4, 2), first_stray=np.full(4, -1), shard_slices=[slice(0, 4)])
    s = csc.summarize(st, seq, rng)
    assert s["samples"] == 4 and s["token_upweight_mean"] == 50.0 and s["share_factor_floor1"] == 0.02


def test_mask_chatml_zeroes_bad_docs():
    spec = importlib.util.spec_from_file_location("mask_chatml_shards", ROOT / "scripts/posttrain/anneal/mask_chatml_shards.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    good, gl = _doc([19, 500, 123], [18, 123, 900, 17, 123, 123, 700, 20, 2])
    unclosed, ul = _doc([19, 500, 123], [18, 123, 900, 901, 20, 2])
    stray, sl = _doc([19, 500, 123], [18, 123, 17, 13, 700, 20, 2])
    t = np.concatenate([good, unclosed, stray])
    lv = np.concatenate([gl, ul, sl]).astype(np.uint8)
    starts = np.array([0, len(good), len(good) + len(unclosed)])
    assert m.zero_bad_docs(t, lv, starts) == 2
    assert lv[: len(good)].tolist() == gl.astype(np.uint8).tolist() and lv[len(good):].sum() == 0
