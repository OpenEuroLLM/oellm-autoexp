#!/usr/bin/env python3
"""Loss-mask sidecars for ALREADY TOKENIZED ChatML shards (the v8 agent / reasoning SFT sets of the pretraining mix,
G4 in config/posttrain/anneal_groups_v1.yaml), from the token ids alone -- no re-tokenization
(docs/nucleus_hybrid_posttraining/single_phase_anneal.md).

    python scripts/posttrain/anneal/mask_chatml_shards.py --tokenizer <tokenizer-256k-agent> \
        --src-root /gpfs/projects/ehpc533/users/korbip/data/v8ml-fresh/s3 \
        --out-root /gpfs/projects/ehpc533/users/korbip/data/v8ml-fresh-masked/s3 \
        --prefix-glob 'Nemotron-Cascade-SFT-Stage-1/**/*_text_document' [--workers 8]

Per source prefix <src-root>/X a MASKED VIEW <out-root>/X: the .bin / .idx hard-linked (symlinked across
filesystems), plus X.lossmask + X.lossmask.json (megatron/core/datasets/loss_mask_sidecar.py). The source tree is
never written, so the same documents stay available unmasked (G4) and masked (the chat group) under two prefixes.
The rule = the SFT renderer's (build_chat_mask_data.py, Megatron sft_tokenizer chatml), applied to token ids:
  inside a turn "<|im_start|>ROLE\\n ... <|im_end|>": an assistant turn's content incl. its <|im_end|> -> 1, its
  "<|im_start|>assistant\\n" header -> 0; system / user / tool turns (markers included) -> 0
  the "\\n" between two turns -> 0; every other token (text outside turns, the final <eos>) -> 1
so a document without ChatML turns keeps weight 1 everywhere (the sidecar is a no-op for it), and a conversation
rendered by build_chat_mask_data.py gets exactly that tool's mask (tests/unit/test_build_chat_mask_data.py).
A turn left open at the document end (truncated) is treated as running to the end. A conversation whose target
has an unclosed <think> (a truncated trace) or a stray control token (chat_shard_check.py's rule) gets weight 0 in
every token (--keep-bad-targets: unchanged); the counts go to the .lossmask.json / summary. Resumable: a view whose
.lossmask.json exists is skipped. A summary (docs with turns, masked token fraction per view) goes to
<out-root>/mask_chatml_summary.tsv.
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import struct
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "oellm_loss_mask_sidecar", ROOT / "submodules/Megatron-LM/megatron/core/datasets/loss_mask_sidecar.py")
sidecar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sidecar)
_spec2 = importlib.util.spec_from_file_location("oellm_chat_shard_check", ROOT / "scripts/posttrain/anneal/chat_shard_check.py")
shard_check = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(shard_check)


def zero_bad_docs(tokens: np.ndarray, lv: np.ndarray, doc_starts: np.ndarray) -> int:
    """Set every weight of conversations with an unclosed <think> / stray control token in the target to 0;
    returns their number."""
    lengths = np.diff(np.r_[doc_starts, len(tokens)]).astype(np.int64)
    st = shard_check.doc_stats(tokens, lv != 0, lengths)
    bad = (st["unclosed"] > 0) | (st["stray"] > 0)
    if bad.any():
        lv[np.repeat(bad, lengths)] = 0
    return int(bad.sum())

_DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32,
           8: np.uint16}


def chatml_ids(tokenizer: str) -> dict:
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(tokenizer)
    enc = lambda s: t(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    head = enc("<|im_start|>assistant\n")
    assert len(head) == 3, head
    return {"im_start": head[0], "assistant": head[1], "nl": head[2], "im_end": enc("<|im_end|>")[0]}


def mask_levels(tokens: np.ndarray, doc_starts: np.ndarray, ids: dict) -> np.ndarray:
    """uint8 levels (0 / 1) of a document-aligned token array; ``doc_starts`` = each document's first position."""
    n = len(tokens)
    lv = np.ones(n, np.uint8)
    if n == 0:
        return lv
    is_s = tokens == ids["im_start"]
    is_e = tokens == ids["im_end"]
    doc = np.zeros(n, np.int64)
    doc[doc_starts[1:]] = 1
    doc = np.cumsum(doc)
    # open[i] = turns started minus turns ended before i, per document: 1 from <|im_start|> through <|im_end|>
    cs = np.cumsum(is_s.astype(np.int64))
    ce = np.cumsum(is_e.astype(np.int64)) - is_e            # ends strictly before i
    base_s = (cs - is_s)[doc_starts][doc]
    base_e = ce[doc_starts][doc]
    depth = (cs - base_s) - (ce - base_e)
    inside = depth > 0
    # role of the turn each inside position belongs to: the token after the turn's last <|im_start|>
    last_start = np.where(is_s, np.arange(n), -1)
    last_start = np.maximum.accumulate(last_start)
    role_pos = np.minimum(last_start + 1, n - 1)
    is_asst = tokens[role_pos] == ids["assistant"]
    lv[inside & ~is_asst] = 0
    # the "<|im_start|>assistant\n" header of assistant turns
    off = np.arange(n) - last_start
    hdr = inside & is_asst & ((off <= 1) | ((off == 2) & (tokens == ids["nl"])))
    lv[hdr] = 0
    # "\n" between turns: previous token <|im_end|> and next token <|im_start|>, outside a turn, same document
    nl = (tokens == ids["nl"]) & ~inside
    prev_e = np.r_[False, is_e[:-1]]
    next_s = np.r_[is_s[1:], False]
    same_prev = np.r_[False, doc[1:] == doc[:-1]]
    same_next = np.r_[doc[1:] == doc[:-1], False]
    lv[nl & prev_e & next_s & same_prev & same_next] = 0
    return lv


def read_index(idx_path: str):
    with open(idx_path, "rb") as f:
        assert f.read(9) == b"MMIDIDX\x00\x00", idx_path
        f.read(8)
        code = struct.unpack("<B", f.read(1))[0]
        n_seq = struct.unpack("<Q", f.read(8))[0]
        f.read(8)
        lengths = np.frombuffer(f.read(4 * n_seq), np.int32)
        pointers = np.frombuffer(f.read(8 * n_seq), np.int64)
    return _DTYPES[code], lengths, pointers


def link(src: str, dst: str) -> None:
    real = os.path.realpath(src)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        if os.path.exists(dst) and os.path.samefile(dst, real):
            return
        os.remove(dst)
    try:
        os.link(real, dst)
    except OSError:
        os.symlink(real, dst)


def mask_shard(args) -> dict:
    """Write the masked view of one shard (the whole .bin, in document-aligned chunks)."""
    src, dst, ids, chunk_tokens, keep_bad = args
    if os.path.exists(dst + sidecar.META_SUFFIX):
        meta = json.load(open(dst + sidecar.META_SUFFIX))
        return {"view": dst, "skipped": True, **{k: meta.get(k) for k in ("docs_with_turns", "masked_fraction")}}
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    dtype, lengths, pointers = read_index(src + ".idx")
    itemsize = np.dtype(dtype).itemsize
    total = os.path.getsize(src + ".bin") // itemsize
    data = np.memmap(src + ".bin", dtype=dtype, mode="r")
    # the .bin in file order; the .idx documents give the chunk cuts (a view .idx may list a subset: the
    # sidecar always covers the WHOLE .bin, positions outside listed documents get 1)
    order = np.argsort(pointers // itemsize, kind="stable")
    starts = (pointers // itemsize)[order]
    w = sidecar.LossMaskWriter(dst + ".tmpmask", weights=[0.0, 1.0], bos_stored=False, drop_continued=True)
    pos, docs_with_turns, masked, zeroed = 0, 0, 0, 0
    i = 0
    while pos < total:
        j = i
        while j < len(starts) and starts[j] - pos < chunk_tokens:
            j += 1
        end = int(starts[j]) if j < len(starts) else total
        if end <= pos:                                   # one document longer than the chunk
            end = int(starts[j + 1]) if j + 1 < len(starts) else total
            j += 1
        toks = np.asarray(data[pos:end])
        ds = starts[i:j] - pos
        ds = ds[(ds >= 0) & (ds < len(toks))]
        if len(ds) == 0 or ds[0] != 0:
            ds = np.r_[0, ds]
        lv = mask_levels(toks, ds.astype(np.int64), ids)
        if not keep_bad:
            zeroed += zero_bad_docs(toks, lv, ds.astype(np.int64))
        has = np.add.reduceat((toks == ids["im_start"]).astype(np.int64), ds) > 0
        docs_with_turns += int(has.sum())
        masked += int((lv == 0).sum())
        w.add_document(lv)
        pos, i = end, j
    w.finalize(num_docs=len(lengths))
    os.replace(dst + ".tmpmask" + sidecar.SUFFIX, dst + sidecar.SUFFIX)
    os.remove(dst + ".tmpmask" + sidecar.META_SUFFIX)
    link(src + ".bin", dst + ".bin")
    link(src + ".idx", dst + ".idx")
    meta = {"format": sidecar.FORMAT, "num_tokens": int(total), "num_docs": int(len(lengths)),
            "weights": [0.0, 1.0], "bos_stored": False, "drop_continued": True, "source": src,
            "rule": "chatml-from-tokens", "docs_with_turns": docs_with_turns,
            "masked_fraction": round(masked / max(1, total), 5), "zeroed_bad_target_docs": zeroed}
    tmp = dst + sidecar.META_SUFFIX + ".tmp"
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, dst + sidecar.META_SUFFIX)
    return {"view": dst, "skipped": False, "docs_with_turns": docs_with_turns, "masked_fraction": meta["masked_fraction"],
            "zeroed_bad_target_docs": zeroed}


def main(argv=None) -> list:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent")
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--prefix-glob", action="append", required=True,
                    help="glob of prefixes below --src-root (no .idx; ** allowed), repeatable")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-tokens", type=int, default=1 << 26)
    ap.add_argument("--keep-bad-targets", action="store_true",
                    help="keep the weights of conversations with an unclosed <think> / a stray control token")
    a = ap.parse_args(argv)
    ids = chatml_ids(a.tokenizer)
    src_root, out_root = a.src_root.rstrip("/"), a.out_root.rstrip("/")
    prefixes = sorted({p[:-4] for g in a.prefix_glob for p in glob.glob(os.path.join(src_root, g) + ".idx",
                                                                         recursive=True)})
    if not prefixes:
        raise SystemExit(f"no shards for {a.prefix_glob} below {src_root}")
    jobs = [(p, out_root + p[len(src_root):], ids, a.chunk_tokens, a.keep_bad_targets) for p in prefixes]
    if a.workers > 1:
        with Pool(a.workers) as pool:
            rows = list(pool.imap(mask_shard, jobs))
    else:
        rows = [mask_shard(j) for j in jobs]
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "mask_chatml_summary.tsv"), "a") as f:
        for r in rows:
            f.write(f"{r['view']}\t{r.get('docs_with_turns')}\t{r.get('masked_fraction')}\t"
                    f"{r.get('zeroed_bad_target_docs')}\n")
    for r in rows:
        print(("[skip] " if r["skipped"] else "[done] ") + f"{r['view']}: docs with turns {r.get('docs_with_turns')}, "
              f"masked {r.get('masked_fraction')}, zeroed bad-target docs {r.get('zeroed_bad_target_docs')}")
    return rows


if __name__ == "__main__":
    main()
