#!/usr/bin/env python3
"""Hygiene + loss-normalization check of masked chat shards (build_chat_mask_data.py / mask_chatml_shards.py
output) for the single-phase anneal (docs/nucleus_hybrid_posttraining/anneal_hub_actions.md).

Two steps, so it runs on the MN5 login node (300 s CPU per process) in short resumable pieces:

    # 1. per-document stats, chunked; exits 3 while work is left (rerun until it exits 0)
    until python scripts/posttrain/anneal/chat_shard_check.py scan \
        --root /gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft --state <dir>; do
        [ $? -eq 3 ] || break; done
    # 2. the report (per block and dataset; markdown on stdout, json with --json)
    python scripts/posttrain/anneal/chat_shard_check.py report --state <dir> [--seq 65536] [--json out.json]

Per document (= one conversation; the loss weights of the .lossmask sidecar, level != 0 = a loss token):
  loss tokens, prompt tokens (the rest), visible answer tokens (loss tokens outside <think>..</think>, not
  <|im_end|> / <eos> / "\\n"), reasoning tokens, assistant turns (<|im_end|> in the target), unclosed <think> in
  the target, stray control tokens in the target (ids of the tokenizer's added vocab other than <eos>,
  <tool_call>, </tool_call>, <think>, </think>, <|im_end|>), the last token (must be <eos> = 2) and <eos> inside.
Report per dataset / block: empty-answer rate (no visible answer and no tool call), <= 8 loss-token rate (the
hub's 7-token empty targets), unclosed-think rate, stray-token docs + the ids, EOS problems, loss tokens per
conversation (p5 / p50 / p95), no-think share, and the PACKING SIMULATION: documents shuffled, a <bos> each
(--dataloader-add-bos), cut into --seq windows; a conversation continued from the previous window weighs 0
(drop_continued), the cut head keeps the loss tokens it contains (loss tokens assumed at the end of a
conversation = single-turn; multi-turn is approximate). Per 64k sample: loss tokens n, and the per-token weight
of its loss tokens relative to a full text sample under the per-micro-batch mean (--loss-token-floor 0) = seq / n.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import struct
import sys
import time

import numpy as np

SPECIAL_MAX = 112            # tokenizer-256k-agent: ids 0..112 are added tokens (+ <pad> 262144)
ALLOWED_IN_TARGET = {2, 11, 12, 17, 18, 20}   # <eos> <tool_call> </tool_call> </think> <think> <|im_end|>
EOS, THINK, END_THINK, IM_END, NL, TOOL_CALL = 2, 18, 17, 20, 123, 11
_DTYPES = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32,
           8: np.uint16}
FIELDS = ("length", "loss", "answer", "reason", "turns", "unclosed", "stray", "last_eos", "inner_eos",
          "tool_calls", "first_stray")


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def read_index(idx: str):
    with open(idx, "rb") as f:
        assert f.read(9) == b"MMIDIDX\x00\x00", idx
        f.read(8)
        code = struct.unpack("<B", f.read(1))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(8)
        lengths = np.frombuffer(f.read(4 * n), np.int32).astype(np.int64)
        pointers = np.frombuffer(f.read(8 * n), np.int64)
    return _DTYPES[code], lengths, pointers


def doc_stats(tokens: np.ndarray, levels: np.ndarray, lengths: np.ndarray) -> dict:
    """Per-document stats of a document-aligned chunk."""
    n = len(lengths)
    starts = np.zeros(n, np.int64)
    np.cumsum(lengths[:-1], out=starts[1:])
    doc = np.repeat(np.arange(n), lengths)
    tgt = levels != 0
    t = tokens

    def per_doc(x):
        return np.bincount(doc, weights=x, minlength=n).astype(np.int64)

    # think depth over TARGET tokens only, document-local
    step = (tgt & (t == THINK)).astype(np.int64) - (tgt & (t == END_THINK)).astype(np.int64)
    cs = np.cumsum(step)
    base = (cs - step)[starts]
    depth = cs - base[doc]
    inside = (depth > 0) | (tgt & (t == END_THINK))
    reason = tgt & inside & (t != THINK) & (t != END_THINK) & (t != NL)   # the empty block's "\n\n" = no reasoning
    answer = tgt & ~inside & (t != IM_END) & (t != EOS) & (t != NL)
    is_special = (t <= SPECIAL_MAX) | (t >= 262144)
    allowed = np.isin(t, list(ALLOWED_IN_TARGET))
    stray = tgt & is_special & ~allowed
    ends = starts + lengths - 1
    first_stray = np.full(n, -1, np.int64)
    sidx = np.nonzero(stray)[0]
    if len(sidx):
        d = doc[sidx]
        _, first = np.unique(d, return_index=True)
        first_stray[d[first]] = t[sidx[first]]
    return {
        "length": lengths.astype(np.int64),
        "loss": per_doc(tgt),
        "answer": per_doc(answer),
        "reason": per_doc(reason),
        "turns": per_doc(tgt & (t == IM_END)),
        "unclosed": (depth[ends] != 0).astype(np.int64),
        "stray": per_doc(stray),
        "last_eos": (t[ends] == EOS).astype(np.int64),
        "inner_eos": per_doc(t == EOS) - (t[ends] == EOS),
        "tool_calls": per_doc(tgt & (t == TOOL_CALL)),
        "first_stray": first_stray,
    }


def shards(root: str, include_valid: bool) -> list[str]:
    out = sorted(p[:-4] for p in glob.glob(os.path.join(root, "*", "*", "*_text_document.idx")))
    if include_valid:
        out += sorted(p[:-4] for p in glob.glob(os.path.join(root, "*", "*", "valid", "*_text_document.idx")))
    return [p for p in out if os.path.exists(p + ".lossmask")]


def state_name(root: str, prefix: str) -> str:
    return os.path.relpath(prefix, root).replace(os.sep, "__")


def scan(a) -> int:
    os.makedirs(a.state, exist_ok=True)
    for prefix in shards(a.root, a.include_valid):
        name = state_name(a.root, prefix)
        final = os.path.join(a.state, name + ".npz")
        if os.path.exists(final):
            continue
        dtype, lengths, pointers = read_index(prefix + ".idx")
        meta = json.load(open(prefix + ".lossmask.json"))
        ntok = int(lengths.sum())
        assert os.path.getsize(prefix + ".lossmask") == ntok, prefix
        tok = np.memmap(prefix + ".bin", dtype=dtype, mode="r")
        lv = np.memmap(prefix + ".lossmask", dtype=np.uint8, mode="r")
        weights = np.asarray(meta.get("weights", [0.0, 1.0]), np.float32)
        parts = sorted(glob.glob(os.path.join(a.state, name + ".part*.npz")))
        d0 = 0
        if parts:
            d0 = int(np.load(parts[-1])["d1"])
        while d0 < len(lengths):
            if cpu_seconds() > a.cpu_budget:
                print(f"[budget] {name}: at doc {d0}/{len(lengths)}", flush=True)
                return 3
            cum = np.cumsum(lengths[d0:])
            d1 = d0 + max(1, int(np.searchsorted(cum, a.chunk_tokens, side="right")))
            d1 = min(d1, len(lengths))
            off = int(pointers[d0] // np.dtype(dtype).itemsize)
            cnt = int(lengths[d0:d1].sum())
            t = np.asarray(tok[off:off + cnt])
            levels = weights[np.asarray(lv[off:off + cnt])] != 0
            st = doc_stats(t, levels, lengths[d0:d1])
            np.savez(os.path.join(a.state, f"{name}.part{d0:010d}.npz"), d0=d0, d1=d1, **st)
            d0 = d1
        parts = sorted(glob.glob(os.path.join(a.state, name + ".part*.npz")))
        merged = {k: np.concatenate([np.load(p)[k] for p in parts]) for k in FIELDS}
        assert len(merged["length"]) == len(lengths)
        np.savez(final, **merged)
        for p in parts:
            os.remove(p)
        print(f"[done] {name}: {len(lengths)} docs, {ntok} tokens ({cpu_seconds():.0f}s cpu)", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ report

def pack(length: np.ndarray, loss: np.ndarray, seq: int, rng) -> np.ndarray:
    """Loss tokens per packed sample (drop_continued, a <bos> per document, loss at the conversation end)."""
    order = rng.permutation(len(length))
    L = length[order] + 1                         # + <bos>
    prompt = L - loss[order]                      # <bos> + prompt = no-loss head
    start = np.zeros(len(L), np.int64)
    np.cumsum(L[:-1], out=start[1:])
    end = start + L
    nsamp = int(end[-1] // seq)
    if nsamp == 0:
        return np.zeros(0, np.int64)
    s_first = start // seq
    # loss tokens of each document that fall in the sample where the document starts
    head = np.minimum(end, (s_first + 1) * seq) - start
    in_first = np.clip(head - prompt, 0, None)
    keep = s_first < nsamp
    return np.bincount(s_first[keep], weights=in_first[keep], minlength=nsamp).astype(np.int64)


def pct(x, qs=(5, 50, 95)):
    return [int(np.percentile(x, q)) if len(x) else 0 for q in qs]


def summarize(st: dict, seq: int, rng) -> dict:
    n = len(st["length"])
    loss, length = st["loss"], st["length"]
    out = {
        "docs": n, "tokens": int(length.sum()), "loss_tokens": int(loss.sum()),
        "loss_frac": round(float(loss.sum() / max(1, length.sum())), 4),
        "empty_answer": round(float(((st["answer"] == 0) & (st["tool_calls"] == 0)).mean()), 5),
        "le8_loss": round(float((loss <= 8).mean()), 5),
        "unclosed_think": round(float(st["unclosed"].mean()), 5),
        "stray_docs": int((st["stray"] > 0).sum()),
        "stray_ids": {int(k): int(v) for k, v in zip(*np.unique(st["first_stray"][st["first_stray"] >= 0],
                                                                  return_counts=True))},
        "no_eos_end": int((st["last_eos"] == 0).sum()), "inner_eos_docs": int((st["inner_eos"] > 0).sum()),
        "loss_per_conv_p5_50_95": pct(loss), "answer_p50_95": pct(st["answer"], (50, 95)),
        "no_think": round(float((st["reason"] == 0).mean()), 4),
        "turns_mean": round(float(st["turns"].mean()), 2),
        "prompt_p50_95": pct(length - loss, (50, 95)),
    }
    per_sample = []
    # each shard is its own blend dataset; simulate per shard
    for s in st["shard_slices"]:
        per_sample.append(pack(length[s], loss[s], seq, rng))
    ps = np.concatenate(per_sample) if per_sample else np.zeros(0)
    if len(ps):
        w = seq / np.maximum(ps, 1)
        out.update({
            "samples": int(len(ps)),
            "sample_loss_p1_5_50": pct(ps, (1, 5, 50)),
            "sample_loss_frac_mean": round(float(ps.mean() / seq), 4),
            "samples_lt1pct": round(float((ps < 0.01 * seq).mean()), 5),
            "samples_lt10pct": round(float((ps < 0.10 * seq).mean()), 5),
            # mean over LOSS TOKENS of the per-token up-weight seq / n (per-micro-batch mean, floor 0)
            "token_upweight_mean": round(float((w * ps).sum() / max(1, ps.sum())), 3),
            "token_upweight_max": round(float(w[ps > 0].max()) if (ps > 0).any() else 0.0, 1),
            # gradient share relative to the blend weight under --loss-token-floor 1 (= mean loss fraction)
            "share_factor_floor1": round(float(ps.mean() / seq), 4),
        })
    return out


def synthetic_long_context(seq: int, rng, n: int = 20000) -> dict:
    """The B7 / B4 risk case (no shards yet): 32-60k-token prompt + a 10-50-token answer per conversation."""
    prompt = rng.integers(32_000, 60_000, n)
    ans = rng.integers(10, 51, n)
    st = {k: np.zeros(n, np.int64) for k in FIELDS}
    st.update(length=prompt + ans, loss=ans, answer=ans - 2, reason=np.zeros(n, np.int64),
              turns=np.ones(n, np.int64), last_eos=np.ones(n, np.int64), first_stray=np.full(n, -1),
              shard_slices=[slice(0, n)])
    return summarize(st, seq, rng)


def report(a) -> dict:
    files = sorted(glob.glob(os.path.join(a.state, "*.npz")))
    files = [f for f in files if ".part" not in os.path.basename(f)]
    groups: dict = {}
    for f in files:
        rel = os.path.basename(f)[:-4].split("__")
        if "valid" in rel and not a.include_valid:
            continue
        block, ds = rel[0], rel[1]
        d = np.load(f)
        for key in (("block", block), ("dataset", f"{block}/{ds}")):
            g = groups.setdefault(key, {k: [] for k in FIELDS})
            for k in FIELDS:
                g[k].append(d[k])
    res = {}
    for (kind, name), g in sorted(groups.items()):
        rng = np.random.default_rng(a.seed)
        lens = [len(x) for x in g["length"]]
        bounds = np.cumsum([0] + lens)
        st = {k: np.concatenate(v) for k, v in g.items()}
        st["shard_slices"] = [slice(bounds[i], bounds[i + 1]) for i in range(len(lens))]
        res[f"{kind}:{name}"] = summarize(st, a.seq, rng)
    res["synthetic:B7_long_32-60k_prompt_10-50_answer"] = synthetic_long_context(a.seq, np.random.default_rng(a.seed))
    cols = ["docs", "tokens", "loss_frac", "empty_answer", "le8_loss", "unclosed_think", "stray_docs",
            "no_eos_end", "inner_eos_docs", "loss_per_conv_p5_50_95", "no_think", "samples", "sample_loss_p1_5_50",
            "samples_lt10pct", "token_upweight_mean", "token_upweight_max", "share_factor_floor1"]
    print("| " + " | ".join(["set"] + cols) + " |")
    print("|" + "---|" * (len(cols) + 1))
    for k, v in res.items():
        print("| " + " | ".join([k] + [str(v.get(c, "")) for c in cols]) + " |")
    strays = {k: v["stray_ids"] for k, v in res.items() if v.get("stray_ids")}
    if strays:
        print("\nstray control tokens (first per doc, id: docs):", json.dumps(strays))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--root", required=True, help="chat_sft root: <root>/<block>/<dataset>/*_text_document")
    s.add_argument("--state", required=True)
    s.add_argument("--cpu-budget", type=float, default=200.0, help="exit 3 after this many CPU seconds")
    s.add_argument("--chunk-tokens", type=int, default=1 << 25)
    s.add_argument("--include-valid", action="store_true")
    r = sub.add_parser("report")
    r.add_argument("--state", required=True)
    r.add_argument("--seq", type=int, default=65536)
    r.add_argument("--seed", type=int, default=1234)
    r.add_argument("--json", default=None)
    r.add_argument("--include-valid", action="store_true")
    a = ap.parse_args(argv)
    t0 = time.time()
    if a.cmd == "scan":
        rc = scan(a)
    else:
        report(a)
        rc = 0
    print(f"[{a.cmd}] {time.time() - t0:.0f}s wall, {cpu_seconds():.0f}s cpu", file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
