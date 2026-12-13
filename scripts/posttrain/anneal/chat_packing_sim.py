#!/usr/bin/env python3
"""Measure chat-aware packing (build_chat_packing_plan.py) against Megatron's plain packing on the REAL chat shards'
document lengths and loss masks (docs/nucleus_hybrid_posttraining/anneal_packing.md §3).

1. scan (MN5 login node, chunked under the 300 s CPU limit; exits 3 while work is left):
       until python scripts/posttrain/anneal/chat_packing_sim.py scan \\
           --root /gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft --out <dir> \\
           --text-idx <a big text .idx>; do [ $? -eq 3 ] || break; done
   per train shard: <dir>/<block>__<name>.npz = document lengths + the runs of loss tokens (start, end per document,
   .bin coordinates); the .idx is copied; --text-idx: 2M document lengths of a text shard (text_lengths.npy).
2. simulate (anywhere with torch + the Megatron submodule; no .bin needed: sparse files stand in):
       python scripts/posttrain/anneal/chat_packing_sim.py simulate --scan <dir> --work <dir> [--chat-share 0.1]
   builds a REAL Megatron blend cache (BlendedMegatronDatasetBuilder) of the chat shards (1 epoch each, weighted by
   tokens to --chat-share) + synthetic B7 (32-60k prompt, 10-50-token answer) and B4-like (1-8k context, 5-50)
   datasets + a single-epoch text dataset (lengths resampled from the real text shard), gbs 1024 x 64k, reference
   layout 512 x 1, phase from 111,899; runs build_chat_packing_plan.py on it and reports per block:
   loss tokens served (plain packing: drop_continued; plan: whole conversations) over the loss tokens of every
   conversation that starts in the phase, per conversation-length bucket, the filler share, padding, per-dataset
   chat-token shares and the plan build time.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import shutil
import struct
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
_DT = {1: np.uint8, 2: np.int8, 3: np.int16, 4: np.int32, 5: np.int64, 6: np.float64, 7: np.float32, 8: np.uint16}


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def read_idx(path: str):
    with open(path, "rb") as f:
        assert f.read(9) == b"MMIDIDX\x00\x00", path
        f.read(8)
        code = struct.unpack("<B", f.read(1))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        f.read(8)
        off = f.tell()
    lengths = np.fromfile(path, np.int32, n, offset=off)
    pointers = np.fromfile(path, np.int64, n, offset=off + 4 * n)
    return np.dtype(_DT[code]), lengths, pointers


def write_idx(path: str, lengths: np.ndarray, itemsize: int = 4, code: int = 4) -> None:
    """A Megatron MMap .idx (version 1) for documents of ``lengths`` (one sequence per document)."""
    lengths = np.asarray(lengths, np.int32)
    n = len(lengths)
    pointers = np.zeros(n, np.int64)
    if n > 1:
        pointers[1:] = np.cumsum(lengths[:-1].astype(np.int64)) * itemsize
    with open(path, "wb") as f:
        f.write(b"MMIDIDX\x00\x00")
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", code))
        f.write(struct.pack("<Q", n))
        f.write(struct.pack("<Q", n + 1))
        f.write(lengths.tobytes())
        f.write(pointers.tobytes())
        f.write(np.arange(n + 1, dtype=np.int64).tobytes())


# ---------------------------------------------------------------------------------------------- scan
def scan(a) -> int:
    os.makedirs(a.out, exist_ok=True)
    cpu0 = cpu_seconds()
    shards = sorted(p[: -len(".lossmask.json")] for p in glob.glob(os.path.join(a.root, "**", "*.lossmask.json"),
                                                                  recursive=True) if "/valid/" not in p)
    for prefix in shards:
        rel = os.path.relpath(prefix, a.root).split(os.sep)
        name = f"{rel[0]}__{os.path.basename(prefix)}"
        dst = os.path.join(a.out, name + ".npz")
        if os.path.exists(dst):
            continue
        if cpu_seconds() - cpu0 > a.max_cpu_s:
            return 3
        dtype, lengths, pointers = read_idx(prefix + ".idx")
        mask = np.memmap(prefix + ".lossmask", np.uint8, mode="r")
        assert len(mask) == int(lengths.astype(np.int64).sum())
        starts, ends = [], []
        step = 1 << 28
        prev = False
        for lo in range(0, len(mask), step):  # loss-token runs over the whole file, chunk by chunk
            nz = np.asarray(mask[lo:lo + step]) != 0
            edge = np.diff(np.r_[prev, nz].astype(np.int8))
            starts.append(np.nonzero(edge == 1)[0] + lo)
            ends.append(np.nonzero(edge == -1)[0] + lo)
            prev = bool(nz[-1])
        s = np.concatenate(starts)
        e = np.concatenate(ends)
        if prev:
            e = np.r_[e, len(mask)]
        doc_start = pointers // dtype.itemsize
        doc_end = doc_start + lengths
        # runs never cross documents? split them at document boundaries to be safe
        cut = np.searchsorted(doc_start, s, side="right") - 1
        e = np.minimum(e, doc_end[cut])
        ptr = np.searchsorted(cut, np.arange(len(lengths) + 1))
        np.savez(dst + ".tmp.npz", lengths=lengths, span_ptr=ptr, span_start=(s - doc_start[cut]).astype(np.int32),
                 span_end=(e - doc_start[cut]).astype(np.int32), prefix=np.array(prefix))
        os.replace(dst + ".tmp.npz", dst)
        print(f"{name}: {len(lengths)} docs, {len(s)} loss runs, {int((e - s).sum())} loss tokens", flush=True)
    if a.text_idx and not os.path.exists(os.path.join(a.out, "text_lengths.npy")):
        _, lengths, _ = read_idx(a.text_idx)
        rng = np.random.default_rng(0)
        np.save(os.path.join(a.out, "text_lengths.npy"), rng.choice(lengths, size=min(2_000_000, len(lengths))))
    print("scan done", flush=True)
    return 0


# ------------------------------------------------------------------------------------------ simulate
def synthetic(rng, n, ctx, ans):
    """lengths + loss runs of n single-turn conversations: context U(ctx), answer U(ans) tokens + <eos>."""
    c = rng.integers(ctx[0], ctx[1] + 1, n)
    k = rng.integers(ans[0], ans[1] + 1, n) + 1
    lengths = (c + k).astype(np.int32)
    return lengths, np.arange(n + 1), c.astype(np.int32), lengths.copy()


class Spans:
    """Loss tokens of a document prefix from its loss runs."""

    def __init__(self, z):
        self.ptr, self.s, self.e = z["span_ptr"], z["span_start"].astype(np.int64), z["span_end"].astype(np.int64)
        self.total = np.add.reduceat(np.r_[self.e - self.s, 0], self.ptr[:-1]) * (np.diff(self.ptr) > 0)

    def prefix(self, doc: int, n: int) -> int:
        a, b = int(self.ptr[doc]), int(self.ptr[doc + 1])
        return int(np.clip(n - self.s[a:b], 0, self.e[a:b] - self.s[a:b]).sum())

    def weights(self, doc: int, length: int) -> np.ndarray:
        w = np.zeros(length, np.float32)
        a, b = int(self.ptr[doc]), int(self.ptr[doc + 1])
        for s, e in zip(self.s[a:b], self.e[a:b]):
            w[s:e] = 1
        return w


def simulate(a) -> int:
    sys.path.insert(0, os.path.join(ROOT, "submodules", "Megatron-LM"))
    sys.path.insert(0, os.path.join(ROOT, "scripts", "korbi", "cross_doc_seqs"))
    sys.path.insert(0, HERE)
    import build_chat_packing_plan as bcp
    from cds_data import BlendStream, SamplerGeometry, StepSampler, find_cache_entry, read_blend
    from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder
    from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig
    from megatron.core.datasets.utils import compile_helpers

    compile_helpers()
    rng = np.random.default_rng(a.seed)
    data = os.path.join(a.work, "data")
    os.makedirs(data, exist_ok=True)
    sets = []  # (name, block, lengths, Spans)
    for f in sorted(glob.glob(os.path.join(a.scan, "*__*.npz"))):
        z = np.load(f)
        name = os.path.basename(f)[:-4]
        sets.append((name, name.split("__")[0].split("_")[0], z["lengths"], Spans(z)))
    for name, block, n, ctx, ans in (("B7syn__long_context", "B7", 20000, (32768, 61440), (10, 50)),
                                     ("B4syn__reading_comp", "B4", 20000, (1024, 8192), (5, 50))):
        ln, ptr, s, e = synthetic(rng, n, ctx, ans)
        sets.append((name, block, ln, Spans({"span_ptr": ptr, "span_start": s, "span_end": e})))
    chat_tokens = sum(int(x[2].astype(np.int64).sum()) + len(x[2]) for x in sets)  # + BOS each
    total_tokens = chat_tokens / a.chat_share
    seq, gbs = a.seq, a.gbs
    steps = int(np.ceil(total_tokens / (seq * gbs)))
    text_tokens = int((total_tokens - chat_tokens) * (1 + a.text_spare))
    tl = np.load(os.path.join(a.scan, "text_lengths.npy"))
    n_text = int(text_tokens / tl.mean())
    text_lengths = rng.choice(tl, n_text).astype(np.int32)
    prefixes, weights = [], []
    for name, block, ln, _ in sets:
        p = os.path.join(data, name)
        if not os.path.exists(p + ".idx"):
            write_idx(p + ".idx", ln)
            with open(p + ".bin", "wb") as fb:
                fb.truncate(int(ln.astype(np.int64).sum()) * 4)  # sparse: never read
            json.dump({"format": "oellm-lossmask-v1", "num_tokens": int(ln.sum()), "weights": [0.0, 1.0],
                       "bos_stored": False, "drop_continued": True, "simulated": True},
                      open(p + ".lossmask.json", "w"))
        prefixes.append(p)
        weights.append((int(ln.astype(np.int64).sum()) + len(ln)) / total_tokens)
    p = os.path.join(data, "text__resampled")
    if not os.path.exists(p + ".idx"):
        write_idx(p + ".idx", text_lengths)
        with open(p + ".bin", "wb") as fb:
            fb.truncate(int(text_lengths.astype(np.int64).sum()) * 4)
    prefixes.append(p)
    weights.append(1.0 - sum(weights))
    mix = os.path.join(a.work, "mix.txt")
    with open(mix, "w") as f:
        f.write("\n".join(f"{w:.12f} {q}" for w, q in zip(weights, prefixes)) + "\n")

    class _Tok:
        bos, eod, pad, vocab_size = 1, 2, 0, 262144
        unique_identifiers = {"class": "sim"}

    phase, train_iters = 111899, 111899 + steps
    t0 = time.time()
    cfg = GPTDatasetConfig(random_seed=1234, sequence_length=seq, blend=(prefixes, weights), split="100,0,0",
                           tokenizer=_Tok(), reset_position_ids=False, reset_attention_mask=False,
                           eod_mask_loss=False, create_attention_mask=False, inter_document_masking=True,
                           add_bos=True, path_to_cache=os.path.join(a.work, "cache"))
    BlendedMegatronDatasetBuilder(GPTDataset, [steps * gbs, 0, 0], lambda: True, cfg).build()
    print(f"blend cache: {len(prefixes)} datasets, {steps} steps x {gbs} ({time.time() - t0:.0f} s)", flush=True)

    plan = os.path.join(a.work, a.plan_name)
    t1, c1 = time.time(), cpu_seconds()
    rc = bcp.main(["--data-args-path", mix, "--data-cache-path", os.path.join(a.work, "cache"), "--seq-length",
                   str(seq), "--global-batch-size", str(gbs), "--train-iters", str(train_iters), "--phase-start",
                   str(phase), "--ref-dp", "512", "--ref-mbs", "1", "--out", plan, "--window", str(a.window),
                   "--lookahead", str(a.lookahead), "--max-lag", str(a.max_lag)]
                  + (["--no-cross-fill"] if a.no_cross_fill else []))
    build_s, build_cpu = time.time() - t1, cpu_seconds() - c1
    assert rc == 0

    # ---- measure ----
    _, prefixes2 = read_blend(mix)
    entry = find_cache_entry(os.path.join(a.work, "cache"), prefixes2, seq)
    geo = SamplerGeometry(total_samples=entry.size, global_batch_size=gbs, phase_start=phase, ref_dp=512, ref_mbs=1)
    sampler, stream = StepSampler(geo), BlendStream(entry)
    stream.dataset_index = np.load(entry.path("BlendedDataset", entry.blend_md5, "dataset_index"))
    stream.dataset_sample_index = np.load(entry.path("BlendedDataset", entry.blend_md5, "dataset_sample_index"))
    nchat = len(sets)
    for d in range(nchat):
        stream.tokens[d].load_lengths()
    buckets = [(0, 8192), (8192, 16384), (16384, 32768), (32768, 65537)]

    def bucket(n):
        return next(i for i, (lo, hi) in enumerate(buckets) if lo <= n < hi)

    blocks = sorted({s[1] for s in sets})
    acc = {k: np.zeros((len(buckets), 3)) for k in blocks}  # [available, plain, plan] loss tokens
    seq_loss_plain, n_chat_slots = [], 0
    for ck in range(phase, train_iters):
        bidx = sampler.step_after(ck)
        dsid = np.asarray(stream.dataset_index[bidx])
        for b, d in zip(bidx.tolist(), dsid.tolist()):
            if d >= nchat:
                continue
            n_chat_slots += 1
            name, block, ln, sp = sets[d]
            got = 0
            for doc, off, n in stream.dataset_pieces(d, int(stream.dataset_sample_index[b])):
                if off == 0:
                    full = int(ln[doc])
                    k = bucket(full + 1)
                    acc[block][k, 0] += sp.total[doc]
                    keep = sp.prefix(doc, n - 1)
                    acc[block][k, 1] += keep
                    got += keep
            seq_loss_plain.append(got)
    seq_loss_plan, filler_seq = [], []
    for pdir in sorted(glob.glob(os.path.join(plan, "ck*_*"))):
        z = {k: np.load(os.path.join(pdir, k + ".npy")) for k in ("seq_ptr", "seg_ds", "seg_doc", "seg_len")}
        per_seq = np.zeros(len(z["seq_ptr"]) - 1)
        fill = np.zeros(len(per_seq))
        sid = np.repeat(np.arange(len(per_seq)), np.diff(z["seq_ptr"]))
        for s_, d, doc, n in zip(sid.tolist(), z["seg_ds"].tolist(), z["seg_doc"].tolist(), z["seg_len"].tolist()):
            if d >= nchat:
                fill[s_] += n
                continue
            name, block, ln, sp = sets[d]
            full = int(ln[doc])
            keep = int(sp.total[doc]) if n == full + 1 else sp.prefix(doc, n - 1)
            acc[block][bucket(full + 1), 2] += keep
            per_seq[s_] += keep
        seq_loss_plan.append(per_seq)
        filler_seq.append(fill)
    seq_loss_plan = np.concatenate(seq_loss_plan)
    filler_seq = np.concatenate(filler_seq)
    stats = {}
    for f in sorted(glob.glob(os.path.join(plan, "ck*_*", "stats.json"))):
        stats = bcp.merge_stats(stats, {k: v for k, v in json.load(open(f)).items()
                                        if not isinstance(v, (dict, str)) and k != "filler_fraction"})
    last = json.load(open(sorted(glob.glob(os.path.join(plan, "ck*_*", "stats.json")))[-1]))
    # per-dataset chat token shares: placed (plan) vs owned by its samples (plain packing)
    placed, owned = {}, {}
    for f in sorted(glob.glob(os.path.join(plan, "ck*_*", "stats.json"))):
        s = json.load(open(f))
        for k, v in s["per_ds_placed_tokens"].items():
            placed[int(k)] = placed.get(int(k), 0) + v
        for k, v in s["per_ds_owned_tokens"].items():
            owned[int(k)] = owned.get(int(k), 0) + v
    rows = []
    for d, (name, block, ln, _) in enumerate(sets):
        rows.append({"dataset": name, "owned": owned.get(d, 0), "placed": placed.get(d, 0),
                     "ratio": placed.get(d, 0) / max(owned.get(d, 1), 1)})
    report = {
        "steps": steps, "gbs": gbs, "seq": seq, "chat_share": a.chat_share, "chat_slots": n_chat_slots,
        "loss_tokens": {blk: {"available": acc[blk][:, 0].tolist(), "plain": acc[blk][:, 1].tolist(),
                              "plan": acc[blk][:, 2].tolist()} for blk in blocks},
        "buckets": buckets,
        "per_sample_loss_tokens": {
            "plain_p1_p5_p50": np.percentile(seq_loss_plain, [1, 5, 50]).tolist(),
            "plan_p1_p5_p50": np.percentile(seq_loss_plan, [1, 5, 50]).tolist()},
        "filler_tokens_per_chat_sequence_p50_p90_p99_max": np.percentile(filler_seq, [50, 90, 99, 100]).tolist(),
        "plan_stats": stats, "left_at_end": {k: last.get(k) for k in ("convs_left_at_end", "tokens_left_at_end")},
        "per_dataset": rows, "build_seconds": round(build_s, 1), "build_cpu_seconds": round(build_cpu, 1),
    }
    disp = [json.load(open(f)).get("displacement_chat_slots", {}) for f in
            sorted(glob.glob(os.path.join(plan, "ck*_*", "stats.json")))]
    report["displacement_chat_slots_p99_max"] = [max(d.get("99", 0) for d in disp), max(d.get("max", 0) for d in disp)]
    report["params"] = {"lookahead": a.lookahead, "max_lag": a.max_lag, "window": a.window,
                        "cross_fill": not a.no_cross_fill}
    json.dump(report, open(os.path.join(a.work, f"report_{a.plan_name}.json"), "w"), indent=1)
    print_report(report)
    return 0


def print_report(r: dict) -> None:
    print(f"\n{r['steps']} steps x {r['gbs']} x {r['seq']}, chat share {r['chat_share']}, {r['chat_slots']} chat slots")
    print("| block | loss tokens of the conversations | plain packing kept | chat-aware plan kept |")
    print("|---|---:|---:|---:|")
    for blk, v in r["loss_tokens"].items():
        av, pl, pn = (np.asarray(v[k]).sum() for k in ("available", "plain", "plan"))
        print(f"| {blk} | {av / 1e6:.1f}M | {pl / av:.1%} | {pn / av:.1%} |")
    print("\nper conversation length (all blocks): kept plain / plan")
    for i, (lo, hi) in enumerate(r["buckets"]):
        av = sum(v["available"][i] for v in r["loss_tokens"].values())
        if av:
            pl = sum(v["plain"][i] for v in r["loss_tokens"].values())
            pn = sum(v["plan"][i] for v in r["loss_tokens"].values())
            print(f"  {lo // 1024}-{hi // 1024}k: {av / 1e6:.1f}M loss tokens, plain {pl / av:.1%}, plan {pn / av:.1%}")
    s = r["plan_stats"]
    seq_tokens = s["chat_slots"] * (r["seq"] + 1)
    print(f"\nfiller {s['filler_tokens'] / seq_tokens:.3%} of chat-sequence tokens (p50/p90/p99/max per sequence "
          f"{r['filler_tokens_per_chat_sequence_p50_p90_p99_max']}), padding 0, filler-only sequences "
          f"{s['filler_only_sequences']}, cross-dataset placements {s['convs_cross_placed']}/{s['convs_placed']}, "
          f"truncated {s['convs_truncated']}, dropped long {s['convs_dropped_long']}, left at end {r['left_at_end']}")
    print(f"per-sample loss tokens p1/p5/p50: plain {r['per_sample_loss_tokens']['plain_p1_p5_p50']}, "
          f"plan {r['per_sample_loss_tokens']['plan_p1_p5_p50']}")
    worst = max(r["per_dataset"], key=lambda x: abs(x["ratio"] - 1))
    print(f"chat tokens placed / owned per dataset: worst {worst['dataset']} {worst['ratio']:.4f}")
    print(f"plan build: {r['build_seconds']} s wall, {r['build_cpu_seconds']} s CPU; params {r.get('params')}; "
          f"displacement (chat slots) p99 / max {r.get('displacement_chat_slots_p99_max')}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--root", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--text-idx", default=None)
    s.add_argument("--max-cpu-s", type=float, default=200)
    m = sub.add_parser("simulate")
    m.add_argument("--scan", required=True)
    m.add_argument("--work", required=True)
    m.add_argument("--chat-share", type=float, default=0.10)
    m.add_argument("--seq", type=int, default=65536)
    m.add_argument("--gbs", type=int, default=1024)
    m.add_argument("--window", type=int, default=500)
    m.add_argument("--lookahead", type=int, default=128)
    m.add_argument("--max-lag", type=int, default=128)
    m.add_argument("--plan-name", default="plan")
    m.add_argument("--no-cross-fill", action="store_true")
    m.add_argument("--text-spare", type=float, default=0.05, help="extra single-epoch text (the filler's source)")
    m.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("report")
    r.add_argument("--work", required=True)
    a = ap.parse_args()
    if a.cmd == "scan":
        return scan(a)
    if a.cmd == "report":
        for f in sorted(glob.glob(os.path.join(a.work, "report_*.json"))):
            print_report(json.load(open(f)))
        return 0
    return simulate(a)


if __name__ == "__main__":
    sys.exit(main())
