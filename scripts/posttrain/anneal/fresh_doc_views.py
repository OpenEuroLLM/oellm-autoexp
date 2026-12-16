#!/usr/bin/env python3
"""Fresh-document views (P0.2 of docs/nucleus_hybrid_posttraining/README.md): replay the main run's data stream up to
a checkpoint, mark every document it consumed, and write .idx views of the UNCONSUMED documents of every shard (.bin
hard-linked, as scripts/datamix_v8/split_stages.py writes its stage views).

    # the main run at 111,899 (both phases, the cross-document packing plans of 51,000-111,899), on a CPU node
    # (~2 GB of blend indices + one dataset's index at a time; NOT on a login node: 300 s CPU limit)
    python scripts/posttrain/anneal/fresh_doc_views.py --preset main_111899 [--part i --nparts n] [--dry-run]
    # the main run up to its decay start (2026-12-16 plan; typed job: anneal_fresh_views_mn5.yaml)
    python scripts/posttrain/anneal/fresh_doc_views.py --preset main --consumed-to <decay start> [--out-tag -<start>]
    # any phase by hand (repeat --phase; keys as below)
    python scripts/posttrain/anneal/fresh_doc_views.py --data-cache-path <cache> \
        --phase "name=p2,datamix=<file>,seq=65536,gbs=1024,start=23691,end=236733,ref_dp=512,ref_mbs=1,\
consumed_to=111899,view_root=<data>/v8ml-stages/s3,out_root=<data>/v8ml-fresh/s3,blend_md5=09a2a1c4..." \
        [--plans <plan dir or dir of plan dirs> ...] [--min-doc-tokens 32768 --out-suffix=-long]

Replay (exact; scripts/korbi/cross_doc_seqs/cds_data.py, the same code that the packing pipeline verifies against
Megatron -- nothing of Megatron's shuffle is re-implemented here):
  1. sampler: cds_data.StepSampler (MegatronPretrainingReferenceLayoutSampler, cyclic, data sharding, the phase's
     reference layout) -> the blended sample indices of every step taken from checkpoints [start, consumed_to);
  2. blend: the cached BlendedDataset dataset_index / dataset_sample_index (the entry is found by its description:
     same paths, sequence length; its size must be the phase's (end - start) x gbs; --phase blend_md5 pins it);
  3. GPTDataset: the cached shuffle_index -> sample_index -> document_index of every dataset give the documents
     whose OWNED tokens (cds_data: the first seq tokens of a sample; the extra label token belongs to the next
     sample) the consumed samples contain. A document counts as consumed if any of its tokens was owned by a
     consumed sample (a document cut by the last consumed step is consumed).
  4. packing plans (--plans; the main run since 51,000): a consumed sample listed in a plan was served as the plan
     sequence, so ITS segments are consumed and the sample's native documents are not (a plan moves documents only
     inside its window: complete windows give the same set either way, the partial window 111,000-111,899 of plan
     g111000 does not).
"Document" in Megatron's GPTDataset is a sequence of the indexed dataset; a real document (.idx doc_idx) is
consumed if any of its sequences is. Held out: a document with any sequence outside the training split (the
--split 998,2,0 validation part, read from the cached document_index: its sequences are exactly the training split)
is never written -- the fixed validation sets were drawn from there.

Outputs: <out_root>/<shard path relative to view_root>{.idx,.bin} (+ .fresh.json per shard: documents, consumed,
held out, kept, tokens), <out_root>/fresh_report.tsv and fresh_manifest.json (provenance: blend md5, steps, plans).
A shard already written (its .fresh.json exists) is skipped, so a rerun resumes; --part / --nparts split the shards
over tasks (each task replays the sampler itself -- cheap -- and handles every nparts-th dataset).
Use the views with build_anneal_mix.py --path-map v8ml-stages/s3=v8ml-fresh/s3 (weights re-spread by fresh tokens).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "korbi", "cross_doc_seqs"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "datamix_v8"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "flag_decontam"))
from cds_data import BlendStream, SamplerGeometry, StepSampler, find_cache_entry, read_blend  # noqa: E402

DATA = "/gpfs/projects/ehpc533/users/korbip/data"
ENV = "/gpfs/projects/ehpc533/users/korbip/hybrid_v019"
PLANS = f"{DATA}/cross_doc_seqs/v4b_p2/plan"

# The main run (recall_surgery/v4b_learned_fork_bg_learned_mn5 and its predecessors on the same stream), stopped with
# a save at 111,899: phase 1 = 8k, gbs 8192, reference layout 512 x 8, iterations 0-23,691 (stage-1 views of the
# 8k / 64k split); phase 2 = 64k, gbs 1024, reference layout 512 x 1, 23,691 -> 111,899 of a 23,691-236,733 phase
# (stage-3 views); cross-document packing plans from 51,000 (q3e256 for 51k-61k, the copy-pool plans q3e128p2 from
# 61k; the run consumed 111,000-111,899 of the g111000 window).
PRESETS = {
    "main_111899": dict(
        data_cache_path="/gpfs/scratch/ehpc533/hybrid_nucleus/data_cache_shared",
        phases=[
            dict(name="p1", datamix=f"{ENV}/data/datamix_v8ml_opt81_8k64k_stage1_mn5.txt", seq=8192, gbs=8192,
                 start=0, end=23691, ref_dp=512, ref_mbs=8, consumed_to=23691,
                 view_root=f"{DATA}/v8ml-stages-8k64k/s1", out_root=f"{DATA}/v8ml-fresh/s1"),
            dict(name="p2", datamix=f"{ENV}/data/datamix_v8ml_opt81_8k64k_stage2_mn5.txt", seq=65536, gbs=1024,
                 start=23691, end=236733, ref_dp=512, ref_mbs=1, consumed_to=111899,
                 view_root=f"{DATA}/v8ml-stages/s3", out_root=f"{DATA}/v8ml-fresh/s3",
                 blend_md5="09a2a1c43379c8fa39237a9bdc9d3115"),
        ],
        plans=[f"{PLANS}/q3e256_g51000"] + [f"{PLANS}/q3e128p2_g{k}000" for k in (61, 71, 81, 91, 101, 111)],
    ),
}


def main_preset(consumed_to: int, out_tag: str = "") -> dict:
    """The main run consumed up to ``consumed_to`` (user 2026-12-16: the main run continues to its decay start; the
    anneal mix's fresh views = the documents not consumed before the decay start). Phase 2's plans: q3e256 for
    51k-61k, then the q3e128p2 window of every 10k start below ``consumed_to`` (the windows the main config lists;
    check its packing_plan_path for a replaced window, e.g. a *_clash* variant, and pass --plans instead)."""
    d = {k: v for k, v in PRESETS["main_111899"].items()}
    phases = [dict(ph) for ph in d["phases"]]
    phases[1]["consumed_to"] = int(consumed_to)
    if out_tag:
        for ph in phases:
            ph["out_root"] = ph["out_root"].replace("/v8ml-fresh/", f"/v8ml-fresh{out_tag}/")
    d["phases"] = phases
    d["plans"] = [f"{PLANS}/q3e256_g51000"] + [f"{PLANS}/q3e128p2_g{k}000" for k in range(61, 1000, 10)
                                              if k * 1000 < int(consumed_to)]
    return d


_INT_KEYS = ("seq", "gbs", "start", "end", "ref_dp", "ref_mbs", "ref_gbs", "consumed_to")


def parse_phase(s: str) -> dict:
    d = dict(kv.split("=", 1) for kv in s.split(","))
    for k in _INT_KEYS:
        if k in d:
            d[k] = int(d[k])
    for k in ("datamix", "seq", "gbs", "start", "end", "ref_dp", "ref_mbs", "consumed_to", "view_root", "out_root"):
        assert k in d, f"--phase needs {k}= ({s})"
    d.setdefault("name", f"phase{d['start']}")
    return d


# --------------------------------------------------------------------------------------------- replay
def open_phase(ph: dict, cache: str):
    """(entry, sampler, stream) of a phase; checks the cache entry against the phase's geometry."""
    weights, prefixes = read_blend(ph["datamix"])
    data_batch = ph.get("ref_gbs") or ph["gbs"]
    n_train = (ph["end"] - ph["start"]) * data_batch
    entry = find_cache_entry(cache, prefixes, ph["seq"], blend_md5=ph.get("blend_md5"))
    # BlendedDataset size = sum_j ceil(N w_j) >= N (extract_doc_stream.py's check)
    assert n_train <= entry.size <= n_train + len(prefixes), (
        f"{ph['name']}: cache entry {entry.blend_md5} has {entry.size} samples, the phase needs {n_train}")
    w = np.asarray(weights, np.float64)
    assert np.allclose(w / w.sum(), np.asarray(entry.desc["weights"], np.float64), rtol=0, atol=1e-12), \
        f"{ph['name']}: datamix weights differ from the cache entry's"
    geo = SamplerGeometry(total_samples=entry.size, global_batch_size=ph["gbs"], phase_start=ph["start"],
                          ref_dp=ph["ref_dp"], ref_mbs=ph["ref_mbs"], ref_gbs=ph.get("ref_gbs"))
    return entry, StepSampler(geo), BlendStream(entry)


def consumed_blended(sampler: StepSampler, start: int, stop: int) -> np.ndarray:
    """Blended sample indices of the steps taken from checkpoints [start, stop) (sorted, unique)."""
    out = np.concatenate([sampler.step_after(ck) for ck in range(start, stop)]) if stop > start else \
        np.zeros(0, np.int64)
    out.sort()
    assert len(out) == 0 or (np.diff(out) > 0).all(), "a sample is served twice (more than one sampler epoch?)"
    return out


def plan_dirs(paths) -> list[str]:
    """Plan directories (meta.json) from plan dirs or dirs of plan dirs (as --packing-plan-path)."""
    out = []
    for p in paths:
        if os.path.exists(os.path.join(p, "meta.json")):
            out.append(p)
        else:
            subs = sorted(os.path.join(p, d) for d in os.listdir(p)
                          if os.path.exists(os.path.join(p, d, "meta.json")) and ".tmp" not in d)
            assert subs, f"{p}: no packing plan (meta.json) inside"
            out += subs
    return out


def apply_plans(bidx: np.ndarray, plans: list[str], entry, seq: int):
    """(native bidx, {ds: plan-served document ids}) for the consumed samples ``bidx``."""
    served: dict[int, list] = {}
    native = np.ones(len(bidx), bool)
    for path in plans:
        meta = json.load(open(os.path.join(path, "meta.json")))
        if meta.get("blend_md5") != entry.blend_md5:
            continue                                   # a plan of another phase / blend
        assert meta.get("format") == 1 and int(meta["seq_length"]) == seq, f"{path}: format / sequence length"
        slot = np.load(os.path.join(path, "slot_bidx.npy"))
        if len(slot) == 0:
            continue
        pos = np.searchsorted(slot, bidx)
        hit = pos < len(slot)
        hit[hit] = slot[pos[hit]] == bidx[hit]
        if not hit.any():
            continue
        assert native[hit].all(), f"{path}: a sample is replaced by two plans"
        native &= ~hit
        slot_seq = np.load(os.path.join(path, "slot_seq.npy"), mmap_mode="r")
        seq_ptr = np.load(os.path.join(path, "seq_ptr.npy"), mmap_mode="r")
        seqs = np.asarray(slot_seq[pos[hit]], np.int64)
        a, b = np.asarray(seq_ptr[seqs], np.int64), np.asarray(seq_ptr[seqs + 1], np.int64)
        n = b - a
        seg = np.repeat(a - np.concatenate([[0], np.cumsum(n)[:-1]]), n) + np.arange(int(n.sum()))
        seg_ds = np.asarray(np.load(os.path.join(path, "seg_ds.npy"), mmap_mode="r")[seg], np.int64)
        seg_doc = np.asarray(np.load(os.path.join(path, "seg_doc.npy"), mmap_mode="r")[seg], np.int64)
        seg_len = np.asarray(np.load(os.path.join(path, "seg_len.npy"), mmap_mode="r")[seg], np.int64)
        keep = seg_len > 0
        for ds in np.unique(seg_ds[keep]):
            served.setdefault(int(ds), []).append(seg_doc[keep & (seg_ds == ds)])
        print(f"  plan {os.path.basename(path)}: {int(hit.sum())} consumed samples served from it", flush=True)
    return bidx[native], {ds: np.unique(np.concatenate(v)) for ds, v in served.items()}


def consumed_docs_of_dataset(stream: BlendStream, ds: int, dsi: np.ndarray) -> np.ndarray:
    """GPTDataset document ids (= indexed-dataset sequences) owned by the dataset samples ``dsi``."""
    doc_index, sample_index, shuffle_index = stream._arrays(ds)
    if len(dsi) == 0:
        return np.zeros(0, np.int64)
    i = np.asarray(shuffle_index[np.sort(dsi)], np.int64)
    s0 = np.asarray(sample_index[i], np.int64)
    s1 = np.asarray(sample_index[i + 1], np.int64)
    d0, d1, o1 = s0[:, 0], s1[:, 0], s1[:, 1]
    # owned positions of the document index: d0 .. d1, without d1 when the sample owns none of its tokens (o1 == 0:
    # only the label token, cds_data.BlendStream.pieces drops that piece)
    last = np.where(o1 > 0, d1, d1 - 1)
    n = len(doc_index)
    cover = np.cumsum(np.bincount(d0, minlength=n + 1) - np.bincount(last + 1, minlength=n + 1))[:n] > 0
    return np.unique(np.asarray(doc_index)[cover]).astype(np.int64)


def replay_phase(ph: dict, cache: str, plans: list[str]):
    """(entry, stream, {ds: consumed GPTDataset document ids}) of one phase."""
    t0 = time.time()
    entry, sampler, stream = open_phase(ph, cache)
    bidx = consumed_blended(sampler, ph["start"], ph["consumed_to"])
    print(f"[{ph['name']}] blend {entry.blend_md5}: {len(entry.prefixes)} datasets, {entry.size} samples; "
          f"{ph['consumed_to'] - ph['start']} steps -> {len(bidx)} consumed samples ({time.time() - t0:.0f} s)",
          flush=True)
    native, served = apply_plans(bidx, plans, entry, ph["seq"])
    ds_of = np.asarray(stream.dataset_index[native], np.int64)
    dsi_of = np.asarray(stream.dataset_sample_index[native], np.int64)
    order = np.argsort(ds_of, kind="stable")
    ds_of, dsi_of = ds_of[order], dsi_of[order]
    bounds = np.searchsorted(ds_of, np.arange(len(entry.prefixes) + 1))
    return entry, stream, (bounds, dsi_of), served


def consumed_of(stream, ds: int, native, served) -> np.ndarray:
    bounds, dsi_of = native
    docs = consumed_docs_of_dataset(stream, ds, dsi_of[bounds[ds]:bounds[ds + 1]])
    if ds in served:
        docs = np.union1d(docs, served[ds])
    return docs


# ---------------------------------------------------------------------------------------------- views
def train_split_size(doc_index: np.ndarray) -> int:
    """Sequences of the training split: the cached document_index holds each of them (every epoch is a permutation
    of the split, which is a contiguous prefix [0, n) of the dataset's sequences)."""
    u = np.unique(np.asarray(doc_index))
    assert len(u) and u[0] == 0 and u[-1] == len(u) - 1, "the training split is not a prefix of the sequences"
    return len(u)


def write_view(prefix: str, out_prefix: str, consumed_seq: np.ndarray, n_train_seq: int, min_doc_tokens: int,
               dry_run: bool) -> dict:
    from common import Index, filter_index, write_index
    from split_stages import link_bin

    idx = Index(prefix + ".idx")
    n_docs = idx.doc_count - 1
    seq_per_doc = np.diff(idx.doc_idx).astype(np.int64)
    doc_of_seq = np.repeat(np.arange(n_docs), seq_per_doc)
    consumed = np.zeros(n_docs, bool)
    consumed[doc_of_seq[consumed_seq]] = True
    held_out = np.zeros(n_docs, bool)
    if n_train_seq < idx.seq_count:
        held_out[np.unique(doc_of_seq[n_train_seq:])] = True
    seq_tok = idx.lengths.astype(np.int64)
    doc_tok = np.add.reduceat(seq_tok, idx.doc_idx[:-1]) if n_docs else np.zeros(0, np.int64)
    doc_tok[seq_per_doc == 0] = 0
    keep = ~consumed & ~held_out & (doc_tok >= min_doc_tokens)
    meta = {"source": prefix, "documents": int(n_docs), "consumed": int(consumed.sum()),
            "held_out": int(held_out.sum()), "kept": int(keep.sum()), "tokens": int(doc_tok.sum()),
            "consumed_tokens": int(doc_tok[consumed].sum()), "kept_tokens": int(doc_tok[keep].sum()),
            "min_doc_tokens": int(min_doc_tokens)}
    if not dry_run:
        link_bin(prefix + ".bin", out_prefix + ".bin")
        # a masked chat shard: its per-token loss-weight sidecar follows the .bin (same byte offsets)
        for ext in (".lossmask", ".lossmask.json"):
            if os.path.exists(prefix + ext):
                link_bin(prefix + ext, out_prefix + ext)
        write_index(out_prefix + ".idx", idx.dtype_code, *filter_index(idx, keep))
        with open(out_prefix + ".fresh.json.tmp", "w") as f:
            json.dump(meta, f, indent=1)
        os.replace(out_prefix + ".fresh.json.tmp", out_prefix + ".fresh.json")
    return meta


def run_phase(ph: dict, cache: str, plans: list[str], a) -> list[dict]:
    out_root = ph["out_root"] + a.out_suffix
    entry, stream, native, served = replay_phase(ph, cache, plans)
    rows = []
    for ds, prefix in enumerate(entry.prefixes):
        if ds % a.nparts != a.part:
            continue
        rel = os.path.relpath(prefix, ph["view_root"])
        assert not rel.startswith(".."), f"{prefix} is not below view_root {ph['view_root']}"
        out_prefix = os.path.join(out_root, rel)
        if os.path.exists(out_prefix + ".fresh.json") and not a.dry_run:
            rows.append(json.load(open(out_prefix + ".fresh.json")))
            continue
        docs = consumed_of(stream, ds, native, served)
        n_train = train_split_size(stream._arrays(ds)[0])
        assert len(docs) == 0 or docs[-1] < n_train, f"{prefix}: a consumed sequence outside the training split"
        if not a.dry_run:
            os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
        m = write_view(prefix, out_prefix, docs, n_train, a.min_doc_tokens, a.dry_run)
        rows.append(m)
        print(f"[{ph['name']}] {ds + 1}/{len(entry.prefixes)} {rel}: {m['consumed']}/{m['documents']} docs consumed "
              f"({m['consumed_tokens'] / max(m['tokens'], 1):.1%} of tokens), {m['held_out']} held out, "
              f"{m['kept_tokens'] / 1e9:.2f}B tokens kept", flush=True)
    if not a.dry_run and a.part == 0:
        os.makedirs(out_root, exist_ok=True)
        with open(os.path.join(out_root, "fresh_manifest.json"), "w") as f:
            json.dump({"phase": ph, "blend_md5": entry.blend_md5, "plans": plans,
                       "min_doc_tokens": a.min_doc_tokens, "written": time.strftime("%Y-%m-%dT%H:%M:%S")}, f, indent=1)
    if not a.dry_run and a.nparts == 1:
        with open(os.path.join(out_root, "fresh_report.tsv"), "w") as f:
            keys = ["source", "documents", "consumed", "held_out", "kept", "tokens", "consumed_tokens", "kept_tokens"]
            f.write("\t".join(keys) + "\n")
            for r in rows:
                f.write("\t".join(str(r[k]) for k in keys) + "\n")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", choices=sorted(PRESETS) + ["main"], default=None,
                    help="main = the main run up to --consumed-to (the decay start)")
    ap.add_argument("--consumed-to", type=int, default=0, help="--preset main: the main run's last consumed step")
    ap.add_argument("--out-tag", default="", help="--preset main: write to v8ml-fresh<TAG>/ (e.g. -125000)")
    ap.add_argument("--phase", action="append", default=[], help="key=value,... (see the module doc)")
    ap.add_argument("--only-phase", default="", help="comma-separated phase names to run (default all)")
    ap.add_argument("--data-cache-path", default=None)
    ap.add_argument("--plans", nargs="*", default=None, help="packing plan dirs (or dirs of them)")
    ap.add_argument("--min-doc-tokens", type=int, default=0,
                    help="keep only documents with at least this many tokens (e.g. 32768: long-document views)")
    ap.add_argument("--out-suffix", default="", help="appended to every out_root (e.g. -long)")
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    ap.add_argument("--nparts", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    ap.add_argument("--dry-run", action="store_true", help="replay and count, write nothing")
    a = ap.parse_args(argv)
    if a.preset == "main":
        assert a.consumed_to > 23691, "--preset main needs --consumed-to <the decay start>"
        preset = main_preset(a.consumed_to, a.out_tag)
    else:
        preset = PRESETS[a.preset] if a.preset else {}
    phases = [parse_phase(p) for p in a.phase] or [dict(p) for p in preset.get("phases", [])]
    if not phases:
        raise SystemExit("no phase (--preset or --phase)")
    if a.only_phase:
        keep = set(a.only_phase.split(","))
        phases = [p for p in phases if p["name"] in keep]
    cache = a.data_cache_path or preset.get("data_cache_path")
    assert cache, "--data-cache-path"
    plans = plan_dirs(a.plans if a.plans is not None else preset.get("plans", []))
    total = {}
    for ph in phases:
        rows = run_phase(ph, cache, plans, a)
        total[ph["name"]] = (sum(r["consumed_tokens"] for r in rows), sum(r["kept_tokens"] for r in rows),
                             sum(r["tokens"] for r in rows))
    for n, (c, k, t) in total.items():
        print(f"{n}: consumed {c / 1e9:.1f}B, kept {k / 1e9:.1f}B of {t / 1e9:.1f}B tokens"
              + (f" (part {a.part}/{a.nparts})" if a.nparts > 1 else ""), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
