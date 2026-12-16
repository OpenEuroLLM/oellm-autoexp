#!/usr/bin/env python3
"""P0.5 fixed validation sets of the anneal (README §2 P0.5): one Megatron shard per set, held out from every
training shard, evaluated completely at each evaluation (aux.extra_valid_* / --fixed-valid-data-path).

    python scripts/posttrain/anneal/collect/build_p05_valid.py --spec config/posttrain/anneal_collect/p05_valid.yaml \
        --root chat=<chat_sft_v1 mirror> --root collect=<collect_sources out-root> --root v8valid=<v8ml-valid mirror> \
        --out <dir> [--rsync-to marenostrum_new:/gpfs/projects/ehpc533/users/korbip/data/v8ml-valid/p05]

Set kinds (spec ``sets:``):
  merge      whole documents of the input shards (globs with {root} placeholders; each input = one held-out shard:
             build_chat_mask_data.py valid/ shards, collect_sources.py <name>/valid shards), seeded shuffle,
             per-input ``cap_tokens``, documents longer than ``max_doc_tokens`` skipped, until ``target_tokens``.
             A set whose inputs carry .lossmask sidecars gets one (assistant- / answer-only loss); mixing inputs
             with and without a sidecar is refused.
  language   the documents of one language (``lang``, e.g. deu_Latn: the path of the stage-3 view the document
             came from) of the held-out multilingual set (build_valid_sets.py: <set>_text_document +
             <set>.selection.npz, rows in document order -- checked), until ``target_tokens``. Plain text, full loss.
Writes <out>/<name>_text_document.{bin,idx[,lossmask,lossmask.json]}, <out>/<name>.info.json (sources, docs,
tokens, loss tokens, seq_length) and <out>/p05_sets.txt ("name seq_length prefix", as v8ml-valid/valid_sets.txt).
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collect_lib import ShardWriter, git_rev, read_index, sidecar, write_json  # noqa: E402


@dataclasses.dataclass
class SetSpec:
    name: str
    kind: str                                   # merge / language
    seq_length: int = 4096
    target_tokens: int = 2_000_000
    max_doc_tokens: int = 0                     # merge: skip longer documents (0 = seq_length - 1)
    inputs: list[dict] = dataclasses.field(default_factory=list)   # merge: [{glob, cap_tokens}]
    source: str = ""                            # language: the multilingual set prefix ({root} placeholders)
    lang: str = ""
    seed: int = 1234
    note: str = ""


def load_sets(path: str) -> list[SetSpec]:
    import yaml

    raw = yaml.safe_load(open(path))
    return [SetSpec(**s) for s in raw["sets"]]


def fill(p: str, roots: dict[str, str]) -> str:
    return re.sub(r"\{(\w+)\}", lambda m: roots[m.group(1)], p)


def read_docs(prefix: str):
    """(lengths, token memmap, levels memmap or None) of a one-sequence-per-document shard."""
    lengths, pointers = read_index(prefix + ".idx")
    toks = np.memmap(prefix + ".bin", np.int32, mode="r")
    lv = np.memmap(prefix + sidecar.SUFFIX, np.uint8, mode="r") if sidecar.has_sidecar(prefix) else None
    starts = (pointers // 4).astype(np.int64)
    return lengths.astype(np.int64), starts, toks, lv


def build_merge(s: SetSpec, roots: dict, out: str) -> dict:
    max_doc = s.max_doc_tokens or s.seq_length - 1
    prefixes = []
    for inp in s.inputs:
        found = sorted({f[:-4] for f in glob.glob(fill(inp["glob"], roots) + ".idx")})
        if not found:
            print(f"[{s.name}] WARNING: no shard for {inp['glob']}", flush=True)
        prefixes += [(p, int(inp.get("cap_tokens", 0))) for p in found if os.path.getsize(p + ".bin") > 0]
    if not prefixes:
        raise SystemExit(f"[{s.name}] no input shards")
    masked = {sidecar.has_sidecar(p) for p, _ in prefixes}
    if len(masked) > 1:
        raise SystemExit(f"[{s.name}] inputs mix shards with and without a loss-mask sidecar: {prefixes}")
    rng = np.random.default_rng(s.seed)
    picks = []                                   # (input k, doc) in output order
    per_input = []
    for k, (p, cap) in enumerate(prefixes):
        lengths, *_ = read_docs(p)
        order = rng.permutation(len(lengths))
        order = order[lengths[order] <= max_doc]
        if cap:
            cum = np.cumsum(lengths[order])
            order = order[: int(np.searchsorted(cum, cap, side="right"))]
        per_input.append([(k, int(d)) for d in order])
    # round-robin over the inputs so a token target that cuts the set keeps every input represented
    n_tok, idx = 0, [0] * len(per_input)
    lens = [read_docs(p)[0] for p, _ in prefixes]
    while n_tok < s.target_tokens and any(i < len(v) for i, v in zip(idx, per_input)):
        for k, v in enumerate(per_input):
            if idx[k] < len(v) and n_tok < s.target_tokens:
                kk, d = v[idx[k]]
                picks.append((kk, d))
                n_tok += int(lens[kk][d])
                idx[k] += 1
    w = ShardWriter(os.path.join(out, f"{s.name}_text_document"), mask=masked.pop())
    src_stats: dict = {}
    cache = {}
    for k, d in picks:
        p = prefixes[k][0]
        if p not in cache:
            cache[p] = read_docs(p)
        lengths, starts, toks, lv = cache[p]
        a, b = starts[d], starts[d] + lengths[d]
        levels = np.asarray(lv[a:b]) if lv is not None else np.ones(b - a, np.uint8)
        w.add(np.asarray(toks[a:b]), levels)
        st = src_stats.setdefault(p, {"docs": 0, "tokens": 0, "loss_tokens": 0})
        st["docs"] += 1
        st["tokens"] += int(b - a)
        st["loss_tokens"] += int((levels > 0).sum())
    prov = {"set": s.name, "kind": "p05 merge", "git": git_rev()}
    stats = w.finalize(**prov) if w.mask is not None else w.finalize()
    return {**stats, "masked": w.mask is not None, "sources": src_stats, "max_doc_tokens": max_doc}


def build_language(s: SetSpec, roots: dict, out: str) -> dict:
    base = fill(s.source, roots)
    lengths, starts, toks, _ = read_docs(base)
    stem = base[: -len("_text_document")] if base.endswith("_text_document") else base
    sel = np.load(stem + ".selection.npz", allow_pickle=True)
    if len(sel["tokens"]) != len(lengths) or not np.array_equal(sel["tokens"].astype(np.int64), lengths):
        raise SystemExit(f"[{s.name}] {stem}.selection.npz rows do not match the set's documents")
    pre = sel["prefixes"]
    want = np.array([f"/{s.lang}/" in str(pre[i]) or f"/{s.lang}_" in str(pre[i]) for i in range(len(pre))])
    rows = np.flatnonzero(want[sel["shard"]])
    w = ShardWriter(os.path.join(out, f"{s.name}_text_document"))
    src: dict = {}
    for r in rows:
        if w.tokens >= s.target_tokens:
            break
        a, b = starts[r], starts[r] + lengths[r]
        w.add(np.asarray(toks[a:b]), np.ones(b - a, np.uint8))
        name = str(pre[sel["shard"][r]]).split("/s3/", 1)[-1].split("/megatron-lm")[0]
        st = src.setdefault(name, {"docs": 0, "tokens": 0})
        st["docs"] += 1
        st["tokens"] += int(b - a)
    stats = w.finalize()
    return {**stats, "masked": False, "lang": s.lang, "available_docs": int(len(rows)),
            "sources": src, "from": base}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--root", action="append", default=[], help="NAME=DIR for {NAME} placeholders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--rsync-to", default="", help="host:/dir -> the set files, size-verified")
    a = ap.parse_args(argv)
    roots = dict(r.split("=", 1) for r in a.root)
    sets = load_sets(a.spec)
    only = {x for x in a.only.split(",") if x}
    os.makedirs(a.out, exist_ok=True)
    infos = {}
    for s in sets:
        if only and s.name not in only:
            continue
        info = build_merge(s, roots, a.out) if s.kind == "merge" else build_language(s, roots, a.out)
        info = {"name": s.name, "seq_length": s.seq_length, "note": s.note, "git": git_rev(),
                "heldout": "held-out documents only (see note); never in a training shard", **info}
        write_json(os.path.join(a.out, f"{s.name}.info.json"), info)
        infos[s.name] = info
        print(f"[{s.name}] docs {info['docs']} tokens {info['tokens']} loss {info['loss_tokens']} "
              f"masked {info['masked']} seq {s.seq_length}", flush=True)
    listing = os.path.join(a.out, "p05_sets.txt")
    rows = {}
    if os.path.exists(listing):
        rows = {ln.split()[0]: ln.rstrip("\n") for ln in open(listing) if ln.strip()}
    dst_root = a.rsync_to.split(":", 1)[1] if a.rsync_to else a.out
    for n, i in infos.items():
        rows[n] = f"{n} {i['seq_length']} {dst_root.rstrip('/')}/{n}_text_document"
    with open(listing, "w") as f:
        f.write("\n".join(rows[k] for k in sorted(rows)) + "\n")
    if a.rsync_to:
        from collect_sources import rsync_and_verify

        host, rdir = a.rsync_to.split(":", 1)
        print(rsync_and_verify(a.out, f"{host}:{os.path.dirname(rdir.rstrip('/'))}",
                               os.path.basename(rdir.rstrip("/"))), flush=True)
    return infos


if __name__ == "__main__":
    main()
