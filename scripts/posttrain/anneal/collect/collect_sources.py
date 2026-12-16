#!/usr/bin/env python3
"""Collect the non-synthetic anneal extras (G2e English worked solutions, G4 instruction following, G5 public
reading comprehension) from pinned HF revisions into Megatron shards
(docs/nucleus_hybrid_posttraining/anneal_data_collection.md).

    python scripts/posttrain/anneal/collect/collect_sources.py \
        --spec config/posttrain/anneal_collect/g5_public.yaml --out-root $WORK/data \
        [--only qasper,cuad] [--include-unbuilt] [--cache $WORK/hf] [--workers 16] \
        [--rsync-to marenostrum_new:/gpfs/projects/ehpc533/users/korbip/data] [--delete-cache]

Per source (spec ``sources:``; ``build: false`` ones only with --include-unbuilt or --only):
  fetch     snapshot of the pinned revision (allow_patterns = ``files``; train splits only)
  adapt     adapters.ADAPTERS[adapter] -> documents (math / chat) or contexts with questions (RC: rc_render.py,
            unanswerable share set to spec ``rc.unanswerable_rate``)
  decon     drop documents sharing a 13-word n-gram with the spec's ``decon_refs`` (evaluation sets) -- an item-level
            pre-filter; the token-level flag_decontam pass over the shards stays the gate (P0.4)
  split     ``valid_fraction`` of the documents (sha1 of the context / conversation id) -> <name>/valid (the P0.5
            sets; never trained on), up to ``valid_max_tokens``
  tokenize  tokenizer-256k-agent, no <bos>, <eos> appended, int32 (as all anneal data)
Writes <out-root>/<group_dir>/<name>/megatron-lm/shard_NNNN_text_document.{bin,idx} (FULL loss: no sidecar -- the
group globs of anneal_groups_v1.yaml), <name>/valid/shard_0000_text_document.{bin,idx,lossmask,lossmask.json}
(answer- / assistant-only loss sidecar for validation) and <name>/manifest.json. With --rsync-to the source dir is
copied and its .idx / .bin sizes are checked on the remote.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc_render  # noqa: E402
from adapters import ADAPTERS, RCItem  # noqa: E402
from collect_lib import (DEFAULT_TOKENIZER, Decon, Doc, ShardWriter, SourceSpec, Tok, chunks, fetch,  # noqa: E402
                         git_rev, hash_frac, load_spec, write_json)

_T: dict = {}


def _init(tok_path: str) -> None:
    _T["tok"] = Tok(tok_path)


def _encode(docs: list[Doc]):
    tok = _T["tok"]
    out = []
    for d in docs:
        try:
            ids, lv = tok.doc(d)
        except ValueError as e:                 # a span straddling a token in the chat renderer
            out.append((d, None, f"render:{str(e)[:30]}"))
            continue
        out.append((d, (ids, lv), None))
    return out


def group_key(d: Doc) -> str:
    return d.id.split("#")[0]


def build_source(spec, src: SourceSpec, a, decon: Decon | None) -> dict:
    t0 = time.time()
    files = fetch(src, a.cache)
    print(f"[{src.name}] {len(files)} files", flush=True)
    raw = ADAPTERS[src.adapter](src, files)
    stats: dict = {"drops": {}}
    if a.limit or src.limit:
        lim = min(x for x in (a.limit, src.limit) if x)
        raw = (x for i, x in enumerate(raw) if i < lim)
    items = list(raw)
    if items and isinstance(items[0], RCItem):
        rc = {**spec.rc, **src.options.get("rc", {})}
        items, stats["rc"] = rc_render.rate_filter(items, float(rc.get("unanswerable_rate", 0.22)),
                                                   langs=rc.get("unanswerable_langs"))
        docs = list(rc_render.render(items, rc))
    else:
        docs = items
    stats["rendered_docs"] = len(docs)
    if decon is not None:
        kept = []
        for d in docs:
            if decon.hit(d.decon_text):
                stats["drops"]["decon"] = stats["drops"].get("decon", 0) + 1
            else:
                kept.append(d)
        docs = kept
    out = os.path.join(a.out_root, spec.group_dir, src.name)
    if os.path.isdir(out):
        shutil.rmtree(out)
    train_n = 0
    train = None
    shards = []
    valid = ShardWriter(os.path.join(out, "valid", "shard_0000_text_document"), mask=True) \
        if src.valid_fraction > 0 else None
    fmt: dict = {}

    def new_train():
        nonlocal train_n
        w = ShardWriter(os.path.join(out, "megatron-lm", f"shard_{train_n:04d}_text_document"))
        train_n += 1
        return w

    pool = Pool(a.workers, initializer=_init, initargs=(a.tokenizer,)) if a.workers > 1 else None
    if pool is None:
        _init(a.tokenizer)
    try:
        res = pool.imap(_encode, chunks(docs, 256)) if pool else map(_encode, chunks(docs, 256))
        for batch in res:
            for d, enc, why in batch:
                if enc is None:
                    stats["drops"][why] = stats["drops"].get(why, 0) + 1
                    continue
                ids, lv = enc
                if len(ids) + 1 > src.max_doc_tokens + 1:
                    stats["drops"]["too_long"] = stats["drops"].get("too_long", 0) + 1
                    continue
                f = d.meta.get("format", "chatml" if d.conv is not None else "plain")
                fmt[f] = fmt.get(f, 0) + 1
                if valid is not None and hash_frac(group_key(d)) < src.valid_fraction and \
                        (not src.valid_max_tokens or valid.tokens < src.valid_max_tokens):
                    valid.add(ids, lv)
                    continue
                if a.valid_only:
                    continue
                if train is None or train.tokens >= a.shard_tokens:
                    if train is not None:
                        shards.append(train.finalize())
                    train = new_train()
                train.add(ids, np.ones(len(ids), np.uint8))
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if train is not None:
        shards.append(train.finalize())
    prov = {"source": src.name, "registry": src.registry, "repo": src.repo, "revision": src.revision,
            "tokenizer": a.tokenizer, "git": git_rev(), "split": "valid",
            "loss": "answer / assistant tokens only (held-out validation; the train shards are full loss)"}
    vst = valid.finalize(**prov) if valid is not None else None
    man = {"group": spec.group, "source": src.name, "registry": src.registry, "repo": src.repo,
           "revision": src.revision, "adapter": src.adapter, "options": src.options,
           "files": [os.path.relpath(f, a.cache) for f in files], "tokenizer": a.tokenizer, "git": git_rev(),
           "train": {"shards": len(shards), "docs": sum(s["docs"] for s in shards),
                     "tokens": sum(s["tokens"] for s in shards)},
           "valid": vst, "formats": fmt, **stats, "seconds": round(time.time() - t0, 1)}
    write_json(os.path.join(out, "manifest.json"), man)
    print(f"[{src.name}] train {man['train']} valid {vst} drops {stats['drops']} rc {stats.get('rc')}", flush=True)
    return man


def rsync_and_verify(local_dir: str, remote: str, rel: str) -> dict:
    host, rroot = remote.split(":", 1)
    dst = f"{rroot.rstrip('/')}/{rel}"
    subprocess.run(["ssh", host, f"mkdir -p {os.path.dirname(dst)}"], check=True)
    subprocess.run(["rsync", "-a", "--delete", local_dir.rstrip("/") + "/", f"{host}:{dst}/"], check=True)
    local = {os.path.relpath(os.path.join(r, f), local_dir): os.path.getsize(os.path.join(r, f))
             for r, _, fs in os.walk(local_dir) for f in fs}
    out = subprocess.run(["ssh", host, f"cd {dst} && find . -type f -printf '%P %s\\n'"], capture_output=True,
                         text=True, check=True).stdout
    remote_sizes = {ln.split()[0]: int(ln.split()[1]) for ln in out.splitlines() if ln.strip()}
    bad = {k: (v, remote_sizes.get(k)) for k, v in local.items() if remote_sizes.get(k) != v}
    if bad:
        raise SystemExit(f"rsync verify failed for {dst}: {bad}")
    return {"remote": f"{host}:{dst}", "files": len(local), "bytes": sum(local.values())}


def main(argv=None) -> list[dict]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--only", default="", help="comma list of source names (builds them even if build: false)")
    ap.add_argument("--include-unbuilt", action="store_true", help="also the build: false sources")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/anneal_collect_hf"))
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    ap.add_argument("--workers", type=int, default=max(1, min(16, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--shard-tokens", type=int, default=1 << 30)
    ap.add_argument("--limit", type=int, default=0, help="max items per source (tests)")
    ap.add_argument("--no-decon", action="store_true")
    ap.add_argument("--valid-only", action="store_true",
                    help="write only the held-out split (P0.5 sets from sources not cleared for training)")
    ap.add_argument("--rsync-to", default="", help="host:/data/root -> <root>/<group_dir>/<name>, size-verified")
    ap.add_argument("--delete-cache", action="store_true", help="remove the HF cache after the run (disk)")
    a = ap.parse_args(argv)
    spec = load_spec(a.spec)
    only = {s for s in a.only.split(",") if s}
    if only:
        srcs = [s for s in spec.sources if s.name in only]
    else:
        srcs = [s for s in spec.sources if s.build or a.include_unbuilt]
    if not srcs:
        raise SystemExit(f"no sources selected from {[s.name for s in spec.sources]}")
    decon = None
    if spec.decon_refs and not a.no_decon:
        decon = Decon(spec.decon_ngram)
        decon.add_refs(spec.decon_refs, a.cache)
        print(f"[decon] {len(decon.keys)} n-grams + {len(decon.short)} short items from {decon.sources}", flush=True)
    mans = []
    for src in srcs:
        man = build_source(spec, src, a, decon)
        if decon is not None:
            man["decon_refs"] = decon.sources
        if a.rsync_to:
            rel = os.path.join(spec.group_dir, src.name)
            man["transfer"] = rsync_and_verify(os.path.join(a.out_root, rel), a.rsync_to, rel)
            print(f"[{src.name}] -> {man['transfer']}", flush=True)
        write_json(os.path.join(a.out_root, spec.group_dir, src.name, "manifest.json"), man)
        if a.rsync_to:              # the manifest with the transfer record
            rsync_and_verify(os.path.join(a.out_root, spec.group_dir, src.name), a.rsync_to,
                             os.path.join(spec.group_dir, src.name))
        mans.append(man)
    if a.delete_cache and os.path.isdir(a.cache):
        shutil.rmtree(a.cache)
    return mans


if __name__ == "__main__":
    main()
