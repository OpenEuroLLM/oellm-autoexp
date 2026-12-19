"""Export-time near-duplicate removal of generated prompts (cool2t_items.md §2 / §7.6).

Teacher-written prompts (``SpecGenerator``) exist only after generation, so the item-pool MinHash pass
(``scripts/posttrain/traces/cool2t_items.py`` stage ``neardup``) cannot see them. This module runs the SAME
signatures (``itempool.minhash32``: char 5-grams, 128 uint32 permutations; LSH 16 bands x 8, verified at
``threshold`` agreement, union-find) over the kept records of several tasks (each task's file = its merged shards,
so the pass spans shards) plus reference signatures that are never output:

* ``.sig.npy`` files of the pool builder (``_work/<ref_pool>/c*.sig.npy``: the chat_sft_v1 prompts), loaded as is;
* jsonl(.gz) files with ``prompt`` / ``messages`` / ``turns`` (a local sample of a pool).

Survivor per component, by priority: references > tasks in the given order > hash rank of the record id (so the
result does not depend on the shard merge order). Records are streamed (byte ranges, a process pool for the
signatures); only (task, byte offset, id) and the signatures stay in memory: 512 B per record.
"""

from __future__ import annotations

import glob
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .itempool import NUM_PERM, band_keys, minhash32, neardup_labels


def record_prompt(d: dict) -> str | None:
    """The first user message of a record's first row (the written prompt), else ``meta.written_prompt``. A typo-noised
    first turn (``meta.user_noise.clean``, usernoise.py) is compared in its clean form."""
    for row in d.get("rows") or []:
        clean = (((row.get("meta") or {}).get("user_noise") or {}).get("clean") or {}).get("0")
        if clean:
            return clean
        for m in row.get("messages") or []:
            if m.get("role") == "user":
                return m.get("content") or None
        break
    return (d.get("meta") or {}).get("written_prompt")


def _ranges(path: Path, parts: int) -> list[tuple[int, int]]:
    size = path.stat().st_size
    if size == 0:
        return []
    step = max(1, -(-size // max(1, parts)))
    return [(s, min(size, s + step)) for s in range(0, size, step)]


def _sig_range(args) -> tuple[list[int], list[str], np.ndarray]:
    """Lines STARTING in [start, end): offsets, record ids and signatures of the kept records with a prompt."""
    path, start, end, kept_only = args
    offs, ids, sigs = [], [], []
    with open(path, "rb") as fh:
        if start:
            fh.seek(start - 1)
            if fh.read(1) != b"\n":
                fh.readline()                     # finish the line that started before this range
        while True:
            off = fh.tell()
            if off >= end:
                break
            line = fh.readline()
            if not line:
                break
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if kept_only and not d.get("keep"):
                continue
            text = record_prompt(d)
            if not text:
                continue
            offs.append(off)
            ids.append(str(d.get("item_id") or d.get("id")))
            sigs.append(minhash32(text))
    arr = np.stack(sigs).astype(np.uint32) if sigs else np.empty((0, NUM_PERM), np.uint32)
    return offs, ids, arr


def file_signatures(path: str | Path, workers: int = 1, kept_only: bool = True
                    ) -> tuple[np.ndarray, list[str], np.ndarray]:
    """(byte offsets, record ids, signatures) of a record file, computed over ``workers`` byte ranges."""
    path = Path(path)
    jobs = [(str(path), s, e, kept_only) for s, e in _ranges(path, max(1, workers) * 4)]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(workers) as ex:
            parts = list(ex.map(_sig_range, jobs))
    else:
        parts = [_sig_range(j) for j in jobs]
    offs = np.array([o for p in parts for o in p[0]], np.int64)
    ids = [i for p in parts for i in p[1]]
    sigs = np.concatenate([p[2] for p in parts]) if parts else np.empty((0, NUM_PERM), np.uint32)
    return offs, ids, sigs


def _texts_of_ref(path: str) -> Iterable[str]:
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = r.get("prompt") or (r.get("turns") or [None])[0] or record_prompt(r) or next(
                (m.get("content") for m in r.get("messages") or [] if m.get("role") == "user"), None)
            if t:
                yield str(t)


def ref_signatures(patterns: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    """Reference signatures (never output) from ``.sig.npy`` files and jsonl(.gz) prompt files (glob patterns)."""
    sigs, names = [], []
    for pat in patterns:
        files = sorted(glob.glob(os.path.expanduser(pat)))
        if not files:
            raise FileNotFoundError(f"near-dup reference pattern matches nothing: {pat}")
        for f in files:
            if f.endswith(".npy"):
                s = np.load(f).astype(np.uint32)
            else:
                rows = [minhash32(t) for t in _texts_of_ref(f)]
                s = np.stack(rows) if rows else np.empty((0, NUM_PERM), np.uint32)
            sigs.append(s.reshape(-1, NUM_PERM))
            names += [f] * len(s)
    return (np.concatenate(sigs) if sigs else np.empty((0, NUM_PERM), np.uint32)), names


def _rank(ids: list[str]) -> np.ndarray:
    from oellm_autoexp.traces.schema import stable_hash

    return np.array([stable_hash("neardup", i) for i in ids], np.uint64)


def neardup_plan(files: dict[str, str | Path], refs: Sequence[str] = (), threshold: float = 0.8, workers: int = 1
                 ) -> tuple[dict[str, dict[int, dict]], dict]:
    """Which records to drop: {task: {byte offset: {"of": survivor, "via": task | "ref"}}} and a summary.
    ``files``: task -> record file, in priority order."""
    ref_sigs, ref_names = ref_signatures(refs) if refs else (np.empty((0, NUM_PERM), np.uint32), [])
    blocks, meta = [ref_sigs], [("ref", i) for i in range(len(ref_sigs))]
    per_task = {}
    for task, path in files.items():
        offs, ids, sigs = file_signatures(path, workers)
        order = np.argsort(_rank(ids), kind="stable")
        offs, sigs = offs[order], sigs[order]
        ids = [ids[i] for i in order]
        per_task[task] = (offs, ids)
        blocks.append(sigs)
        meta += [(task, i) for i in range(len(ids))]
    sigs = np.concatenate(blocks) if blocks else np.empty((0, NUM_PERM), np.uint32)
    summary = {"references": int(len(ref_sigs)), "records": {t: len(v[1]) for t, v in per_task.items()},
               "threshold": threshold}
    drops: dict[str, dict[int, dict]] = {t: {} for t in files}
    if len(sigs) < 2:
        summary.update(dropped={t: 0 for t in files}, candidate_pairs=0, edges=0)
        return drops, summary
    labels, st = neardup_labels(band_keys(sigs), sigs, threshold)
    summary.update(st)
    for j in np.flatnonzero(labels != np.arange(len(labels))):
        task, i = meta[j]
        if task == "ref":
            continue
        st_task, si = meta[int(labels[j])]
        of = ref_names[si] if st_task == "ref" else per_task[st_task][1][si]
        drops[task][int(per_task[task][0][i])] = {"of": of, "via": "ref" if st_task == "ref" else st_task}
    summary["dropped"] = {t: len(d) for t, d in drops.items()}
    summary["dropped_vs_ref"] = {t: sum(v["via"] == "ref" for v in d.values()) for t, d in drops.items()}
    return drops, summary


def rewrite(src: str | Path, dst: str | Path, drops: dict[int, dict]) -> int:
    """Copy ``src`` to ``dst`` (atomic), marking the records at the given byte offsets as dropped (``near_dup``)."""
    dst = Path(dst)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    n = 0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            off = fi.tell()
            line = fi.readline()
            if not line:
                break
            info = drops.get(off)
            if info is not None:
                d = json.loads(line)
                d["keep"] = False
                d["drop"] = sorted(set(d.get("drop") or []) | {"near_dup"})
                d.setdefault("meta", {})["near_dup"] = info
                line = (json.dumps(d, ensure_ascii=False) + "\n").encode()
                n += 1
            fo.write(line)
    os.replace(tmp, dst)
    return n


__all__ = ["record_prompt", "file_signatures", "ref_signatures", "neardup_plan", "rewrite"]
