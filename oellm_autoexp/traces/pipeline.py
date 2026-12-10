"""Stage functions behind scripts/posttrain/traces/traces.py (one per subcommand). Each reads
and writes files, so stages run where their resources are (CPU login / GPU node / workstation)
and can be re-run; stats go to ``<out>.stats.json``.
"""

from __future__ import annotations

import asyncio
import glob
import json
import logging
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import cluster as cluster_mod
from . import convert as convert_mod
from . import dedup as dedup_mod
from . import difficulty as difficulty_mod
from .decontam import NgramIndex, apply_scan_drops, decontaminate, export_for_scan
from .generate import Generator, SamplingPolicy, TeacherConfig, collect_records, shard_pool
from .schema import load_pool, read_jsonl, write_jsonl, write_pool
from .select import select as select_traces
from .workqueue import ShardQueue

logger = logging.getLogger(__name__)


def load_yaml(path: str | os.PathLike) -> Any:
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


def write_stats(out: str | os.PathLike, stats: Mapping) -> None:
    p = Path(str(out) + ".stats.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(stats, indent=1, ensure_ascii=False, default=str))


# ---------------------------------------------------------------- pool side


def stage_pool(config: str, out: str, seed: int = 0, only: Sequence[str] | None = None) -> dict:
    from .sources import build_pool

    cfg = load_yaml(config)
    sources = cfg["sources"] if isinstance(cfg, dict) else cfg
    if only:
        sources = [s for s in sources if s["name"] in only]
    pool, stats = build_pool(sources, seed=seed)
    n = write_pool(out, pool)
    stats = {"items": n, "sources": stats, "domains": dict(Counter(it.domain for it in pool))}
    write_stats(out, stats)
    return stats


def stage_decon(pool: str, out: str, refs: Sequence[str], n: int = 13, min_run: int = 25,
                min_fraction: float = 0.5, include: Sequence[str] | None = None, dropped_out: str | None = None) -> dict:
    items = load_pool(pool)
    index = NgramIndex.from_refs(refs, n=n, include=include)
    kept, dropped, stats = decontaminate(items, index, min_run, min_fraction)
    write_pool(out, kept)
    if dropped_out:
        write_pool(dropped_out, dropped)
    write_stats(out, stats)
    return stats


def stage_decon_export(pool: str, export_dir: str, tokenizer: str) -> dict:
    st = export_for_scan(load_pool(pool), export_dir, tokenizer)
    write_stats(Path(export_dir) / "export", st)
    return st


def stage_decon_apply(pool: str, export_dir: str, decon_out: str, out: str) -> dict:
    kept, dropped = apply_scan_drops(load_pool(pool), export_dir, decon_out)
    write_pool(out, kept)
    stats = {"items": len(kept) + len(dropped), "dropped": len(dropped)}
    write_stats(out, stats)
    return stats


def stage_dedup(pool: str, out: str, threshold: float = 0.8, workers: int = 1,
                source_priority: Mapping[str, float] | None = None) -> dict:
    items = load_pool(pool)
    prio = dict(source_priority or {})
    kept, stats = dedup_mod.dedup(items, threshold=threshold, workers=workers,
                                  priority=lambda it: prio.get(it.source, 0.0) + (0.5 if it.verifier else 0.0))
    write_pool(out, kept)
    write_stats(out, stats)
    return stats


def stage_embed(pool: str, out: str, backend: str = "hash", model: str | None = None, batch_size: int = 64,
                max_len: int = 512, device: str = "cuda", url: str | None = None, dim: int = 1024) -> dict:
    import numpy as np

    from . import embed as embed_mod

    items = load_pool(pool)
    texts = [it.user_text() for it in items]
    if backend == "hash":
        x = embed_mod.hash_embed(texts, dim=dim)
    elif backend == "hf":
        x = embed_mod.hf_embed(texts, model, batch_size=batch_size, max_len=max_len, device=device)
    elif backend == "http":
        from .client import OpenAIClient

        x = asyncio.run(embed_mod.http_embed(texts, OpenAIClient(url, model or "embed")))
    else:
        raise ValueError(f"unknown embedding backend {backend}")
    np.save(out, x.astype(np.float16))
    Path(str(out) + ".ids").write_text("\n".join(it.id for it in items) + "\n")
    stats = {"items": len(items), "dim": int(x.shape[1]), "backend": backend, "model": model}
    write_stats(out, stats)
    return stats


def stage_cluster(pool: str, emb: str, out: str, cap: int, k: int | None = None, items_per_cluster: int = 200,
                  shares: Mapping[str, float] | None = None, total: int | None = None, seed: int = 0) -> dict:
    import numpy as np

    items = load_pool(pool)
    ids = Path(str(emb) + ".ids").read_text().split()
    if ids != [it.id for it in items]:
        raise SystemExit("embedding ids do not match the pool (re-embed)")
    x = np.load(emb).astype(np.float32)
    cluster_mod.assign_clusters(items, x, k or 0, seed=seed, items_per_cluster=items_per_cluster)
    kept, st = cluster_mod.cap_clusters(items, cap, seed=seed)
    stats = {"cap": st}
    if shares and total:
        kept, sb = cluster_mod.balance(kept, shares, total, seed=seed)
        stats["balance"] = sb
    write_pool(out, kept)
    stats["kept"] = len(kept)
    stats["domains"] = dict(Counter(it.domain for it in kept))
    write_stats(out, stats)
    return stats


# ---------------------------------------------------------------- generation side


def stage_shard(pool: str, work: str, n_shards: int, queue: str | None = None) -> dict:
    names = shard_pool(load_pool(pool), work, n_shards)
    st = {"shards": len(names)}
    if queue:
        st["queued"] = ShardQueue(Path(work) / f"queue_{queue}").init(names)
    return st


def load_teachers(path: str, urls: Mapping[str, str] | None = None, only: Sequence[str] | None = None) -> list[TeacherConfig]:
    cfg = load_yaml(path)
    teachers = cfg["teachers"] if isinstance(cfg, dict) and "teachers" in cfg else cfg
    out = []
    for t in teachers:
        if only and t["name"] not in only:
            continue
        t = dict(t)
        t.pop("serve", None)  # engine launch settings (teacher_job_mn5.sh), not generator fields
        if urls and t["name"] in urls:
            t["base_urls"] = urls[t["name"]]
        t["base_urls"] = [os.path.expandvars(u) for u in (t.get("base_urls") or [])] \
            if not isinstance(t.get("base_urls"), str) else os.path.expandvars(t["base_urls"])
        out.append(TeacherConfig.from_dict(t))
    return out


def stage_generate(work: str, teachers: Sequence[TeacherConfig], policy: SamplingPolicy, queue: str,
                   records_subdir: str = "records", max_shards: int | None = None, sandbox: Mapping | None = None,
                   episode: Mapping | None = None, max_items_inflight: int = 512, clients=None, web=None,
                   init_queue: bool = True) -> dict:
    q = ShardQueue(Path(work) / f"queue_{queue}")
    if init_queue:
        names = sorted(Path(p).stem for p in glob.glob(str(Path(work) / "shards" / "*.jsonl")))
        q.init(names)
    gen = Generator(work, teachers, policy, clients=clients, sandbox_config=sandbox, episode=episode, web=web,
                    max_items_inflight=max_items_inflight, records_subdir=records_subdir)
    done = asyncio.run(gen.run_queue(q, max_shards))
    return {"shards": done, "counters": dict(gen.counters), "queue": q.status()}


def stage_difficulty(pool: str, work: str, out: str, records_subdir: str = "student_records",
                     hard_max: float = 0.3, keep_below: float = 0.7, drop_easy: bool = True,
                     model: str | None = None) -> dict:
    items = load_pool(pool)
    agg = difficulty_mod.aggregate(collect_records(work, records_subdir=records_subdir))
    kept, stats = difficulty_mod.apply(items, agg, hard_max, keep_below, drop_easy, model=model)
    write_pool(out, kept)
    write_stats(out, stats)
    return stats


def stage_score(work: str, tokenizer: str | None, student_url: str | None = None, student_model: str = "student",
                hf_model: str | None = None, device: str = "cuda", mode: str = "think", identity: str = "drop",
                concurrency: int = 64, only_good: bool = True) -> dict:
    """Convert-check every record and attach the student NLL; writes <work>/scored/<teacher>/<shard>.jsonl."""
    from . import nll as nll_mod
    from .client import OpenAIClient

    tok = None
    if tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(tokenizer)
    hf = nll_mod.HFScorer(hf_model, device=device) if hf_model else None
    client = OpenAIClient(student_url, student_model) if student_url else None
    stats: Counter = Counter()
    for f in sorted(glob.glob(str(Path(work) / "records" / "*" / "*.jsonl"))):
        dst = Path(work) / "scored" / Path(f).parent.name / Path(f).name
        if dst.exists() and dst.stat().st_mtime >= Path(f).stat().st_mtime:
            stats["files_skipped_uptodate"] += 1
            continue
        recs = list(read_jsonl(f))
        convs, idx = [], []
        for i, r in enumerate(recs):
            v = r.get("verify") or {}
            good = v.get("correct") if v.get("correct") is not None else v.get("acceptable")
            try:
                msgs = convert_mod.record_to_conversation(r, mode, identity)
                r["convert_ok"] = True
            except ValueError as e:
                r["convert_ok"] = False
                r["convert_reason"] = str(e)[:120]
                stats["convert_rejected"] += 1
                continue
            if only_good and not good:
                continue
            convs.append(msgs)
            idx.append(i)
        if (client is not None or hf is not None) and tok is not None and convs:
            res = asyncio.run(nll_mod.score_conversations(convs, tok, client=client, hf=hf, concurrency=concurrency))
            for i, s in zip(idx, res):
                recs[i]["student_nll"] = s
                stats["scored"] += 1
        elif tok is not None:
            for i, msgs in zip(idx, convs):
                ids, mask = nll_mod.tokenize_with_mask(tok, msgs)
                recs[i]["student_nll"] = {"mean": None, "tokens": sum(mask), "total_tokens": len(ids)}
                stats["length_only"] += 1
        write_jsonl(dst, recs)
        stats["files"] += 1
    if client is not None:
        asyncio.run(client.aclose())
    return dict(stats)


def stage_select(work: str, out: str, hard_keep: int = 2, max_tokens: int = 32768, nll_tie: float = 0.01) -> dict:
    files = sorted(glob.glob(str(Path(work) / "scored" / "*" / "*.jsonl")))
    if not files:
        raise SystemExit("no scored records: run `score` first")
    recs = [r for f in files for r in read_jsonl(f)]
    sel, stats = select_traces(recs, hard_keep=hard_keep, max_tokens=max_tokens, nll_tie=nll_tie)
    write_jsonl(out, sel)
    write_stats(out, stats)
    return stats


def stage_convert(selected: str, out: str, modes: Sequence[str] = ("think",), identity: str = "drop",
                  pool: str | None = None, exclude_teachers: Sequence[str] = (), split_by_teacher: bool = False) -> dict:
    """Selected traces -> SFT rows. ``exclude_teachers`` drops a teacher's traces (licence decisions);
    ``split_by_teacher`` also writes <out stem>.<teacher>.jsonl, one SFT source per teacher, so the SFT mix
    can include / exclude / weight teachers without re-converting."""
    meta_by_id = {}
    if pool:
        for it in load_pool(pool):
            meta_by_id[it.id] = it.meta
    rows, stats = [], Counter()
    norm_stats: dict = {}
    for tr in read_jsonl(selected):
        if tr.get("teacher") in exclude_teachers:
            stats[f"excluded_teacher_{tr['teacher']}"] += 1
            continue
        if tr["item_id"] in meta_by_id:
            tr["pool_meta"] = {k: v for k, v in meta_by_id[tr["item_id"]].items() if k != "decontam"}
        for mode in modes:
            try:
                rows.append(convert_mod.to_sft_row(tr, mode=mode, identity=identity, stats=norm_stats))
                stats[f"ok_{mode}"] += 1
            except ValueError as e:
                stats[f"rejected: {str(e)[:50]}"] += 1
    write_jsonl(out, rows)
    if split_by_teacher:
        by_t: dict[str, list] = defaultdict(list)
        for r in rows:
            by_t[r["meta"].get("teacher", "unknown")].append(r)
        stem = str(out)[:-6] if str(out).endswith(".jsonl") else str(out)
        for t, rs in by_t.items():
            write_jsonl(f"{stem}.{t}.jsonl", rs)
    st = {**dict(stats), **norm_stats, "rows": len(rows)}
    write_stats(out, st)
    return st


def stage_translate(rows_path: str, out: str, url: str, model: str, cfg: Mapping | None = None,
                    pool: str | None = None, concurrency: int = 64) -> dict:
    from .client import OpenAIClient
    from .translate import TranslateConfig, translate_rows

    tcfg = TranslateConfig.from_dict(cfg)
    rows = list(read_jsonl(rows_path))
    verifiers = {}
    if pool:
        verifiers = {it.id: it.verifier for it in load_pool(pool) if it.verifier}
    client = OpenAIClient(url, model)

    async def run():
        try:
            return await translate_rows(rows, client, tcfg, verifiers, concurrency)
        finally:
            await client.aclose()
    out_rows, stats = asyncio.run(run())
    write_jsonl(out, out_rows)
    write_stats(out, stats)
    return stats


def stage_stats(work: str) -> dict:
    recs = collect_records(work)
    st: dict = defaultdict(lambda: defaultdict(float))
    for r in recs:
        t = st[r["teacher"]]
        v = r.get("verify") or {}
        t["samples"] += 1
        t["correct"] += int(bool(v.get("correct")))
        t["length_cut"] += int(r.get("finish_reason") == "length")
        t["latency_s"] += float((r.get("timing") or {}).get("latency_s") or 0)
    return {k: dict(v) for k, v in st.items()}
