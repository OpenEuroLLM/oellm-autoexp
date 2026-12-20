#!/usr/bin/env python3
"""Synthetic chat data that compensates the deficiencies of the chat pool
(docs/nucleus_hybrid_posttraining/synthetic_data.md; generators in oellm_autoexp/traces/synth/).

    S="python scripts/posttrain/traces/synth_data.py"; C=config/posttrain/traces/synth_v0.yaml
    # effort / steering probe for thinking levels (math items with a reference answer)
    $S probe-levels --config $C --items math.jsonl --n 30 --samples 2 --out probe.jsonl
    # generation (one record per attempted item, kept or not; resumable: ids already in --out are skipped)
    $S run --config $C --gen levels   --items math.jsonl        --n 100 --out levels.jsonl
    $S run --config $C --gen nothink  --items prompts.jsonl     --n 200 --out nothink.jsonl
    $S run --config $C --gen bridge   --items prompts.jsonl     --n 200 --out bridge.jsonl  # or --write-prompts
    $S run --config $C --gen mtif     --items prompts.jsonl     --n 150 --out mtif.jsonl
    $S run --config $C --gen safety   --items aegis2.jsonl.gz   --n 200 --out safety.jsonl
    $S run --config $C --gen identity --items identity_v0.jsonl.gz --n 120 --out identity.jsonl
    $S run --config $C --gen longctx  --items docs.jsonl        --n 40  --out longctx.jsonl
    $S run --config $C --gen chat     --n 150 --out chat.jsonl
    # long documents for longctx (finepdfs train shards, HTTP range reads of one row group per file)
    $S lc-docs --langs eng_Latn deu_Latn --per-lang 30 --out docs.jsonl
    # stats (tokens with the 256k-agent tokenizer, drops, cost) and the conversation rows
    $S stats  --records levels.jsonl nothink.jsonl ... [--tokenizer DIR] [--out stats.json]
    $S export --records levels.jsonl ... --out synth_sft.jsonl   # -> scripts/posttrain/anneal/build_chat_mask_data.py

Items are jsonl(.gz) rows with "id" and "prompt" (or "messages") plus generator-specific fields (math
"verifier", "language", aegis "meta.prompt_label", identity "messages", longctx "text"). The teacher comes from
``teachers:`` in the config (generate.TeacherConfig keys); ``--teacher`` / ``--aux-teacher`` pick entries (the aux
teacher writes prompts / plays the user / judges).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.traces.schema import append_jsonl, read_jsonl, write_jsonl  # noqa: E402

GPUH_PER_1B_GENERATED = 444.0  # DS-V4.1-Flash on MN5 at ~2,500 tok/s per 4-GPU node (tool_traces.md §7, est.)
PREFILL_OVERHEAD = 0.2


def _cfg(path):
    import yaml

    return yaml.safe_load(Path(path).read_text()) if path else {}


def _teacher(cfg, name, url=None):
    from oellm_autoexp.traces.generate import TeacherConfig
    from oellm_autoexp.traces.synth.common import Teacher

    for t in cfg.get("teachers", []):
        if t["name"] == name:
            t = {k: v for k, v in t.items() if k != "serve"}
            if url:
                t["base_urls"] = [u for u in url.split(",") if u]
            g = cfg.get("generation", {})
            kw = {k: g[k] for k in ("think_off", "effort_key") if k in g}
            return Teacher.from_config(TeacherConfig.from_dict(t), **kw)
    raise SystemExit(f"teacher {name} not in config")


def _noise_cfg(cfg) -> dict:
    """The config's noise block, empty when disabled (noise.py: typo robustness on user prompts)."""
    noise = dict(cfg.get("noise") or {})
    if not noise or noise.get("enabled") is False:
        return {}
    noise.pop("enabled", None)
    return noise


def _items(paths, n=None, seed=0, shuffle=False, noise=None):
    rows = [r for p in paths for r in read_jsonl(p)]
    if shuffle:
        random.Random(seed).shuffle(rows)
    if noise:
        from oellm_autoexp.traces.noise import noise_item
        from oellm_autoexp.traces.schema import PoolItem

        noisy = []
        for i, r in enumerate(rows):
            try:
                item, _info = noise_item(PoolItem.from_dict(r), seed=int(noise.get("seed", 0)) + i, **{
                    k: v for k, v in noise.items() if k in ("rate", "share")})
                noisy.append(item.to_dict())
            except Exception:  # noqa: BLE001 - a malformed row keeps its clean form
                noisy.append(r)
        rows = noisy
    return rows[:n] if n else rows


def _done_ids(path):
    return {r["id"] for r in read_jsonl(path)} if os.path.exists(path) else set()


# ------------------------------------------------------------------------------------------------ commands

def cmd_probe_levels(a):
    from oellm_autoexp.traces.synth import levels

    cfg = _cfg(a.config)
    t = _teacher(cfg, a.teacher, a.url)
    items = _items(a.items, a.n, a.seed, shuffle=True, noise=_noise_cfg(cfg))
    efforts = [None if e == "default" else e for e in a.efforts]
    t0 = time.time()
    rows = asyncio.run(levels.probe(t, items, efforts, a.samples, steer=a.steer, concurrency=a.concurrency,
                                    on_row=lambda r: append_jsonl(a.out + ".partial", r)))
    write_jsonl(a.out, rows)
    summ = levels.summarize_probe(rows)
    summ["_wall_s"] = round(time.time() - t0)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def _gen_kwargs(cfg, gen):
    return dict((cfg.get("generators") or {}).get(gen) or {})


def cmd_run(a):
    """Thin wrapper over the typed adapters (oellm_autoexp/synthgen/generators/synth.py): the merged kwargs are
    validated against the generator's typed config (an unknown option or a wrong type fails here instead of being
    swallowed by ``**_``), the noise block goes only to a generator whose run() takes it (chat; levels.run would
    forward it to generate() and crash), and ``--seed`` salts the per-request teacher seeds (before, the seed salt
    was never set and runs with different seeds sent identical requests; seed 0 is unchanged)."""
    from oellm_autoexp.synthgen.generators.synth import adapter_for, validate_kwargs
    from oellm_autoexp.traces.synth import GENERATORS

    cfg = _cfg(a.config)
    t = _teacher(cfg, a.teacher, a.url)
    aux = _teacher(cfg, a.aux_teacher, a.url) if a.aux_teacher else t
    t.seed_salt = aux.seed_salt = int(a.seed)
    kw = _gen_kwargs(cfg, a.gen)
    kw.update(json.loads(a.kwargs) if a.kwargs else {})
    validate_kwargs(a.gen, kw)
    noise = {} if getattr(a, "no_noise", False) else _noise_cfg(cfg)
    items = _items(a.items, None, a.seed, shuffle=a.shuffle, noise=noise) if a.items else []
    if noise and adapter_for(a.gen).accepts_noise:
        kw.setdefault("noise", noise)
    fn = GENERATORS[a.gen]
    done = _done_ids(a.out)
    t0 = time.time()

    async def main():
        from oellm_autoexp.synthgen.teacher import stamp_teacher   # meta.teacher for per-teacher ablations

        from oellm_autoexp.traces.client import TransportGuard   # no record when the server never replied

        recs = await fn(t, aux, items, n=a.n, seed=a.seed, skip=done, concurrency=a.concurrency,
                        on_record=TransportGuard(lambda r: append_jsonl(a.out, stamp_teacher(r, t.name, aux.name))),
                        **kw)
        return recs

    recs = asyncio.run(main())
    kept = sum(r["keep"] for r in recs)
    print(json.dumps({"gen": a.gen, "records": len(recs), "kept": kept, "wall_s": round(time.time() - t0),
                      "out": a.out}))


def _tokenizer(path):
    if not path:
        return None
    try:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(os.path.expanduser(path))
    except Exception as e:  # noqa: BLE001
        print("tokenizer unavailable:", e, file=sys.stderr)
        return None


def _count(tok, text):
    if not text:
        return 0
    return len(tok(text, add_special_tokens=False)["input_ids"]) if tok else max(1, len(text) // 4)


def cmd_stats(a):
    from oellm_autoexp.traces.synth.stats import record_stats

    tok = _tokenizer(a.tokenizer)
    recs = [r for p in a.records for r in read_jsonl(p)]
    out = record_stats(recs, lambda s: _count(tok, s), GPUH_PER_1B_GENERATED, PREFILL_OVERHEAD)
    out["_tokenizer"] = a.tokenizer if tok else "chars/4"
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


def cmd_export(a):
    rows = [row for p in a.records for r in read_jsonl(p) if r.get("keep") for row in r.get("rows", [])]
    print(write_jsonl(a.out, rows), "rows ->", a.out)


def cmd_regen_seeds(a):
    from oellm_autoexp.traces.synth.regen import load_seeds

    n = 0
    for name in a.sources:
        for s in load_seeds(name, a.n, a.seed):
            append_jsonl(a.out, s)
            n += 1
    print(n, "seeds ->", a.out)


def cmd_tasks(a):
    """RL task rows (rl/tasks.py format) of the kept problem-synthesis records."""
    rows = [r["meta"]["task"] for p in a.records for r in read_jsonl(p) if r.get("keep") and r["meta"].get("task")]
    print(write_jsonl(a.out, rows), "tasks ->", a.out)


def _text_of(rec):
    t = rec["meta"].get("task")
    if t:
        return t["prompt"]
    return "\n".join(m.get("content") or "" for row in rec.get("rows", []) for m in row["messages"]
                     if m["role"] == "user")


def cmd_decon(a):
    """Decontamination of the kept records against the eval references, streamed: the index is built from the
    (few) generated texts and every reference row is matched against it (a hit = a reference that shares a
    >= --min-run word run, or >= --min-fraction of its n-grams, with a generated text). --refs-cmd streams the
    refs from MN5 without storing them (the workstation disk is tight)."""
    import subprocess

    from oellm_autoexp.traces.decontam import NgramIndex

    recs = [r for p in a.records for r in read_jsonl(p)]
    texts = [(r["id"], _text_of(r)) for r in recs if r.get("keep")]
    idx = NgramIndex.from_texts(texts, n=a.n, min_words=a.n)
    proc = subprocess.Popen(a.refs_cmd, shell=True, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    hits, n_refs, t0 = {}, 0, time.time()
    for line in proc.stdout:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = row.get("text") or row.get("prompt") or row.get("question") or row.get("problem")
        if not text:
            continue
        n_refs += 1
        m = idx.match(str(text))
        if m["ref"] is not None and (m["run"] >= a.min_run or (m["frac"] >= a.min_fraction and
                                                               len(str(text).split()) >= 2 * a.n)):
            hits.setdefault(m["ref"], {"ref_src": row.get("src"), "run": m["run"], "frac": round(m["frac"], 3)})
    proc.wait()
    for r in recs:
        if r["id"] in hits:
            r["keep"] = False
            r["drop"] = sorted(set(r["drop"]) | {"decontam"})
            r["meta"]["decontam"] = hits[r["id"]]
    out = a.out or a.records[0]
    write_jsonl(out, recs)
    print(json.dumps({"checked": len(texts), "refs": n_refs, "hits": len(hits), "by_id": hits,
                      "wall_s": round(time.time() - t0)}, indent=1))


def cmd_dedup(a):
    """Near-dup (MinHash, dedup.py) of the kept records against each other and against existing pools."""
    from oellm_autoexp.traces import dedup as dd
    from oellm_autoexp.traces.schema import PoolItem

    recs = [r for p in a.records for r in read_jsonl(p)]
    items = [PoolItem(id=r["id"], source="synth", domain="x", prompt=_text_of(r)) for r in recs if r.get("keep")]
    pool = []
    for p in a.pool or []:
        for k, row in enumerate(read_jsonl(p)):
            text = row.get("prompt") or next((m.get("content") for m in row.get("messages") or []
                                              if m.get("role") == "user"), None)
            if text:
                pool.append(PoolItem(id=f"pool{k}:{row.get('id')}", source="pool", domain="x", prompt=str(text)))
    kept, st = dd.dedup(items + pool, threshold=a.threshold,
                        priority=lambda it: 1.0 if it.source == "pool" else 0.0)
    keep_ids = {it.id for it in kept}
    dropped = [it.id for it in items if it.id not in keep_ids]
    for r in recs:
        if r["id"] in dropped:
            r["keep"] = False
            r["drop"] = sorted(set(r["drop"]) | {"near_dup"})
    write_jsonl(a.out or a.records[0], recs)
    print(json.dumps({"checked": len(items), "pool": len(pool), "near_dups": len(dropped), "ids": dropped[:20]}))


def cmd_lc_docs(a):
    from oellm_autoexp.traces.synth.longctx import fetch_finepdfs_docs

    n = 0
    for lang in a.langs:
        for d in fetch_finepdfs_docs(lang, a.per_lang, a.min_tokens, a.max_tokens, a.min_edu, a.files,
                                     a.seed, repo=a.repo, revision=a.revision, rounds=a.rounds):
            append_jsonl(a.out, d)
            n += 1
    print(n, "docs ->", a.out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--config", default=str(ROOT / "config/posttrain/traces/synth_v0.yaml"))
        p.add_argument("--teacher", default="ds41flash_api")
        p.add_argument("--url", default=None, help="override the teacher's base_urls (comma-separated)")
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--concurrency", type=int, default=8)

    p = sub.add_parser("probe-levels")
    common(p)
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--efforts", nargs="+", default=["default", "low", "medium", "high", "max"])
    p.add_argument("--steer", action="store_true", help="also low / high with the steering note")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_probe_levels)

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--gen", required=True)
    p.add_argument("--aux-teacher", default="ds41flash_api_nothink")
    p.add_argument("--items", nargs="*", default=[])
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--kwargs", default=None, help="JSON overrides of the generator's config block")
    p.add_argument("--no-noise", action="store_true", help="ignore the config's legacy noise block (typed plans own noise)")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("stats")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--tokenizer", default="~/.cache/oellm/tokenizers/tokenizer-256k-agent")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_stats)

    p = sub.add_parser("export")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("regen-seeds")
    p.add_argument("--sources", nargs="+", default=["dolci_instruct", "dolci_think_safety", "silo_en",
                                                    "silo_bridge", "euromultisynth", "smoltalk2_mtif"])
    p.add_argument("--n", type=int, default=12, help="seeds per source")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_regen_seeds)

    p = sub.add_parser("tasks")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_tasks)

    p = sub.add_parser("decon")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--refs-cmd", default="ssh marenostrum_new zcat /gpfs/projects/ehpc533/users/korbip/data/"
                                         "posttrain/decon_refs/posttrain_refs_v6sub.jsonl.gz")
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--min-run", type=int, default=25)
    p.add_argument("--min-fraction", type=float, default=0.5)
    p.add_argument("--out", default=None, help="default: rewrite the (first) records file")
    p.set_defaults(fn=cmd_decon)

    p = sub.add_parser("dedup")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--pool", nargs="*", default=[], help="existing pools (jsonl with prompt / messages)")
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_dedup)

    p = sub.add_parser("lc-docs")
    p.add_argument("--langs", nargs="+", default=["eng_Latn"])
    p.add_argument("--per-lang", type=int, default=30)
    p.add_argument("--min-tokens", type=int, default=8000)
    p.add_argument("--max-tokens", type=int, default=56000)
    p.add_argument("--min-edu", type=float, default=2.0)
    p.add_argument("--files", type=int, default=2, help="parquet files per language (one row group each per round)")
    p.add_argument("--rounds", type=int, default=1, help="row groups per file")
    p.add_argument("--repo", default="HuggingFaceFW/finepdfs", help="or HuggingFaceFW/finepdfs-edu")
    p.add_argument("--revision", default=None, help="pin the dataset revision (commit sha)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_lc_docs)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
