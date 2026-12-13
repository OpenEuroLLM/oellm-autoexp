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


def _items(paths, n=None, seed=0, shuffle=False):
    rows = [r for p in paths for r in read_jsonl(p)]
    if shuffle:
        random.Random(seed).shuffle(rows)
    return rows[:n] if n else rows


def _done_ids(path):
    return {r["id"] for r in read_jsonl(path)} if os.path.exists(path) else set()


# ------------------------------------------------------------------------------------------------ commands

def cmd_probe_levels(a):
    from oellm_autoexp.traces.synth import levels

    cfg = _cfg(a.config)
    t = _teacher(cfg, a.teacher, a.url)
    items = _items(a.items, a.n, a.seed, shuffle=True)
    efforts = [None if e == "default" else e for e in a.efforts]
    t0 = time.time()
    rows = asyncio.run(levels.probe(t, items, efforts, a.samples, steer=a.steer, concurrency=a.concurrency))
    write_jsonl(a.out, rows)
    summ = levels.summarize_probe(rows)
    summ["_wall_s"] = round(time.time() - t0)
    Path(a.out).with_suffix(".summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def _gen_kwargs(cfg, gen):
    return dict((cfg.get("generators") or {}).get(gen) or {})


def cmd_run(a):
    from oellm_autoexp.traces.synth import GENERATORS

    cfg = _cfg(a.config)
    t = _teacher(cfg, a.teacher, a.url)
    aux = _teacher(cfg, a.aux_teacher, a.url) if a.aux_teacher else t
    kw = _gen_kwargs(cfg, a.gen)
    kw.update(json.loads(a.kwargs) if a.kwargs else {})
    items = _items(a.items, None, a.seed, shuffle=a.shuffle) if a.items else []
    fn = GENERATORS[a.gen]
    done = _done_ids(a.out)
    t0 = time.time()

    async def main():
        recs = await fn(t, aux, items, n=a.n, seed=a.seed, skip=done, concurrency=a.concurrency,
                        on_record=lambda r: append_jsonl(a.out, r), **kw)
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


def cmd_lc_docs(a):
    from oellm_autoexp.traces.synth.longctx import fetch_finepdfs_docs

    n = 0
    for lang in a.langs:
        for d in fetch_finepdfs_docs(lang, a.per_lang, a.min_tokens, a.max_tokens, a.min_edu, a.files,
                                     a.seed):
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

    p = sub.add_parser("lc-docs")
    p.add_argument("--langs", nargs="+", default=["eng_Latn"])
    p.add_argument("--per-lang", type=int, default=30)
    p.add_argument("--min-tokens", type=int, default=8000)
    p.add_argument("--max-tokens", type=int, default=56000)
    p.add_argument("--min-edu", type=float, default=2.0)
    p.add_argument("--files", type=int, default=2, help="parquet files per language (one row group each)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_lc_docs)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
