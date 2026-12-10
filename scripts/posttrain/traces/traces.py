#!/usr/bin/env python3
"""Distillation-trace pipeline (docs/nucleus_hybrid_posttraining/teacher_traces.md).

    T="python scripts/posttrain/traces/traces.py"
    $T pool      --config config/posttrain/traces/pool_v0.yaml --out $W/pool.jsonl
    $T if-augment --pool $W/pool_chat.jsonl --out $W/pool_ifaug.jsonl
    $T decon     --pool $W/pool.jsonl --refs $REFS/posttrain_evals.jsonl --out $W/pool.decon.jsonl
    $T decon-export --pool ... --export-dir $X --tokenizer $TOK      # then scripts/flag_decontam scan/finalize
    $T decon-apply  --pool ... --export-dir $X --decon-out $O --out ...
    $T dedup     --pool $W/pool.decon.jsonl --out $W/pool.dedup.jsonl --workers 32
    $T embed     --pool $W/pool.dedup.jsonl --out $W/emb.npy --backend hf --model $M/Qwen3-Embedding-0.6B
    $T cluster   --pool $W/pool.dedup.jsonl --emb $W/emb.npy --cap 50 --out $W/pool.div.jsonl
    $T shard     --pool $W/pool.div.jsonl --work $W/student --n-shards 256
    $T generate  --work $W/student --teachers config/posttrain/traces/student.yaml --fixed-k 8 \
                 --records-subdir student_records --queue student        # pass@k of our model
    $T difficulty --pool $W/pool.div.jsonl --work $W/student --out $W/pool.diff.jsonl
    $T shard     --pool $W/pool.diff.jsonl --work $W/gen --n-shards 1024
    $T generate  --work $W/gen --teachers config/posttrain/traces/teachers.yaml --only ds41flash \
                 --policy config/posttrain/traces/policy_v0.yaml --queue ds41flash --url ds41flash=http://...
    $T score     --work $W/gen --tokenizer $TOK --student-url http://... (or --hf-model)
    $T select    --work $W/gen --out $W/selected.jsonl
    $T convert   --selected $W/selected.jsonl --out $W/sft_en.jsonl --modes think
    $T translate --rows $W/sft_en.jsonl --out $W/sft_xx.jsonl --url http://... --model translator \
                 --config config/posttrain/traces/translate_v0.yaml --pool $W/pool.diff.jsonl
    $T stats     --work $W/gen
The SFT builder takes sft_*.jsonl as sources (format messages):
    python scripts/posttrain/sft/build_sft_jsonl.py --source traces_en=$W/sft_en.jsonl:messages@1.0 ...
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from oellm_autoexp.traces import pipeline as P  # noqa: E402


def _kv(items):
    out = {}
    for s in items or []:
        k, v = s.split("=", 1)
        out.setdefault(k, []).extend(v.split(","))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pool")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*")
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("if-augment")
    p.add_argument("--pool", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--min", type=int, default=1)
    p.add_argument("--max", type=int, default=3)

    p = sub.add_parser("decon")
    p.add_argument("--pool", required=True)
    p.add_argument("--refs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dropped-out")
    p.add_argument("--n", type=int, default=13)
    p.add_argument("--min-run", type=int, default=25)
    p.add_argument("--min-fraction", type=float, default=0.5)
    p.add_argument("--include", nargs="*")

    p = sub.add_parser("decon-export")
    p.add_argument("--pool", required=True)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--tokenizer", required=True)

    p = sub.add_parser("decon-apply")
    p.add_argument("--pool", required=True)
    p.add_argument("--export-dir", required=True)
    p.add_argument("--decon-out", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("dedup")
    p.add_argument("--pool", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threshold", type=float, default=0.8)
    p.add_argument("--workers", type=int, default=1)

    p = sub.add_parser("embed")
    p.add_argument("--pool", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--backend", default="hash", choices=["hash", "hf", "http"])
    p.add_argument("--model")
    p.add_argument("--url")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=512)

    p = sub.add_parser("cluster")
    p.add_argument("--pool", required=True)
    p.add_argument("--emb", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cap", type=int, required=True)
    p.add_argument("--k", type=int)
    p.add_argument("--items-per-cluster", type=int, default=200)
    p.add_argument("--shares", help='JSON {"math": 0.4, ...}')
    p.add_argument("--total", type=int)

    p = sub.add_parser("shard")
    p.add_argument("--pool", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--n-shards", type=int, required=True)

    p = sub.add_parser("generate")
    p.add_argument("--work", required=True)
    p.add_argument("--teachers", required=True, help="YAML list of TeacherConfig")
    p.add_argument("--only", nargs="*", help="teacher names to use (default: all)")
    p.add_argument("--url", action="append", help="NAME=URL[,URL...] (overrides base_urls)")
    p.add_argument("--policy", help="YAML SamplingPolicy")
    p.add_argument("--fixed-k", type=int, help="exactly k samples per item (student pass@k)")
    p.add_argument("--queue", required=True)
    p.add_argument("--records-subdir", default="records")
    p.add_argument("--max-shards", type=int)
    p.add_argument("--max-items-inflight", type=int, default=512)
    p.add_argument("--sandbox", help="JSON SandboxConfig")
    p.add_argument("--episode", help="JSON EpisodeConfig (agentic)")
    p.add_argument("--web-url", help="offline web service for web tools")

    p = sub.add_parser("difficulty")
    p.add_argument("--pool", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--records-subdir", default="student_records")
    p.add_argument("--hard-max", type=float, default=0.3)
    p.add_argument("--keep-below", type=float, default=0.7)
    p.add_argument("--keep-easy", action="store_true")
    p.add_argument("--model")

    p = sub.add_parser("score")
    p.add_argument("--work", required=True)
    p.add_argument("--tokenizer")
    p.add_argument("--student-url")
    p.add_argument("--student-model", default="student")
    p.add_argument("--hf-model")
    p.add_argument("--device", default="cuda")
    p.add_argument("--concurrency", type=int, default=64)

    p = sub.add_parser("select")
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hard-keep", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=32768)

    p = sub.add_parser("convert")
    p.add_argument("--selected", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--modes", nargs="+", default=["think"])
    p.add_argument("--identity", default="drop", choices=["drop", "strip", "keep"])
    p.add_argument("--pool")
    p.add_argument("--exclude-teachers", nargs="*", default=[], help="drop these teachers' traces (licence)")
    p.add_argument("--split-by-teacher", action="store_true", help="also write <out>.<teacher>.jsonl per teacher")

    p = sub.add_parser("translate")
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--config")
    p.add_argument("--pool")
    p.add_argument("--concurrency", type=int, default=64)

    p = sub.add_parser("stats")
    p.add_argument("--work", required=True)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "pool":
        st = P.stage_pool(a.config, a.out, a.seed, a.only)
    elif a.cmd == "if-augment":
        from oellm_autoexp.traces.schema import load_pool, write_pool
        from oellm_autoexp.traces.synth import augment_if

        items = augment_if(load_pool(a.pool), (a.min, a.max))
        st = {"items": write_pool(a.out, items)}
    elif a.cmd == "decon":
        st = P.stage_decon(a.pool, a.out, a.refs, a.n, a.min_run, a.min_fraction, a.include, a.dropped_out)
    elif a.cmd == "decon-export":
        st = P.stage_decon_export(a.pool, a.export_dir, a.tokenizer)
    elif a.cmd == "decon-apply":
        st = P.stage_decon_apply(a.pool, a.export_dir, a.decon_out, a.out)
    elif a.cmd == "dedup":
        st = P.stage_dedup(a.pool, a.out, a.threshold, a.workers)
    elif a.cmd == "embed":
        st = P.stage_embed(a.pool, a.out, a.backend, a.model, a.batch_size, a.max_len, a.device, a.url)
    elif a.cmd == "cluster":
        st = P.stage_cluster(a.pool, a.emb, a.out, a.cap, a.k, a.items_per_cluster,
                             json.loads(a.shares) if a.shares else None, a.total)
    elif a.cmd == "shard":
        st = P.stage_shard(a.pool, a.work, a.n_shards)
    elif a.cmd == "generate":
        from oellm_autoexp.traces.generate import SamplingPolicy

        urls = _kv(a.url)
        teachers = P.load_teachers(a.teachers, urls, a.only)
        policy = SamplingPolicy.fixed(a.fixed_k) if a.fixed_k else SamplingPolicy.from_dict(
            P.load_yaml(a.policy) if a.policy else None)
        web = None
        if a.web_url:
            from oellm_autoexp.rl.tools.web import make_web_backend

            web = make_web_backend(a.web_url, None)
        st = P.stage_generate(a.work, teachers, policy, a.queue, a.records_subdir, a.max_shards,
                              json.loads(a.sandbox) if a.sandbox else None,
                              json.loads(a.episode) if a.episode else None, a.max_items_inflight, web=web)
    elif a.cmd == "difficulty":
        st = P.stage_difficulty(a.pool, a.work, a.out, a.records_subdir, a.hard_max, a.keep_below,
                                not a.keep_easy, a.model)
    elif a.cmd == "score":
        st = P.stage_score(a.work, a.tokenizer, a.student_url, a.student_model, a.hf_model, a.device,
                           concurrency=a.concurrency)
    elif a.cmd == "select":
        st = P.stage_select(a.work, a.out, a.hard_keep, a.max_tokens)
    elif a.cmd == "convert":
        st = P.stage_convert(a.selected, a.out, a.modes, a.identity, a.pool, a.exclude_teachers, a.split_by_teacher)
    elif a.cmd == "translate":
        st = P.stage_translate(a.rows, a.out, a.url, a.model, P.load_yaml(a.config) if a.config else None,
                               a.pool, a.concurrency)
    elif a.cmd == "stats":
        st = P.stage_stats(a.work)
    print(json.dumps(st, indent=1, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
