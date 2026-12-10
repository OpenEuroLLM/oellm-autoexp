#!/usr/bin/env python3
"""End-to-end smoke of the trace pipeline with small stand-in models behind OpenAI-compatible servers
(vLLM, or scripts/posttrain/traces/hf_openai_server.py on one small GPU).

    python scripts/posttrain/traces/smoke_e2e.py prep --out $S --gsm8k <dir with train/test parquet> \
        --dolci <Dolci-Instruct-SFT parquet> --code <taco_verified_sample.jsonl> [--n-math 120 ...]
    python scripts/posttrain/traces/smoke_e2e.py run --out $S --teacher-url http://127.0.0.1:8101 \
        --student-url http://127.0.0.1:8102 --translator-url http://127.0.0.1:8101 \
        --tokenizer <student HF dir> [--languages de fr]

`prep` writes a pool config + the eval refs (GSM8K test = the decontamination reference; 15 test items are
planted into the pool as the positive control) and synthetic file-system tool tasks (rl/synth_fs.py).
`run` executes: pool -> decon -> dedup -> embed (hash) -> cluster caps -> student pass@k -> difficulty ->
teacher generation (adaptive, agentic tool tasks through rl.EpisodeRunner) -> score (student NLL) -> select
-> convert -> translate, writing every stage's output + stats below --out, and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from oellm_autoexp.traces import pipeline as P  # noqa: E402
from oellm_autoexp.traces.generate import SamplingPolicy, TeacherConfig  # noqa: E402
from oellm_autoexp.traces.schema import load_pool, read_jsonl, write_jsonl, write_pool  # noqa: E402


def prep(a) -> None:
    import pyarrow.parquet as pq
    import yaml

    out = Path(a.out)
    (out / "src").mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    train = pq.read_table(Path(a.gsm8k) / "train-00000-of-00001.parquet").to_pylist()
    test = pq.read_table(Path(a.gsm8k) / "test-00000-of-00001.parquet").to_pylist()
    rng.shuffle(train)
    math_rows = train[: a.n_math] + test[:15]          # 15 eval items planted: must be caught by decon
    math_rows += [dict(train[0], question=train[0]["question"] + " ")]  # an exact duplicate for dedup
    write_jsonl(out / "src/gsm8k_mix.jsonl", math_rows)
    write_jsonl(out / "src/refs_gsm8k_test.jsonl", ({"src": "gsm8k_test", "text": r["question"]} for r in test))
    dolci = pq.read_table(a.dolci, columns=["messages"]).slice(0, 4000).to_pylist()
    prompts = []
    for r in dolci:
        msgs = r["messages"]
        if len(msgs) == 2 and msgs[0]["role"] == "user" and 40 < len(msgs[0]["content"]) < 400:
            prompts.append({"prompt": msgs[0]["content"]})
    rng.shuffle(prompts)
    write_jsonl(out / "src/chat.jsonl", prompts[: a.n_chat])
    write_jsonl(out / "src/if_base.jsonl", prompts[a.n_chat: a.n_chat + a.n_if])
    from oellm_autoexp.rl.synth_fs import generate

    write_jsonl(out / "src/fs_tasks.jsonl", generate(a.n_tool, seed=0))
    cfg = {"sources": [
        {"name": "gsm8k", "path": str(out / "src/gsm8k_mix.jsonl"), "adapter": "math", "licence": "mit",
         "fields": {"prompt": "question", "answer": "answer"}, "options": {"answer_regex": r"####\s*(.+)$"}},
        {"name": "taco", "path": a.code, "adapter": "code", "licence": "mit (TACO-verified; APPS/CodeContests parts)",
         "fields": {"prompt": "question", "tests": "input_output", "id": "id"}, "limit": a.n_code,
         "options": {"max_cases": 8, "timeout_s": 10}},
        {"name": "dolci_chat", "path": str(out / "src/chat.jsonl"), "adapter": "chat", "licence": "odc-by"},
        {"name": "fs_env", "path": str(out / "src/fs_tasks.jsonl"), "adapter": "rl_task", "licence": "generated"},
    ]}
    (out / "pool_smoke.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(json.dumps({"math": len(math_rows), "chat": a.n_chat, "if_base": a.n_if, "tool": a.n_tool}))


def run(a) -> None:
    out = Path(a.out)
    t0 = time.time()
    summary = {}

    order = ["pool", "decon", "dedup", "embed", "cluster", "shard_student", "student_pass@k", "difficulty",
             "shard_gen", "generate", "score", "select", "convert", "translate"]
    start = order.index(a.from_stage) if a.from_stage else 0

    def step(name, fn, *args, **kw):
        if order.index(name) < start:
            return {}
        t = time.time()
        st = fn(*args, **kw)
        summary[name] = {"s": round(time.time() - t, 1), **({k: v for k, v in st.items() if k != "shards"}
                                                          if isinstance(st, dict) else {})}
        print(f"== {name} ({summary[name]['s']} s): {json.dumps(summary[name], default=str)[:600]}", flush=True)
        return st

    if start == 0:
        step("pool", P.stage_pool, str(out / "pool_smoke.yaml"), str(out / "pool.jsonl"))
        # IF prompts with programmatic constraints, appended to the pool
        from oellm_autoexp.traces.schema import PoolItem
        from oellm_autoexp.traces.synth import augment_if

        base = [PoolItem(id=f"ifbase:{i}", source="dolci_if", domain="chat", prompt=r["prompt"], licence="odc-by")
                for i, r in enumerate(read_jsonl(out / "src/if_base.jsonl"))]
        pool = load_pool(out / "pool.jsonl") + augment_if(base, (1, 2), seed=0)
        write_pool(out / "pool.jsonl", pool)
    step("decon", P.stage_decon, str(out / "pool.jsonl"), str(out / "pool.decon.jsonl"),
         [str(out / "src/refs_gsm8k_test.jsonl")], dropped_out=str(out / "pool.decon_dropped.jsonl"))
    step("dedup", P.stage_dedup, str(out / "pool.decon.jsonl"), str(out / "pool.dedup.jsonl"), 0.8)
    step("embed", P.stage_embed, str(out / "pool.dedup.jsonl"), str(out / "emb.npy"), backend="hash")
    step("cluster", P.stage_cluster, str(out / "pool.dedup.jsonl"), str(out / "emb.npy"), str(out / "pool.div.jsonl"),
         cap=a.cap, items_per_cluster=8)
    # student pass@k
    student = TeacherConfig(name="student", model=a.student_model, base_urls=[a.student_url],
                            sampling={"temperature": 1.0, "top_p": 1.0, "max_tokens": a.student_max_tokens},
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    step("shard_student", P.stage_shard, str(out / "pool.div.jsonl"), str(out / "student"), 4)
    step("student_pass@k", P.stage_generate, str(out / "student"), [student], SamplingPolicy.fixed(a.k),
         "student", records_subdir="student_records", max_items_inflight=64,
         sandbox={"backend": "rlimit", "require": []})
    step("difficulty", P.stage_difficulty, str(out / "pool.div.jsonl"), str(out / "student"),
         str(out / "pool.diff.jsonl"), model=a.student_model)
    teacher = TeacherConfig(name="teacher", model=a.teacher_model, base_urls=[a.teacher_url], repo=a.teacher_model,
                            revision="smoke", engine=a.engine,
                            sampling={"temperature": 0.7, "top_p": 0.95, "max_tokens": a.teacher_max_tokens},
                            extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    step("shard_gen", P.stage_shard, str(out / "pool.diff.jsonl"), str(out / "gen"), 4)
    policy = SamplingPolicy(first_round=2, step=2, budget={"easy": 2, "medium": 4, "hard": 4, "unsolved": 6, "none": 2},
                            target_correct={"easy": 1, "medium": 1, "hard": 2, "unsolved": 2, "none": 1})
    step("generate", P.stage_generate, str(out / "gen"), [teacher], policy, "teacher", max_items_inflight=64,
         max_shards=a.max_generate_shards,
         sandbox={"backend": "rlimit", "require": []},
         episode={"max_turns": 8, "max_context_tokens": 16384, "max_tokens_per_turn": a.teacher_max_tokens})
    if a.hf_scorer:
        step("score", P.stage_score, str(out / "gen"), a.tokenizer, hf_model=a.hf_scorer, device=a.device)
    else:
        step("score", P.stage_score, str(out / "gen"), a.tokenizer, student_url=a.student_url,
             student_model=a.student_model)
    step("select", P.stage_select, str(out / "gen"), str(out / "selected.jsonl"), max_tokens=16384)
    step("convert", P.stage_convert, str(out / "selected.jsonl"), str(out / "sft_en.jsonl"), ["think"],
         pool=str(out / "pool.diff.jsonl"))
    if a.translator_url and order.index("translate") >= start:
        rows = list(read_jsonl(out / "sft_en.jsonl"))
        rng = random.Random(0)
        sub = [r for r in rows if r["meta"].get("domain") in ("math", "chat", "code")]
        rng.shuffle(sub)
        write_jsonl(out / "sft_en_sub.jsonl", sub[: a.n_translate])
        step("translate", P.stage_translate, str(out / "sft_en_sub.jsonl"), str(out / "sft_xx.jsonl"), a.translator_url,
             a.translator_model, {"languages": a.languages, "reasoning": "keep",
                                  "sampling": {"temperature": 0.0, "max_tokens": 2048},
                                  "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
             pool=str(out / "pool.diff.jsonl"), concurrency=16)
    summary["total_s"] = round(time.time() - t0, 1)
    summary["generation_stats"] = P.stage_stats(str(out / "gen"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary["generation_stats"], indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--out", required=True)
    p.add_argument("--gsm8k", required=True)
    p.add_argument("--dolci", required=True)
    p.add_argument("--code", required=True)
    p.add_argument("--n-math", type=int, default=120)
    p.add_argument("--n-chat", type=int, default=40)
    p.add_argument("--n-if", type=int, default=40)
    p.add_argument("--n-tool", type=int, default=30)
    p.add_argument("--n-code", type=int, default=40)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--teacher-url", required=True)
    p.add_argument("--teacher-model", default="teacher")
    p.add_argument("--student-url", required=True)
    p.add_argument("--student-model", default="student")
    p.add_argument("--translator-url")
    p.add_argument("--translator-model", default="teacher")
    p.add_argument("--tokenizer", required=True, help="student HF tokenizer (NLL)")
    p.add_argument("--hf-scorer", help="score NLL with this HF model locally instead of the student server")
    p.add_argument("--device", default="cuda")
    p.add_argument("--engine", default="hf_openai_server")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--cap", type=int, default=6)
    p.add_argument("--student-max-tokens", type=int, default=768)
    p.add_argument("--teacher-max-tokens", type=int, default=2048)
    p.add_argument("--languages", nargs="+", default=["de", "fr"])
    p.add_argument("--n-translate", type=int, default=12)
    p.add_argument("--from-stage", help="skip the stages before this one (their outputs exist)")
    p.add_argument("--max-generate-shards", type=int, help="stop generation after this many shards")
    a = ap.parse_args(argv)
    prep(a) if a.cmd == "prep" else run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
