#!/usr/bin/env python3
"""Multi-turn tool-call traces for the anneal chat mix (docs/nucleus_hybrid_posttraining/tool_traces.md).

    T="python scripts/posttrain/traces/tool_traces.py"
    # items
    $T fc-pool   --n 2000 --sim 1000 --seed 0 --out fc_items.jsonl        # mock scenarios + designed (sim) requests
    $T sessions  --n 1000 --seed 0 --out sessions.jsonl [--web-tasks web_multihop_train.jsonl]
    # generation (resumable: ids already in --out are skipped; one line per conversation)
    $T run --gen fc  --items fc_items.jsonl  --out fc_records.jsonl  --config config/posttrain/traces/tool_traces_v0.yaml \
        --teachers config/posttrain/traces/teachers.yaml --teacher ds41flash --url ds41flash=http://host:8400/v1
    $T run --gen env --items sessions.jsonl --out env_records.jsonl ...
    $T run --gen pi  --items sessions.jsonl --out pi_records.jsonl ...  [--pi-node /path/node --pi-root /path/pi]
    # stats, SFT rows (kept records only) -> scripts/posttrain/anneal/build_chat_mask_data.py
    $T stats  --records fc_records.jsonl env_records.jsonl pi_records.jsonl [--out stats.json]
    $T refilter --records ...      # re-apply the current filters (after a filter change) without regenerating
    $T export --records fc_records.jsonl ... --out tool_sft.jsonl [--split-by-teacher]

The user simulator / tool simulator / judge default to the assistant teacher's endpoint; ``--user-teacher`` /
``--tool-teacher`` / ``--judge-url`` put them elsewhere (e.g. a cheaper teacher for the simulators).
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

from oellm_autoexp.traces.schema import read_jsonl, write_jsonl  # noqa: E402


def _load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text()) if path else {}


def _teacher(cfg_path, name, urls):
    from oellm_autoexp.traces.generate import TeacherConfig

    d = _load_yaml(cfg_path)
    for t in d.get("teachers", []):
        if t["name"] == name:
            t = {k: v for k, v in t.items() if k != "serve"}
            if name in urls:
                t["base_urls"] = urls[name]
            return TeacherConfig.from_dict(t)
    raise SystemExit(f"teacher {name} not in {cfg_path}")


def _urls(items):
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        out[k] = [u for u in v.split(",") if u]
    return out


def cmd_fc_pool(a):
    from oellm_autoexp.traces.tool_conversations import sim_pool_items
    from oellm_autoexp.traces.tool_domains import pool_items

    items = pool_items(a.n, a.seed) + (sim_pool_items(a.sim, a.seed) if a.sim else [])
    random.Random(a.seed).shuffle(items)
    print(write_jsonl(a.out, items), "items ->", a.out)


def cmd_sessions(a):
    from oellm_autoexp.traces.tool_sessions import make_sessions

    web = list(read_jsonl(a.web_tasks)) if a.web_tasks else None
    fams = json.loads(a.families) if a.families else None
    out = make_sessions(a.n, a.seed, fams, web)
    print(write_jsonl(a.out, out), "sessions ->", a.out)


async def _run(a):
    from oellm_autoexp.traces import tool_common as tc
    from oellm_autoexp.traces.user_sim import UserSimulator

    cfg = _load_yaml(a.config)
    urls = _urls(a.url)
    teacher = _teacher(a.teachers, a.teacher, urls)
    client = tc.make_client(teacher, a.max_retries)
    ut = _teacher(a.teachers, a.user_teacher, urls) if a.user_teacher else teacher
    us_cfg = cfg.get("user_sim") or {}
    user = UserSimulator(client if ut is teacher else tc.make_client(ut, a.max_retries),
                         us_cfg.get("sampling"), us_cfg.get("extra_body", ut.extra_body))
    judge = None
    jcfg = cfg.get("judge") or {}
    if a.judge_endpoint:  # typed cross-family judge entry (config/judges/endpoints/registry.yaml)
        from oellm_autoexp.judges.endpoints import check_cross_family, judge_client
        from oellm_autoexp.traces.tool_conversations import GoalJudge

        check_cross_family(a.teacher, a.judge_endpoint)
        judge = GoalJudge(judge_client(a.judge_endpoint, a.judge_url, cache_path=jcfg.get("cache")),
                          jcfg.get("sampling"))
    elif a.judge_url or jcfg.get("url"):
        from oellm_autoexp.judges import JudgeClient
        from oellm_autoexp.traces.tool_conversations import GoalJudge

        jc = JudgeClient(a.judge_url or jcfg["url"], a.judge_model or jcfg.get("model"),
                         chat_template_kwargs=jcfg.get("chat_template_kwargs"),
                         cache_path=jcfg.get("cache"))
        judge = GoalJudge(jc, jcfg.get("sampling"))
    done = set()
    if Path(a.out).exists():
        for r in read_jsonl(a.out):
            if not r.get("error") or not a.retry_errors:
                done.add(r["item_id"])
    items = [it for it in read_jsonl(a.items) if it["id"] not in done]
    if a.shard:
        from oellm_autoexp.traces.schema import stable_hash

        k, n = map(int, a.shard.split("/"))
        items = [it for it in items if stable_hash(it["id"]) % n == k]
    if a.limit:
        items = items[: a.limit]
    print(f"[tool_traces] {a.gen}: {len(items)} items to run ({len(done)} done)", flush=True)
    sem = asyncio.Semaphore(a.concurrency)
    out = open(a.out, "a", encoding="utf-8")
    t0 = time.time()
    n_done = n_keep = 0

    if a.gen == "fc":
        from oellm_autoexp.traces.tool_conversations import FCConfig, design_scenario, run_fc_item

        fcfg = FCConfig.from_dict(cfg.get("fc"))
        tt = _teacher(a.teachers, a.tool_teacher, urls) if a.tool_teacher else teacher
        tool_client = client if tt is teacher else tc.make_client(tt, a.max_retries)
        tool_sampling = (cfg.get("tool_sim") or {}).get("sampling")
        design_sampling = (cfg.get("design") or {}).get("sampling")

        async def one(it):
            if it["kind"] == "design":
                from oellm_autoexp.traces.tool_common import Seeds

                sc, usage, probs = await design_scenario(tool_client, it["domain"], it["scenario_kind"],
                                                         design_sampling, tt.extra_body,
                                                         seeds=Seeds(it["id"], "design", a.seed))
                if sc is None:
                    return {"id": f"{it['id']}:{teacher.name}", "item_id": it["id"], "generator": "fc_sim",
                            "teacher": teacher.name, "keep": False, "drop_reasons": ["design_invalid"],
                            "meta": {"kind": it["scenario_kind"], "design_problems": probs[:5]},
                            "usage": {"design": usage}}
                rec = await run_fc_item({**it, "kind": "sim", "scenario": sc}, teacher, client, user, fcfg,
                                        tool_client, tool_sampling, judge, seed=a.seed)
                rec.setdefault("usage", {})["design"] = usage
                rec["generator"] = "fc_sim"
                return rec
            return await run_fc_item(it, teacher, client, user, fcfg, tool_client, tool_sampling, judge, seed=a.seed)
    elif a.gen == "env":
        from oellm_autoexp.traces.env_followups import EnvConfig, run_env_session

        ecfg = EnvConfig.from_dict(cfg.get("env"))
        web = None
        if a.web_store:
            from oellm_autoexp.rl.tools.web import make_web_backend

            web = make_web_backend(None, a.web_store)
        sb = dict(cfg.get("sandbox") or {})
        if a.workspace_root:
            sb["workspace_root"] = a.workspace_root

        async def one(it):
            return await run_env_session(it, teacher, client, ecfg, user, sb, web, judge, seed=a.seed)
    elif a.gen == "pi":
        from oellm_autoexp.traces import pi_harness as ph

        pcfg_d = dict(cfg.get("pi") or {})
        pt = pcfg_d.pop("per_teacher", None) or {}
        # exact name, else the longest per_teacher key the name starts with (ds41flash_api -> ds41flash)
        per = pt.get(teacher.name) or next((pt[k] for k in sorted(pt, key=len, reverse=True)
                                            if teacher.name.startswith(k)), {})
        pcfg_d["compat"] = {**(pcfg_d.get("compat") or {}), **(per.get("compat") or {})}
        # the teacher's sampling (temperature / top_p ...) goes into every pi request body; pi sets max_tokens itself
        smp = {k: v for k, v in (teacher.sampling or {}).items() if k != "max_tokens"}
        pcfg_d["sampling_params"] = {**smp, **(pcfg_d.get("sampling_params") or {}), **(per.get("sampling_params") or {})}
        for k in ("thinking", "context_window", "max_tokens"):
            if k in per:
                pcfg_d[k] = per[k]
        node, root = ph.detect_node(a.pi_node)
        pcfg_d.setdefault("node", node)
        pcfg_d["pi_root"] = a.pi_root or pcfg_d.get("pi_root") or root
        pcfg_d["base_url"] = (urls.get(teacher.name) or teacher.base_urls)[0]
        pcfg_d["model"] = teacher.model
        pcfg = ph.PiConfig.from_dict(pcfg_d)
        if not pcfg.node or not pcfg.pi_root:
            raise SystemExit("pi: node / pi package not found (--pi-node, --pi-root, $OELLM_PI_NODE/_ROOT)")
        if pcfg.proxy:  # pi talks to a local retrying proxy (the sandbox may connect to its port only)
            proxy = ph.TeacherProxy(tc.make_client(teacher, a.max_retries), seed=a.seed)
            pcfg.base_url = await proxy.start()
        sandbox = ph.make_sandbox(pcfg)
        print(f"[tool_traces] pi {ph.pi_version(pcfg.pi_root)} node={pcfg.node} sandbox={sandbox.backend}",
              flush=True)

        async def one(it):
            return await ph.run_pi_session(it, teacher, pcfg, sandbox, user, a.workspace_root, seed=a.seed,
                                           keep_dir=a.keep_sessions)
    else:
        raise SystemExit(f"unknown --gen {a.gen}")

    from oellm_autoexp.traces.client import TransportGuard, item_scope

    def _write(rec):
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.flush()

    write_rec = TransportGuard(_write)   # a server that never replied: no record, the item stays open

    async def guarded(it):
        nonlocal n_done, n_keep
        async with sem:
            item_scope()      # this item's transport failures taint its record (TransportGuard)
            try:
                rec = await one(it)
            except Exception as exc:  # recorded; --retry-errors re-runs it
                rec = {"id": f"{it['id']}:{teacher.name}", "item_id": it["id"], "generator": a.gen,
                       "teacher": teacher.name, "keep": False, "error": repr(exc)[:500]}
            write_rec(rec)
            n_done += 1
            n_keep += bool(rec.get("keep"))
            if n_done % a.log_every == 0:
                print(f"[tool_traces] {n_done}/{len(items)} kept {n_keep} ({time.time() - t0:.0f}s)", flush=True)

    await asyncio.gather(*(guarded(it) for it in items))
    out.close()
    await client.aclose()
    print(f"[tool_traces] done {n_done} kept {n_keep} in {time.time() - t0:.0f}s", flush=True)


def cmd_stats(a):
    from oellm_autoexp.traces.tool_common import summarize

    from oellm_autoexp.synthgen.record import tool_record_v0   # v1 records of a records step (NoiseStep)

    recs = [tool_record_v0(r) for p in a.records for r in read_jsonl(p)]
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    s = summarize(recs, tok)
    text = json.dumps(s, indent=1, ensure_ascii=False)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


FILTER_REASONS = {"invalid_call_json", "hallucinated_tool", "hallucinated_arg", "schema_violation", "unclosed_think",
                  "unfinished", "empty_answer", "assistant_turns", "user_turns", "repeated_call", "call_loop",
                  "repeated_text", "repetition", "tool_errors", "too_long", "user_role_flip"}


def cmd_refilter(a):
    """Re-run the current filters on existing records (generation-time reasons such as verify_failed are kept)."""
    from oellm_autoexp.traces.env_followups import EnvConfig
    from oellm_autoexp.traces.pi_harness import PiConfig
    from oellm_autoexp.traces.tool_conversations import FCConfig
    from oellm_autoexp.traces.tool_filters import check_conversation

    cfg = _load_yaml(a.config)
    fcfg = {"fc": FCConfig.from_dict(cfg.get("fc")).filters, "env": EnvConfig.from_dict(cfg.get("env")).filters,
            "pi": PiConfig.from_dict(cfg.get("pi")).filters}
    for p in a.records:
        rows, changed = [], 0
        for r in read_jsonl(p):
            if r.get("conversation"):
                gen = r.get("generator", "")
                f = fcfg["fc" if gen.startswith("fc") else gen]
                reasons, stats = check_conversation(r["conversation"], r.get("tools"), f)
                if gen == "env" and any(s.get("invalid_calls") for s in (r.get("verify") or {}).get("segments", [])):
                    reasons.append("invalid_calls")
                old = [x for x in (r.get("drop_reasons") or []) if x not in FILTER_REASONS and x != "invalid_calls"]
                new = old + reasons
                changed += sorted(new) != sorted(r.get("drop_reasons") or [])
                r["drop_reasons"], r["keep"] = new, not new
                r["filter"] = {"ok": not reasons, "reasons": reasons}
                r["stats"] = {**(r.get("stats") or {}), **stats}
            rows.append(r)
        write_jsonl(p, rows)
        print(p, len(rows), "records,", changed, "changed")


def cmd_export(a):
    from oellm_autoexp.synthgen.record import tool_record_v0   # v1 records of a records step (NoiseStep)
    from oellm_autoexp.traces.tool_common import export_row

    stats: dict = {}
    rows = []
    for p in a.records:
        for r in map(tool_record_v0, read_jsonl(p)):
            if not r.get("keep"):
                continue
            for mode in a.modes:
                row = export_row(r, mode=mode, stats=stats)
                if row is not None:
                    rows.append(row)
    if a.split_by_teacher:
        by: dict = {}
        for r in rows:
            by.setdefault(r["meta"].get("teacher", "unknown"), []).append(r)
        base = Path(a.out)
        for t, rs in by.items():
            write_jsonl(base.with_name(base.stem.replace(".jsonl", "") + f"_{t}.jsonl"), rs)
    n = write_jsonl(a.out, rows)
    print(json.dumps({"rows": n, "convert": stats}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fc-pool")
    p.add_argument("--n", type=int, default=1000, help="mock-domain scenarios")
    p.add_argument("--sim", type=int, default=0, help="teacher-designed scenario requests")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p = sub.add_parser("sessions")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--families", default=None, help='JSON weights, e.g. {"data_multi": 1, "repo_fix_test": 1}')
    p.add_argument("--web-tasks", default=None)
    p.add_argument("--out", required=True)
    p = sub.add_parser("run")
    p.add_argument("--gen", required=True, choices=["fc", "env", "pi"])
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--config", default=str(ROOT / "config/posttrain/traces/tool_traces_v0.yaml"))
    p.add_argument("--teachers", default=str(ROOT / "config/posttrain/traces/teachers.yaml"))
    p.add_argument("--teacher", required=True)
    p.add_argument("--user-teacher", default=None)
    p.add_argument("--tool-teacher", default=None)
    p.add_argument("--url", action="append", help="NAME=http://host:port/v1[,more replicas]")
    p.add_argument("--judge-url", default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-endpoint", default=None,
                   help="typed judge entry (use or endpoint of config/judges/endpoints/registry.yaml), e.g. "
                   "goal_completion; --judge-url then only overrides its URL")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--max-retries", type=int, default=10)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard", default=None, help="k/n: only items with stable_hash(id) %% n == k (one --out each)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--web-store", default=None)
    p.add_argument("--workspace-root", default=os.environ.get("OELLM_RL_WORKSPACE_ROOT"))
    p.add_argument("--pi-node", default=None)
    p.add_argument("--pi-root", default=None)
    p.add_argument("--keep-sessions", default=None, help="copy pi session JSONL files here")
    p = sub.add_parser("stats")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--out", default=None)
    p = sub.add_parser("refilter")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--config", default=str(ROOT / "config/posttrain/traces/tool_traces_v0.yaml"))
    p = sub.add_parser("export")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--modes", nargs="+", default=["think"])
    p.add_argument("--split-by-teacher", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "fc-pool":
        cmd_fc_pool(a)
    elif a.cmd == "sessions":
        cmd_sessions(a)
    elif a.cmd == "run":
        asyncio.run(_run(a))
    elif a.cmd == "stats":
        cmd_stats(a)
    elif a.cmd == "refilter":
        cmd_refilter(a)
    elif a.cmd == "export":
        cmd_export(a)


if __name__ == "__main__":
    main()
