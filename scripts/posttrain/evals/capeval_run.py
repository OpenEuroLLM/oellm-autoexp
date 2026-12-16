#!/usr/bin/env python3
"""Capability evaluation of one model (todo.md §1, docs/nucleus_hybrid_posttraining/blind_spots.md) as a
LOW-PRIORITY, segmented, resumable pool run on the main run's excluded buffer nodes.

    # inside a pool step (config/experiments/korbi/posttrain/capeval_mn5.yaml, 1 node)
    python scripts/posttrain/evals/capeval_run.py --model <export or HF dir> --kind oellm --label amb_115000
    # plan only: model view (template, EOS ids), conditions, tasks, the client commands
    python scripts/posttrain/evals/capeval_run.py ... --dry-run
    # against a running server (local GPU smoke test; no pool, no container)
    python scripts/posttrain/evals/capeval_run.py ... --url http://127.0.0.1:8100 --no-guard --local

What it adds to chat_eval.py (which does the per-condition generation / grading, resumable per item and task):
* **Placement guard + yield** of synthgen_run.py (imported, not copied): every node of the step must be on the
  pool's / host's exclusion lists, else exit 0 before anything starts; a run of priority >= 100 waiting
  unassigned > 120 s, a stop / preempt marker or a host exit / signal / freeze marker ends the segment.
* **Chat view of the export**: the export's own chat template (``chat_template.jinja`` / tokenizer config), else
  ours for oellm exports; both EOS ids (``<eos>`` and ``<|im_end|>``) from generation_config.json; if the
  turn-end id is missing there, it is sent as ``stop_token_ids`` with every request (old exports).
* **Explicit scheduler budget**: ``--max-num-batched-tokens`` per engine (default 8192 = per GPU at DP4),
  ``--max-num-seqs`` and the window are passed to serve_vllm.sh and recorded.
* **Conditions** (config/eval_tasks/capeval_v1.yaml ``conditions``): base / chat / think / nothink, one
  chat_eval.py call each into ``<out>/<label>/<condition>/``; a condition with a COMPLETE marker is skipped.
* **Segments**: the client stops at ``--segment-s``; rerun (re-enqueue) to continue.
* **Provenance / gate record** per segment: ``<out>/<label>/capeval_segments.jsonl`` (snapshot SYNC_STAMP, nodes,
  job, model view, serve settings, per-condition rc and elapsed, node-hours).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import synthgen_run as sg  # noqa: E402  (placement guard, yield, shm cleanup; imports pool_teacher)

pt = sg.pt
SUITE = ROOT / "config/eval_tasks/capeval_v1.yaml"
OUR_TEMPLATE = ROOT / "oellm_autoexp/hf_export/chat_template_oellm.jinja"
SETUP = {"fork": "scripts/korbi/vllm/setup_vllm_uv.sh", "teacher": "scripts/korbi/vllm/setup_vllm_teacher.sh"}
STOP = sg.STOP


# ------------------------------------------------------------------------------------------------ model view

def model_view(model: str, kind: str, template_override: str | None = None) -> dict:
    """Which chat template the prompts use and which ids end a turn (the 'chat view' of an export)."""
    d = Path(model)
    tok_cfg = _json(d / "tokenizer_config.json")
    gen_cfg = _json(d / "generation_config.json")
    added = _json(d / "added_tokens.json")
    vocab_ids = {**added, **{v.get("content"): int(k) for k, v in (tok_cfg.get("added_tokens_decoder") or {}).items()
                             if isinstance(v, dict)}}
    if template_override:
        tmpl, src = template_override, "override"
    elif (d / "chat_template.jinja").exists():
        tmpl, src = str(d / "chat_template.jinja"), "export chat_template.jinja"
    elif tok_cfg.get("chat_template"):
        tmpl, src = None, "tokenizer_config"
    elif kind == "oellm":
        tmpl, src = str(OUR_TEMPLATE), "ours (export predates the template)"
    else:
        tmpl, src = None, "tokenizer encoder (no jinja template)"
    eos = gen_cfg.get("eos_token_id")
    eos = eos if isinstance(eos, list) else ([eos] if eos is not None else [])
    turn_end = vocab_ids.get("<|im_end|>")
    missing = [i for i in ([turn_end] if turn_end is not None else []) if i not in eos]
    return {"model": model, "kind": kind, "template": tmpl, "template_source": src, "eos_token_ids": eos,
            "turn_end_id": turn_end, "stop_token_ids_added": missing,
            "both_eos_in_generation_config": not missing and len(eos) >= (2 if kind == "oellm" else 1)}


def truncated_shards(model: str) -> list[str]:
    """safetensors files shorter than their header says (a partial copy; 12-16: the shared
    Qwen3-30B-A3B-Thinking-2507 had one, and vLLM died at load with 'incomplete metadata')."""
    import struct

    bad = []
    for f in sorted(Path(model).glob("*.safetensors")):
        try:
            with f.open("rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                hdr = json.loads(fh.read(n))
            end = max((v["data_offsets"][1] for k, v in hdr.items() if k != "__metadata__"), default=0)
            if 8 + n + end != f.stat().st_size:
                bad.append(f.name)
        except (OSError, ValueError, struct.error):
            bad.append(f.name)
    return bad


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


# ------------------------------------------------------------------------------------------------ plan

def plan_conditions(suite_path: Path, conditions: list[str], data_dir: str, task_filter: list[str] | None,
                    skip_tasks: list[str]) -> list[dict]:
    """condition -> profile -> runnable tasks (registered, data file present, not filtered out)."""
    import yaml

    from chatevals.tasks import TASKS

    suite = yaml.safe_load(suite_path.read_text())
    out = []
    for c in conditions:
        prof = suite["conditions"].get(c, c)
        tasks, missing = [], []
        for t in suite["profiles"][prof]["tasks"]:
            if task_filter and t not in task_filter or t in skip_tasks:
                continue
            task = TASKS.get(t)
            if task is None or not (Path(data_dir) / task.file).exists():
                missing.append(t)
                continue
            tasks.append(t)
        out.append({"condition": c, "profile": prof, "tasks": tasks, "unavailable": missing})
    return out


# ------------------------------------------------------------------------------------------------ processes

def _sing() -> list[str]:
    s = pt.pick_singularity()
    return [s] if s else ["bash", "-c", 'module load singularity/4.1.5 >/dev/null 2>&1; exec singularity "$@"',
                          "bash"]


def server_argv(a, view: dict) -> list[str]:
    """serve_vllm.sh inside the training image with the engine's runtime (fork: our vLLM; teacher: vLLM 0.35)."""
    py = "${TEACHER_PY}" if a.engine == "teacher" else "${INFER_PY}"
    inner = (f'cd {shlex.quote(str(ROOT))} && source {SETUP[a.engine]} && export INFER_PY="{py}" && '
             f'exec bash scripts/posttrain/evals/serve_vllm.sh "$@"')
    extra = shlex.split(a.serve_args or "")
    return [*_sing(), "exec", "--nv", "-B", "/gpfs", str(pt.SIF), "bash", "-c", inner, "bash",
            a.model, str(a.port), a.kind, *extra]


def serve_env(a, view: dict) -> dict:
    env = dict(os.environ)
    env.update({"VLLM_DP": str(a.dp), "VLLM_TP": str(a.tp), "VLLM_MAX_MODEL_LEN": str(a.max_model_len),
                "VLLM_MAX_NUM_BATCHED_TOKENS": str(a.max_num_batched_tokens), "VLLM_HOST": "127.0.0.1"})
    if a.max_num_seqs:
        env["VLLM_MAX_NUM_SEQS"] = str(a.max_num_seqs)
    if view["template"]:
        env["VLLM_CHAT_TEMPLATE"] = view["template"]
    for kv in a.serve_env:
        k, _, v = kv.partition("=")
        env[k] = v
    return env


def client_argv(a, view: dict, cond: dict, url: str) -> list[str]:
    out = Path(a.out_root) / a.label / cond["condition"]
    args = ["scripts/posttrain/evals/chat_eval.py", "--suite", str(a.suite), "--profile", cond["profile"],
            "--tasks", ",".join(cond["tasks"]), "--data-dir", a.data_dir, "--out", str(out),
            "--base-url", f"{url}/v1", "--tokenizer", a.model, "--label", f"{a.label}/{cond['condition']}",
            "--concurrency", str(a.concurrency), "--workspace-root", f"/tmp/capeval_ws_{os.getpid()}"]
    if view["template"]:
        args += ["--chat-template", view["template"]]
    if a.template_kwargs:
        args += ["--template-kwargs", a.template_kwargs]
    if a.sandbox_require is not None:
        args += ["--sandbox-require", a.sandbox_require]
    if a.local:
        return [sys.executable, *args]
    ifdeps = pt.IFDEPS
    inner = (f'cd {shlex.quote(str(ROOT))} && source {SETUP["fork"]} && '
             f'export PYTHONPATH="$PYTHONPATH:{ROOT}:{ifdeps}/pylibs" OELLM_LID_MODEL={ifdeps}/lid.176.ftz '
             f'OELLM_NLTK_DATA={ifdeps}/nltk_data && exec "$INFER_PY" "$@"')
    return [*_sing(), "exec", "-B", "/gpfs", str(pt.SIF), "bash", "-c", inner, "bash", *args]


def client_env(view: dict) -> dict:
    env = dict(os.environ)
    if view["stop_token_ids_added"]:
        env["CHATEVALS_STOP_TOKEN_IDS"] = ",".join(str(i) for i in view["stop_token_ids_added"])
    return env


def wait_server(url: str, proc: subprocess.Popen | None, timeout_s: float) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s and not STOP.is_set():
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return True
        except OSError:
            pass
        if proc is not None and proc.poll() is not None:
            return False
        STOP.wait(10)
    return False


def run_client(argv: list[str], env: dict, log_path: Path, deadline: float) -> int | None:
    """One condition; None when stopped (deadline / yield / signal) before it finished."""
    with log_path.open("a") as log:
        log.write(f"\n# {time.strftime('%F %T')} {shlex.join(argv)}\n")
        log.flush()
        p = subprocess.Popen(argv, cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True)
        while p.poll() is None:
            if STOP.is_set() or time.time() >= deadline:
                if not STOP.is_set():
                    sg.stop("segment deadline")
                sg.terminate([p], grace=30)
                return None
            STOP.wait(10)
        return p.returncode


# ------------------------------------------------------------------------------------------------ main

def kv_json(text: str | None) -> str | None:
    """'k=v,k2=v2' or JSON -> JSON (None when empty); values are JSON-decoded when possible."""
    text = (text or "").strip()
    if not text:
        return None
    if text.startswith("{"):
        return json.dumps(json.loads(text))
    out = {}
    for kv in text.split(","):
        k, _, v = kv.partition("=")
        try:
            out[k.strip()] = json.loads(v)
        except json.JSONDecodeError:
            out[k.strip()] = v.strip()
    return json.dumps(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--kind", choices=["oellm", "ref"], required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--engine", choices=sorted(SETUP), default="fork",
                    help="vLLM runtime: fork (ours, oellm exports + Qwen3) | teacher (upstream 0.35)")
    ap.add_argument("--suite", type=Path, default=SUITE)
    ap.add_argument("--conditions", default="base,chat,think,nothink")
    env = os.environ.get
    ap.add_argument("--tasks", default=env("CAPEVAL_TASKS", ""), help="comma list: only these tasks")
    ap.add_argument("--skip-tasks", default=env("CAPEVAL_SKIP_TASKS", ""), help="comma list: never these tasks")
    ap.add_argument("--data-dir", default="/gpfs/projects/ehpc533/users/korbip/data/chat_evals/capeval_v1")
    ap.add_argument("--out-root", default="/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/capeval")
    ap.add_argument("--chat-template", default=None, help="template file overriding the model view's")
    ap.add_argument("--template-kwargs", default=env("CAPEVAL_TEMPLATE_KWARGS", ""),
                    help="chat-template kwargs: JSON or k=v,k=v (Qwen4 reasoning_effort=high)")
    ap.add_argument("--dp", type=int, default=4)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=40960)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192,
                    help="scheduler budget per engine (DP4: per GPU); posttraining_improvement.md")
    ap.add_argument("--max-num-seqs", type=int, default=0, help="0 = serve_vllm.sh default")
    ap.add_argument("--serve-args", default=env("CAPEVAL_SERVE_ARGS", ""), help="extra vllm serve args")
    ap.add_argument("--serve-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--concurrency", type=int, default=256)
    ap.add_argument("--sandbox-require", default=None)
    ap.add_argument("--port", type=int, default=18300)
    ap.add_argument("--segment-s", type=int, default=5 * 3600)
    ap.add_argument("--load-timeout-s", type=int, default=3600)
    ap.add_argument("--end-margin-s", type=int, default=600, help="stop this long before the host allocation ends")
    ap.add_argument("--yield-priority", type=int, default=100)
    ap.add_argument("--yield-wait-s", type=float, default=120)
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--no-guard", action="store_true", help="skip placement guard + yield (local tests only)")
    ap.add_argument("--url", default="", help="use a running server (no serving)")
    ap.add_argument("--local", action="store_true", help="client with this python, no container")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    a.template_kwargs = kv_json(a.template_kwargs)
    t_start = time.time()
    os.chdir(ROOT)
    view = model_view(a.model, a.kind, a.chat_template)
    conds = plan_conditions(a.suite, [c for c in a.conditions.split(",") if c], a.data_dir,
                            [t for t in a.tasks.split(",") if t] or None, [t for t in a.skip_tasks.split(",") if t])
    nodes, rank = pt.pool_nodes()
    pool_dir = Path(os.environ.get("AUTOEXP_POOL_DIR", ""))
    host, rid = os.environ.get("AUTOEXP_POOL_HOST", ""), os.environ.get("AUTOEXP_RUN_ID", "")
    out = Path(a.out_root) / a.label
    print(f"[capeval] {a.label}: view {json.dumps(view)}", flush=True)
    for c in conds:
        print(f"[capeval]   {c['condition']} ({c['profile']}): {','.join(c['tasks'])}"
              f"{'  unavailable: ' + ','.join(c['unavailable']) if c['unavailable'] else ''}", flush=True)
    if a.dry_run:
        url = a.url or f"http://127.0.0.1:{a.port}"
        if not a.url:
            print(shlex.join(server_argv(a, view)))
        for c in conds:
            print(shlex.join(client_argv(a, view, c, url)))
        return 0

    bad = [] if a.url else truncated_shards(a.model)
    if bad:
        print(f"[capeval] {a.model}: truncated / unreadable shards {bad}; not starting", flush=True)
        return 4
    if not a.no_guard:
        if not (pool_dir.is_dir() and host and rid):
            print("[capeval] not inside a pool run (AUTOEXP_POOL_DIR/HOST/RUN_ID unset): refusing", flush=True)
            return 0
        bad = sg.placement_ok(nodes, sg.excluded_nodes(pool_dir, host))
        if bad:
            print(f"[capeval] placed on nodes the main run may need: {bad}; exiting without starting", flush=True)
            return 0
        why = sg.yield_reasons(pool_dir, host, rid, a.yield_priority, a.yield_wait_s)
        if why:
            print(f"[capeval] not starting: {why}", flush=True)
            return 0
        threading.Thread(target=sg.watcher, args=(pool_dir, host, rid, a), daemon=True).start()
    if rank > 0:
        return 0  # one node per model; extra ranks have nothing to do
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(s, lambda sig, _f: sg.stop(f"signal {sig}"))
    out.mkdir(parents=True, exist_ok=True)
    tag = f"{rid or 'norid'}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.{os.environ.get('SLURM_STEP_ID', '0')}"
    rec = {"tag": tag, "start": t_start, "nodes": nodes, "label": a.label, "view": view,
           "serve": {"engine": a.engine, "dp": a.dp, "tp": a.tp, "max_model_len": a.max_model_len,
                     "max_num_batched_tokens": a.max_num_batched_tokens, "max_num_seqs": a.max_num_seqs or None,
                     "serve_args": a.serve_args, "serve_env": a.serve_env},
           "suite": str(a.suite), "sync_stamp": (sg._read(ROOT / "SYNC_STAMP").splitlines() or [None])[0],
           "host": host, "rid": rid, "slurm_job": os.environ.get("SLURM_JOB_ID"), "conditions": []}
    server = None
    try:
        url = a.url
        if not url:
            print(f"[capeval] cleanup {pt.kill_stale_workers()}", flush=True)
            url = f"http://127.0.0.1:{a.port}"
            slog = out / f"server_{tag}.log"
            server = subprocess.Popen(server_argv(a, view), env=serve_env(a, view), stdout=slog.open("a"),
                                      stderr=subprocess.STDOUT, start_new_session=True)
            if not wait_server(url, server, a.load_timeout_s):
                rec["error"] = f"server not up (stop={STOP.is_set()}, rc={server.poll()})"
                print(f"[capeval] {rec['error']}; see {slog}", flush=True)
                return 0 if STOP.is_set() else 3
            rec["load_s"] = round(time.time() - t_start)
            print(f"[capeval] server up after {rec['load_s']} s", flush=True)
        deadline = t_start + a.segment_s
        end = sg.allocation_end_ts() if hasattr(sg, "allocation_end_ts") else None
        if end is not None and end - a.end_margin_s < deadline:  # stop cleanly before the host job ends
            deadline = end - a.end_margin_s
            print(f"[capeval] allocation ends {time.ctime(end)}: client stops at {time.ctime(deadline)}", flush=True)
        for c in conds:
            cdir = out / c["condition"]
            done = set(sg._read(cdir / "COMPLETE").strip().split(",")) - {""}
            if set(c["tasks"]) <= done:  # chat_eval.py writes the finished task list (a later run may add tasks)
                rec["conditions"].append({**c, "rc": "complete" if c["tasks"] else "no tasks"})
                continue
            if STOP.is_set():
                break
            cdir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            rc = run_client(client_argv(a, view, c, url), client_env(view), cdir / "client.log", deadline)
            rec["conditions"].append({**c, "rc": rc, "elapsed_s": round(time.time() - t0)})
            print(f"[capeval] {c['condition']}: rc {rc} after {time.time() - t0:.0f} s", flush=True)
            if rc is None:
                break
            if rc == 75 and server is not None and server.poll() is not None:
                rec["error"] = "server died"
                break
        return 0
    finally:
        rec.update(end=time.time(), why=list(sg.STOP_WHY),
                   node_hours=round(len(nodes[:1]) * (time.time() - t_start) / 3600, 3))
        with (out / "capeval_segments.jsonl").open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        if server is not None:
            sg.terminate([server], grace=60)
        if not a.url:
            print(f"[capeval] shm cleaned {len(sg.clean_shm(t_start))} file(s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
