#!/usr/bin/env python3
"""Student-takeover generation as a LOW-PRIORITY pool run (docs/nucleus_hybrid_posttraining/student_takeover.md §6):
our latest HF export (the student) on one node, the teacher on the other nodes, the TakeoverGenerator tasks of one
plan part as clients.

    # inside a pool step (config/experiments/korbi/posttrain/takeover_mn5.yaml): N >= 2 nodes, the LAST node serves
    # the student, the others run synthgen_run.py (teacher serving + clients) with $OELLM_STUDENT_URL set
    python scripts/posttrain/traces/takeover_run.py --plan config/posttrain/synthgen/takeover_v1.yaml --part T1 \
        --student-model /gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_115000
    # one node, against a running teacher (a fleet server): the student + the clients on this node
    python scripts/posttrain/traces/takeover_run.py ... --teacher-url http://<head>:8200
    # plan only: roles, the student server command, the clients' commands (no server, no pool)
    python scripts/posttrain/traces/takeover_run.py ... --dry-run [--dry-nodes as01r1b01,as01r1b02,as01r1b03]

The teacher side is synthgen_run.py unchanged (imported; it imports pool_teacher.py, which this script does not
change): placement guard, yield, segments, done marker. The student node runs the same guard and yield, serves
``serve_vllm.sh <export> <port> oellm`` (our vLLM fork, DP4 x EP, no tool / reasoning parser, served name
``student``) on 0.0.0.0, and stops when the teacher side writes its done marker, on a stop / yield, or at the
segment end. The plan's TakeoverGenerator tasks must name this export in ``student_label`` (checked).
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
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthgen_run as sg  # noqa: E402  (placement guard, yield, shm cleanup, teacher side; imports pool_teacher)

pt = sg.pt
ROOT = pt.ROOT
STOP = sg.STOP
SETUP = {"fork": "scripts/korbi/vllm/setup_vllm_uv.sh", "teacher": "scripts/korbi/vllm/setup_vllm_teacher.sh"}
OUR_TEMPLATE = ROOT / "oellm_autoexp/hf_export/chat_template_oellm.jinja"


def _sing() -> list[str]:
    s = pt.pick_singularity()
    return [s] if s else ["bash", "-c", 'module load singularity/4.1.5 >/dev/null 2>&1; exec singularity "$@"',
                          "bash"]


def student_server_argv(a) -> list[str]:
    """serve_vllm.sh inside the training image with our vLLM fork (as capeval_run.py)."""
    inner = (f'cd {shlex.quote(str(ROOT))} && source {SETUP["fork"]} && export INFER_PY="${{INFER_PY}}" && '
             f'exec bash scripts/posttrain/evals/serve_vllm.sh "$@"')
    return [*_sing(), "exec", "--nv", "-B", "/gpfs", str(pt.SIF), "bash", "-c", inner, "bash",
            a.student_model, str(a.student_port), "oellm", *shlex.split(a.serve_args or "")]


def student_env(a) -> dict:
    env = dict(os.environ)
    env.update({"VLLM_DP": str(a.dp), "VLLM_TP": "1", "VLLM_MAX_MODEL_LEN": str(a.max_model_len),
                "VLLM_MAX_NUM_BATCHED_TOKENS": str(a.max_num_batched_tokens), "VLLM_HOST": "0.0.0.0",
                "VLLM_SERVED_NAME": "student"})
    tmpl = Path(a.student_model) / "chat_template.jinja"
    if not tmpl.exists() and not (Path(a.student_model) / "chat_template_oellm.jinja").exists():
        env.setdefault("VLLM_CHAT_TEMPLATE", str(OUR_TEMPLATE))
    return env


def roles(nodes: list[str], teacher_url: str) -> dict:
    """The student node (the last one) and the teacher nodes (the others); one node with --teacher-url."""
    if teacher_url:
        return {"student": nodes[0], "teacher_nodes": [], "clients": nodes[0]}
    if len(nodes) < 2:
        raise SystemExit("takeover_run: need >= 2 nodes (teacher + student) or --teacher-url")
    return {"student": nodes[-1], "teacher_nodes": nodes[:-1], "clients": nodes[0]}


def plan_check(plan_path: str, part: str, student_model: str) -> tuple[list[str], str]:
    """Strict plan load + the part's takeover tasks: (errors, the plan's out_root). An error when a task's
    student_label is not the served export, or the part has no TakeoverGenerator task."""
    sys.path.insert(0, str(ROOT))
    from oellm_autoexp.synthgen import plan as sp

    tp = sp.load_plan(plan_path)
    errors, _w = sp.validate_plan(tp, None)
    label = Path(student_model.rstrip("/")).name
    n = 0
    for t in sp.part_tasks(tp, part):
        g = t.generator
        if getattr(g, "class_name", "") != "TakeoverGenerator":
            continue
        n += 1
        if g.student_label != label:
            errors.append(f"task {t.name}: student_label {g.student_label!r} != served export {label!r}")
    if not n:
        errors.append(f"part {part}: no TakeoverGenerator task")
    return errors, tp.out_root


def teacher_argv(a) -> list[str]:
    argv = ["--plan", a.plan, "--part", a.part, "--segment-s", str(a.segment_s), "--placement", a.placement,
            "--yield-priority", str(a.yield_priority), "--yield-wait-s", str(a.yield_wait_s)]
    if a.teacher:
        argv += ["--teacher", a.teacher]
    if a.state_dir:
        argv += ["--state-dir", a.state_dir]
    if a.teacher_url:
        argv += ["--url", a.teacher_url]
    if a.no_guard:
        argv.append("--no-guard")
    return argv


def wait_http(url: str, proc: subprocess.Popen | None, timeout_s: float) -> bool:
    import urllib.request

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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--student-model", required=True, help="HF export of the student (our vLLM fork, kind oellm)")
    ap.add_argument("--student-port", type=int, default=18400)
    ap.add_argument("--teacher", default="", help="default: the part's teacher (synthgen_run.py)")
    ap.add_argument("--teacher-url", default="", help="a running teacher: one node (student + clients)")
    ap.add_argument("--dp", type=int, default=4)
    ap.add_argument("--max-model-len", type=int, default=65536, help="sessions run up to 64k context")
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--serve-args", default=os.environ.get("TAKEOVER_SERVE_ARGS", ""))
    ap.add_argument("--segment-s", type=int, default=5 * 3600)
    ap.add_argument("--load-timeout-s", type=int, default=3600)
    ap.add_argument("--state-dir", default="")
    ap.add_argument("--placement", default="excluded_only", choices=sg.PLACEMENTS)
    ap.add_argument("--yield-priority", type=int, default=100)
    ap.add_argument("--yield-wait-s", type=float, default=120)
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--no-guard", action="store_true", help="skip placement guard + yield (local tests only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-nodes", default="", help="dry run: comma-separated node names instead of the step's")
    a = ap.parse_args(argv)
    t_start = time.time()
    os.chdir(ROOT)
    nodes, rank = pt.pool_nodes()
    if a.dry_run and a.dry_nodes:
        nodes, rank = [n for n in a.dry_nodes.split(",") if n], 0
    r = roles(nodes, a.teacher_url)
    student_url = f"http://{'127.0.0.1' if a.teacher_url else r['student']}:{a.student_port}/v1"
    errors, out_root = plan_check(a.plan, a.part, a.student_model)
    a.state_dir = a.state_dir or str(Path(out_root) / "_runs")      # synthgen_run.py's default: same markers
    if a.dry_run:
        print(json.dumps({"nodes": nodes, **r, "student_url": student_url, "plan_errors": errors}, indent=1))
        print("# student node:", shlex.join(student_server_argv(a)))
        env = student_env(a)
        print("#   env:", " ".join(f"{k}={env[k]}" for k in sorted(env) if k.startswith("VLLM_")))
        print("# teacher side (synthgen_run.py, OELLM_STUDENT_URL=%s, nodes %s):" % (
            student_url, ",".join(r["teacher_nodes"] or [r["clients"]])), shlex.join(teacher_argv(a)))
        os.environ["OELLM_STUDENT_URL"] = student_url
        rc = sg.main(teacher_argv(a) + ["--dry-run"])
        return 1 if errors else rc
    if errors:
        print(f"[takeover] plan errors: {errors}", flush=True)
        return 2
    me = nodes[rank] if rank < len(nodes) else nodes[0]
    is_student = me == r["student"]
    os.environ["OELLM_STUDENT_URL"] = student_url
    if not is_student:
        # teacher side: synthgen_run.py over the teacher nodes only (its ranks = ours, the student is last)
        os.environ["AUTOEXP_STEP_NODELIST"] = ",".join(r["teacher_nodes"])
        return sg.main(teacher_argv(a))
    # ---- student node
    pool_dir = Path(os.environ.get("AUTOEXP_POOL_DIR", ""))
    host, rid = os.environ.get("AUTOEXP_POOL_HOST", ""), os.environ.get("AUTOEXP_RUN_ID", "")
    if not a.no_guard:
        if not (pool_dir.is_dir() and host and rid):
            print("[takeover] not inside a pool run (AUTOEXP_POOL_DIR/HOST/RUN_ID unset): refusing", flush=True)
            return 0
        why = sg.start_check(a.placement, [me], pool_dir, host, rid, a.yield_priority, a.yield_wait_s)
        if why:
            print(f"[takeover] student node not starting ({a.placement}): {why}", flush=True)
            return 0
        threading.Thread(target=sg.watcher, args=(pool_dir, host, rid, a), daemon=True).start()
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(s, lambda sig, _f: sg.stop(f"signal {sig}"))
    tag = f"{rid or 'norid'}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.{os.environ.get('SLURM_STEP_ID', '0')}"
    state = Path(a.state_dir)
    logs = state / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    print(f"[takeover] student node {me}: cleanup {pt.kill_stale_workers()}", flush=True)
    server = subprocess.Popen(student_server_argv(a), env=student_env(a),
                              stdout=(logs / f"student_{tag}.log").open("a"), stderr=subprocess.STDOUT,
                              start_new_session=True)
    rc = 0
    try:
        local = f"http://127.0.0.1:{a.student_port}"
        if not wait_http(local, server, a.load_timeout_s):
            print(f"[takeover] student server not up (stop={STOP.is_set()}, rc={server.poll()})", flush=True)
            return 0 if STOP.is_set() else 3
        print(f"[takeover] student up after {time.time() - t_start:.0f} s at {student_url}", flush=True)
        if a.teacher_url:                          # one node: the clients run here
            return sg.main(teacher_argv(a))
        done = state / "markers" / f"{tag}.done"
        deadline = t_start + a.segment_s + 900
        while not STOP.is_set() and not done.exists() and server.poll() is None and time.time() < deadline:
            STOP.wait(15)
        if server.poll() is not None:
            print(f"[takeover] student server died rc={server.poll()}", flush=True)
            rc = 3
        return rc
    finally:
        sg.terminate([server], grace=60)
        print(f"[takeover] student node: shm cleaned {len(sg.clean_shm(t_start))} file(s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
