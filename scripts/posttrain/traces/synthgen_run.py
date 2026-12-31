#!/usr/bin/env python3
"""Segmented, resumable mass generation with a self-hosted teacher, as a LOW-PRIORITY pool run on the
buffer nodes of the main training run (docs/nucleus_hybrid_posttraining/synthgen_mn5.md).

    # inside a pool step on 2 nodes (one task per node; rank 0 serves + runs the clients, rank 1 is headless)
    python scripts/posttrain/traces/synthgen_run.py --plan config/posttrain/traces/synthgen_tranche1.yaml --part A
    # plan only (no server, no pool): the per-task commands and remaining counts
    python scripts/posttrain/traces/synthgen_run.py --plan ... --part A --dry-run
    # guard + yield around any other pool command (teacher benches): exits 0 without running it when misplaced
    python scripts/posttrain/traces/synthgen_run.py --wrap -- python pool_teacher.py bench ...

Serving reuses pool_teacher.py (teachers.yaml ``serve:`` block, DP x EP, optional DSpark). This script adds what a
long-running job on the main run's spare nodes needs:

* **Placement guard** (``--placement``, default ``excluded_only``). ``excluded_only``: every node of the step must
  be on the pool's / host's exclusion lists (the nodes the main run never takes). The pool places a
  ``USE_EXCLUDED_NODES`` run on excluded nodes first but spills onto healthy ones when too few are free; such a
  placement exits at once (rc 0), before anything starts. ``yield_only`` (the 2T cooldown fleet while the main run
  trains on 128 nodes of a 264-node host, cooldown_2t_plan.md §4): healthy non-excluded nodes are allowed, so the
  run relies on the yield alone -- it does not start while ANY run of priority >= ``--yield-priority`` is queued
  unassigned (no wait threshold at start) or a host control / own stop marker exists, and while running it yields
  exactly as below. Set it only when the main run cannot need these nodes (shrunk host / 128-node segment).
* **Yield.** Every ``--poll-s`` rank 0 checks the pool: a run with ``priority >= --yield-priority`` (the main run
  is enqueued at 150+) that has been queued without an assignment for ``--yield-wait-s``, a stop / preempt marker
  of this run, or a host control marker (exit / signal / freeze) ends the segment gracefully.
* **Segments.** The clients stop at ``--segment-s``; outputs are append-only and every client skips the ids it
  already has, so the next segment continues where this one stopped.
* **Serve profile** (``--serve-profile NAME``): the teacher's ``serve.profiles[NAME]`` (teachers.yaml) -- engine
  flags replacing the defaults (the DSpark memory budget) and the teacher's own, server env, and ``client_env`` for
  every generation client (e.g. ``OELLM_DP_AFFINITY_RANKS=8``: session affinity over the DP engines,
  traces/client.py). Empty = the wave-1 behaviour.
* **Clean exit** on every rank: engine processes terminated, our own /dev/shm files of this segment removed (a
  leftover 150-200 GB /dev/shm broke the main run's NCCL init on 2026-12-07), a ``done`` marker for the peers.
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
sys.path.insert(0, str(HERE))
import pool_teacher as pt  # noqa: E402

ROOT = pt.ROOT
STOP = threading.Event()
STOP_WHY: list[str] = []


def stop(why: str) -> None:
    if not STOP.is_set():
        STOP_WHY.append(why)
        print(f"[synthgen] stop: {why}", flush=True)
    STOP.set()


# ------------------------------------------------------------------------------------------------ pool checks

def _read(p: Path) -> str:
    try:
        return p.read_text()
    except OSError:
        return ""


def _expand(entries: str) -> set[str]:
    """Node names of an exclusion file (one or more per line, comma / space separated, may hold ranges)."""
    out: set[str] = set()
    text = " ".join(line.split("#", 1)[0] for line in entries.splitlines())   # comments are not nodes
    for tok in text.replace(",", " ").split():
        if "[" in tok:
            r = subprocess.run(["scontrol", "show", "hostnames", tok], capture_output=True, text=True)
            out |= set(r.stdout.split())
        else:
            out.add(tok)
    return out


def excluded_nodes(pool_dir: Path, host: str) -> set[str]:
    hd = pool_dir / "hosts" / host
    return _expand(_read(pool_dir / "exclude_nodes") + " " + _read(hd / "exclude_nodes") + " " +
                   _read(hd / "dead_nodes"))


def placement_ok(nodes: list[str], excluded: set[str]) -> list[str]:
    """The step's nodes the main run could use (empty = the placement is safe)."""
    return [n for n in nodes if n not in excluded]


def waiting_priority_runs(pool_dir: Path, own_rid: str, floor: int, min_wait_s: float,
                          now: float | None = None, recent_s: float = 3 * 86400) -> list[str]:
    """Runs of priority >= floor that are queued (no assignment, no rc, not cancelled) for >= min_wait_s."""
    now = time.time() if now is None else now
    runs = pool_dir / "runs"
    out = []
    try:
        dirs = list(os.scandir(runs))
    except OSError:
        return out
    for d in dirs:
        if d.name == own_rid or not d.is_dir():
            continue
        try:
            if now - d.stat().st_mtime > recent_s:
                continue
        except OSError:
            continue
        rd = Path(d.path)
        if (rd / "assigned").exists() or (rd / "rc").exists() or (rd / "cancel").exists():
            continue
        try:
            info = json.loads(_read(rd / "run.json") or "{}")
        except json.JSONDecodeError:
            continue
        if int(info.get("priority") or 0) < floor:
            continue
        since = float(info.get("submitted_ts") or info.get("enqueued_ts") or now)
        if now - since >= min_wait_s:
            out.append(f"{d.name} (prio {info.get('priority')}, {info.get('name')}, queued {now - since:.0f}s)")
    return out


def host_control(pool_dir: Path, host: str) -> list[str]:
    ctl = pool_dir / "hosts" / host / "control"
    return [m for m in ("exit", "signal", "freeze") if (ctl / m).exists()]


def own_markers(pool_dir: Path, rid: str) -> list[str]:
    rd = pool_dir / "runs" / rid
    return [m for m in ("stop", "preempt") if (rd / m).exists()]


def yield_reasons(pool_dir: Path, host: str, rid: str, floor: int, wait_s: float) -> list[str]:
    return (own_markers(pool_dir, rid) + [f"host control {m}" for m in host_control(pool_dir, host)] +
            [f"waiting run {w}" for w in waiting_priority_runs(pool_dir, rid, floor, wait_s)])


PLACEMENTS = ("excluded_only", "yield_only")


def start_check(mode: str, nodes: list[str], pool_dir: Path, host: str, rid: str, floor: int,
                wait_s: float) -> list[str]:
    """Reasons NOT to start (empty = start). ``excluded_only``: a node the main run could use, or a yield reason.
    ``yield_only``: no node check, but a stricter start: any queued run of priority >= floor (wait 0), a host
    control marker or our own stop / preempt marker."""
    if mode not in PLACEMENTS:
        return [f"unknown placement mode {mode!r} (one of {PLACEMENTS})"]
    if mode == "excluded_only":
        bad = placement_ok(nodes, excluded_nodes(pool_dir, host))
        if bad:
            return [f"placed on nodes the main run may need: {bad}"]
        return yield_reasons(pool_dir, host, rid, floor, wait_s)
    return yield_reasons(pool_dir, host, rid, floor, 0.0)


# ------------------------------------------------------------------------------------------------ plan

def _csv(text: str | None) -> list[str]:
    return [x.strip() for x in (text or "").split(",") if x.strip()]


def parse_weights(text: str | None) -> dict[str, float]:
    """``--weights chat=16.5,bridge_spec=32`` -> {task: weight} (task = the plan's task name, not a shard)."""
    out: dict[str, float] = {}
    for kv in _csv(text):
        k, sep, v = kv.partition("=")
        if not sep or not k.strip():
            raise SystemExit(f"--weights: {kv!r} is not task=weight")
        try:
            out[k.strip()] = float(v)
        except ValueError:
            raise SystemExit(f"--weights: {kv!r}: weight is not a number") from None
        if out[k.strip()] <= 0:
            raise SystemExit(f"--weights: {kv!r}: weight must be > 0")
    return out


def select_tasks(tp, tasks: list[str] = (), tags: list[str] = ()) -> list[str]:
    """Names of the typed plan's tasks this run serves: all, or those named in ``tasks`` and / or carrying one of
    ``tags`` (union). The plan itself is unchanged: task seeds, item shards, shard targets and out paths depend only
    on the task (name, source, target), so a run of a subset writes exactly what the full plan would, and a later
    run with more tasks resumes the same files (the fleet splits one shard part over several servers this way)."""
    names = [t.name for t in tp.tasks]
    unknown = sorted(set(tasks) - set(names))
    if unknown:
        raise SystemExit(f"--tasks: {unknown} not in the plan (tasks: {', '.join(names)})")
    if not tasks and not tags:
        return names
    return [t.name for t in tp.tasks if t.name in set(tasks) or set(t.tags) & set(tags)]


def load_plan(path: str, part: str, tasks: list[str] = (), tags: list[str] = (),
              weights: dict[str, float] | None = None) -> tuple[dict, list[dict]]:
    """The plan and the tasks of ``part``. A TYPED plan (oellm_autoexp/synthgen, config/posttrain/synthgen/) is
    parsed and validated by the package; its tasks become dicts with the same keys plus ``_typed`` (the TaskConfig),
    and out_path / task_argv / wrap delegate to it. The pre-unification format stays as it was.

    Typed plans only: ``tasks`` / ``tags`` keep a subset of the plan's tasks (:func:`select_tasks`, after the whole
    plan validated); ``weights`` overrides the concurrency weight of named tasks (driver side only: the weight
    splits this server's concurrency and never reaches the client or the records)."""
    import yaml

    plan = yaml.safe_load(Path(path).read_text())
    if "sources" in plan or any(isinstance(t, dict) and "generator" in t for t in plan.get("tasks") or []):
        sys.path.insert(0, str(ROOT))
        from oellm_autoexp.synthgen import plan as sp

        tp = sp.load_plan(path)
        errors, _warnings = sp.validate_plan(tp, ROOT / "config/posttrain/anneal_groups_v1.yaml")
        if errors:
            raise SystemExit(f"plan {path} does not validate: {errors}")
        keep = set(select_tasks(tp, list(tasks), list(tags)))
        weights = dict(weights or {})
        unknown = sorted(set(weights) - keep)
        if unknown:
            raise SystemExit(f"--weights: {unknown} are not tasks of this run ({', '.join(sorted(keep))})")
        tp.tasks = [t for t in tp.tasks if t.name in keep]
        plan = {"out_root": tp.out_root, "concurrency": tp.concurrency, "_typed": tp, "_path": str(path)}
        tasks = [{"name": t.name, "part": t.part, "target": t.target,
                  "weight": weights.get(t.shard_of or t.name, t.weight), "runner": sp.runner_of(t),
                  "_typed": t} for t in sp.part_tasks(tp, part)]
    else:
        if tasks or tags or weights:
            raise SystemExit("--tasks / --tags / --weights need a typed plan (config/posttrain/synthgen/)")
        tasks = [t for t in plan["tasks"] if str(t.get("part")) == part]
    if not tasks:
        raise SystemExit(f"no task of part {part} in {path}")
    return plan, tasks


PLACEMENT_FILE = "config/posttrain/synthgen/placement.yaml"
SITES = ("mn5", "lumi", "any")


def placement_of(placement_path: Path, plan_key: str) -> tuple[str, dict] | None:
    """(default site, {site: {task: "all" | [parts]}}) of ``plan_key`` in placement.yaml, or None when the file or
    the plan's entry is missing (no constraint)."""
    import yaml

    try:
        doc = yaml.safe_load(Path(placement_path).read_text()) or {}
    except OSError:
        return None
    entry = (doc.get("plans") or {}).get(plan_key)
    if entry is None:
        return None
    return str(entry.get("default", "mn5")), dict(entry.get("sites") or {})


def task_site(task: str, part: str, default: str, sites: dict) -> str:
    """The site that owns ``task`` x ``part`` (a task listed under a site with "all" or with the part)."""
    for site, tasks in sites.items():
        owned = (tasks or {}).get(task)
        if owned == "all" or (isinstance(owned, list) and part in owned):
            return site
    return default


def apply_placement(tasks: list[dict], site: str, plan_key: str,
                    placement_path: Path | None = None) -> tuple[list[dict], list[str]]:
    """Keep the tasks this site owns (placement.yaml); ``site="any"`` keeps all (smoke runs with their own out_root).
    Returns (kept, skipped names)."""
    if site == "any":
        return tasks, []
    pl = placement_of(placement_path or ROOT / PLACEMENT_FILE, plan_key)
    if pl is None:
        return tasks, []
    default, sites = pl
    kept, skipped = [], []
    for t in tasks:
        typed = t.get("_typed")
        base = (getattr(typed, "shard_of", None) if typed is not None else None) or str(t["name"]).split(".")[0]
        owner = task_site(base, str(t.get("part")), default, sites)
        (kept if owner == site else skipped).append(t if owner == site else f"{t['name']}@{owner}")
    return kept, skipped


def plan_key_of(plan_path: str) -> str:
    """placement.yaml key of a plan: its path relative to the repo (an outside path is its own key)."""
    p = Path(plan_path).resolve()
    try:
        return str(p.relative_to(ROOT.resolve()))
    except ValueError:
        return str(plan_path)


def _items(task: dict, plan: dict) -> str | None:
    it = task.get("items")
    return it.format(**plan.get("items", {})) if it else None


def count_records(path: Path, key: str = "id") -> int:
    """Attempted items in an append-only output (distinct ids; a truncated last line is ignored)."""
    if not path.exists():
        return 0
    ids = set()
    with path.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            ids.add(r.get(key) or r.get("item_id") or r.get("id"))
    return len(ids)


def out_path(plan: dict, task: dict) -> Path:
    if "_typed" in task:
        from oellm_autoexp.synthgen import plan as sp

        return sp.out_path(plan["_typed"], task["_typed"])
    return Path(plan["out_root"]) / task["name"] / f"{task['gen']}.jsonl"


def task_argv(plan: dict, task: dict, url: str, conc: int, remaining: int, teacher: str, seed: int) -> list[str]:
    """The client command of one task (runs on the head node). A typed task: the generator builds it (its own
    teacher and task seed; ``teacher`` / ``seed`` here only apply to the pre-unification format)."""
    if "_typed" in task:
        from oellm_autoexp.synthgen import plan as sp

        return sp.task_argv(plan["_typed"], task["_typed"], url=url, concurrency=conc, remaining=remaining,
                            plan_path=plan["_path"])
    out = str(out_path(plan, task))
    items = _items(task, plan)
    if task["runner"] in ("synth", "synth_container"):
        argv = ["scripts/posttrain/traces/synth_data.py", "run", "--config", "config/posttrain/traces/synth_v0.yaml",
                "--teacher", teacher, "--aux-teacher", f"{teacher}_nothink", "--url", f"{url}/v1",
                "--gen", task["gen"], "--n", str(remaining), "--concurrency", str(conc), "--shuffle",
                "--seed", str(seed), "--out", out]
        if items:
            argv += ["--items", items]
        if task.get("kwargs"):
            argv += ["--kwargs", json.dumps(task["kwargs"], separators=(",", ":"))]
        return argv
    if task["runner"] == "tool":
        return ["scripts/posttrain/traces/tool_traces.py", "run", "--gen", task["gen"], "--items", items,
                "--out", out, "--config",
                os.environ.get("OELLM_TOOL_CONFIG", "config/posttrain/traces/tool_traces_v0.yaml"),
                "--teachers", "config/posttrain/traces/teachers.yaml", "--teacher", teacher,
                "--url", f"{teacher}={url}/v1", "--judge-url", f"{url}/v1", "--judge-model", "teacher",
                "--concurrency", str(conc), "--limit", str(remaining), "--seed", str(seed),
                "--workspace-root", f"/tmp/synthgen_ws_{task['name']}"]
    raise SystemExit(f"unknown runner {task['runner']}")


CLIENT_ENV: dict[str, str] = {}   # the serve profile's client_env (set in main)


def client_env() -> dict:
    env = dict(os.environ)
    env.update(CLIENT_ENV)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(pt.IFDEPS / "pylibs")])
    env.setdefault("OELLM_LID_MODEL", str(pt.IFDEPS / "lid.176.ftz"))
    env.setdefault("NLTK_DATA", str(pt.IFDEPS / "nltk_data"))
    env.setdefault("OELLM_NLTK_DATA", str(pt.IFDEPS / "nltk_data"))
    env.setdefault("OELLM_PI_NODE", str(pt.HYBRID_ENV / "pi_node/bin/node"))
    env.setdefault("OELLM_PI_ROOT", str(pt.HYBRID_ENV / "pi_node/lib/node_modules/@earendil-works/pi-coding-agent"))
    if "OELLM_PI_PLUGINS" not in env:
        cand = Path(env["OELLM_PI_NODE"]).parents[1] / "lib" / "pi_plugins"
        if cand.is_dir():
            env["OELLM_PI_PLUGINS"] = str(cand)
    return env


def wrap(task: dict, argv: list[str], site: str = "mn5") -> list[str]:
    """synth: the autoexp env (as pool_teacher's generate); tool / sandboxed: the training image (bwrap, pandas).

    On the lumi site the tool runner is a plain host client (tool_traces.py itself starts the apptainer sandbox for
    pi), so it uses the same interpreter as the synth clients instead of the MN5 training image.
    """
    if task["runner"] == "synth":
        return [str(pt.PY), *argv]
    runtime_site = site if site != "any" else os.environ.get("SYNTHGEN_SITE", "mn5")
    if runtime_site == "lumi":
        if task["runner"] == "tool":
            return [str(pt.PY), *argv]
        raise SystemExit(f"runner {task['runner']!r} is not supported on site lumi")
    sing = pt.pick_singularity() or "singularity"
    env = client_env()
    keep = ["PYTHONPATH", "OELLM_LID_MODEL", "NLTK_DATA", "OELLM_NLTK_DATA", "OELLM_PI_NODE", "OELLM_PI_ROOT",
            "OELLM_PI_PLUGINS", *sorted(CLIENT_ENV)]
    return [sing, "exec", "-B", "/gpfs", str(pt.SIF), "env", *[f"{k}={env[k]}" for k in keep if k in env],
            "python3", *argv]


def split_concurrency(tasks: list[dict], total: int) -> dict[str, int]:
    w = sum(float(t.get("weight", 1)) for t in tasks) or 1.0
    return {t["name"]: max(4, int(total * float(t.get("weight", 1)) / w)) for t in tasks}


# ------------------------------------------------------------------------------------------------ run

def clean_shm(since: float) -> list[str]:
    """Remove our own /dev/shm files created during this segment (vLLM / Engram pinned buffers)."""
    gone = []
    uid = os.getuid()
    for p in Path("/dev/shm").glob("*"):
        try:
            st = p.lstat()
            if st.st_uid == uid and st.st_mtime >= since - 60 and p.is_file():
                p.unlink()
                gone.append(p.name)
        except OSError:
            pass
    return gone


def terminate(procs: list[subprocess.Popen], grace: float = 30.0) -> None:
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                p.terminate()
    t0 = time.time()
    while time.time() - t0 < grace and any(p.poll() is None for p in procs):
        time.sleep(1)
    for p in procs:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                p.kill()


def run_clients(plan: dict, tasks: list[dict], url: str, a, deadline: float, ctx: dict) -> dict:
    conc = split_concurrency(tasks, int(a.concurrency or plan.get("concurrency", 384)))
    logs = Path(a.state_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    procs, summary = {}, {}
    for t in tasks:
        out = out_path(plan, t)
        out.parent.mkdir(parents=True, exist_ok=True)
        done = count_records(out)
        remaining = int(t["target"]) - done
        summary[t["name"]] = {"done_before": done, "target": int(t["target"]), "concurrency": conc[t["name"]]}
        if remaining <= 0:
            continue
        argv = wrap(t, task_argv(plan, t, url, conc[t["name"]], remaining, a.teacher, a.seed),
                    site=getattr(a, "site", "mn5"))
        log = open(logs / f"{t['name']}.{ctx['tag']}.log", "a")
        print(f"[synthgen] {t['name']}: {done}/{t['target']} done, +{remaining} at concurrency {conc[t['name']]}",
              flush=True)
        procs[t["name"]] = subprocess.Popen(argv, cwd=str(ROOT), env=client_env(), stdout=log,
                                            stderr=subprocess.STDOUT, start_new_session=True)
    while procs and not STOP.is_set():
        if all(p.poll() is not None for p in procs.values()):
            break
        if time.time() >= deadline:
            stop("segment deadline")
            break
        STOP.wait(15)
    terminate(list(procs.values()))
    for t in tasks:
        s = summary[t["name"]]
        s["done_after"] = count_records(out_path(plan, t))
        p = procs.get(t["name"])
        s["rc"] = None if p is None else p.returncode
    return summary


def watcher(pool_dir: Path, host: str, rid: str, a) -> None:
    while not STOP.is_set():
        why = yield_reasons(pool_dir, host, rid, a.yield_priority, a.yield_wait_s)
        if why:
            stop("yield: " + "; ".join(why))
            return
        STOP.wait(a.poll_s)


def allocation_end_ts(job_id: str | None = None) -> float | None:
    """End time of the host's Slurm allocation (the pool step dies with it), from squeue; None if unknown."""
    job_id = job_id or os.environ.get("SLURM_JOB_ID", "")
    if not job_id:
        return None
    try:
        r = subprocess.run(["squeue", "-h", "-j", job_id, "-o", "%e"], capture_output=True, text=True, timeout=60)
        import datetime as _dt
        return _dt.datetime.strptime(r.stdout.strip().splitlines()[0], "%Y-%m-%dT%H:%M:%S").timestamp()
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def provenance(plan_path: str, a, nodes: list[str], serve: dict) -> dict:
    import hashlib

    stamp = _read(ROOT / "SYNC_STAMP").splitlines()[:1]
    try:
        sha = hashlib.sha256(Path(plan_path).read_bytes()).hexdigest()
    except OSError:
        sha = None
    return {"plan": plan_path, "plan_sha256": sha, "part": a.part, "placement": getattr(a, "placement", None),
            "group": getattr(a, "group", "") or None, "tasks_filter": getattr(a, "tasks", "") or None,
            "teacher": a.teacher, "weights": serve.get("weights"),
            "engine": a.engine, "spec": a.spec, "serve_profile": getattr(a, "serve_profile", "") or None,
            "nodes": nodes, "rid": os.environ.get("AUTOEXP_RUN_ID"),
            "host": os.environ.get("AUTOEXP_POOL_HOST"), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "snapshot": str(ROOT), "sync_stamp": stamp[0] if stamp else None}


def guard_wrap(cmd: list[str], yield_priority: int = 100, yield_wait_s: float = 120, poll_s: float = 60,
               placement: str = "excluded_only") -> int:
    """``--wrap [--placement MODE] -- CMD...``: the placement guard and the yield around any command (teacher
    benches, the older generation config, CPU jobs). A reason not to start (start_check): exit 0 without running
    CMD. While CMD runs, a yield reason or a signal terminates its process group (rc 0)."""
    if not cmd:
        print("[guard] --wrap needs a command", flush=True)
        return 2
    nodes, rank = pt.pool_nodes()
    pool_dir = Path(os.environ.get("AUTOEXP_POOL_DIR", ""))
    host = os.environ.get("AUTOEXP_POOL_HOST", "")
    rid = os.environ.get("AUTOEXP_RUN_ID", "")
    if not (pool_dir.is_dir() and host and rid):
        print("[guard] not inside a pool run (AUTOEXP_POOL_DIR/HOST/RUN_ID unset): refusing", flush=True)
        return 0
    why = start_check(placement, nodes, pool_dir, host, rid, yield_priority, yield_wait_s)
    if why:
        print(f"[guard] not starting ({placement}): {why}", flush=True)
        return 0
    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(s, lambda sig, _f: stop(f"signal {sig}"))
    t0 = time.time()
    print(f"[guard] rank {rank} nodes {nodes} placement {placement}: running {shlex.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True)
    a = argparse.Namespace(yield_priority=yield_priority, yield_wait_s=yield_wait_s, poll_s=poll_s)
    threading.Thread(target=watcher, args=(pool_dir, host, rid, a), daemon=True).start()
    while proc.poll() is None and not STOP.is_set():
        STOP.wait(5)
    if proc.poll() is None:
        terminate([proc], grace=60)
    print(f"[guard] rank {rank}: rc {proc.returncode}, stop {STOP_WHY}, shm cleaned {len(clean_shm(t0))} file(s)",
          flush=True)
    return 0 if STOP_WHY else int(proc.returncode or 0)


DS_EXTRA = "--gpu-memory-utilization 0.96 --max-num-batched-tokens 2048 --max-num-seqs 128"


def resolve_teacher_args(a, plan: dict, serve_block=None) -> None:
    """Fill ``--teacher`` / ``--engine`` / ``--spec`` / ``--extra-args`` left at their defaults: the teacher of the
    part (a typed plan's ``teacher_mix`` fleet or the tasks' generator teacher; ds41flash otherwise), then that
    teacher's ``serve.engine`` / ``serve.spec`` (teachers.yaml). DeepSeek keeps exactly the old defaults (fork,
    dspark5, the DSpark memory budget)."""
    if not a.teacher:
        if "_typed" in plan:
            from oellm_autoexp.synthgen import plan as sp

            a.teacher = sp.part_teacher(plan["_typed"], a.part) or "ds41flash"
        else:
            a.teacher = "ds41flash"
    sb = serve_block if serve_block is not None else _serve_block(a.teacher)
    if a.engine == "auto":
        a.engine = str(sb.get("engine") or "fork")
    if a.spec == "auto":
        a.spec = str(sb["spec"]) if "spec" in sb else ("dspark5" if a.engine == "fork" else "")
    if a.extra_args == "auto":
        a.extra_args = DS_EXTRA if a.engine == "fork" else ""
        a._extra_auto = True   # a serve profile may replace these defaults (serve_extra)


def serve_extra(a, serve: dict) -> tuple[list[str], dict]:
    """(engine flags on top of the teacher's serve.args, the serve profile). Precedence: the auto default (the DSpark
    memory budget) < the profile's args < explicit --extra-args; the Engram override (fork) always applies."""
    prof = pt.serve_profile(serve, getattr(a, "serve_profile", "") or "")
    explicit = shlex.split(a.extra_args or "")
    if getattr(a, "_extra_auto", False):
        extra = pt.profile_flags(explicit, prof["args"])
    else:
        extra = pt.profile_flags([], prof["args"], explicit)
    if a.engram_across_dp and a.engine == "fork":   # DeepSeek's Engram tables: our fork only
        extra += ["--engram-config", json.dumps(pt.ENGRAM_ACROSS_DP, separators=(",", ":"))]
    return extra, prof


def _serve_block(teacher: str) -> dict:
    import yaml

    cfg = yaml.safe_load(pt.TEACHERS_YAML.read_text())
    t = next((x for x in cfg["teachers"] if x["name"] == teacher), None)
    if t is None:
        raise SystemExit(f"teacher {teacher} not in {pt.TEACHERS_YAML}")
    return dict(t.get("serve") or {})


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--wrap"]:
        rest, placement = argv[1:], "excluded_only"
        if rest[:1] == ["--placement"]:
            placement, rest = rest[1], rest[2:]
        elif rest[:1] and rest[0].startswith("--placement="):
            placement, rest = rest[0].split("=", 1)[1], rest[1:]
        if placement not in PLACEMENTS:
            print(f"[guard] unknown --placement {placement!r} (one of {PLACEMENTS})", flush=True)
            return 2
        return guard_wrap(rest[1:] if rest[:1] == ["--"] else rest, placement=placement)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--part", required=True)
    ap.add_argument("--teacher", default="",
                    help="default: the part's teacher (plan teacher_mix / the tasks' generator teacher), else ds41flash")
    ap.add_argument("--engine", default="auto", choices=["auto", *sorted(pt.SETUP)],
                    help="auto: the teacher's serve.engine (teachers.yaml), else fork")
    ap.add_argument("--spec", default="auto", help='"", dspark5, mtp3; auto: serve.spec, else dspark5 on the fork')
    ap.add_argument("--extra-args", default="auto",
                    help="engine flags on top of the teacher's; auto: the DSpark memory budget of teacher_speed_mn5.md "
                    "on the fork, none otherwise")
    ap.add_argument("--serve-profile", default="",
                    help="named serve profile of the teacher (teachers.yaml serve.profiles): engine flags over the "
                    "defaults, server env, client env (DP affinity); '' = none (the wave-1 setting)")
    ap.add_argument("--engram-across-dp", action="store_true", default=True)
    ap.add_argument("--port", type=int, default=8200)
    ap.add_argument("--concurrency", type=int, default=0, help="0 = the plan's")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--segment-s", type=int, default=5 * 3600, help="stop the clients after this (from start)")
    ap.add_argument("--wait-s", type=int, default=5400, help="server start-up limit")
    ap.add_argument("--end-margin-s", type=int, default=600, help="stop this long before the allocation ends")
    ap.add_argument("--yield-priority", type=int, default=100)
    ap.add_argument("--yield-wait-s", type=float, default=120)
    ap.add_argument("--poll-s", type=float, default=60)
    ap.add_argument("--state-dir", default="", help="logs / markers / segment summaries (default <out_root>/_runs)")
    ap.add_argument("--placement", default="excluded_only", choices=PLACEMENTS,
                    help="excluded_only: every node must be excluded (the main run's buffer nodes); yield_only: any "
                    "node, start only when no priority >= --yield-priority run is queued, yield as always (the fleet "
                    "beside a 128-node main run)")
    ap.add_argument("--tasks", default="", help="typed plans: serve only these tasks (comma list of plan task names); "
                    "seeds, items, shard targets and outputs are those of the full plan, so another run can serve the "
                    "other tasks of the same part (the fleet's task groups)")
    ap.add_argument("--tags", default="", help="typed plans: also serve the tasks carrying one of these tags (comma list)")
    ap.add_argument("--weights", default="", help="typed plans: concurrency weights task=w,... (driver only)")
    ap.add_argument("--group", default="", help="label of this run's task group: segment summaries and log tags "
                    "get it, so two runs of the same part do not share a summary file")
    ap.add_argument("--no-guard", action="store_true", help="skip the placement guard and the yield (tests only)")
    ap.add_argument("--url", default="", help="use a running server instead of serving (client test)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--site", default="mn5", choices=SITES,
                    help=f"skip the task x part that {PLACEMENT_FILE} assigns to another site; any = no check (smoke)")
    ap.add_argument("--placement-key", default="",
                    help="the plan's key in placement.yaml (default: its repo-relative path; a LUMI plan copy "
                         "passes the original's)")
    a = ap.parse_args(argv)
    t_start = time.time()
    os.chdir(ROOT)
    plan, tasks = load_plan(a.plan, a.part, _csv(a.tasks), _csv(a.tags), parse_weights(a.weights))
    tasks, skipped = apply_placement(tasks, a.site, a.placement_key or plan_key_of(a.plan))
    if skipped:
        print(f"[synthgen] site {a.site}: skipping {skipped} (placed elsewhere, {PLACEMENT_FILE})", flush=True)
    if not tasks:
        print(f"[synthgen] site {a.site}: no task of part {a.part} is placed here", flush=True)
        return 0
    resolve_teacher_args(a, plan)
    a.state_dir = a.state_dir or str(Path(plan["out_root"]) / "_runs")
    nodes, rank = pt.pool_nodes()
    pool_dir = Path(os.environ.get("AUTOEXP_POOL_DIR", ""))
    host = os.environ.get("AUTOEXP_POOL_HOST", "")
    rid = os.environ.get("AUTOEXP_RUN_ID", "")
    tag = f"{rid or 'norid'}_{os.environ.get('SLURM_JOB_ID', 'nojob')}.{os.environ.get('SLURM_STEP_ID', '0')}"
    if a.group:
        tag = f"{a.group}_{tag}"
    ctx = {"tag": tag, "segment": int(t_start) // 3600}

    if a.dry_run:
        if a.serve_profile:   # the engine flags / client env the profile gives (the server itself is not built)
            sv = pt.apply_layout(pt.teacher_serve(a.teacher), "auto", 2)
            ex, pr = serve_extra(a, sv)
            print(f"# serve profile {a.serve_profile}: extra {shlex.join(ex)}; env {pr['env']}; "
                  f"client_env {pr['client_env']}")
        conc = split_concurrency(tasks, int(a.concurrency or plan.get("concurrency", 384)))
        for t in tasks:
            done = count_records(out_path(plan, t))
            print(f"# {t['name']}: {done}/{t['target']} done")
            print(shlex.join(wrap(t, task_argv(plan, t, "http://HEAD:8200", conc[t["name"]],
                                               max(0, int(t["target"]) - done), a.teacher, a.seed), site=a.site)))
        return 0

    if not a.no_guard:
        if not (pool_dir.is_dir() and host and rid):
            print("[synthgen] not inside a pool run (AUTOEXP_POOL_DIR/HOST/RUN_ID unset): refusing", flush=True)
            return 0
        why = start_check(a.placement, nodes, pool_dir, host, rid, a.yield_priority, a.yield_wait_s)
        if why:
            print(f"[synthgen] not starting ({a.placement}): {why}", flush=True)
            return 0

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1, signal.SIGUSR2):
        signal.signal(s, lambda sig, _f: stop(f"signal {sig}"))
    state = Path(a.state_dir)
    (state / "markers").mkdir(parents=True, exist_ok=True)
    done_marker = state / "markers" / f"{tag}.done"
    serve = pt.apply_layout(pt.teacher_serve(a.teacher), "auto", len(nodes))
    extra, prof = serve_extra(a, serve)
    serve["profile_env"] = prof["env"]
    CLIENT_ENV.clear()
    CLIENT_ENV.update(prof["client_env"])
    print(f"[synthgen] part {a.part} rank {rank}/{len(nodes)} nodes {nodes} placement {a.placement} "
          # --url: a server the caller started on this node (LUMI launcher) -- no stale workers to kill
          f"cleanup {[] if a.url else pt.kill_stale_workers()}",
          flush=True)
    if not a.no_guard:
        threading.Thread(target=watcher, args=(pool_dir, host, rid, a), daemon=True).start()

    engine = None
    try:
        if not a.url:
            sargv = pt.container_argv(a.engine, pt.engine_argv(serve, nodes, rank, a.engine, a.port, a.spec, extra),
                                      weights=str(pt.MODELS / serve["weights"]))
            engine = subprocess.Popen(sargv, env=pt._env(serve), start_new_session=True)
        if rank > 0 and engine is None:
            return 0  # --url: nothing to serve here
        if rank > 0:
            # headless engines: run until rank 0 is done (marker), we are told to stop, or the engine dies
            while not STOP.is_set() and engine.poll() is None and not done_marker.exists():
                STOP.wait(15)
            return 0
        url = a.url or f"http://{nodes[0]}:{a.port}"
        if not a.url:
            while True:  # wait for the server, but give up on a stop / dead engine
                try:
                    with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                if STOP.is_set() or engine.poll() is not None or time.time() - t_start > a.wait_s:
                    print(f"[synthgen] server not up (stop={STOP.is_set()}, rc={engine.poll()})", flush=True)
                    return 0 if STOP.is_set() else 3
                time.sleep(10)
            print(f"[synthgen] server up after {time.time() - t_start:.0f} s at {url}", flush=True)
        deadline = t_start + a.segment_s
        end = allocation_end_ts()
        if end is not None and end - a.end_margin_s < deadline:   # stop cleanly before the host job ends
            deadline = end - a.end_margin_s
            print(f"[synthgen] allocation ends {time.ctime(end)}: clients stop at {time.ctime(deadline)}", flush=True)
        summary = run_clients(plan, tasks, url, a, deadline, ctx)
        rec = {"tag": tag, "start": t_start, "end": time.time(), "why": STOP_WHY, "tasks": summary,
               "provenance": provenance(a.plan, a, nodes, serve)}
        (state / "segments").mkdir(parents=True, exist_ok=True)
        with open(state / "segments" / f"part{a.part}{'.' + a.group if a.group else ''}.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        for t in tasks:  # provenance next to each block's output
            with open(out_path(plan, t).parent / "_provenance.jsonl", "a") as f:
                f.write(json.dumps({"task": t["name"], "tag": tag, **summary[t["name"]],
                                    **rec["provenance"]}) + "\n")
        print(f"[synthgen] segment done: {json.dumps(summary)}", flush=True)
        return 0
    finally:
        if rank == 0:
            done_marker.touch()
        if engine is not None:
            terminate([engine], grace=60)
        print(f"[synthgen] rank {rank}: shm cleaned {len(clean_shm(t_start))} file(s)", flush=True)


if __name__ == "__main__":
    sys.exit(main())
