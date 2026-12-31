#!/usr/bin/env python3
"""LUMI synthetic-data fleet autopilot.

Runs on the LUMI login node. It is a single-instance loop that:
  * reads the fixed LUMI production plan targets and the segment progress files,
  * waits while any pk_synth* job is PENDING/RUNNING,
  * when the fleet is empty, submits one replacement array for all incomplete shards,
  * logs a compact status heartbeat and handles transient squeue/sbatch failures.

It never cancels, requeues, or edits existing Slurm jobs. New submissions only.
"""
import glob
import json
import os
import subprocess
import sys
import time
import traceback

B = "/scratch/project_465002530/poppelko_serve"
PLAN = B + "/plans/cool2t_v1.prod.stable.yaml"
OUT = B + "/out/cool2t_v1"
LOG = B + "/lumi_fleet_autopilot.log"
STATUS = B + "/lumi_fleet_autopilot_status.txt"
TASKS = [
    "chat", "nothink_spec", "bridge_spec", "if_human", "mtif_spec", "if_spec",
    "intent_chat", "levels", "safety_edgy", "safety_unsafe", "longctx",
    "pushback", "premise", "prob_math", "prob_if", "tool_pi",
]
INTERVAL_S = int(os.environ.get("AUTOPILOT_INTERVAL_S", "300"))
DRY = "--dry-run" in sys.argv

sys.path.insert(0, B + "/repo")
from oellm_autoexp.synthgen import plan as sp  # noqa: E402


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(message):
    line = f"{now()} {message}"
    print(line, flush=True)
    try:
        with open(LOG, "a") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def write_status(lines):
    tmp = STATUS + ".tmp"
    with open(tmp, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, STATUS)


def squeue_active():
    r = subprocess.run(
        ["squeue", "-u", "poppelko", "-h", "-t", "PENDING,RUNNING",
         "-o", "%i|%j|%T"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
        timeout=30,
    )
    if r.returncode != 0:
        raise RuntimeError(f"squeue rc={r.returncode}: {r.stderr.strip()[:200]}")
    active = []
    for line in r.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) >= 3 and parts[1].startswith("pk_synth"):
            active.append((parts[0], parts[1], parts[2]))
    return active


def segment_done():
    done = {}
    for path in glob.glob(OUT + "/_runs/lumi/segments/part*.lumi_prod.jsonl"):
        try:
            with open(path, errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    for key, info in (rec.get("tasks") or {}).items():
                        if "." not in key or not isinstance(info, dict):
                            continue
                        task, part = key.rsplit(".", 1)
                        if task not in TASKS:
                            continue
                        val = info.get("done_after")
                        if isinstance(val, (int, float)):
                            done[(task, part)] = max(done.get((task, part), 0), int(val))
        except OSError:
            continue
    return done


def shard_targets(plan, task):
    """Target per shard for one task; pre-sharded pools read _counts.json once."""
    if not task.source:
        return [sp.shard_target(plan, task, k) for k in range(plan.shards)]
    src = sp.presharded(plan, task)
    if src is not None:
        return list(src.shard_targets(int(task.target)))
    return [sp.shard_target(plan, task, k) for k in range(plan.shards)]


def incomplete_parts(plan=None):
    if plan is None:
        plan = sp.load_plan(PLAN)
    tasks = [sp.task_by_name(plan, name) for name in TASKS]
    parts = sp.shard_parts(plan)
    done = segment_done()
    tgt = {task.name: shard_targets(plan, task) for task in tasks}
    missing = []
    progress = []
    for k, part in enumerate(parts):
        incomplete = False
        values = []
        for task in tasks:
            target = int(tgt[task.name][k])
            got = int(done.get((task.name, part), 0))
            values.append((task.name, got, target))
            if got < target:
                incomplete = True
        if incomplete:
            missing.append(part)
            progress.append((part, values))
    return missing, progress


def submit(parts):
    parts_arg = ":".join(parts)
    export = (
        "ALL,MODE=prod,PLAN=config/posttrain/synthgen/cool2t_v1.yaml,"
        f"TASKS={':'.join(TASKS)},PARTS={parts_arg},"
        "SEGMENT_S=36000,CONC=96,EAGER=0,UTIL=0.85,MAXSEQS=128,MAXBT=1024,"
        "MAXLEN=98304,STARTUP_TIMEOUT_S=10800,"
        f"SPEC_CONFIG_FILE={B}/dspark_spec_k5.json,"
        f"CUDAGRAPH_JSON_FILE={B}/dspark_grid_small.json"
    )
    cmd = [
        "sbatch", f"--array=0-{len(parts) - 1}", "--time=12:00:00",
        "--job-name=pk_synth_auto", f"--export={export}",
        f"{B}/synthgen_lumi.sh",
    ]
    if DRY:
        log(f"DRY submit {len(parts)} parts: {parts_arg}")
        return
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                       universal_newlines=True, timeout=60)
    if r.returncode != 0:
        raise RuntimeError(f"sbatch rc={r.returncode}: {r.stderr.strip()[:300]}")
    log(f"submitted {r.stdout.strip()} for {len(parts)} incomplete parts: {parts_arg}")


def step():
    plan = sp.load_plan(PLAN)
    missing, progress = incomplete_parts(plan)
    active = squeue_active()
    total_targets = {t.name: int(t.target) for t in (sp.task_by_name(plan, n) for n in TASKS)}
    status = [
        f"time={now()}",
        f"active_pk_synth={len(active)} ({'; '.join(' '.join(a) for a in active[:8])})",
        f"incomplete_parts={len(missing)}/{int(plan.shards)}",
        "task_targets=" + json.dumps(total_targets),
    ]
    write_status(status)
    log(f"active={len(active)} incomplete_parts={len(missing)}")
    if active:
        return
    if not missing:
        log("all LUMI shards complete")
        return
    submit(missing)


def main():
    while True:
        try:
            step()
        except Exception as exc:
            log(f"ERROR {type(exc).__name__}: {exc}; {traceback.format_exc().splitlines()[-1]}")
        time.sleep(INTERVAL_S)


if __name__ == "__main__":
    main()
