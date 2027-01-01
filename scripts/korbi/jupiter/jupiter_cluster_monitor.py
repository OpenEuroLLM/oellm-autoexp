#!/usr/bin/env python3
"""Jupiter cluster / pool host monitor (runs on the Jupiter login node).

Writes a compact state file and a JSONL history every interval:
user jobs (pending/running), recent sacct completions, pool monitor state and
host states. It only observes; it never changes Slurm jobs.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

BASE = Path(os.environ.get("JUPITER_BASE", "/e/scratch/e-sta-openeurollm/poeppel1"))
POOL_STATE = BASE / "pool_state"
STATUS = POOL_STATE / "jupiter_cluster_status.txt"
HIST = POOL_STATE / "jupiter_cluster_history.jsonl"
LOG = POOL_STATE / "jupiter_cluster_monitor.log"
INTERVAL = int(os.environ.get("JUPITER_MONITOR_INTERVAL_S", "300"))
LOOKBACK_H = int(os.environ.get("JUPITER_MONITOR_LOOKBACK_H", "24"))
USER = os.environ.get("USER", "poeppel1")

POOL_DIRS = [
    BASE / "pools" / "jupiter_pool_posttrain",
    BASE / "pools" / "jupiter_pool_posttrain_ext",
    BASE / "pools" / "jupiter_pool_posttrain_ext_n2",
    BASE / "pools" / "jupiter_pool_posttrain_264",
    BASE / "pools" / "jupiter_pool_quick2h",
    BASE / "pools" / "jupiter_pool_quick30",
    Path("/e/scratch/e-ext-2025e02-108/oellm_32b_dense_b1/pools/oellm32b_b1_relaxed_20261103"),
]


def _run(argv: list[str], timeout: int = 20) -> tuple[int, str]:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except Exception as exc:  # noqa: BLE001
        return 1, repr(exc)


def parse_squeue(text: str) -> list[dict]:
    jobs = []
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) < 9:
            continue
        jid, name, state, nodes, prio, elapsed, reason, start, left = p[:9]
        if not jid.isdigit():
            continue
        jobs.append({
            "id": jid, "name": name, "state": state, "nodes": nodes,
            "priority": prio, "elapsed": elapsed, "reason": reason,
            "start": start, "limited_left": left,
        })
    return jobs


def parse_sacct(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        p = line.strip().split("|")
        if len(p) < 8 or not p[0].split("_")[0].split(".")[0].isdigit():
            continue
        rows.append({"id": p[0], "name": p[1], "state": p[2], "start": p[3],
                     "end": p[4], "elapsed": p[5], "nodes": p[6], "nodelist": p[7]})
    return rows


def pool_state(pool_dir: Path, now: float) -> dict | None:
    if not pool_dir.exists():
        return None
    alive = pool_dir / "monitor.alive"
    info: dict = {"path": str(pool_dir), "name": pool_dir.name}
    try:
        st = alive.stat()
        info["monitor_alive_age_s"] = round(now - st.st_mtime, 1)
    except OSError:
        info["monitor_alive_age_s"] = None
    try:
        info["state"] = json.loads((pool_dir / "state.json").read_text())
    except (OSError, ValueError):
        info["state"] = None
    hosts = []
    hdir = pool_dir / "hosts"
    if hdir.exists():
        for h in sorted(hdir.iterdir()):
            if not h.is_dir():
                continue
            try:
                state = (h / "state").read_text().strip()
            except OSError:
                state = "unknown"
            hosts.append({"host": h.name, "state": state})
    info["hosts"] = hosts
    ledger = pool_dir / "ledger.tsv"
    try:
        lines = ledger.read_text(errors="replace").splitlines()
        info["last_ledger"] = lines[-3:]
    except OSError:
        info["last_ledger"] = []
    return info


def collect(now: float | None = None) -> dict:
    now = time.time() if now is None else now
    rc, out = _run(["squeue", "-u", USER, "-h", "-t", "PENDING,RUNNING",
                    "-o", "%i|%j|%T|%D|%Q|%M|%R|%S|%L"])
    jobs = parse_squeue(out) if rc == 0 else []
    rc2, out2 = _run(["sacct", "-u", USER, "-X", "-n", "-S", f"now-{LOOKBACK_H}hours",
                      "-o", "JobID,JobName,State,Start,End,Elapsed,AllocNodes,NodeList"], timeout=30)
    recent = parse_sacct(out2) if rc2 == 0 else []
    pools = [p for p in (pool_state(d, now) for d in POOL_DIRS) if p]
    monitors = []
    rc3, m = _run(["pgrep", "-af", "monitor_autoexp.py|jupiter_queue_monitor.sh|jupiter_alloc_watch.sh"])
    if rc3 == 0:
        monitors = [x for x in m.splitlines() if x.strip()][:20]
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "pending": sum(1 for j in jobs if j["state"] == "PENDING"),
        "running": sum(1 for j in jobs if j["state"] == "RUNNING"),
        "jobs": jobs,
        "recent_sacct": recent[-20:],
        "pools": pools,
        "monitors": monitors,
        "squeue_rc": rc,
        "sacct_rc": rc2,
    }


def render(s: dict) -> str:
    lines = [
        f"time={s['time']} pending={s['pending']} running={s['running']} "
        f"squeue_rc={s['squeue_rc']} sacct_rc={s['sacct_rc']}",
    ]
    for j in s["jobs"]:
        lines.append("job=" + "|".join(str(j[k]) for k in (
            "id", "name", "state", "nodes", "priority", "elapsed", "reason", "start", "limited_left")))
    for p in s["pools"]:
        states = ",".join(f"{h['host']}:{h['state']}" for h in p["hosts"]) or "-"
        alive = p["monitor_alive_age_s"]
        lines.append(f"pool={p['name']} monitor_age_s={alive} hosts={states}")
        for row in p.get("last_ledger", [])[-1:]:
            lines.append(f"ledger={p['name']}|{row}")
    for r in s["recent_sacct"][-8:]:
        lines.append("recent=" + "|".join(str(r[k]) for k in (
            "id", "name", "state", "start", "end", "elapsed", "nodes")))
    for m in s["monitors"]:
        lines.append("monitor=" + m)
    return "\n".join(lines) + "\n"


def main() -> int:
    if "--once" in os.sys.argv:
        print(render(collect()), end="")
        return 0
    print(f"jupiter monitor start interval={INTERVAL}s", flush=True)
    while True:
        try:
            s = collect()
            tmp = STATUS.with_suffix(".tmp")
            tmp.write_text(render(s))
            os.replace(tmp, STATUS)
            with HIST.open("a") as fh:
                fh.write(json.dumps(s, separators=(",", ":")) + "\n")
            if s["squeue_rc"] != 0 or s["sacct_rc"] != 0:
                with LOG.open("a") as fh:
                    fh.write(f"{s['time']} error squeue_rc={s['squeue_rc']} sacct_rc={s['sacct_rc']}\n")
        except Exception as exc:  # noqa: BLE001
            with LOG.open("a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} error {type(exc).__name__}: {exc}\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
