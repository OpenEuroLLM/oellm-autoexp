#!/usr/bin/env python3
"""LUMI generation health/progress monitor (runs on the LUMI login node).

Every interval it writes $B/lumi_datagen_status.txt and appends a JSON line to
$B/lumi_datagen_history.jsonl: queued/running jobs, output shard bytes, recent
client transport failures, server error logs, finished segment summaries and
autopilot/monitor process state. It only observes; it never changes Slurm jobs.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

B = Path(os.environ.get("LUMI_B", "/scratch/project_465002530/poppelko_serve"))
OUT = B / "out" / "cool2t_v1"
STATUS = B / "lumi_datagen_status.txt"
LOG = B / "lumi_datagen_monitor.log"
HIST = B / "lumi_datagen_history.jsonl"
INTERVAL = int(os.environ.get("DATAGEN_MONITOR_INTERVAL_S", "300"))
LOOKBACK_S = int(os.environ.get("DATAGEN_MONITOR_LOOKBACK_S", "7200"))


def _run(argv: list[str], timeout: int = 30) -> tuple[int, str]:
    import subprocess
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except Exception as exc:  # noqa: BLE001
        return 1, repr(exc)


def collect(now: float | None = None) -> dict:
    now = time.time() if now is None else now
    rc, sq = _run(["squeue", "-u", os.environ.get("USER", "poppelko"), "-h", "-t", "PENDING,RUNNING",
                   "-o", "%i|%j|%T|%D|%Q|%M|%R"])
    running = pending = 0
    other_running = 0
    pk_jobs = []
    if rc == 0:
        for line in sq.splitlines():
            parts = line.strip().split("|")
            if len(parts) < 7:
                continue
            jid, name, state, nodes, prio, elapsed, reason = parts[:7]
            if state == "RUNNING":
                running += 1
            elif state == "PENDING":
                pending += 1
            if name.startswith("pk_synth"):
                pk_jobs.append({"id": jid, "name": name, "state": state, "nodes": nodes,
                                "priority": prio, "elapsed": elapsed, "reason": reason})
            elif state == "RUNNING":
                other_running += 1
    pk_running = sum(1 for j in pk_jobs if j["state"] == "RUNNING")
    pk_pending = sum(1 for j in pk_jobs if j["state"] == "PENDING")

    total_bytes = 0
    n_files = 0
    latest_write = 0.0
    for p in OUT.glob("*/shards/*/*.jsonl"):
        if p.name.startswith("_"):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        n_files += 1
        total_bytes += st.st_size
        latest_write = max(latest_write, st.st_mtime)

    transport_fail = 0
    recent_client_logs = 0
    cutoff = now - LOOKBACK_S
    for p in (OUT / "_runs" / "lumi" / "logs").glob("*.log"):
        try:
            if p.stat().st_mtime < cutoff:
                continue
        except OSError:
            continue
        recent_client_logs += 1
        try:
            txt = p.read_text(errors="replace")
        except OSError:
            continue
        if "requests in a row got no reply" in txt or "transport" in txt and "exiting" in txt:
            transport_fail += 1

    server_errors = 0
    for p in (B / "logs").glob("synth_*_server.out"):
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_mtime < cutoff:
            continue
        try:
            with p.open("rb") as fh:
                fh.seek(max(0, st.st_size - 65536))
                tail = fh.read().decode("utf-8", "replace")
        except OSError:
            continue
        if ("EngineDeadError" in tail or "died unexpectedly" in tail or "EngineCore encountered a fatal error" in tail
                or "500 Internal Server Error" in tail):
            server_errors += 1

    segments = sorted((OUT / "_runs" / "lumi" / "segments").glob("part*.jsonl"), key=lambda p: p.stat().st_mtime)
    segments_done = len(segments)
    latest_segment = None
    if segments:
        try:
            lines = segments[-1].read_text(errors="replace").splitlines()
            latest_segment = json.loads(lines[-1]) if lines else None
        except (OSError, ValueError):
            latest_segment = None

    def pid_of(pattern: str) -> int | None:
        r, out = _run(["pgrep", "-f", pattern], 10)
        for tok in out.split():
            if tok.isdigit():
                return int(tok)
        return None

    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(now)),
        "pk_synth_running": pk_running,
        "pk_synth_pending": pk_pending,
        "other_running": other_running,
        "pk_jobs": len(pk_jobs),
        "shard_bytes": total_bytes,
        "shard_files": n_files,
        "latest_shard_write": (time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(latest_write))
                               if latest_write else None),
        "recent_client_logs_2h": recent_client_logs,
        "client_transport_failures_2h": transport_fail,
        "server_error_logs_2h": server_errors,
        "segments_done": segments_done,
        "latest_segment": latest_segment,
        "autopilot_pid": pid_of("lumi_fleet_autopilot"),
        "queue_monitor_pid": pid_of("lumi_queue_monitor"),
    }


def render(s: dict) -> str:
    alerts = []
    if s["pk_synth_running"] == 0 and s["pk_synth_pending"] == 0:
        alerts.append("no pk_synth job running or pending")
    if s["pk_synth_running"] > 0 and s["client_transport_failures_2h"] > 0:
        alerts.append(f"{s['client_transport_failures_2h']} client log(s) with transport failures")
    if s["server_error_logs_2h"] > 0:
        alerts.append(f"{s['server_error_logs_2h']} server log(s) with fatal errors")
    if s["autopilot_pid"] is None:
        alerts.append("autopilot not running")
    if s["queue_monitor_pid"] is None:
        alerts.append("queue monitor not running")
    lines = [
        f"time={s['time']}",
        f"pk_synth_running={s['pk_synth_running']} pk_synth_pending={s['pk_synth_pending']} "
        f"other_running={s['other_running']}",
        f"shard_bytes={s['shard_bytes']} ({s['shard_bytes']/1e9:.2f} GB) shard_files={s['shard_files']} "
        f"latest_shard_write={s['latest_shard_write']}",
        f"recent_client_logs_2h={s['recent_client_logs_2h']} "
        f"client_transport_failures_2h={s['client_transport_failures_2h']} "
        f"server_error_logs_2h={s['server_error_logs_2h']}",
        f"segments_done={s['segments_done']} autopilot_pid={s['autopilot_pid']} "
        f"queue_monitor_pid={s['queue_monitor_pid']}",
        "alerts=" + (", ".join(alerts) if alerts else "none"),
    ]
    if s.get("latest_segment"):
        lines.append("latest_segment=" + json.dumps(s["latest_segment"], separators=(",", ":")))
    return "\n".join(lines) + "\n"


def main() -> int:
    if "--once" in os.sys.argv:
        s = collect()
        print(render(s), end="")
        return 0
    print(f"monitor start interval={INTERVAL}s lookback={LOOKBACK_S}s", flush=True)
    last_alert = None
    while True:
        try:
            s = collect()
            tmp = STATUS.with_suffix(".tmp")
            text = render(s)
            tmp.write_text(text)
            os.replace(tmp, STATUS)
            with HIST.open("a") as fh:
                fh.write(json.dumps(s, separators=(",", ":")) + "\n")
            alert_line = next((x for x in text.splitlines() if x.startswith("alerts=")), "")
            if alert_line != "alerts=none" and alert_line != last_alert:
                with LOG.open("a") as fh:
                    fh.write(f"{s['time']} {alert_line}\n")
                last_alert = alert_line
            elif alert_line == "alerts=none":
                last_alert = None
        except Exception as exc:  # noqa: BLE001
            with LOG.open("a") as fh:
                fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} error {type(exc).__name__}: {exc}\n")
        time.sleep(INTERVAL)


if __name__ == "__main__":
    raise SystemExit(main())
