#!/usr/bin/env python3
"""Local change watcher for the Jupiter and LUMI cluster monitors.

Polls the status files written on the login nodes every INTERVAL seconds.
It keeps a baseline, writes a small history, and exits (so a background task
notification wakes the agent) as soon as job/pool/alert state changes.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

JUP_STATUS = "/e/scratch/e-sta-openeurollm/poeppel1/pool_state/jupiter_cluster_status.txt"
LUMI_STATUS = "/scratch/project_465002530/poppelko_serve/lumi_datagen_status.txt"
SMOKE_DIR = "/e/scratch/e-sta-openeurollm/poeppel1/posttrain_tests"
SMOKE_CMD = ("for d in " + SMOKE_DIR + "/ds41_smoke*; do "
             "[ -d \"$d\" ] || continue; "
             "printf 'smoke=%s summary=%s log=%s\\n' \"$(basename \"$d\")\" "
             "\"$([ -f \"$d/summary.json\" ] && echo yes || echo no)\" "
             "\"$([ -f \"$d/server.log\" ] && echo yes || echo no)\"; done")


def _sh(argv: list[str], timeout: int = 45) -> str:
    try:
        r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return r.stdout if r.returncode == 0 else ""
    except Exception:
        return ""


def _pool_signature(line: str) -> str:
    """Normalize a pool line, dropping heartbeat ages, ledger timestamps, and monitor pids."""
    name = ""
    hosts = ""
    for part in line.split():
        if part.startswith("pool="):
            name = part
        elif part.startswith("hosts="):
            hosts = part[6:]
    norm = []
    for item in hosts.split(","):
        if not item:
            continue
        h, _, st = item.partition(":")
        toks = st.split()
        state = toks[0] if toks else "unknown"
        if state == "busy" and len(toks) > 1:
            state = "busy:" + toks[1]
        norm.append(f"{h}:{state}")
    return name + " hosts=" + ",".join(norm)


def _jupiter_healthy(jtxt: str) -> bool:
    """True only when the status file was written from a successful squeue call."""
    for ln in jtxt.splitlines():
        if ln.startswith("time="):
            return "squeue_rc=0" in ln.split()
    return False


def _signature(jtxt: str, ltxt: str) -> dict:
    j = {"jobs": [], "pools": [], "recent": [], "smoke": []}
    for ln in jtxt.splitlines():
        if ln.startswith("job="):
            parts = ln[4:].split("|")
            if len(parts) >= 4:
                j["jobs"].append(parts[0] + ":" + parts[2] + ":" + parts[3])
        elif ln.startswith("pool="):
            j["pools"].append(_pool_signature(ln))
        elif ln.startswith("recent="):
            j["recent"].append(ln)
        elif ln.startswith("smoke="):
            j["smoke"].append(ln)
    j["jobs"].sort()
    j["pools"].sort()
    j["recent"].sort()
    j["smoke"].sort()
    l = {}
    for ln in ltxt.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            if k in ("pk_synth_running", "pk_synth_pending", "client_transport_failures_2h",
                     "server_error_logs_2h", "alerts", "segments_done"):
                l[k] = v
    return {"jupiter": j, "lumi": l}


def _diff(old: dict, new: dict) -> list[str]:
    changes = []
    for key in ("jupiter", "lumi"):
        if old.get(key) != new.get(key):
            if isinstance(new.get(key), dict):
                for sub in new[key]:
                    if old.get(key, {}).get(sub) != new[key][sub]:
                        changes.append(f"{key}.{sub}: {old.get(key, {}).get(sub)!r} -> {new[key][sub]!r}")
            else:
                changes.append(f"{key}: {old.get(key)!r} -> {new.get(key)!r}")
    return changes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=60)
    ap.add_argument("--max-hours", type=float, default=12.0)
    ap.add_argument("--jupiter-ssh", default="/tmp/jm")
    ap.add_argument("--lumi-ssh", default="lumi")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--persistent", action="store_true",
                    help="do not exit on state changes; keep a 12 h process and log changes")
    ap.add_argument("--change-log", default="/tmp/cluster_watch_changes.log")
    args = ap.parse_args()
    deadline = time.time() + args.max_hours * 3600
    baseline = None
    failures = 0
    history = Path("/tmp/cluster_watch_history.jsonl")
    while time.time() < deadline:
        jtxt = _sh([args.jupiter_ssh, "cat " + JUP_STATUS + "; " + SMOKE_CMD])
        ltxt = _sh(["ssh", "-o", "ConnectTimeout=15", args.lumi_ssh, "cat " + LUMI_STATUS])
        raw_ok = bool(jtxt) and bool(ltxt)
        if not raw_ok:
            failures += 1
            if failures >= 10:
                print(f"cluster watcher: status fetch failed 10 times (jupiter={bool(jtxt)} lumi={bool(ltxt)})", flush=True)
                return 1
        else:
            failures = 0
        jup_ok = raw_ok and _jupiter_healthy(jtxt)
        if not jup_ok:
            # The login-node monitor can briefly record squeue_rc=1 (e.g. squeue timeout).
            # Wait for the next healthy snapshot instead of treating it as an empty cluster.
            if args.once:
                return 1
            time.sleep(args.interval)
            continue
        sig = _signature(jtxt, ltxt)
        with history.open("a") as fh:
            fh.write(json.dumps({"t": time.time(), "sig": sig}, separators=(",", ":")) + "\n")
        if baseline is None:
            baseline = sig
            print(f"cluster watcher baseline: jupiter_jobs={len(sig['jupiter']['jobs'])} "
                  f"lumi={sig['lumi']}", flush=True)
        else:
            changes = _diff(baseline, sig)
            if changes:
                msg = "cluster state change detected:\n" + "\n".join(changes[:40])
                print(msg, flush=True)
                with open(args.change_log, "a") as fh:
                    fh.write(json.dumps({"t": time.time(), "changes": changes}, separators=(",", ":")) + "\n")
                if not args.persistent:
                    return 0
                baseline = sig
        if args.once:
            return 0
        time.sleep(args.interval)
    print("cluster watcher: max runtime reached", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
