#!/usr/bin/env python3
"""Load test of the offline-web replay proxy: C concurrent clients fetch pages over HTTPS
(CONNECT + TLS with our CA) or plain HTTP, and the latency percentiles and throughput are
printed. The service runs as its own process, as on a rollout node.

    python scripts/posttrain/rl/web/load_test.py --pages 10000 --concurrency 200 --requests 4000
    python scripts/posttrain/rl/web/load_test.py --store /tmp/oellm_rl_web/web.sqlite --ca-dir ... \\
        --proxy http://127.0.0.1:8765          # against a running service / real store

Modes: ``--mode https`` (default: one fresh CONNECT + TLS handshake per request, as a
sandboxed ``curl`` does), ``https-keepalive`` (one tunnel per client, reused), ``http``.
"""

from __future__ import annotations

import argparse
import http.client
import json
import multiprocessing
import os
import random
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.rl.web.netem import OfflineCA  # noqa: E402
from oellm_autoexp.rl.web.service import finalize, health  # noqa: E402
from oellm_autoexp.rl.web.store import Page, PageStore  # noqa: E402

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi "
         "rho sigma tau upsilon phi chi psi omega river mountain city history science").split()


def build_store(path: Path, n: int, seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    store = PageStore(path)
    urls = []

    def pages():
        for i in range(n):
            host = ["en.wikipedia.org", "docs.python.org", "developer.mozilla.org",
                    f"site{i % 50}.example-docs.org"][i % 4]
            url = f"https://{host}/wiki/Page_{i}"
            urls.append(url)
            body = " ".join(rng.choice(WORDS) for _ in range(rng.randint(300, 1500)))
            html = f"<html><head><title>Page {i}</title></head><body><p>{body}</p></body></html>"
            yield Page(url=url, title=f"Page {i}", text=body, html=html, source="loadtest")

    store.put_many(pages())
    store.close()
    finalize(str(path))
    return urls


def _client(args):
    """One process: `threads` concurrent clients, each doing its share of requests."""
    proxy, mode, urls, threads, per_thread, cafile, miss_frac, seed = args
    p = urllib.parse.urlsplit(proxy)
    ctx = ssl.create_default_context(cafile=cafile) if cafile else None
    out: list[tuple[float, int]] = []
    errors: list[str] = []
    lock = threading.Lock()

    def worker(tid):
        rng = random.Random(seed * 1000 + tid)
        conn = None
        tunnel_host = None
        local, local_err = [], []
        for _ in range(per_thread):
            url = rng.choice(urls)
            if rng.random() < miss_frac:
                url = url.replace("/Page_", "/Missing_")
            u = urllib.parse.urlsplit(url)
            t0 = time.perf_counter()
            try:
                if mode == "http":
                    c = http.client.HTTPConnection(p.hostname, p.port, timeout=30)
                    c.request("GET", url.replace("https://", "http://"))
                else:
                    if mode == "https" or conn is None or tunnel_host != u.hostname:
                        if conn is not None:
                            conn.close()
                        conn = http.client.HTTPSConnection(p.hostname, p.port, context=ctx,
                                                           timeout=30)
                        conn.set_tunnel(u.hostname, 443)
                        tunnel_host = u.hostname
                    c = conn
                    c.request("GET", u.path)
                resp = c.getresponse()
                resp.read()
                local.append((time.perf_counter() - t0, resp.status))
                if mode == "http" or mode == "https":
                    c.close()
                    conn = None
            except Exception as exc:  # noqa: BLE001
                local_err.append(repr(exc)[:200])
                conn = None
        with lock:
            out.extend(local)
            errors.extend(local_err)

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out, errors


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", default=None, help="existing finalized store (else synthetic)")
    ap.add_argument("--ca-dir", default=None)
    ap.add_argument("--proxy", default=None, help="running service (else started here)")
    ap.add_argument("--pages", type=int, default=10000)
    ap.add_argument("--concurrency", type=int, default=200)
    ap.add_argument("--requests", type=int, default=4000)
    ap.add_argument("--processes", type=int, default=8, help="client processes")
    ap.add_argument("--mode", choices=["https", "https-keepalive", "http"], default="https")
    ap.add_argument("--miss-frac", type=float, default=0.1, help="share of uncached URLs")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--urls-from-store", type=int, default=20000,
                    help="with --store: sample this many URLs from it")
    args = ap.parse_args(argv)

    work = Path(args.workdir or tempfile.mkdtemp(prefix="netem_load_"))
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.store:
        store = PageStore(args.store, readonly=True)
        rows = store._conn().execute(
            "SELECT url FROM pages WHERE status < 300 ORDER BY id LIMIT ?",
            (args.urls_from_store,)).fetchall()
        urls = [r[0] for r in rows]
        store_path = Path(args.store)
    else:
        store_path = work / "web.sqlite"
        urls = build_store(store_path, args.pages)
    ca_dir = Path(args.ca_dir) if args.ca_dir else work / "netem_ca"
    ca = OfflineCA(ca_dir).ensure()
    print(f"store: {len(urls)} urls ({time.time() - t0:.1f} s)", flush=True)

    proc = None
    proxy = args.proxy
    if proxy is None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        proxy = f"http://127.0.0.1:{port}"
        proc = subprocess.Popen([sys.executable, "-m", "oellm_autoexp.rl.web.service", "serve",
                                 "--store", str(store_path), "--port", str(port), "--readonly",
                                 "--proxy", "--ca-dir", str(ca_dir)],
                                env={**os.environ, "PYTHONPATH": str(ROOT)},
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(300):
            if health(proxy):
                break
            time.sleep(0.1)
    try:
        # warm-up: leaf certificates for every host (first-use cost measured separately)
        hosts = sorted({urllib.parse.urlsplit(u).hostname for u in urls})
        t1 = time.perf_counter()
        _client((proxy, "https", [f"https://{h}/" for h in hosts[:200]], 1, min(200, len(hosts)),
                 str(ca.ca_crt), 0.0, 99))
        warm = time.perf_counter() - t1
        nproc = max(1, min(args.processes, args.concurrency))
        threads = max(1, args.concurrency // nproc)
        per_thread = max(1, args.requests // (nproc * threads))
        jobs = [(proxy, args.mode, urls, threads, per_thread,
                 str(ca.ca_crt) if args.mode != "http" else None, args.miss_frac, i)
                for i in range(nproc)]
        cpu0 = _proc_cpu(proc.pid) if proc else None
        t2 = time.perf_counter()
        with multiprocessing.get_context("fork").Pool(nproc) as pool:
            results = pool.map(_client, jobs)
        wall = time.perf_counter() - t2
        cpu1 = _proc_cpu(proc.pid) if proc else None
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait()
    lat = sorted(x[0] for r in results for x in r[0])
    statuses: dict[int, int] = {}
    for r in results:
        for _, s in r[0]:
            statuses[s] = statuses.get(s, 0) + 1
    errors = [e for r in results for e in r[1]]

    def pct(q):
        return 1000 * lat[min(len(lat) - 1, int(q * len(lat)))] if lat else float("nan")

    report = {
        "mode": args.mode, "urls": len(urls), "concurrency": nproc * threads,
        "requests": len(lat), "errors": len(errors), "statuses": statuses,
        "wall_s": round(wall, 2), "req_per_s": round(len(lat) / wall, 1),
        "latency_ms": {"p50": round(pct(0.5), 1), "p90": round(pct(0.9), 1),
                       "p99": round(pct(0.99), 1), "max": round(1000 * lat[-1], 1) if lat else None},
        "server_cpu_s": round(cpu1 - cpu0, 1) if cpu0 is not None else None,
        "leaf_warmup_s": round(warm, 2), "warmup_hosts": min(200, len(hosts)),
        "error_examples": errors[:3],
    }
    print(json.dumps(report, indent=1))
    return 0 if not errors else 1


def _proc_cpu(pid: int) -> float:
    with open(f"/proc/{pid}/stat") as fh:
        fields = fh.read().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


if __name__ == "__main__":
    sys.exit(main())
