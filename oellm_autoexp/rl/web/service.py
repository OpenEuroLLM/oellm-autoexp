"""Offline web service: one per node, shared by all rollout workers.

    python -m oellm_autoexp.rl.web.service serve --store /local/web.sqlite --port 8765
    python -m oellm_autoexp.rl.web.service ingest --store web.sqlite wiki.jsonl.gz
    python -m oellm_autoexp.rl.web.service finalize --store web.sqlite   # before copying
    python -m oellm_autoexp.rl.web.service stats --store web.sqlite

Endpoints (JSON):
  GET /health
  GET /search?q=...&k=5         -> {"results": [{"url", "title", "snippet"}]}
  GET /fetch?url=...            -> {"url", "title", "text", "status", "cached"}

Replay proxy: with ``--proxy`` the same server also accepts absolute-form proxy requests
(``GET http://host/path``, i.e. ``http_proxy=http://127.0.0.1:8765``) and serves the cached
HTML, or a deterministic "not cached" 404 page. ``CONNECT`` (HTTPS tunnelling) is refused:
TLS cannot be replayed without a MITM CA, so tasks use the ``web_fetch`` tool (which maps
https URLs to the same cache key) instead.

Record-through (workstation with internet only): ``--record`` fetches misses live and stores
them, and answers unrecorded searches from the configured search backend.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .store import Page, PageStore, SearchHit, ingest_jsonl

logger = logging.getLogger(__name__)

NOT_CACHED_STATUS = 404


def not_cached_text(url: str) -> str:
    return (
        f"Error 404: {url} is not available in the offline web cache. "
        "The page may not exist; try web_search to find a related page."
    )


def not_cached_html(url: str) -> str:
    import html

    msg = html.escape(not_cached_text(url))
    return f"<!DOCTYPE html><html><head><title>Not cached</title></head><body><p>{msg}</p></body></html>"


class _Handler(BaseHTTPRequestHandler):
    server_version = "oellm-offline-web/1"
    protocol_version = "HTTP/1.1"

    # set on the class by make_server
    store: PageStore
    proxy: bool = False
    recorder = None  # recorder.Recorder for record-through

    def log_message(self, fmt, *args):  # quiet by default
        logger.debug("%s " + fmt, self.address_string(), *args)

    def _send(self, status: int, body: bytes, ctype: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def _lookup(self, url: str, with_html: bool = False) -> Page | None:
        page = self.store.get(url, with_html=with_html)
        if page is None and self.recorder is not None:
            page = self.recorder.record_url(url)
            if page is not None and with_html and page.html is None:
                page = self.store.get(url, with_html=True) or page
        return page

    def do_CONNECT(self):  # noqa: N802
        self._send(405, b"HTTPS tunnelling is not supported by the offline replay proxy; "
                        b"use the web_fetch tool.\n", "text/plain")

    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    def do_GET(self):  # noqa: N802
        if self.path.startswith(("http://", "https://")):
            if not self.proxy:
                return self._send(403, b"proxy mode disabled\n", "text/plain")
            return self._proxy_get(self.path)
        parsed = urllib.parse.urlsplit(self.path)
        qs = dict(urllib.parse.parse_qsl(parsed.query))
        try:
            if parsed.path == "/health":
                return self._json({"ok": True, **self.store.stats()})
            if parsed.path == "/search":
                k = max(1, min(int(qs.get("k", 5)), 50))
                query = qs.get("q", "")
                hits = self.store.search(query, k)
                if not hits and self.recorder is not None and query:
                    self.recorder.record_query(query)
                    hits = self.store.search(query, k)
                return self._json({"query": query, "results": [h.__dict__ for h in hits]})
            if parsed.path == "/fetch":
                url = qs.get("url", "")
                if not url:
                    return self._json({"error": "missing url"}, 400)
                page = self._lookup(url)
                if page is None:
                    return self._json({"url": url, "title": "", "text": not_cached_text(url),
                                       "status": NOT_CACHED_STATUS, "cached": False})
                return self._json({"url": page.url, "title": page.title, "text": page.text,
                                   "status": page.status, "cached": True})
        except (ValueError, KeyError) as exc:
            return self._json({"error": str(exc)}, 400)
        return self._json({"error": "not found"}, 404)

    def _proxy_get(self, url: str) -> None:
        page = self._lookup(url, with_html=True)
        if page is None:
            return self._send(NOT_CACHED_STATUS, not_cached_html(url).encode(),
                              "text/html; charset=utf-8")
        if page.html is not None:
            return self._send(page.status, page.html.encode(), "text/html; charset=utf-8")
        return self._send(page.status, page.text.encode(), "text/plain; charset=utf-8")


def make_server(store: PageStore, host: str = "127.0.0.1", port: int = 8765,
                proxy: bool = False, recorder=None) -> ThreadingHTTPServer:
    handler = type("Handler", (_Handler,), {"store": store, "proxy": proxy,
                                            "recorder": recorder})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def serve_in_thread(store: PageStore, host: str = "127.0.0.1", port: int = 0,
                    proxy: bool = False, recorder=None) -> tuple[ThreadingHTTPServer, str]:
    """Start a server on a background thread (tests, single-process use)."""
    server = make_server(store, host, port, proxy, recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://{host}:{server.server_address[1]}"


# ------------------------------------------------------------------ client side


def _http_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    # never route the corpus service through an http_proxy from the environment
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def health(base_url: str, timeout: float = 2.0) -> bool:
    try:
        return bool(_http_json(base_url.rstrip("/") + "/health", timeout).get("ok"))
    except (OSError, ValueError, urllib.error.URLError):
        return False


def ensure_service(store_path: str, port: int, host: str = "127.0.0.1",
                   wait_s: float = 60.0) -> str:
    """Start one service per node (file lock), or reuse a running one. Returns base URL.
    The server is detached (outlives the caller); its pid is in ``$TMPDIR/oellm_offline_web_<port>.lock.pid``."""
    base = f"http://{host}:{port}"
    if health(base):
        return base
    lock_path = Path(os.environ.get("TMPDIR", "/tmp")) / f"oellm_offline_web_{port}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not health(base):
            log = open(str(lock_path) + ".log", "ab")
            proc = subprocess.Popen(
                [sys.executable, "-m", "oellm_autoexp.rl.web.service", "serve", "--store",
                 str(store_path), "--host", host, "--port", str(port), "--readonly"],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(
                    [str(Path(__file__).resolve().parents[3]), os.environ.get("PYTHONPATH", "")])},
            )
            Path(str(lock_path) + ".pid").write_text(str(proc.pid))
            deadline = time.monotonic() + wait_s
            while not health(base):
                if time.monotonic() > deadline:
                    raise RuntimeError(f"offline web service did not come up on {base}")
                time.sleep(0.2)
    return base


# ------------------------------------------------------------------ CLI


def finalize(store_path: str) -> None:
    """Checkpoint WAL, switch to rollback journal and optimize FTS: safe to copy and open
    read-only/immutable afterwards."""
    store = PageStore(store_path)
    store.optimize()
    conn = store._conn()
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("VACUUM")
    store.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="offline web cache service")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--store", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--proxy", action="store_true", help="also act as replay HTTP proxy")
    s.add_argument("--readonly", action="store_true")
    s.add_argument("--record", action="store_true",
                   help="record-through: fetch misses live (machine WITH internet only)")
    s.add_argument("--search-backend", default=None, help="recorder search backend spec")
    i = sub.add_parser("ingest")
    i.add_argument("--store", required=True)
    i.add_argument("--source", default="dump")
    i.add_argument("files", nargs="+")
    f = sub.add_parser("finalize")
    f.add_argument("--store", required=True)
    st = sub.add_parser("stats")
    st.add_argument("--store", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    if args.cmd == "ingest":
        print(ingest_jsonl(PageStore(args.store), args.files, source=args.source), "pages")
    elif args.cmd == "finalize":
        finalize(args.store)
    elif args.cmd == "stats":
        print(json.dumps(PageStore(args.store, readonly=True).stats(), indent=1))
    else:
        store = PageStore(args.store, readonly=args.readonly and not args.record)
        recorder = None
        if args.record:
            from .recorder import Recorder, make_search_backend

            recorder = Recorder(store, make_search_backend(args.search_backend))
        server = make_server(store, args.host, args.port, args.proxy, recorder)
        logger.info("offline web on http://%s:%d (proxy=%s record=%s) %s", args.host,
                    server.server_address[1], args.proxy, args.record, store.stats())
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["make_server", "serve_in_thread", "ensure_service", "health", "SearchHit"]
