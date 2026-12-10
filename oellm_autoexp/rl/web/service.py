"""Offline web service: one per node, shared by all rollout workers.

    python -m oellm_autoexp.rl.web.service serve --store /local/web.sqlite --port 8765
    python -m oellm_autoexp.rl.web.service ingest --store web.sqlite wiki.jsonl.gz
    python -m oellm_autoexp.rl.web.service merge --store web.sqlite crawl.sqlite wiki.sqlite
    python -m oellm_autoexp.rl.web.service finalize --store web.sqlite   # before copying
    python -m oellm_autoexp.rl.web.service stats --store web.sqlite

Endpoints (JSON):
  GET /health
  GET /search?q=...&k=5         -> {"results": [{"url", "title", "snippet"}]}
  GET /fetch?url=...            -> {"url", "title", "text", "status", "cached"}

Replay proxy (network emulation): with ``--proxy`` the same server also accepts
absolute-form proxy requests (``GET http://host/path``, i.e. ``http_proxy=http://127.0.0.1:8765``)
and serves the cached page, or a deterministic "not cached" 404 page. With ``--ca-dir`` it
also accepts ``CONNECT host:port`` (``https_proxy=``): it terminates TLS with a leaf
certificate for ``host`` signed by our offline CA (``netem.py``) and serves the requests
inside the tunnel from the same cache. Clients trust the CA via ``SSL_CERT_FILE`` & co
(``netem.sandbox_settings``). Replay details:

- recorded redirects -> their 3xx status + ``Location``; recorded 404s -> 404;
- content type as recorded (HTML, JSON, plain text, ...); text-only pages (Wikipedia from
  the HF dump) are wrapped in a minimal HTML page when recorded as ``text/html``;
- GET and HEAD; other methods get a deterministic 405 (no POST / API replay);
- HTTP/1.1 keep-alive; gzip when the client asks for it (``mtime=0``: same bytes);
- fixed ``Date`` / ``Server`` headers: same request -> same response bytes.

Record-through (workstation with internet only): ``--record`` fetches misses live and stores
them, and answers unrecorded searches from the configured search backend.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import html as html_lib
import json
import logging
import os
import socket
import ssl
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
FIXED_DATE = "Mon, 01 Jun 2026 00:00:00 GMT"  # every response: deterministic bytes
GZIP_MIN_BYTES = 1024
REDIRECT_CODES = (301, 302, 303, 307, 308)


def not_cached_text(url: str) -> str:
    return (
        f"Error 404: {url} is not available in the offline web cache. "
        "The page may not exist; try web_search to find a related page."
    )


def not_cached_html(url: str) -> str:
    msg = html_lib.escape(not_cached_text(url))
    return f"<!DOCTYPE html><html><head><title>Not cached</title></head><body><p>{msg}</p></body></html>"


def text_to_html(title: str, text: str) -> str:
    """Minimal HTML page for a text-only cached page (e.g. Wikipedia from a text dump)."""
    esc = html_lib.escape
    paras = "\n".join(f"<p>{esc(p.strip())}</p>" for p in text.split("\n\n") if p.strip())
    return (f'<!DOCTYPE html>\n<html><head><meta charset="utf-8"><title>{esc(title)}</title>'
            f"</head><body>\n<h1>{esc(title)}</h1>\n{paras}\n</body></html>\n")


def redirect_html(location: str) -> str:
    loc = html_lib.escape(location, quote=True)
    return (f'<!DOCTYPE html><html><head><title>Moved</title></head><body>'
            f'<p>Moved to <a href="{loc}">{loc}</a>.</p></body></html>')


TEXT_LIKE = ("text/", "application/json", "application/xml", "application/javascript",
             "application/xhtml+xml", "application/ld+json", "image/svg+xml")


class _Handler(BaseHTTPRequestHandler):
    server_version = "oellm-offline-web/1"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 120  # idle keep-alive connections / stalled clients

    # set on the class by make_server
    store: PageStore
    proxy: bool = False
    recorder = None  # recorder.Recorder for record-through
    ca = None  # netem.OfflineCA: enables CONNECT (HTTPS) in proxy mode
    _tunnel: tuple[str, str] | None = None  # (scheme, host[:port]) inside a CONNECT tunnel
    _tls = None

    def log_message(self, fmt, *args):  # quiet by default
        logger.debug("%s " + fmt, self.address_string(), *args)

    def date_time_string(self, timestamp=None):  # noqa: ARG002
        return FIXED_DATE

    def finish(self):
        try:
            super().finish()
        finally:
            if self._tls is not None:
                try:
                    self._tls.close()
                except OSError:
                    pass

    def _send(self, status: int, body: bytes, ctype: str,
              headers: dict[str, str] | None = None, compress: bool = False) -> None:
        if (compress and len(body) >= GZIP_MIN_BYTES
                and "gzip" in self.headers.get("Accept-Encoding", "").lower()):
            body = gzip.compress(body, compresslevel=6, mtime=0)
            headers = {**(headers or {}), "Content-Encoding": "gzip"}
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode(), "application/json")

    def _lookup(self, url: str, with_html: bool = False,
                follow_redirects: bool = True) -> Page | None:
        page = self.store.get(url, with_html=with_html, follow_redirects=follow_redirects)
        if page is None and self.recorder is not None:
            page = self.recorder.record_url(url)
            if page is not None:
                page = self.store.get(url, with_html=with_html,
                                      follow_redirects=follow_redirects) or page
        return page

    # ------------------------------------------------------------------ CONNECT (HTTPS)
    def do_CONNECT(self):  # noqa: N802
        if not self.proxy or self.ca is None:
            return self._send(405, b"HTTPS tunnelling is not enabled on this offline replay "
                                   b"proxy; use the web_fetch tool.\n", "text/plain")
        if self._tunnel is not None:
            return self._send(400, b"nested CONNECT\n", "text/plain")
        host, sep, port = self.path.rpartition(":")
        if not sep or not port.isdigit():
            host, port = self.path, "443"
        host = host.strip("[]").lower().rstrip(".")
        self.send_response(200, "Connection Established")
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        try:
            first = self.connection.recv(1, socket.MSG_PEEK)
        except OSError:
            return
        if not first:
            return
        if first == b"\x16":  # TLS handshake record
            from .netem import CAError

            try:
                ctx = self.ca.context_for(host)
                conn = ctx.wrap_socket(self.connection, server_side=True)
            except (CAError, ssl.SSLError, OSError) as exc:
                logger.debug("TLS for %s failed: %s", host, exc)
                return
            self._tls = conn
            scheme, default_port = "https", "443"
        else:  # plain HTTP through the tunnel
            conn, scheme, default_port = self.connection, "http", "80"
        self.connection = conn
        self.rfile = conn.makefile("rb", self.rbufsize)
        self.wfile = conn.makefile("wb", 0)
        self._tunnel = (scheme, host if port == default_port else f"{host}:{port}")
        self.close_connection = False
        while not self.close_connection:
            self.handle_one_request()
        self.close_connection = True

    # ------------------------------------------------------------------ methods
    def do_HEAD(self):  # noqa: N802
        self.do_GET()

    def _unsupported(self):
        length = int(self.headers.get("Content-Length") or 0)
        if 0 < length <= 16 << 20:
            self.rfile.read(length)
        elif length or self.headers.get("Transfer-Encoding"):
            self.close_connection = True
        self._send(405, f"{self.command} is not available in the offline web; only GET and "
                        f"HEAD are replayed.\n".encode(), "text/plain; charset=utf-8",
                   {"Allow": "GET, HEAD"})

    do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _unsupported  # noqa: N815

    def do_GET(self):  # noqa: N802
        if self._tunnel is not None:
            scheme, hostport = self._tunnel
            url = self.path if self.path.startswith(("http://", "https://")) else \
                f"{scheme}://{hostport}{self.path if self.path.startswith('/') else '/'}"
            return self._proxy_get(url)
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
        status, body, ctype, headers = render_page(url, self._lookup(
            url, with_html=True, follow_redirects=False))
        self._send(status, body, ctype, headers, compress=True)


def render_page(url: str, page: Page | None) -> tuple[int, bytes, str, dict[str, str]]:
    """(status, body, content type, extra headers) of the replayed response for ``url``."""
    if page is None:
        return NOT_CACHED_STATUS, not_cached_html(url).encode(), "text/html; charset=utf-8", {}
    if page.is_redirect:
        status = page.status if page.status in REDIRECT_CODES else 302
        location = urllib.parse.urljoin(url, page.final_url)
        return (status, redirect_html(location).encode(), "text/html; charset=utf-8",
                {"Location": location})
    if page.html is not None:
        return page.status, page.html.encode(), "text/html; charset=utf-8", {}
    ctype = (page.content_type or "text/plain").split(";")[0].strip().lower() or "text/plain"
    if ctype in ("text/html", "application/xhtml+xml"):
        return (page.status, text_to_html(page.title, page.text).encode(),
                "text/html; charset=utf-8", {})
    if ctype.startswith(TEXT_LIKE):
        ctype += "; charset=utf-8"
    return page.status, page.text.encode(), ctype, {}


class OfflineWebServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 1024  # many sandboxes connect at once; the default backlog is 5


def make_server(store: PageStore, host: str = "127.0.0.1", port: int = 8765,
                proxy: bool = False, recorder=None, ca=None) -> ThreadingHTTPServer:
    """``ca``: a :class:`netem.OfflineCA` (or a CA dir) to accept CONNECT in proxy mode."""
    if ca is not None and not hasattr(ca, "context_for"):
        from .netem import OfflineCA, leaf_dir_for

        ca = OfflineCA(ca, leaf_dir_for(ca))
        if not ca.exists():
            raise FileNotFoundError(f"no offline CA in {ca.dir} (netem.py init-ca)")
    handler = type("Handler", (_Handler,), {"store": store, "proxy": proxy,
                                            "recorder": recorder, "ca": ca})
    return OfflineWebServer((host, port), handler)


def serve_in_thread(store: PageStore, host: str = "127.0.0.1", port: int = 0,
                    proxy: bool = False, recorder=None,
                    ca=None) -> tuple[ThreadingHTTPServer, str]:
    """Start a server on a background thread (tests, single-process use)."""
    server = make_server(store, host, port, proxy, recorder, ca)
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
                   wait_s: float = 60.0, proxy: bool = False,
                   ca_dir: str | None = None, stage_from: str | None = None) -> str:
    """Start one service per node (file lock), or reuse a running one. Returns base URL.
    The server is detached (outlives the caller); its pid is in ``$TMPDIR/oellm_offline_web_<port>.lock.pid``.
    ``proxy``: also act as replay proxy; ``ca_dir``: also accept CONNECT (HTTPS) with that CA.
    ``stage_from``: a finalized store on shared storage (GPFS), copied to ``store_path``
    (node-local) under the lock when missing; its ``netem_ca/`` is copied along.
    A running service is reused as is (its flags are not checked)."""
    base = f"http://{host}:{port}"
    if health(base):
        return base
    lock_path = Path(os.environ.get("TMPDIR", "/tmp")) / f"oellm_offline_web_{port}.lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not health(base) and stage_from:
            _stage_store(stage_from, store_path, ca_dir)
        if not health(base):
            log = open(str(lock_path) + ".log", "ab")
            extra = (["--proxy"] if proxy or ca_dir else []) + (
                ["--ca-dir", str(ca_dir)] if ca_dir else [])
            proc = subprocess.Popen(
                [sys.executable, "-m", "oellm_autoexp.rl.web.service", "serve", "--store",
                 str(store_path), "--host", host, "--port", str(port), "--readonly", *extra],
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


def _stage_store(src: str, dst: str, ca_dir: str | None) -> None:
    """Copy a store (+ its netem_ca keys) from shared storage to node-local disk, once."""
    import shutil

    src_p, dst_p = Path(src), Path(dst)
    if not dst_p.exists() or dst_p.stat().st_size != src_p.stat().st_size:
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst_p.with_name(dst_p.name + f".tmp{os.getpid()}")
        t0 = time.monotonic()
        shutil.copyfile(src_p, tmp)
        os.replace(tmp, dst_p)
        logger.info("staged %s -> %s in %.0f s", src_p, dst_p, time.monotonic() - t0)
    src_ca = src_p.parent / "netem_ca"
    if ca_dir and src_ca.is_dir() and not (Path(ca_dir) / "ca.key").exists():
        from .netem import OfflineCA

        Path(ca_dir).mkdir(parents=True, exist_ok=True, mode=0o700)
        for name in ("ca.crt", "ca.key", "leaf.key"):
            shutil.copyfile(src_ca / name, Path(ca_dir) / name)
            os.chmod(Path(ca_dir) / name, 0o600 if name.endswith(".key") else 0o644)
        OfflineCA(ca_dir).write_public()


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
    s.add_argument("--ca-dir", default=None,
                   help="offline CA dir (netem.py init-ca): proxy also accepts CONNECT/HTTPS")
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
    lc = sub.add_parser("license", help="backfill licence rows for all pages of a source")
    lc.add_argument("--store", required=True)
    lc.add_argument("--source", default="wikipedia")
    lc.add_argument("--license", default="CC BY-SA 4.0")
    lc.add_argument("--license-url", default="https://creativecommons.org/licenses/by-sa/4.0/")
    lc.add_argument("--attribution-suffix", default="?action=history")
    m = sub.add_parser("merge", help="copy other stores into --store (first key wins)")
    m.add_argument("--store", required=True)
    m.add_argument("sources", nargs="+")
    st = sub.add_parser("stats")
    st.add_argument("--store", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    if args.cmd == "ingest":
        print(ingest_jsonl(PageStore(args.store), args.files, source=args.source), "pages")
    elif args.cmd == "finalize":
        finalize(args.store)
    elif args.cmd == "license":
        n = PageStore(args.store).set_license_for_source(args.source, args.license,
                                                         args.license_url,
                                                         args.attribution_suffix)
        print(n, "licence rows")
    elif args.cmd == "merge":
        store = PageStore(args.store)
        for src in args.sources:
            print(src, store.merge_from(src), "new pages", flush=True)
        store.optimize()
    elif args.cmd == "stats":
        print(json.dumps(PageStore(args.store, readonly=True).stats(), indent=1))
    else:
        store = PageStore(args.store, readonly=args.readonly and not args.record)
        recorder = None
        if args.record:
            from .recorder import Recorder, make_search_backend

            recorder = Recorder(store, make_search_backend(args.search_backend))
        server = make_server(store, args.host, args.port, args.proxy or bool(args.ca_dir),
                             recorder, args.ca_dir)
        logger.info("offline web on http://%s:%d (proxy=%s https=%s record=%s) %s", args.host,
                    server.server_address[1], args.proxy or bool(args.ca_dir),
                    bool(args.ca_dir), args.record, store.stats())
        server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = ["make_server", "serve_in_thread", "ensure_service", "health", "SearchHit"]
