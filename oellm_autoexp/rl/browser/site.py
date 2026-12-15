"""A tiny offline web site served to the episode's browser from the recorded corpus.

The browser must never reach the internet, and it needs pages that can be clicked and typed into. This server
renders the offline store (``rl/web``) as an HTML site on 127.0.0.1:

    /                 search form + a few entry points
    /search?q=...     ranked results, each a link to /page?url=...
    /page?url=...     the cached page (title, text, related searches)

Links stay inside the site, so ``browser_click`` navigation, back/forward and form submission all work without a
network.
"""

from __future__ import annotations

import asyncio
import html
import http.server
import threading
import urllib.parse

PAGE_CHARS = 20_000


def _sync(web, name: str, *args):
    """Call a web backend from a synchronous renderer (sync variant when it exists)."""
    fn = getattr(web, f"{name}_sync", None)
    if fn is not None:
        return fn(*args)
    return _run(getattr(web, name)(*args))


def _run(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # inside a running loop (unlikely: the server is a thread) fall back to a private loop
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


def _layout(title: str, body: str, query: str = "") -> str:
    box = (f'<form action="/search" method="get">'
           f'<input name="q" value="{html.escape(query)}" placeholder="search">'
           f'<button type="submit">Search</button></form>')
    return ("<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{html.escape(title)}</title></head><body>"
            f"<header><a href='/'>Home</a>{box}</header><h1>{html.escape(title)}</h1>"
            f"<main>{body}</main></body></html>")


class Site:
    """The offline site; ``web`` is a WebBackend (async search/fetch) from ``rl/tools/web.py``."""

    def __init__(self, web, host: str = "127.0.0.1", port: int = 0, entry_urls: list[str] | None = None):
        self.web = web
        self.host = host
        self.port = int(port)
        self.entry_urls = list(entry_urls or [])
        self.httpd: http.server.ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    # ---- rendering ---------------------------------------------------------------------
    def render_home(self) -> str:
        items = "".join(f"<li><a href='/page?url={urllib.parse.quote(u)}'>{html.escape(u)}</a></li>"
                        for u in self.entry_urls[:10])
        body = ("<p>Offline reference site. Use the search box or a cached page below.</p>"
                + (f"<h2>Cached pages</h2><ul>{items}</ul>" if items else ""))
        return _layout("Home", body)

    def render_search(self, query: str) -> str:
        if not query.strip():
            return _layout("Search", "<p>Type a query above.</p>")
        hits = _sync(self.web, "search", query, 10) or []
        rows = []
        for i, h in enumerate(hits, 1):
            href = "/page?url=" + urllib.parse.quote(getattr(h, "url", ""))
            rows.append(f"<li><a href='{href}'>{i}. {html.escape(str(getattr(h, 'title', '') or h.url))}</a>"
                        f"<br><small>{html.escape(str(getattr(h, 'snippet', '') or ''))}</small></li>")
        body = (f"<p>{len(rows)} result(s) for {html.escape(query)}</p><ol>{''.join(rows)}</ol>"
                if rows else f"<p>No results for {html.escape(query)}.</p>")
        return _layout(f"Search: {query}", body, query)

    def render_page(self, url: str) -> str:
        page = _sync(self.web, "fetch", url) if url else None
        if page is None:
            body = (f"<p>Page not in the offline cache: {html.escape(url)}</p>"
                    "<p><a href='/'>Home</a></p>")
            return _layout("Not cached", body)
        text = str(getattr(page, "text", "") or "")[:PAGE_CHARS]
        paras = "".join(f"<p>{html.escape(p)}</p>" for p in text.split("\n\n") if p.strip())
        words = [w for w in str(getattr(page, "title", "") or "").split() if len(w) > 3][:5]
        related = "".join(f"<li><a href='/search?q={urllib.parse.quote(w)}'>search {html.escape(w)}</a></li>"
                          for w in words)
        body = (f"<p><a href='/'>Home</a></p>{paras}"
                + (f"<h2>Related</h2><ul>{related}</ul>" if related else ""))
        return _layout(str(getattr(page, "title", "") or url), body)

    # ---- server ------------------------------------------------------------------------
    def start(self) -> str:
        site = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def _send(self, code: int, body: str, ctype: str = "text/html; charset=utf-8") -> None:
                raw = body.encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                u = urllib.parse.urlparse(self.path)
                qs = urllib.parse.parse_qs(u.query)
                try:
                    if u.path in ("/", "/index.html"):
                        self._send(200, site.render_home())
                    elif u.path == "/search":
                        self._send(200, site.render_search((qs.get("q") or [""])[0]))
                    elif u.path == "/page":
                        self._send(200, site.render_page((qs.get("url") or [""])[0]))
                    else:
                        self._send(404, _layout("Not found", "<p>404</p>"))
                except Exception as exc:  # noqa: BLE001 - a page error must not kill the server
                    self._send(500, _layout("Error", f"<p>{html.escape(str(exc))}</p>"))

            def log_message(self, *_a) -> None:  # silence
                return

        self.httpd = http.server.ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True, name="oellm-site")
        self.thread.start()
        return self.base_url

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/"

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        if self.thread is not None:
            self.thread.join(timeout=2)
            self.thread = None

    def __enter__(self) -> "Site":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
