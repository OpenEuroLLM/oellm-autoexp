"""Offline web: store + BM25, HTTP service, replay proxy, recorder against a local 'internet'."""

import asyncio
import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oellm_autoexp.rl.tools import ToolContext, build_toolset
from oellm_autoexp.rl.tools.web import HttpWebBackend, LocalWebBackend
from oellm_autoexp.rl.web.recorder import Recorder, StaticSearch, extract_links, seeds_from_tasks
from oellm_autoexp.rl.web.service import finalize, serve_in_thread
from oellm_autoexp.rl.web.store import Page, PageStore, html_to_text, ingest_jsonl, normalize_url

PAGES = {
    "/marie-curie": ("Marie Curie", "Marie Curie was a physicist and chemist who won the Nobel "
                     "Prize in Physics in 1903 and in Chemistry in 1911. She was born in Warsaw.",
                     ["/warsaw"]),
    "/warsaw": ("Warsaw", "Warsaw is the capital of Poland, on the Vistula river.", []),
    "/pierre": ("Pierre Curie", "Pierre Curie shared the 1903 Nobel Prize with Marie Curie.", []),
}


def _html(title, body, links):
    a = "".join(f'<a href="{href}">link</a>' for href in links)
    return (f"<html><head><title>{title}</title><script>var x=1;</script></head><body>"
            f"<nav>menu</nav><h1>{title}</h1><p>{body}</p>{a}</body></html>")


@pytest.fixture
def internet():
    """A local HTTP server standing in for the live web (recorder side)."""

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/robots.txt":
                body, ctype, status = b"User-agent: *\nDisallow: /private\n", "text/plain", 200
            elif self.path in PAGES:
                body = _html(*PAGES[self.path]).encode()
                ctype, status = "text/html; charset=utf-8", 200
            elif self.path == "/old":
                self.send_response(301)
                self.send_header("Location", "/warsaw")
                self.end_headers()
                return
            else:
                body, ctype, status = b"nope", "text/plain", 404
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_normalize_url():
    assert normalize_url("https://WWW.Example.com:443/a/b/?utm_source=x&b=2&a=1#frag") == \
        "example.com/a/b?a=1&b=2"
    assert normalize_url("http://example.com/a/b") == normalize_url("https://example.com/a/b/")
    assert normalize_url("example.com") == "example.com/"
    assert normalize_url("http://ex.com:8080/x") == "ex.com:8080/x"
    assert normalize_url("https://en.wikipedia.org/wiki/Marie_Curie") != \
        normalize_url("https://en.wikipedia.org/wiki/Pierre_Curie")


def test_html_to_text():
    title, text = html_to_text(_html("T", "Hello &amp; welcome", []))
    assert title == "T" and "Hello & welcome" in text
    assert "var x" not in text and "menu" not in text


def test_store_search_fetch(tmp_path):
    store = PageStore(tmp_path / "web.sqlite")
    for path, (title, body, _) in PAGES.items():
        store.put(Page(url=f"https://example.org{path}", title=title, text=body))
    store.put(Page(url="https://example.org/gone", title="Gone", text="Marie Curie", status=404))
    hits = store.search("Nobel prize Curie", k=5)
    assert [h.title for h in hits][:2] == ["Marie Curie", "Pierre Curie"] or \
        [h.title for h in hits][:2] == ["Pierre Curie", "Marie Curie"]
    assert all("gone" not in h.url for h in hits)
    assert store.search("capital of Poland", 3)[0].title == "Warsaw"
    assert store.search("!!! ???") == []
    assert store.search('quote"injection OR (', 3) is not None  # no FTS syntax error
    page = store.get("http://www.example.org/warsaw/")
    assert page is not None and page.title == "Warsaw"
    assert store.get("https://example.org/nowhere") is None
    # recorded SERP replayed verbatim
    store.put_serp("who was marie curie", [{"url": "https://example.org/warsaw", "title": "W",
                                            "snippet": "custom"}])
    hits = store.search("Who was Marie Curie?")
    assert [(h.title, h.snippet) for h in hits] == [("W", "custom")]
    # determinism
    assert [h.url for h in store.search("Curie", 3)] == [h.url for h in store.search("Curie", 3)]


def test_ingest_dump(tmp_path):
    dump = tmp_path / "wiki.jsonl"
    dump.write_text("\n".join(json.dumps({"url": f"https://en.wikipedia.org/wiki/P{i}",
                                          "title": f"P{i}", "text": f"page number {i} about topic{i}"})
                              for i in range(50)))
    store = PageStore(tmp_path / "w.sqlite")
    assert ingest_jsonl(store, [dump], source="wikipedia") == 50
    assert store.search("topic7", 1)[0].title == "P7"
    assert store.stats()["sources"] == {"wikipedia": 50}


def test_service_and_replay_proxy_roundtrip(tmp_path):
    store = PageStore(tmp_path / "web.sqlite")
    store.put(Page(url="https://example.org/warsaw", title="Warsaw", text=PAGES["/warsaw"][1],
                   html=_html(*PAGES["/warsaw"])))
    store.close()  # finalize needs the only connection (journal mode switch)
    finalize(str(tmp_path / "web.sqlite"))
    ro = PageStore(tmp_path / "web.sqlite", readonly=True)
    server, base = serve_in_thread(ro, proxy=True)
    try:
        backend = HttpWebBackend(base)
        hits = asyncio.run(backend.search("capital Poland", 3))
        assert hits and hits[0].url == "https://example.org/warsaw"
        page = asyncio.run(backend.fetch("http://example.org/warsaw"))
        assert page.title == "Warsaw" and "Vistula" in page.text
        assert asyncio.run(backend.fetch("https://example.org/unknown")) is None

        proxy = urllib.request.build_opener(urllib.request.ProxyHandler({"http": base}))
        with proxy.open("http://example.org/warsaw", timeout=5) as resp:
            assert resp.status == 200 and b"<title>Warsaw</title>" in resp.read()
        with pytest.raises(urllib.error.HTTPError) as err:
            proxy.open("http://example.org/not-recorded", timeout=5)
        assert err.value.code == 404
        body1 = err.value.read()
        with pytest.raises(urllib.error.HTTPError) as err2:
            proxy.open("http://example.org/not-recorded", timeout=5)
        assert body1 == err2.value.read() and b"not available in the offline web cache" in body1
    finally:
        server.shutdown()


def test_web_tools(tmp_path):
    store = PageStore(tmp_path / "web.sqlite")
    long_text = "Curie " + "x" * 9000 + " END"
    store.put(Page(url="https://example.org/marie-curie", title="Marie Curie", text=long_text))
    ts = build_toolset(["web_search", "web_fetch"])
    ctx = ToolContext(web=LocalWebBackend(store))
    out = asyncio.run(ts.call("web_search", {"query": "Curie"}, ctx)).content
    assert out.startswith("1. Marie Curie\n   URL: https://example.org/marie-curie")
    out = asyncio.run(ts.call("web_fetch", {"url": "example.org/marie-curie"}, ctx)).content
    assert "Title: Marie Curie" in out and "start=6000" in out and "END" not in out
    out = asyncio.run(ts.call("web_fetch", {"url": "https://example.org/marie-curie",
                                            "start": 6000}, ctx)).content
    assert out.rstrip().endswith("END")
    out = asyncio.run(ts.call("web_fetch", {"url": "https://nowhere.example/x"}, ctx)).content
    assert "not available in the offline web cache" in out
    assert "No results" in asyncio.run(ts.call("web_search", {"query": "zzzz"}, ctx)).content


def test_recorder_populates_cache(tmp_path, internet):
    store = PageStore(tmp_path / "rec.sqlite")
    search = StaticSearch({"marie curie nobel": [
        {"url": f"{internet}/marie-curie", "title": "Marie Curie", "snippet": "physicist"},
        {"url": f"{internet}/private/x", "title": "Private", "snippet": "robots"},
        {"url": f"{internet}/missing", "title": "Missing", "snippet": "404"},
    ]})
    rec = Recorder(store, search, min_host_interval_s=0.0)
    counts = rec.record_seeds([{"query": "Marie Curie Nobel"}, {"url": f"{internet}/old"}],
                              follow_links=3, workers=2)
    assert counts["queries"] == 1 and counts["urls"] == 1
    assert store.get(f"{internet}/marie-curie").title == "Marie Curie"
    assert store.get(f"{internet}/warsaw") is not None  # followed link + redirect target
    assert store.get(f"{internet}/old").title == "Warsaw"  # alias of the redirect
    assert store.get(f"{internet}/private/x") is None  # robots.txt
    assert store.get(f"{internet}/missing").status == 404  # real 404 recorded
    hits = store.search("marie curie nobel")
    assert [h.title for h in hits] == ["Marie Curie"]  # SERP replay (404/robots dropped)


def test_record_through_service(tmp_path, internet):
    store = PageStore(tmp_path / "rt.sqlite")
    server, base = serve_in_thread(store, recorder=Recorder(store, min_host_interval_s=0.0))
    try:
        page = asyncio.run(HttpWebBackend(base).fetch(f"{internet}/pierre"))
        assert page is not None and page.title == "Pierre Curie"
        assert store.get(f"{internet}/pierre") is not None
    finally:
        server.shutdown()


def test_link_extraction_and_task_seeds(tmp_path):
    links = extract_links('<a href="/a#x">1</a><a href="https://o.org/b">2</a><a href="#top">3</a>'
                          '<a href="mailto:x@y">4</a>', "https://ex.com/dir/page")
    assert links == ["https://ex.com/a", "https://o.org/b"]
    tasks = tmp_path / "t.jsonl"
    tasks.write_text(json.dumps({"id": 1, "web_seeds": {"queries": ["q1"], "urls": ["https://u"]}}))
    assert seeds_from_tasks([tasks]) == [{"query": "q1"}, {"url": "https://u"}]


def test_ensure_service_starts_one_shared_server(tmp_path, monkeypatch):
    import os
    import signal
    import socket

    from oellm_autoexp.rl.web.service import ensure_service, health

    store = PageStore(tmp_path / "web.sqlite")
    store.put(Page(url="https://example.org/a", title="A", text="alpha page"))
    store.close()
    finalize(str(tmp_path / "web.sqlite"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    base = ensure_service(str(tmp_path / "web.sqlite"), port, wait_s=60)
    pid = int((tmp_path / f"oellm_offline_web_{port}.lock.pid").read_text())
    try:
        assert health(base)
        assert ensure_service(str(tmp_path / "web.sqlite"), port) == base  # reused, no 2nd server
        assert int((tmp_path / f"oellm_offline_web_{port}.lock.pid").read_text()) == pid
        hits = asyncio.run(HttpWebBackend(base).search("alpha", 1))
        assert hits[0].title == "A"
    finally:
        os.kill(pid, signal.SIGTERM)
