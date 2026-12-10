"""Recorder compliance: robots.txt failure semantics (RFC 9309), TDM / indexing opt-outs
(X-Robots-Tag, meta robots, TDMRep), user agent, per-URL decisions + opt-out stats, and the
licence records of the Wikipedia ingest."""

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oellm_autoexp.rl.web.recorder import (
    UA_TOKEN,
    USER_AGENT,
    Recorder,
    html_meta,
    robots_directives,
    tdmrep_reserved,
)
from oellm_autoexp.rl.web.store import Page, PageStore

PAGE = "<html><head>{meta}<title>T</title></head><body><p>text</p></body></html>"


def _site(robots_status=200, robots_body="User-agent: *\nAllow: /\n", tdmrep=None):
    seen_ua = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _reply(self, status, body, ctype="text/html", headers=()):
            body = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in headers:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            seen_ua.append(self.headers.get("User-Agent"))
            p = self.path
            if p == "/robots.txt":
                return self._reply(robots_status, robots_body, "text/plain")
            if p == "/.well-known/tdmrep.json":
                return self._reply(200, json.dumps(tdmrep), "application/json") if tdmrep \
                    else self._reply(404, "no", "text/plain")
            headers = {
                "/xrt-noai": [("X-Robots-Tag", "noai")],
                "/xrt-other": [("X-Robots-Tag", "otherbot: noindex")],
                "/xrt-ours": [("X-Robots-Tag", f"{UA_TOKEN}: noindex, nofollow")],
                "/xrt-noimageai": [("X-Robots-Tag", "noimageai")],
                "/tdm-header": [("tdm-reservation", "1")],
            }.get(p, [])
            meta = {
                "/meta-noindex": '<meta name="robots" content="noindex, follow">',
                "/meta-tdm": '<meta name="tdm-reservation" content="1">',
                "/meta-nofollow": '<meta name="robots" content="nofollow">',
            }.get(p, "")
            self._reply(200, PAGE.format(meta=meta), headers=headers)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", seen_ua


@pytest.fixture
def store(tmp_path):
    return PageStore(tmp_path / "s.sqlite")


def test_robots_5xx_disallows_all_4xx_allows_all(store):
    srv5, base5, _ = _site(robots_status=503)
    srv4, base4, _ = _site(robots_status=404)
    try:
        rec = Recorder(store, min_host_interval_s=0.0)
        assert rec.record_url(f"{base5}/page") is None
        assert store.failure(f"{base5}/page") == "robots-unreachable"
        assert store.decision(f"{base5}/page") == ("skipped", "robots-unreachable")
        assert rec.record_url(f"{base4}/page") is not None
        assert store.decision(f"{base4}/page") == ("stored", "allowed")
        assert rec.optout_stats() == {"robots-unreachable": 1}
    finally:
        srv5.shutdown()
        srv4.shutdown()


def test_robots_unreachable_host(store):
    with socket.socket() as s:  # a port nobody listens on
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    rec = Recorder(store, min_host_interval_s=0.0, timeout_s=3)
    assert rec.record_url(f"http://127.0.0.1:{port}/x") is None
    assert store.failure(f"http://127.0.0.1:{port}/x") == "robots-unreachable"


def test_tdm_and_robots_optouts(store):
    tdmrep = [{"location": "/reserved/*", "tdm-reservation": 1,
               "tdm-policy": "https://example.org/policy.json"},
              {"location": "/*", "tdm-reservation": 0}]
    srv, base, seen_ua = _site(tdmrep=tdmrep)
    try:
        rec = Recorder(store, min_host_interval_s=0.0)
        expect_skip = {
            "/xrt-noai": "x-robots-tag:noai",
            "/xrt-ours": "x-robots-tag:noindex",
            "/tdm-header": "tdm-reservation-header",
            "/meta-noindex": "meta-robots:noindex",
            "/meta-tdm": "tdm-reservation-meta",
            "/reserved/doc": "tdmrep-json",
        }
        expect_keep = ["/xrt-other", "/xrt-noimageai", "/meta-nofollow", "/free"]
        rec.record_seeds([{"url": base + p} for p in [*expect_skip, *expect_keep]], workers=2)
        for path, reason in expect_skip.items():
            assert store.get(base + path) is None, path
            assert store.decision(base + path) == ("skipped", reason)
        for path in expect_keep:
            assert store.get(base + path) is not None, path
            assert store.decision(base + path) == ("stored", "allowed")
        stats = rec.optout_stats()
        assert stats == {r: 1 for r in expect_skip.values()} | {"x-robots-tag:noindex": 1}
        assert rec.counts["noimageai-seen"] == 1
        assert set(seen_ua) == {USER_AGENT} and "https://" in USER_AGENT
    finally:
        srv.shutdown()


def test_custom_user_agent(store):
    srv, base, seen_ua = _site()
    try:
        Recorder(store, min_host_interval_s=0.0,
                 user_agent="mybot/2 (+mailto:crawler@example.eu)").record_url(f"{base}/a")
        assert set(seen_ua) == {"mybot/2 (+mailto:crawler@example.eu)"}
    finally:
        srv.shutdown()


def test_directive_parsing():
    assert robots_directives(["noindex, nofollow"]) == {"noindex", "nofollow"}
    assert robots_directives(["googlebot: noindex"]) == set()
    assert robots_directives([f"{UA_TOKEN}: noai", "unavailable_after: 2026-01-01"]) == \
        {"noai", "unavailable_after"}
    assert html_meta('<meta name="Robots" content="NONE"><body><meta name="x" content="y">') == \
        [("robots", "NONE")]
    rules = [{"location": "/a/*", "tdm-reservation": 1}, {"location": "*", "tdm-reservation": 0}]
    assert tdmrep_reserved(rules, "/a/b") is True
    assert tdmrep_reserved(rules, "/c") is False
    assert tdmrep_reserved(None, "/c") is None


def test_wikipedia_licence_records(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    from oellm_autoexp.rl.web.wiki import ingest, iter_hf_parquet

    pq.write_table(pa.table({"id": ["1"], "url": ["https://en.wikipedia.org/wiki/Paris"],
                             "title": ["Paris"], "text": ["Paris is a city."]}),
                   tmp_path / "w.parquet")
    st = PageStore(tmp_path / "w.sqlite")
    ingest(st, iter_hf_parquet([str(tmp_path / "w.parquet")]))
    assert st.license("https://en.m.wikipedia.org/wiki/Paris") == {
        "license": "CC BY-SA 4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "attribution": "https://en.wikipedia.org/wiki/Paris?action=history"}
    # backfill for stores ingested before licence rows existed; merge carries them over
    old = PageStore(tmp_path / "old.sqlite")
    old.put_many([Page(url="https://en.wikipedia.org/wiki/Rome", title="Rome", text="x",
                       source="wikipedia")])
    assert old.set_license_for_source("wikipedia", "CC BY-SA 4.0", "u", "?action=history") == 1
    old.close()
    assert st.merge_from(tmp_path / "old.sqlite") == 1
    assert st.license("https://en.wikipedia.org/wiki/Rome")["attribution"].endswith(
        "/wiki/Rome?action=history")
