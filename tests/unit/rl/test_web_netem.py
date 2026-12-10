"""Network emulation: offline CA, HTTPS replay through CONNECT, redirects, content types,
determinism, sandbox env, recorder redirect capture."""

import asyncio
import dataclasses
import gzip
import http.client
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oellm_autoexp.rl.web.netem import (
    CA_ENV_VARS,
    OfflineCA,
    apply_to_sandbox_config,
    sandbox_settings,
)
from oellm_autoexp.rl.web.recorder import Recorder, interleave_by_host
from oellm_autoexp.rl.web.service import finalize, serve_in_thread
from oellm_autoexp.rl.web.store import Page, PageStore, normalize_url

pytestmark = pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl CLI")

CURIE_HTML = ("<html><head><title>Marie Curie</title></head><body><p>Marie Curie was a "
              "physicist. " + "Radioactivity. " * 200 + "</p></body></html>")


@pytest.fixture(scope="module")
def ca(tmp_path_factory):
    return OfflineCA(tmp_path_factory.mktemp("ca") / "netem_ca").ensure()


@pytest.fixture(scope="module")
def proxy(tmp_path_factory, ca):
    path = tmp_path_factory.mktemp("store") / "web.sqlite"
    store = PageStore(path)
    store.put(Page(url="https://en.wikipedia.org/wiki/Marie_Curie", title="Marie Curie",
                   text="Marie Curie was a physicist.", html=CURIE_HTML))
    store.put(Page(url="https://api.example.org/v1/data.json", title="", text='{"a": 1}',
                   content_type="application/json"))
    store.put(Page(url="https://docs.example.org/readme.txt", title="", text="plain readme\n",
                   content_type="text/plain"))
    store.put(Page(url="https://en.wikipedia.org/wiki/Warsaw", title="Warsaw",
                   text="Warsaw is the capital of Poland.\n\nIt lies on the Vistula.",
                   content_type="text/html"))  # text-only (HF dump) page
    store.put_redirect("https://en.wikipedia.org/wiki/Curie", "https://en.wikipedia.org/wiki/Marie_Curie", 301)
    store.put_redirect("http://old.example.org/x", "https://docs.example.org/readme.txt", 302)
    store.put(Page(url="https://en.wikipedia.org/wiki/Gone", title="Gone", text="gone", status=404))
    store.close()
    finalize(str(path))
    server, base = serve_in_thread(PageStore(path, readonly=True), proxy=True, ca=ca.dir)
    yield base, int(base.rsplit(":", 1)[1]), ca
    server.shutdown()


def _client_ctx(ca):
    """Trusts ONLY our CA (no system store)."""
    return ssl.create_default_context(cafile=str(ca.ca_crt))


def _tunnel_get(port, ca, host, path, method="GET", headers=None, conn=None):
    conn = conn or http.client.HTTPSConnection("127.0.0.1", port, context=_client_ctx(ca),
                                               timeout=10)
    if conn.sock is None:
        conn.set_tunnel(host, 443)
    conn.request(method, path, headers=headers or {})
    resp = conn.getresponse()
    return resp, resp.read(), conn


def test_ca_files_and_leaf(ca, tmp_path):
    assert (ca.public / "ca.crt").read_text() == ca.ca_crt.read_text()
    bundle = ca.bundle.read_text()
    assert bundle.rstrip().endswith(ca.ca_crt.read_text().rstrip())
    assert oct(ca.ca_key.stat().st_mode & 0o777) == "0o600"
    leaf = ca.leaf_cert("Some-Arbitrary.Host.test")
    assert leaf == ca.leaf_cert("some-arbitrary.host.test")  # cached, case-folded
    out = subprocess.run(["openssl", "verify", "-CAfile", str(ca.ca_crt), str(leaf)],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    text = subprocess.run(["openssl", "x509", "-in", str(leaf), "-noout", "-text"],
                          capture_output=True, text=True).stdout
    assert "DNS:some-arbitrary.host.test" in text
    assert "IP Address:10.1.2.3" in subprocess.run(
        ["openssl", "x509", "-in", str(ca.leaf_cert("10.1.2.3")), "-noout", "-text"],
        capture_output=True, text=True).stdout
    # a second CA object on the same dir reuses the CA (created once)
    assert OfflineCA(ca.dir).ensure().ca_crt.read_bytes() == ca.ca_crt.read_bytes()


def test_https_cached_page_and_keepalive(proxy):
    _, port, ca = proxy
    resp, body, conn = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Marie_Curie")
    assert resp.status == 200 and resp.getheader("Content-Type").startswith("text/html")
    assert body == CURIE_HTML.encode()
    # same TLS connection, second request (keep-alive), HEAD
    resp2, body2, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Warsaw", conn=conn)
    assert resp2.status == 200 and b"<h1>Warsaw</h1>" in body2 and b"<p>It lies on the Vistula.</p>" in body2
    resp3, body3, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Marie_Curie", "HEAD",
                                  conn=conn)
    assert resp3.status == 200 and body3 == b"" and \
        int(resp3.getheader("Content-Length")) == len(CURIE_HTML)
    conn.close()


def test_https_404_redirect_types_methods(proxy):
    _, port, ca = proxy
    r1, b1, _ = _tunnel_get(port, ca, "unknown-host.test", "/some/page?q=1")
    r2, b2, _ = _tunnel_get(port, ca, "unknown-host.test", "/some/page?q=1")
    assert r1.status == r2.status == 404 and b1 == b2
    assert b"not available in the offline web cache" in b1
    assert [h for h in r1.getheaders() if h[0] != "Connection"] == \
        [h for h in r2.getheaders() if h[0] != "Connection"]  # incl. fixed Date
    r, _, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Curie")
    assert r.status == 301 and r.getheader("Location") == "https://en.wikipedia.org/wiki/Marie_Curie"
    r, b, _ = _tunnel_get(port, ca, "api.example.org", "/v1/data.json")
    assert r.status == 200 and r.getheader("Content-Type") == "application/json; charset=utf-8"
    assert json.loads(b) == {"a": 1}
    r, b, _ = _tunnel_get(port, ca, "docs.example.org", "/readme.txt")
    assert r.getheader("Content-Type") == "text/plain; charset=utf-8" and b == b"plain readme\n"
    r, _, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Gone")
    assert r.status == 404
    r, b, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/w/api.php", "POST",
                          {"Content-Length": "0"})
    assert r.status == 405 and b"only GET and HEAD" in b


def test_gzip_deterministic(proxy):
    _, port, ca = proxy
    r1, b1, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Marie_Curie",
                            headers={"Accept-Encoding": "gzip"})
    r2, b2, _ = _tunnel_get(port, ca, "en.wikipedia.org", "/wiki/Marie_Curie",
                            headers={"Accept-Encoding": "gzip"})
    assert r1.getheader("Content-Encoding") == "gzip" and b1 == b2
    assert gzip.decompress(b1) == CURIE_HTML.encode()


def test_plain_http_proxy_redirect(proxy):
    base, _, _ = proxy
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"http": base}))
    # urllib follows the replayed 302 (to https -> through CONNECT, which this opener lacks)
    req = urllib.request.Request("http://old.example.org/x")
    no_follow = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": base}),
        type("NoRedirect", (urllib.request.HTTPRedirectHandler,),
             {"redirect_request": lambda *a, **k: None}))
    with pytest.raises(urllib.error.HTTPError) as err:
        no_follow.open(req, timeout=5)
    assert err.value.code == 302
    assert err.value.headers["Location"] == "https://docs.example.org/readme.txt"
    with opener.open("http://en.wikipedia.org/wiki/Marie_Curie", timeout=5) as resp:
        assert resp.read() == CURIE_HTML.encode()


def test_urllib_and_requests_through_proxy(proxy, monkeypatch):
    base, _, ca = proxy
    ctx = _client_ctx(ca)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({"https": base}),
                                         urllib.request.HTTPSHandler(context=ctx))
    with opener.open("https://en.m.wikipedia.org/wiki/Marie%20Curie", timeout=10) as resp:
        assert resp.read() == CURIE_HTML.encode()
    # redirect followed end to end (301 -> cached page)
    with opener.open("https://en.wikipedia.org/wiki/Curie", timeout=10) as resp:
        assert resp.status == 200 and resp.geturl().endswith("/wiki/Marie_Curie")
    requests = pytest.importorskip("requests")
    r = requests.get("https://en.wikipedia.org/wiki/Marie_Curie",
                     proxies={"https": base, "http": base}, verify=str(ca.ca_crt), timeout=10)
    assert r.status_code == 200 and r.text == CURIE_HTML
    # without our CA the MITM certificate is rejected
    with pytest.raises(requests.exceptions.SSLError):
        requests.get("https://en.wikipedia.org/wiki/Marie_Curie",
                     proxies={"https": base}, verify=True, timeout=10)


@pytest.mark.skipif(shutil.which("curl") is None, reason="needs curl")
def test_curl_with_sandbox_env(proxy, tmp_path):
    base, port, ca = proxy
    settings = sandbox_settings(base, ca.bundle)
    env = {"PATH": os.environ["PATH"], **settings["env"]}
    out = subprocess.run(["curl", "-sS", "-w", "\\n%{http_code}",
                          "https://en.wikipedia.org/wiki/Marie_Curie"],
                         env=env, capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr
    assert out.stdout.endswith("\n200") and "Marie Curie was a physicist" in out.stdout
    # only our CA (no system bundle): still verifies
    out = subprocess.run(["curl", "-sS", "--cacert", str(ca.public / "ca.crt"), "-o", "/dev/null",
                          "-w", "%{http_code}", "https://unknown.test/x"], env=env,
                         capture_output=True, text=True, timeout=20)
    assert out.stdout == "404", out.stderr
    out = subprocess.run(["curl", "-sS", "-I", "https://en.wikipedia.org/wiki/Curie"], env=env,
                         capture_output=True, text=True, timeout=20)
    assert "HTTP/1.1 301" in out.stdout, out.stdout
    assert "location: https://en.wikipedia.org/wiki/marie_curie" in out.stdout.lower()


def test_sandbox_settings_and_config_merge(tmp_path):
    bundle = tmp_path / "netem_ca" / "public" / "ca-bundle.pem"
    bundle.parent.mkdir(parents=True)
    bundle.write_text("x")
    (bundle.parent / "wgetrc").write_text("ca_certificate = x\n")
    s = sandbox_settings("http://127.0.0.1:8765", bundle)
    assert s["allow_connect_ports"] == [8765]
    assert s["extra_ro_paths"] == [str(bundle.parent)]
    env = s["env"]
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        assert env[k] == "http://127.0.0.1:8765"
    for k in CA_ENV_VARS:
        assert env[k] == str(bundle)
    assert env["no_proxy"] == "" and env["WGETRC"].endswith("wgetrc")
    cfg = apply_to_sandbox_config({"backend": "rlimit", "env": {"FOO": "1"},
                                   "allow_connect_ports": [9000], "extra_ro_paths": ["/data"]},
                                  {}, "http://127.0.0.1:8765",
                                  store_path=str(tmp_path / "web.sqlite"))
    assert cfg["env"]["FOO"] == "1" and cfg["env"]["SSL_CERT_FILE"] == str(bundle)
    assert cfg["allow_connect_ports"] == [8765, 9000]
    assert cfg["extra_ro_paths"] == ["/data", str(bundle.parent)]
    with pytest.raises(ValueError):
        apply_to_sandbox_config({}, {}, None)


def test_concurrent_https_clients(proxy):
    _, port, ca = proxy

    def one(i):
        host = ["en.wikipedia.org", f"h{i % 7}.test"][i % 2]
        r, b, c = _tunnel_get(port, ca, host, "/wiki/Marie_Curie")
        c.close()
        return r.status, len(b)

    with ThreadPoolExecutor(64) as pool:
        res = list(pool.map(one, range(256)))
    assert {s for s, _ in res[::2]} == {200} and {s for s, _ in res[1::2]} == {404}


# --------------------------------------------------------------------------- store / recorder


def test_store_redirect_rows(tmp_path):
    st = PageStore(tmp_path / "s.sqlite")
    st.put(Page(url="https://a.org/final", title="F", text="final"))
    st.put_redirect("https://a.org/r1", "https://a.org/r2", 301)
    st.put_redirect("https://a.org/r2", "https://a.org/final", 302)
    st.put_redirect("http://a.org/final", "https://a.org/final/")  # same key: no row
    st.put_redirect("https://a.org/loop1", "https://a.org/loop2")
    st.put_redirect("https://a.org/loop2", "https://a.org/loop1")
    st.put_redirect("https://a.org/final", "https://a.org/elsewhere")  # never over a page
    assert st.get("https://a.org/r1").title == "F"
    raw = st.get("https://a.org/r1", follow_redirects=False)
    assert raw.status == 301 and raw.final_url == "https://a.org/r2" and raw.is_redirect
    assert st.get("https://a.org/loop1") is None
    assert st.get("https://a.org/final").title == "F"
    assert st.bm25("final")[0].url == "https://a.org/final"  # redirect rows are not results


def test_wiki_normalization():
    k = normalize_url("https://en.wikipedia.org/wiki/Marie_Curie")
    assert normalize_url("http://en.m.wikipedia.org/wiki/Marie%20Curie") == k
    assert normalize_url("https://en.wikipedia.org/w/index.php?title=Marie_Curie") == k
    assert normalize_url("https://en.wikipedia.org/wiki/Marie Curie#Life") == k
    assert normalize_url("https://en.wikipedia.org/w/index.php?title=X&action=edit") != \
        normalize_url("https://en.wikipedia.org/wiki/X")
    assert normalize_url("https://m.example.org/a b") == "m.example.org/a%20b"


@pytest.fixture
def live_site():
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            if self.path == "/robots.txt":
                body, ctype = b"User-agent: *\nCrawl-delay: 0\n", "text/plain"
            elif self.path == "/a":
                self.send_response(301)
                self.send_header("Location", "/b")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            elif self.path == "/b":
                self.send_response(302)
                self.send_header("Location", "/c")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            elif self.path == "/c":
                body, ctype = b"<html><title>C</title><body>page c</body></html>", "text/html"
            elif self.path == "/big":
                body, ctype = b"x" * 5000, "text/plain"
            elif self.path == "/img":
                body, ctype = b"\x89PNG", "image/png"
            elif self.path == "/err":
                body, ctype = b"oops", "text/plain"
                self.send_response(503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            else:
                body, ctype = b"{\"k\": 2}", "application/json"
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_recorder_redirects_failures_resume(tmp_path, live_site, ca):
    st = PageStore(tmp_path / "r.sqlite")
    rec = Recorder(st, min_host_interval_s=0.0, max_bytes=1000)
    counts = rec.record_seeds([{"url": f"{live_site}/a"}, {"url": f"{live_site}/big"},
                               {"url": f"{live_site}/img"}, {"url": f"{live_site}/err"},
                               {"url": f"{live_site}/data.json"}], workers=2)
    assert counts["urls"] == 5 and counts["failed"] == 3
    assert st.get(f"{live_site}/a", follow_redirects=False).status == 301
    assert st.get(f"{live_site}/b", follow_redirects=False).status == 302
    assert st.get(f"{live_site}/a").title == "C"
    assert st.get(f"{live_site}/data.json").content_type == "application/json"
    assert st.failure(f"{live_site}/big") == "too-large"
    assert st.failure(f"{live_site}/img") == "non-text"
    assert st.failure(f"{live_site}/err").startswith("server-error")
    rec2 = Recorder(st, min_host_interval_s=0.0, max_bytes=1000)
    rec2.record_seeds([{"url": f"{live_site}/a"}, {"url": f"{live_site}/big"}], workers=1)
    assert rec2.counts["cached"] == 1 and rec2.counts["skipped-failed"] == 1
    # replay: the proxy answers the recorded hops with the recorded statuses
    st.close()
    finalize(str(tmp_path / "r.sqlite"))
    server, base = serve_in_thread(PageStore(tmp_path / "r.sqlite", readonly=True), proxy=True)
    try:
        no_follow = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": base}),
            type("NoRedirect", (urllib.request.HTTPRedirectHandler,),
                 {"redirect_request": lambda *a, **k: None}))
        with pytest.raises(urllib.error.HTTPError) as err:
            no_follow.open(f"{live_site}/a", timeout=5)
        assert err.value.code == 301 and err.value.headers["Location"].endswith("/b")
        follow = urllib.request.build_opener(urllib.request.ProxyHandler({"http": base}))
        with follow.open(f"{live_site}/a", timeout=5) as resp:
            assert b"page c" in resp.read()
    finally:
        server.shutdown()


def test_interleave_by_host():
    seeds = [{"url": "https://a.org/1"}, {"url": "https://a.org/2"}, {"url": "https://b.org/1"},
             {"query": "q"}, {"url": "https://www.a.org/3"}, {"url": "https://c.org/1"}]
    out = interleave_by_host(seeds)
    assert out[0] == {"query": "q"}
    assert [s["url"] for s in out[1:]] == ["https://a.org/1", "https://b.org/1", "https://c.org/1",
                                            "https://a.org/2", "https://www.a.org/3"]


# --------------------------------------------------------------------------- sandbox (end to end)


def _sandbox_supports_ports():
    from oellm_autoexp.rl.sandbox import SandboxConfig, probe_capabilities

    return ("allow_connect_ports" in {f.name for f in dataclasses.fields(SandboxConfig)}
            and probe_capabilities().landlock_abi >= 4)


@pytest.mark.skipif(not _sandbox_supports_ports(), reason="sandbox without allow_connect_ports "
                                                          "or Landlock ABI < 4")
def test_https_from_inside_sandbox(proxy, workspace):
    from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig

    base, port, ca = proxy
    other = socket.socket()
    other.bind(("127.0.0.1", 0))
    other.listen(1)
    cfg = apply_to_sandbox_config({"backend": "rlimit", "timeout_s": 20, "require": ["net", "fs"]},
                                  {"ca_bundle": str(ca.bundle)}, base)
    box = Sandbox(SandboxConfig.from_dict(cfg))
    code = (
        "import socket, sys, urllib.request\n"
        "print(urllib.request.urlopen('https://en.wikipedia.org/wiki/Marie_Curie', timeout=10)"
        ".read()[:40])\n"
        f"s = socket.socket(); s.settimeout(3)\n"
        f"try:\n    s.connect(('127.0.0.1', {other.getsockname()[1]})); print('DIRECT OK')\n"
        "except OSError as e:\n    print('DIRECT BLOCKED', e.errno)\n"
        "import os; print('CA', os.environ['SSL_CERT_FILE'])\n"
    )
    try:
        res = asyncio.run(box.run_python(code, workspace))
    finally:
        other.close()
    assert "b'<html><head><title>Marie Curie</title>" in res.stdout, res.format()
    assert "DIRECT BLOCKED" in res.stdout, res.format()


def test_store_merge(tmp_path):
    a = PageStore(tmp_path / "a.sqlite")
    a.put(Page(url="https://x.org/1", title="A1", text="alpha"))
    a.close()
    b = PageStore(tmp_path / "b.sqlite")
    b.put(Page(url="https://x.org/1", title="B1", text="beta"))
    b.put(Page(url="https://x.org/2", title="B2", text="gamma"), aliases=["https://x.org/two"])
    b.put_redirect("https://x.org/r", "https://x.org/2")
    b.log_failure("https://x.org/bad", "robots")
    b.close()
    a = PageStore(tmp_path / "a.sqlite")
    assert a.merge_from(tmp_path / "b.sqlite") == 2  # x.org/2 + redirect row
    assert a.get("https://x.org/1").title == "A1"  # first one wins
    assert a.get("https://x.org/two").title == "B2" and a.get("https://x.org/r").title == "B2"
    assert a.failure("https://x.org/bad") == "robots"
    assert a.search("gamma", 1)[0].title == "B2"  # FTS filled by the triggers


def test_ensure_service_stages_from_shared(tmp_path, monkeypatch, ca):
    import signal

    from oellm_autoexp.rl.web.netem import autostart_kwargs
    from oellm_autoexp.rl.web.service import ensure_service

    shared = tmp_path / "gpfs"
    shared.mkdir()
    st = PageStore(shared / "web.sqlite")
    st.put(Page(url="https://en.wikipedia.org/wiki/A", title="A", text="alpha page"))
    st.close()
    finalize(str(shared / "web.sqlite"))
    shutil.copytree(ca.dir, shared / "netem_ca", ignore=shutil.ignore_patterns("leaves"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    local = tmp_path / "local" / "web.sqlite"
    kw = autostart_kwargs({"store": str(local), "stage_from": str(shared / "web.sqlite")}, {})
    assert kw["proxy"] and kw["ca_dir"].endswith("local/netem_ca")
    assert ensure_service(str(local), port, wait_s=60, **kw).endswith(str(port))
    pid = int((tmp_path / f"oellm_offline_web_{port}.lock.pid").read_text())
    try:
        assert local.exists() and (local.parent / "netem_ca" / "public" / "ca-bundle.pem").exists()
        conn = http.client.HTTPSConnection("127.0.0.1", port, timeout=10, context=_client_ctx(ca))
        conn.set_tunnel("en.wikipedia.org", 443)
        conn.request("GET", "/wiki/A")
        assert conn.getresponse().status == 200
    finally:
        os.kill(pid, signal.SIGTERM)


def test_env_cli_compact(tmp_path, capsys):
    from oellm_autoexp.rl.web.netem import main

    main(["env", "--proxy", "http://127.0.0.1:8765", "--dir", str(tmp_path / "ca"), "--compact",
          "--assume-files"])
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["allow_connect_ports"] == [8765]
    assert cfg["env"]["WGETRC"] == str(tmp_path / "ca" / "public" / "wgetrc")
    assert cfg["extra_ro_paths"] == [str(tmp_path / "ca" / "public")]
