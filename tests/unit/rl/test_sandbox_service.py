"""Sandbox service on the rollout nodes: workspace lifecycle, tool calls, verifiers, auth,
timeouts, the global concurrency limit, idle GC, and the client pool (routing, dead servers,
full servers, a server lost mid-episode). Services run in-process on 127.0.0.1."""

import asyncio
import json
import socket
import time
import urllib.request

import pytest

from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable
from oellm_autoexp.rl.sandbox_service import (
    Endpoint,
    RemoteToolSet,
    SandboxPool,
    SandboxService,
    SandboxServiceUnavailable,
    parse_endpoints,
    serve_in_thread,
)
from oellm_autoexp.rl.tools import ToolContext, build_toolset, expand_tool_names


def _sandbox_cfg():
    try:
        Sandbox(SandboxConfig())
        return {}
    except SandboxUnavailable:
        return {"require": []}


@pytest.fixture
def make_service(tmp_path):
    started = []

    def make(token=None, **kw):
        kw.setdefault("max_concurrency", 4)
        svc = SandboxService(tmp_path / f"svc{len(started)}", _sandbox_cfg(), token=token, **kw)
        server, url = serve_in_thread(svc)
        started.append((svc, server))
        return svc, url

    yield make
    for svc, server in started:
        server.shutdown()
        server.server_close()
        svc.close()


def run(coro):
    return asyncio.run(coro)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_workspace_lifecycle(make_service):
    svc, url = make_service()
    pool = SandboxPool(url)

    async def main():
        ws = await pool.create(files={"a.txt": "one\ntwo\n"}, sandbox={"timeout_s": 10})
        out = {}
        out["list"] = await ws.call("list_dir", {"path": "."})
        out["read"] = await ws.call("read_file", {"path": "/workspace/a.txt"})
        out["write"] = await ws.call("write_file", {"path": "b/c.txt", "content": "hi"})
        out["bash"] = await ws.call("bash", {"command": "cat b/c.txt; wc -l < a.txt; pwd"})
        out["py"] = await ws.call("python", {"code": "print(6 * 7)"})
        out["bad"] = await ws.call("read_file", {"path": "../../etc/passwd"})
        out["unknown"] = await ws.call("nope", {})
        out["snap"] = await ws.snapshot()
        out["fs"] = await ws.verify({"type": "fs_state", "files": {"b/c.txt": "hi"}}, visible="")
        out["cmd"] = await ws.verify({"type": "command", "command": "test -f a.txt",
                                      "files": {"t.sh": "x"}}, visible="")
        out["stats"] = svc.stats()
        await ws.close()
        out["after"] = svc.stats()
        return out

    out = run(main())
    assert "a.txt" in out["list"]["content"] and not out["list"]["is_error"]
    assert "one" in out["read"]["content"]
    assert out["write"]["content"].startswith("Created /workspace/b/c.txt")
    assert out["bash"]["content"].startswith("[exit code 0]") and "hi" in out["bash"]["content"]
    assert "42" in out["py"]["content"]
    assert out["bad"]["is_error"] and "outside the workspace" in out["bad"]["content"]
    assert out["unknown"]["is_error"]
    assert out["snap"]["b/c.txt"] == "hi"
    assert out["fs"][0] == 1.0 and out["cmd"][0] == 1.0
    assert out["stats"]["workspaces"] == 1 and out["after"]["workspaces"] == 0
    assert [p.name for p in svc.root.iterdir()] == [".oellm_sandbox_service"]  # ws removed


def test_stateless_code_verify(make_service):
    _svc, url = make_service()
    pool = SandboxPool(url)
    spec = {"type": "code", "mode": "assert", "tests": "assert add(2, 3) == 5"}
    good = "```python\ndef add(a, b):\n    return a + b\n```"
    assert run(pool.verify(spec, visible=good, finish_reason="stop"))[0] == 1.0
    assert run(pool.verify(spec, visible=good.replace("+", "-")))[0] == 0.0


def test_auth_required(make_service):
    svc, url = make_service(token="s3cret")
    with urllib.request.urlopen(f"{url}/health") as r:  # health is public
        assert json.loads(r.read())["ok"]
    with pytest.raises(SandboxServiceUnavailable, match="401"):
        run(SandboxPool([Endpoint(url, None)]).create())
    with pytest.raises(SandboxServiceUnavailable, match="401"):
        run(SandboxPool([Endpoint(url, "wrong")]).create())
    ws = run(SandboxPool([Endpoint(url, "s3cret")]).create())
    assert svc.stats()["workspaces"] == 1
    run(ws.close())


def test_client_limits_only(make_service):
    """Clients can change limits but not isolation settings."""
    svc, url = make_service()
    pool = SandboxPool(url)
    ws = run(pool.create(sandbox={"timeout_s": 1.5, "require": [], "seccomp": False,
                                  "allow_connect_ports": [22]}))
    entry = svc._entries[ws.id]
    assert entry.sandbox.config.timeout_s == 1.5
    assert entry.sandbox.config.seccomp is True and not entry.sandbox.config.allow_connect_ports
    res = run(ws.call("bash", {"command": "sleep 20"}))
    assert "timed out" in res["content"]
    run(ws.close())


def test_global_concurrency_limit(make_service):
    svc, url = make_service(max_concurrency=2)
    pool = SandboxPool(url)

    async def main():
        spaces = [await pool.create() for _ in range(4)]
        t0 = time.monotonic()
        res = await asyncio.gather(*[w.call("bash", {"command": "sleep 0.6"}) for w in spaces])
        dt = time.monotonic() - t0
        for w in spaces:
            await w.close()
        return res, dt

    res, dt = run(main())
    assert all(r["content"].startswith("[exit code 0]") for r in res)
    assert dt >= 1.15  # 4 commands, 2 at a time


def test_idle_gc_and_unknown_workspace(make_service):
    svc, url = make_service(idle_ttl_s=0.2)
    pool = SandboxPool(url)
    ws = run(pool.create())
    time.sleep(0.3)
    assert svc.gc() == 1 and svc.stats()["workspaces"] == 0

    toolset = RemoteToolSet(build_toolset(expand_tool_names(["fs"])))
    ctx = ToolContext()
    ctx.extra["remote"] = ws
    res = run(toolset.call("list_dir", {}, ctx))
    assert res.is_error and ctx.fatal and "infra_error" in ctx.extra


def test_max_workspaces_routes_to_next_server(make_service):
    svc1, url1 = make_service(max_workspaces=1)
    svc2, url2 = make_service(max_workspaces=10)
    pool = SandboxPool(f"{url1},{url2}")

    async def main():
        spaces = [await pool.create(key=str(i)) for i in range(3)]
        counts = (svc1.stats()["workspaces"], svc2.stats()["workspaces"])
        for w in spaces:
            await w.close()
        return counts

    assert run(main()) == (1, 2)


def test_routing_balances_and_skips_dead(make_service):
    svc1, url1 = make_service()
    svc2, url2 = make_service()
    dead = f"http://127.0.0.1:{_free_port()}"
    pool = SandboxPool([dead, url1, url2])

    async def main():
        spaces = [await pool.create(key=str(i)) for i in range(6)]
        counts = (svc1.stats()["workspaces"], svc2.stats()["workspaces"])
        for w in spaces:
            await w.close()
        return counts

    assert run(main()) == (3, 3)
    assert pool.endpoints[0].down_until > time.monotonic()


def test_all_servers_dead_fails_loudly():
    pool = SandboxPool([f"http://127.0.0.1:{_free_port()}"], connect_retries=1)
    with pytest.raises(SandboxServiceUnavailable):
        run(pool.create())


def test_remote_toolset_local_tools_and_lost_server(make_service, tmp_path):
    svc, url = make_service()
    pool = SandboxPool(url)
    toolset = RemoteToolSet(build_toolset(["write_file", "bash"], {"tools": [
        {"name": "ping", "responses": [{"match": {}, "response": "pong"}]}]}))
    ws = run(pool.create())
    ctx = ToolContext()
    ctx.extra["remote"] = ws
    r = run(toolset.call("write_file", {"path": "x", "content": "1"}, ctx))
    assert not r.is_error
    assert run(toolset.call("ping", {}, ctx)).content == "pong"  # mock API: client side
    r = run(toolset.call("bash", {}, ctx))  # validated on the client
    assert r.is_error and "missing required argument" in r.content
    assert [e["name"] for e in ctx.call_log] == ["write_file", "ping", "bash"]
    svc._drop(ws.id)  # the server lost the workspace (restart)
    r = run(toolset.call("bash", {"command": "ls"}, ctx))
    assert r.is_error and "episode terminated" in r.content and ctx.fatal


def test_quota_fatal_propagates(make_service):
    svc, url = make_service()
    pool = SandboxPool(url)
    ws = run(pool.create(sandbox={"workspace_quota_mb": 1}))
    toolset = RemoteToolSet(build_toolset(["bash"]))
    ctx = ToolContext()
    ctx.extra["remote"] = ws
    r = run(toolset.call("bash", {"command": "head -c 2000000 /dev/zero > big"}, ctx))
    assert "quota exceeded" in r.content and ctx.fatal and "quota" in ctx.fatal
    run(ws.close())


def test_parse_endpoints(tmp_path, monkeypatch):
    f = tmp_path / "eps"
    f.write_text("http://n1:8400 tok1\n\n# comment\nn2:8400\n")
    monkeypatch.setenv("OELLM_RL_SANDBOX_TOKEN", "envtok")
    eps = parse_endpoints(f"@{f}")
    assert [(e.url, e.token) for e in eps] == [("http://n1:8400", "tok1"),
                                               ("http://n2:8400", "envtok")]
    assert parse_endpoints("$OELLM_UNSET_VAR_X") == []
    with pytest.raises(SandboxServiceUnavailable):
        parse_endpoints(f"@{tmp_path}/missing")


def test_root_guard(tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "keep.txt").write_text("x")
    with pytest.raises(ValueError, match="not a service root"):
        SandboxService(foreign, _sandbox_cfg())
    assert (foreign / "keep.txt").exists()
    svc = SandboxService(tmp_path / "own", _sandbox_cfg())
    (svc.root / "stale").mkdir()
    svc.close()
    svc = SandboxService(tmp_path / "own", _sandbox_cfg())  # restart: own leftovers wiped
    assert not (svc.root / "stale").exists()
    svc.close()
