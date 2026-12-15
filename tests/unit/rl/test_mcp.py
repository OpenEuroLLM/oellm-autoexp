"""Tests for the MCP client and the reference filesystem MCP server (rl/mcp.py)."""

from __future__ import annotations

import asyncio
import os
import sys
import textwrap

import pytest

from oellm_autoexp.rl.mcp import MCPClient, MCPError, MCPPool, tool_name

PY = sys.executable


def fs_spec(root):
    return {"name": "fs", "command": [PY, "-m", "oellm_autoexp.rl.mcp_servers.fs_server", "--root", str(root)]}


def test_tool_name_is_sanitised_and_bounded():
    assert tool_name("fs", "read_file") == "mcp__fs__read_file"
    assert tool_name("my server", "a.b/c") == "mcp__my_server__a_b_c"
    assert len(tool_name("x" * 200, "y" * 200)) == 64


def test_list_tools_and_openai_schema(tmp_path):
    with MCPClient(fs_spec(tmp_path)["command"], name="fs") as c:
        tools = c.list_tools()
        names = sorted(t.name for t in tools)
        assert names == ["list_dir", "read_file", "search_files", "write_file"]
        schemas = c.openai_tools()
        assert all(s["type"] == "function" for s in schemas)
        assert {s["function"]["name"] for s in schemas} == {f"mcp__fs__{n}" for n in names}
        assert c.server_info.get("name") == "oellm-fs"


def test_round_trip_through_the_pool(tmp_path):
    with MCPPool([fs_spec(tmp_path)]) as pool:
        assert set(pool.tools) == {f"mcp__fs__{n}" for n in
                                   ("list_dir", "read_file", "search_files", "write_file")}
        assert not pool.errors
        assert "wrote" in pool.call("mcp__fs__write_file", {"path": "a/b.txt", "content": "hello world"})["text"]
        assert pool.call("mcp__fs__read_file", {"path": "a/b.txt"})["text"] == "hello world"
        assert "b.txt" in pool.call("mcp__fs__list_dir", {"path": "a"})["text"]
        assert "a/b.txt:1:" in pool.call("mcp__fs__search_files", {"pattern": "hello"})["text"]
        assert "hello world" in (tmp_path / "a" / "b.txt").read_text()


def test_traversal_and_missing_file_are_tool_errors(tmp_path):
    with MCPPool([fs_spec(tmp_path)]) as pool:
        bad = pool.call("mcp__fs__read_file", {"path": "../outside.txt"})
        assert bad["is_error"] and "escapes" in bad["text"]
        missing = pool.call("mcp__fs__read_file", {"path": "nope.txt"})
        assert missing["is_error"] and "not a file" in missing["text"]
        unknown = pool.call("mcp__fs__write_file", {"path": "/etc/passwd", "content": "x"})
        assert unknown["is_error"]


def test_unknown_tool_name_raises(tmp_path):
    with MCPPool([fs_spec(tmp_path)]) as pool:
        with pytest.raises(MCPError):
            pool.call("mcp__fs__nope", {})


def test_server_that_exits_is_reported(tmp_path):
    with MCPPool([{"name": "dead", "command": [PY, "-c", "import sys; sys.exit(3)"]}]) as pool:
        assert "dead" in pool.errors
        assert not pool.tools


def test_startup_timeout(tmp_path):
    with pytest.raises(MCPError):
        MCPClient([PY, "-c", "import time; time.sleep(30)"], name="slow",
                  startup_timeout_s=0.5).start()


def test_bad_json_line_is_tolerated(tmp_path):
    script = textwrap.dedent(
        """
        import sys, json
        for line in sys.stdin:
            m = json.loads(line)
            if m.get("method") == "initialize":
                sys.stdout.write("not json\\n")
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": {"protocolVersion": "x", "capabilities": {}, "serverInfo": {"name": "j"}}}) + "\\n")
            elif m.get("method") == "tools/list":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": {"tools": [{"name": "t", "description": "d", "inputSchema": {"type": "object", "properties": {}}}]}}) + "\\n")
            sys.stdout.flush()
        """
    )
    with MCPClient([PY, "-c", script], name="j") as c:
        assert [t.name for t in c.list_tools()] == ["t"]


def test_toolset_integration(tmp_path):
    from oellm_autoexp.rl.tools import ToolContext, build_toolset

    ts = build_toolset(["mcp"], mcp_spec=[fs_spec(tmp_path)])
    ctx = ToolContext()
    ok = asyncio.run(ts.call("mcp__fs__write_file", {"path": "x.txt", "content": "abc"}, ctx))
    assert not ok.is_error
    err = asyncio.run(ts.call("mcp__fs__read_file", {"path": "../escape"}, ctx))
    assert err.is_error and "escapes" in err.content
    bad_args = asyncio.run(ts.call("mcp__fs__write_file", {"path": "x.txt"}, ctx))
    assert bad_args.is_error and "missing required argument" in bad_args.content
