import asyncio
import json
import os

import pytest

from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable
from oellm_autoexp.rl.tools import (
    ToolContext,
    ToolSet,
    build_toolset,
    expand_tool_names,
    validate_arguments,
)


def call(ts, name, args, ctx):
    return asyncio.run(ts.call(name, args, ctx))


@pytest.fixture
def fs(workspace):
    workspace.write_files({
        "src/app.py": "def main():\n    return 1\n\n\ndef helper():\n    return 2\n",
        "src/util.py": "VALUE = 3\n",
        "README.md": "hello\nworld\n",
    })
    return build_toolset(expand_tool_names(["fs"])), ToolContext(workspace=workspace)


def test_expand_and_schemas():
    names = expand_tool_names(["fs", "exec", "web", "read_file"])
    assert names[:6] == ["list_dir", "read_file", "write_file", "edit_file", "grep", "glob"]
    assert names.count("read_file") == 1 and "bash" in names and "web_fetch" in names
    ts = build_toolset(names)
    for schema in ts.schemas():
        assert schema["type"] == "function" and schema["function"]["parameters"]["type"] == "object"
    with pytest.raises(ValueError):
        build_toolset(["rm_rf"])


def test_validate_arguments():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}, "s": {"type": "string"}},
              "required": ["s"], "additionalProperties": False}
    assert validate_arguments(schema, {"s": "x", "n": 3}) is None
    assert "missing" in validate_arguments(schema, {"n": 3})
    assert "type integer" in validate_arguments(schema, {"s": "x", "n": "3"})
    assert "type integer" in validate_arguments(schema, {"s": "x", "n": True})
    assert "unknown" in validate_arguments(schema, {"s": "x", "z": 1})


def test_list_read_write_edit(fs):
    ts, ctx = fs
    out = call(ts, "list_dir", {"depth": 2}, ctx).content
    assert "src/app.py" in out and "README.md" in out and ".tmp" not in out
    out = call(ts, "read_file", {"path": "/workspace/src/app.py", "offset": 2, "limit": 1}, ctx)
    assert out.content.startswith("     2\t    return 1") and "more lines" in out.content
    res = call(ts, "write_file", {"path": "new/dir/f.txt", "content": "abc"}, ctx)
    assert not res.is_error and (ctx.workspace.root / "new/dir/f.txt").read_text() == "abc"
    res = call(ts, "edit_file", {"path": "src/app.py", "old_str": "return", "new_str": "yield"}, ctx)
    assert res.is_error and "occurs 2 times" in res.content
    res = call(ts, "edit_file", {"path": "src/app.py", "old_str": "return 2",
                                 "new_str": "return 22"}, ctx)
    assert not res.is_error and "return 22" in (ctx.workspace.root / "src/app.py").read_text()
    res = call(ts, "edit_file", {"path": "src/app.py", "old_str": "nope", "new_str": "x"}, ctx)
    assert res.is_error and "not found" in res.content


def test_grep_and_glob(fs):
    ts, ctx = fs
    out = call(ts, "grep", {"pattern": r"def \w+", "include": "*.py"}, ctx).content
    assert "/workspace/src/app.py:1: def main():" in out and "helper" in out
    assert call(ts, "grep", {"pattern": "zzz"}, ctx).content == "No matches."
    assert call(ts, "grep", {"pattern": "("}, ctx).is_error
    out = call(ts, "glob", {"pattern": "**/*.py"}, ctx).content.splitlines()
    assert out == ["/workspace/src/app.py", "/workspace/src/util.py"]


def test_fs_confinement(fs, tmp_path):
    ts, ctx = fs
    (tmp_path / "secret").write_text("s")
    for name, args in [("read_file", {"path": "../../etc/passwd"}),
                       ("read_file", {"path": "/etc/passwd"}),
                       ("write_file", {"path": str(tmp_path / "x"), "content": "x"}),
                       ("list_dir", {"path": ".."}),
                       ("glob", {"pattern": "../*"})]:
        res = call(ts, name, args, ctx)
        assert res.is_error, (name, args, res.content)
    os.symlink(str(tmp_path / "secret"), ctx.workspace.root / "link")
    res = call(ts, "read_file", {"path": "link"}, ctx)
    assert res.is_error and "outside the workspace" in res.content
    assert not (tmp_path / "x").exists()


def test_unknown_tool_and_bad_args_logged(fs):
    ts, ctx = fs
    res = call(ts, "rm", {}, ctx)
    assert res.is_error and "unknown tool" in res.content
    res = call(ts, "read_file", {}, ctx)
    assert res.is_error and "missing required argument 'path'" in res.content
    assert [e["name"] for e in ctx.call_log] == ["rm", "read_file"]
    assert all(e["error"] for e in ctx.call_log)


def test_output_truncation(fs):
    ts, ctx = fs
    ctx.workspace.write_files({"big.txt": "line\n" * 5000})
    ctx.max_output_chars = 500
    res = call(ts, "read_file", {"path": "big.txt"}, ctx)
    assert len(res.content) <= 500 and "truncated" in res.content


def _sandbox():
    try:
        return Sandbox(SandboxConfig(timeout_s=10))
    except SandboxUnavailable:
        pytest.skip("no isolating sandbox backend")


def test_exec_tools(workspace):
    ts = build_toolset(["python", "bash", "read_file"])
    ctx = ToolContext(workspace=workspace, sandbox=_sandbox())
    out = call(ts, "python", {"code": "open('r.txt','w').write('42'); print(6*7)"}, ctx).content
    assert out.startswith("[exit code 0]") and "42" in out
    assert call(ts, "read_file", {"path": "r.txt"}, ctx).content.endswith("42")
    out = call(ts, "bash", {"command": "ls; echo err >&2; exit 2"}, ctx).content
    assert "[exit code 2]" in out and "r.txt" in out and "stderr:\nerr" in out


def test_exec_quota_is_fatal(workspace):
    box = Sandbox(SandboxConfig(timeout_s=10, workspace_quota_mb=1)) if _sandbox() else None
    ts = build_toolset(["bash"])
    ctx = ToolContext(workspace=workspace, sandbox=box)
    out = call(ts, "bash", {"command": "head -c 3000000 /dev/zero > big.bin"}, ctx).content
    assert "quota exceeded" in out and ctx.fatal


def test_mock_api_stateful():
    spec = {
        "state": {"logged_in": False},
        "tools": [
            {"name": "login", "parameters": {"type": "object", "properties": {"user": {"type": "string"}}},
             "responses": [{"match": {"user": "ada"}, "set_state": {"logged_in": True},
                            "response": {"ok": True}}]},
            {"name": "get_order", "parameters": {"type": "object",
                                                 "properties": {"order_id": {"type": ["string", "integer"]}},
                                                 "required": ["order_id"]},
             "responses": [
                 {"match": {"order_id": "A17"}, "when_state": {"logged_in": True},
                  "response": {"status": "shipped"}},
                 {"match": {"order_id": "A17"}, "response": {"error": "login required"}},
             ]},
        ],
    }
    from oellm_autoexp.rl.tools.mock_api import MockState

    ts = build_toolset([], mock_api_spec=spec)
    ctx = ToolContext(mock_api=MockState(spec))
    assert "login required" in call(ts, "get_order", {"order_id": "a17 "}, ctx).content
    assert json.loads(call(ts, "login", {"user": " Ada"}, ctx).content) == {"ok": True}
    assert json.loads(call(ts, "get_order", {"order_id": "A17"}, ctx).content)["status"] == "shipped"
    assert "no matching record" in call(ts, "get_order", {"order_id": "B1"}, ctx).content
    assert ctx.mock_api.state == {"logged_in": True}
    assert spec["state"] == {"logged_in": False}  # task spec not mutated
    assert isinstance(ts, ToolSet) and len(ts) == 2
