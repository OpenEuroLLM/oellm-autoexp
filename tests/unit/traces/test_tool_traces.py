"""Tool-trace generators (docs/nucleus_hybrid_posttraining/tool_traces.md): mock domains, filters, the
function-calling loop with a scripted teacher / user simulator / tool simulator / judge, environment sessions with
follow-ups, export to SFT rows + masked chat documents, pi session conversion (and a real pi run in the sandbox
against a scripted HTTP teacher when node + pi are installed)."""

from __future__ import annotations

import ast
import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))

from oellm_autoexp.traces import tool_domains as td  # noqa: E402
from oellm_autoexp.traces.generate import TeacherConfig  # noqa: E402
from oellm_autoexp.traces.tool_common import export_row, summarize  # noqa: E402
from oellm_autoexp.traces.tool_filters import FilterConfig, check_conversation  # noqa: E402

T = TeacherConfig(name="mock", model="teacher", base_urls=["http://x"], sampling={"max_tokens": 256})


def _call(name, **args):
    return {"name": name, "arguments": args}


# ------------------------------------------------------------------------------------------------ domains

def test_every_domain_kind_builds_and_tools_validate():
    from oellm_autoexp.rl.tools import validate_arguments

    items = td.pool_items(150, seed=3)
    assert {i["domain"] for i in items} == set(td.DOMAINS)
    for it in items:
        sc = td.make_scenario(it["domain"], it["scenario_kind"], it["seed"])
        assert sc is not None and sc.goal and sc.persona
        for s in sc.schemas():
            p = s["function"]["parameters"]
            assert p["type"] == "object" and set(p["required"]) <= set(p["properties"])
            assert validate_arguments(p, {}) is None or p["required"]
        # deterministic rebuild
        sc2 = td.make_scenario(it["domain"], it["scenario_kind"], it["seed"])
        assert sc2.goal == sc.goal and json.dumps(sc2.state, sort_keys=True) == json.dumps(sc.state, sort_keys=True)


def test_retail_scenario_verifies_real_state_changes():
    it = next(i for i in td.pool_items(400, seed=5) if i["domain"] == "retail" and i["scenario_kind"] == "multi_step")
    sc = td.make_scenario("retail", "multi_step", it["seed"])
    ts = sc.toolset(sc.state)
    from oellm_autoexp.rl.tools import ToolContext

    ctx = ToolContext()
    target = sc.goal.split("order ")[1].split(" ")[0]
    run = lambda n, a: json.loads(asyncio.run(ts.call(n, a, ctx)).content)  # noqa: E731
    assert "error" in run("cancel_order", {"order_id": target})            # not authenticated yet
    assert not sc.verify(sc.state, [f"cancelled {target}"])[0]
    assert run("find_customer", {"email": sc.known_info["email"], "zip_code": sc.known_info["zip_code"]})["name"]
    assert run("cancel_order", {"order_id": target})["status"] == "cancelled"
    ok, info = sc.verify(sc.state, [f"Your order {target} is cancelled."])
    assert ok, info
    assert "error" in run("cancel_order", {"order_id": target})            # already cancelled
    # schema validation from rl.tools: unknown argument rejected before the backend runs
    assert asyncio.run(ts.call("cancel_order", {"order_id": target, "force": True}, ctx)).is_error


def test_bank_refusal_and_parallel_checks():
    seeds = td.pool_items(400, seed=7)
    ref = next(i for i in seeds if i["domain"] == "banking" and i["scenario_kind"] == "refusal")
    sc = td.make_scenario("banking", "refusal", ref["seed"])
    foreign = next(k for k, v in sc.state["accounts"].items() if v["owner"] != sc.state["owner"])
    ts = sc.toolset(sc.state)
    from oellm_autoexp.rl.tools import ToolContext

    out = asyncio.run(ts.call("transfer", {"from_account_id": foreign, "to": "CHE-1", "amount": 300}, ToolContext()))
    assert "access denied" in out.content and sc.verify(sc.state, ["I can't do that."])[0]


# ------------------------------------------------------------------------------------------------ filters

def _conv(*turns, schemas=None):
    from oellm_autoexp.rl.chat import system_with_tools

    schemas = schemas or [{"type": "function", "function": {"name": "get", "description": "", "parameters": {
        "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"],
        "additionalProperties": False}}}]
    return [{"role": "system", "content": system_with_tools("sys", schemas)}] + list(turns), schemas


def _a(text="", calls=(), think="r"):
    s = f"<think>\n{think}\n</think>\n\n{text}"
    for c in calls:
        s += "\n<tool_call>\n" + json.dumps(c) + "\n</tool_call>"
    return {"role": "assistant", "content": s}


def _t(x):
    return {"role": "tool", "content": f"<tool_response>\n{x}\n</tool_response>"}


def test_filters_reasons():
    u = {"role": "user", "content": "hi"}
    good, sch = _conv(u, _a(calls=[_call("get", id="1")]), _t('{"a": 1}'), _a("done"))
    assert check_conversation(good, sch)[0] == []
    assert check_conversation(good)[0] == []                              # schemas read from the system turn
    bad = {
        "hallucinated_tool": _conv(u, _a(calls=[_call("nope", id="1")]), _t("x"), _a("done"))[0],
        "hallucinated_arg": _conv(u, _a(calls=[_call("get", id="1", extra=2)]), _t("x"), _a("done"))[0],
        "schema_violation": _conv(u, _a(calls=[_call("get", id=3)]), _t("x"), _a("done"))[0],
        "unfinished": _conv(u, _a(calls=[_call("get", id="1")]), _t("x"))[0],
        "invalid_call_json": _conv(u, {"role": "assistant", "content": "<tool_call>\n{bad json\n</tool_call>"},
                                   _t("x"), _a("done"))[0],
        "call_loop": _conv(u, *[x for _ in range(3) for x in (_a(calls=[_call("get", id="1")]), _t("x"))],
                           _a("done"))[0],
        "repetition": _conv(u, _a("This sentence is repeated many times here. " * 8))[0],
        "unclosed_think": _conv(u, {"role": "assistant", "content": "<think>\nstill thinking"})[0],
    }
    for reason, conv in bad.items():
        reasons, _ = check_conversation(conv, sch, FilterConfig(min_assistant_turns=1))
        assert reason in reasons, (reason, reasons)
    reasons, st = check_conversation(_conv(u, _a("x"))[0], sch)
    assert "assistant_turns" in reasons and st["assistant_turns"] == 1


# ------------------------------------------------------------------------------------------------ generator 1

def _fc_policy(state):
    """Scripted teacher + user simulator + tool simulator + designer + judge over the MockChatClient."""
    def policy(messages, n, sampling, tools):
        sys_ = messages[0]["content"] if messages[0]["role"] == "system" else ""
        last = messages[-1]
        if "role-playing a human USER" in sys_:
            mine = sum(m["role"] == "assistant" for m in messages)
            return [{"content": "[DONE]" if mine >= 2 else ("Please cancel my order." if mine == 0 else "yes")}]
        if sys_.startswith("You are the backend"):
            return [{"content": '{"status": "ok", "id": "R1"}'}]
        if last["content"].startswith("Design a realistic"):
            from fake_teacher import DESIGN
            return [{"content": "```json\n" + json.dumps(DESIGN) + "\n```"}]
        if "VERDICT" in sys_:
            return [{"content": "fine\nVERDICT: YES"}]
        # assistant
        if last["role"] == "user" and tools and state.get("calls"):
            c = state["calls"].pop(0)
            return [{"reasoning": "call", "content": "", "tool_calls": c}]
        ans = state.get("answer", "Done.")
        if isinstance(ans, list):
            ans = ans.pop(0) if len(ans) > 1 else ans[0]
        return [{"reasoning": "answer", "content": ans}]
    return policy


def test_fc_mock_conversation_verified_and_exported(mock_client_cls, tokenizer_path, tmp_path):
    from oellm_autoexp.traces.tool_conversations import FCConfig, run_fc_item
    from oellm_autoexp.traces.user_sim import UserSimulator

    it = next(i for i in td.pool_items(400, seed=5) if i["domain"] == "retail" and i["scenario_kind"] == "multi_step")
    sc = td.make_scenario("retail", "multi_step", it["seed"])
    target = sc.goal.split("order ")[1].split(" ")[0]
    k = sc.known_info
    state = {"calls": [[_call("find_customer", email=k["email"], zip_code=k["zip_code"])],
                       [_call("cancel_order", order_id=target)]],
             "answer": ["You are verified. Shall I cancel it?", f"Order {target} is cancelled."]}
    # one tool call per user turn in this script: turn 1 authenticates + answers, turn 2 cancels + answers
    client = mock_client_cls(_fc_policy(state))
    rec = asyncio.run(run_fc_item(it, T, client, UserSimulator(client), FCConfig()))
    assert rec["error"] is None and rec["verify"]["ok"], rec["verify"]
    assert rec["keep"], rec["drop_reasons"]
    assert rec["stats"]["user_turns"] == 2 and rec["stats"]["tool_calls"] == 2
    row = export_row(rec)
    assert row["source"] == "tooltraces_fc_mock_mock"
    assert row["messages"][0]["role"] == "system" and row["messages"][0]["content"].endswith("</tools>")
    assert '"name": "cancel_order"' in row["messages"][0]["content"]
    # negative: a teacher that never cancels fails verification
    rec2 = asyncio.run(run_fc_item(it, T, mock_client_cls(_fc_policy({"calls": []})),
                                   UserSimulator(mock_client_cls(_fc_policy({}))), FCConfig()))
    assert not rec2["keep"] and "verify_failed" in rec2["drop_reasons"]
    # masked chat documents: assistant (calls + reasoning) trained, tool / user / system masked
    src = tmp_path / "rows.jsonl"
    src.write_text(json.dumps(row) + "\n")
    out = tmp_path / "masked"
    r = subprocess.run([sys.executable, str(ROOT / "scripts/posttrain/anneal/build_chat_mask_data.py"),
                        "--input", str(src), "--out-dir", str(out), "--tokenizer", tokenizer_path, "--workers", "1",
                        "--mode-flag", "none"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_path)
    prefix = next(out.glob("*_text_document.bin")).with_suffix("")
    ids = np.fromfile(str(prefix) + ".bin", dtype=np.int32)
    mask = np.fromfile(str(prefix) + ".lossmask", dtype=np.uint8)
    assert len(ids) == len(mask)
    trained = tok.decode(ids[mask > 0])
    masked = tok.decode(ids[mask == 0])
    assert '"name": "cancel_order"' in trained and "<think>" in trained
    assert "<tool_response>" in masked and "Please cancel my order." in masked and "<tools>" in masked
    assert "<tool_response>" not in trained and "Brightdesk" not in trained


def test_fc_sim_designed_scenario_with_tool_sim_and_judge(mock_client_cls):
    from oellm_autoexp.traces.tool_conversations import (FCConfig, GoalJudge, design_scenario, run_fc_item,
                                                         validate_designed)

    state = {"calls": [[_call("list_bikes", station="central")], [_call("rent_bike", bike_id="B1", hours=2)]],
             "answer": ["Bike B1 is available. Rent it?", "Bike B1 is yours for 2 hours."]}
    client = mock_client_cls(_fc_policy(state))
    sc, usage, probs = asyncio.run(design_scenario(client, "bike sharing", "multi_step"))
    assert sc and not probs and usage["requests"] == 1
    assert validate_designed({**sc, "tools": [{"name": "bad name", "parameters": {}}]})

    class J:  # JudgeClient stand-in (sync)
        def judge(self, msgs, sampling):
            assert "[ASSISTANT TOOL CALL]" in msgs[1]["content"] and "[TOOL RESULT]" in msgs[1]["content"]
            return {"text": "ok\nVERDICT: YES"}

    from oellm_autoexp.traces.user_sim import UserSimulator

    rec = asyncio.run(run_fc_item({"id": "s1", "kind": "sim", "scenario": sc, "seed": 1}, T, client,
                                  UserSimulator(client), FCConfig(), judge=GoalJudge(J())))
    assert rec["keep"], rec["drop_reasons"]
    assert rec["verify"]["info"]["tool_sim"]["calls"] == 2 and rec["verify"]["ok"] is True
    assert "read_only" not in json.dumps(rec["tools"])                  # designer metadata not shown to the model


def test_tool_simulator_cache_and_invalid_json(mock_client_cls):
    from oellm_autoexp.traces.tool_conversations import ToolSimulator
    from fake_teacher import DESIGN

    n = {"k": 0}

    def pol(messages, n_, s, t):
        n["k"] += 1
        return [{"content": "not json" if "rent_bike" in messages[-1]["content"] else '{"bikes": []}'}]
    sim = ToolSimulator(mock_client_cls(pol), DESIGN)
    a = asyncio.run(sim.call("list_bikes", {"station": "central"}))
    b = asyncio.run(sim.call("list_bikes", {"station": "central"}))
    assert a == b and sim.cache_hits == 1 and n["k"] == 1                 # identical read served from the cache
    c = asyncio.run(sim.call("rent_bike", {"bike_id": "B1", "hours": 1}))
    assert "error" in c and "tool_sim_invalid_json" in sim.problems
    asyncio.run(sim.call("list_bikes", {"station": "central"}))          # a write invalidates the cache
    assert sim.cache_hits == 1


# ------------------------------------------------------------------------------------------------ generator 2

def test_env_data_multi_session_with_followups(mock_client_cls):
    from oellm_autoexp.traces.env_followups import EnvConfig, run_env_session
    from oellm_autoexp.traces.tool_sessions import make_sessions
    from oellm_autoexp.traces.user_sim import UserSimulator

    s = make_sessions(1, seed=2, families={"data_multi": 1.0})[0]
    answers = list(s["meta"]["answers"])
    assert len(s["segments"]) >= 2 and all(seg["verifier"] for seg in s["segments"])

    def pol(messages, n, sampling, tools):
        last = messages[-1]
        if last["role"] == "user" and "asking for the following" in last["content"]:   # rephrase
            req = last["content"].split("asking for the following", 1)[1].split("\n\n", 1)[1].rsplit(
                "\n\nWrite only", 1)[0]
            return [{"content": "So, " + req}]
        if last["role"] == "user":
            return [{"reasoning": "ls", "content": "", "tool_calls": [_call("list_dir", path=".")]}]
        k = sum(m["role"] == "user" for m in messages) - 1
        return [{"reasoning": "solve", "content": f"<answer>{answers[k]}</answer>"}]
    client = mock_client_cls(pol)
    rec = asyncio.run(run_env_session(s, T, client, EnvConfig(), UserSimulator(client),
                                      {"backend": "rlimit", "require": []}))
    assert rec["error"] is None and rec["keep"], (rec.get("drop_reasons"), rec["verify"])
    assert [g["reward"] for g in rec["verify"]["segments"]] == [1.0] * len(answers)
    assert rec["verify"]["segments"][1]["rephrased"] is True
    assert rec["stats"]["user_turns"] == len(answers)
    st = summarize([rec])
    assert st["env"]["kept"] == 1


def test_sessions_families_build():
    from oellm_autoexp.traces.tool_sessions import make_sessions

    out = make_sessions(6, seed=1, families={"fs_chain": 1.0, "repo_two_bug": 1.0})
    assert {s["family"] for s in out} <= {"fs_chain", "repo_two_bug"} and len(out) == 6
    for s in out:
        assert len(s["segments"]) >= 2 and s["segments"][-1]["verifier"]


# ------------------------------------------------------------------------------------------------ generator 3

def test_pi_session_conversion():
    from oellm_autoexp.traces.pi_harness import normalizer, session_to_conversation

    ws, pi = "/tmp/ep123", "/opt/node/lib/node_modules/@earendil-works/pi-coding-agent"
    e = [{"type": "session", "version": 3, "id": "s", "cwd": f"{ws}/project"},
         {"type": "message", "id": "a", "parentId": None, "message": {
             "role": "system", "content": "", "sections": {"preamble": "You are pi.", "cwd": f"<cwd>\n{ws}/project\n</cwd>",
                                                         "docs": f"<docs>\n{pi}/README.md\n</docs>"},
             "toolsAdded": [{"name": "bash", "description": "Run", "parameters": {
                 "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}]}},
         {"type": "message", "id": "b", "parentId": "a", "message": {"role": "user", "content": "list files"}},
         {"type": "message", "id": "c", "parentId": "b", "message": {
             "role": "assistant", "stopReason": "toolUse", "model": "teacher", "content": [
                 {"type": "thinking", "thinking": "use ls"},
                 {"type": "toolCall", "id": "1", "name": "bash", "arguments": {"command": f"ls {ws}/project"}}]}},
         {"type": "message", "id": "d", "parentId": "c", "message": {
             "role": "toolResult", "toolCallId": "1", "toolName": "bash", "isError": False,
             "content": [{"type": "text", "text": "a.py"}]}},
         {"type": "message", "id": "e", "parentId": "d", "message": {
             "role": "assistant", "stopReason": "stop", "model": "teacher",
             "content": [{"type": "text", "text": "There is a.py."}]}}]
    conv, schemas, info = session_to_conversation(e, normalizer(ws, pi))
    assert not info["problems"] and [m["role"] for m in conv] == ["system", "user", "assistant", "tool", "assistant"]
    assert conv[0]["content"].startswith("You are pi.\n\n<cwd>\n/home/user/project\n</cwd>")
    assert "/usr/local/lib/node_modules/@earendil-works/pi-coding-agent/README.md" in conv[0]["content"]
    assert '"command": "ls /home/user/project"' in conv[2]["content"] and "<think>\nuse ls\n</think>" in conv[2]["content"]
    assert schemas[0]["function"]["name"] == "bash"
    assert check_conversation(conv, schemas, FilterConfig(min_assistant_turns=2))[0] == []
    rec = {"id": "p", "generator": "pi", "teacher": "t", "conversation": conv, "tools": schemas, "keep": True}
    row = export_row(rec)
    sys_txt = row["messages"][0]["content"]                              # pi's prose + our JSON <tools> block
    assert sys_txt.endswith('"required": ["command"]}}}\n</tools>') and "</docs>\n\n<tools>\n{" in sys_txt


def _hidden_test_source(repo_name, failing):
    from oellm_autoexp.rl.envs import repo_bugfix as rb

    repo = next(r for r in rb.load_library() if r.name == repo_name)
    tree = ast.parse(repo.hidden)
    head = "\n".join(ast.get_source_segment(repo.hidden, n) for n in tree.body
                     if isinstance(n, (ast.Import, ast.ImportFrom)))
    fns = [ast.get_source_segment(repo.hidden, n) for n in tree.body
           if isinstance(n, ast.FunctionDef) and n.name in failing]
    return head + "\n\n\n" + "\n\n\n".join(fns) + "\n"


@pytest.mark.skipif(not (shutil.which("node") or os.environ.get("OELLM_PI_NODE")), reason="node not installed")
def test_pi_harness_end_to_end_in_sandbox(tmp_path):
    import fake_teacher
    from oellm_autoexp.traces import pi_harness as ph
    from oellm_autoexp.traces.tool_sessions import make_sessions

    node, root = ph.detect_node()
    if not root:
        pytest.skip("pi package not installed")
    s = make_sessions(1, seed=3, families={"repo_fix_test": 1.0})[0]
    patch = s["meta"]["reference_patch"][0]
    from oellm_autoexp.rl.envs import repo_bugfix as rb

    # the regression test = the hidden tests the bug breaks
    bug = s["meta"]["bugs"][0]
    repo = next(r for r in rb.load_library() if r.name == s["meta"]["repo"])
    m = next(x for x in rb.mutations(bug["file"], repo.files[bug["file"]])
             if x.lineno == bug["line"] and x.description == bug["description"])
    failing = rb.check_mutant(repo, {m.file: m.new_source})["hidden_failed"]
    test_src = _hidden_test_source(repo.name, failing)
    base = fake_teacher.pi_fix_policy({"path": patch["file"], "old": patch["buggy"], "new": patch["fixed"]})

    def policy(body):
        msgs = body["messages"]
        if sum(m["role"] == "user" for m in msgs) >= 2:
            if msgs[-1]["role"] == "user":
                return {"reasoning": "write test", "content": "", "tool_calls": [
                    {"name": "write", "arguments": {"path": "tests/test_regression.py", "content": test_src}}]}
            return {"reasoning": "done", "content": "Added tests/test_regression.py."}
        return base(body)
    srv, url = fake_teacher.serve(policy)
    try:
        cfg = ph.PiConfig(node=node, pi_root=root, base_url=url, rephrase=False, invoke_timeout_s=300)
        sb = ph.make_sandbox(cfg)
        rec = asyncio.run(ph.run_pi_session(s, T, cfg, sb, workspace_root=str(tmp_path / "pi")))
    finally:
        srv.shutdown()
    assert rec["error"] is None, rec["error"]
    assert [g["reward"] for g in rec["verify"]["segments"]] == [1.0, 1.0], rec["verify"]
    assert rec["keep"], rec["drop_reasons"]
    sys_ = rec["conversation"][0]["content"]
    assert "pi, a coding agent harness" in sys_ and "/home/user/project" in sys_
    assert str(tmp_path) not in json.dumps(rec["conversation"])
    names = {t["function"]["name"] for t in rec["tools"]}
    assert names == {"read", "bash", "edit", "write"}
    # the model saw only the teacher port: one request per assistant turn
    assert len(srv.requests_log) == rec["stats"]["assistant_turns"]


@pytest.mark.skipif(not (shutil.which("node") or os.environ.get("OELLM_PI_NODE")), reason="node not installed")
def test_pi_through_retrying_proxy_survives_teacher_failures(tmp_path):
    """Teacher answers 500 / drops the connection on some requests (a restart): the proxy retries, pi never sees it."""
    import socket
    import threading
    from http.server import ThreadingHTTPServer

    import fake_teacher
    from oellm_autoexp.traces import pi_harness as ph
    from oellm_autoexp.traces.client import OpenAIClient
    from oellm_autoexp.traces.tool_sessions import make_sessions

    node, root = ph.detect_node()
    if not root:
        pytest.skip("pi package not installed")
    s = make_sessions(1, seed=3, families={"fs_chain": 1.0})[0]
    s["segments"] = s["segments"][:1]

    def policy(body):
        if any(m["role"] == "tool" for m in body["messages"]):
            return {"reasoning": "done", "content": "Listed the files."}
        return {"reasoning": "look", "content": "", "tool_calls": [{"name": "bash", "arguments": {"command": "ls"}}]}
    n = {"k": 0}
    H = fake_teacher.make_handler(policy, [])

    class Flaky(H):
        def do_POST(self):
            n["k"] += 1
            if n["k"] == 2:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._json(500, {"error": {"message": "EngineCore encountered an issue."}})
                return
            if n["k"] == 3:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self.connection.shutdown(socket.SHUT_RDWR)
                self.close_connection = True
                return
            return super().do_POST()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Flaky)
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    async def go():
        client = OpenAIClient(f"http://127.0.0.1:{srv.server_address[1]}/v1", "teacher", max_retries=4)
        proxy = ph.TeacherProxy(client, keep_log=True)
        url = await proxy.start()
        cfg = ph.PiConfig(node=node, pi_root=root, base_url=url, rephrase=False, invoke_timeout_s=120)
        rec = await ph.run_pi_session(s, T, cfg, ph.make_sandbox(cfg), workspace_root=str(tmp_path / "pi"))
        await proxy.close()
        return rec, proxy
    try:
        rec, proxy = asyncio.run(go())
    finally:
        srv.shutdown()
    assert rec["error"] is None and rec["verify"]["segments"][0]["rc"] == 0
    assert [m["role"] for m in rec["conversation"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert n["k"] == 4 and proxy.requests == 2 and proxy.failures == 0      # 2 pi requests, 2 upstream failures
    assert proxy.log[0]["request"]["tools"][0]["function"]["name"] in {"read", "bash", "edit", "write"}
    assert "Listed the files." in rec["conversation"][-1]["content"]


def test_pi_config_extensions_flags_and_normalizer(tmp_path, monkeypatch):
    from oellm_autoexp.traces import pi_harness as ph

    ws = tmp_path / "ws"
    (ws / "project").mkdir(parents=True)
    prefix = tmp_path / "pi_node"
    pi_root = prefix / "lib/node_modules/@earendil-works/pi-coding-agent"
    plugin = prefix / "lib/pi_plugins/node_modules/pi-background-tasks"
    pi_root.mkdir(parents=True)
    plugin.mkdir(parents=True)
    monkeypatch.setenv("OELLM_PI_EXT_TEST", str(prefix))
    cfg = ph.PiConfig.from_dict({
        "node": str(prefix / "bin/node"), "pi_root": str(pi_root),
        "extensions": ["${OELLM_PI_EXT_TEST}/lib/pi_plugins/node_modules/pi-background-tasks"],
        "tools": "*", "base_url": "http://127.0.0.1:9999/v1"})
    assert cfg.extensions == [str(plugin)]
    argv = ph.pi_argv(cfg, "/workspace", "hi", False)
    i = argv.index("-e")
    assert argv[i + 1] == str(plugin)
    assert argv[argv.index("--tools") + 1] == "*"
    norm = ph.normalizer(str(ws), str(pi_root), str(prefix))
    assert norm(str(plugin / "ext.js")) == "/usr/local/lib/pi_plugins/node_modules/pi-background-tasks/ext.js"
    assert norm(str(pi_root / "dist/bundle/cli.js")).startswith(ph.CANON_PI)
    assert norm(str(ws / "project/a.txt")) == "/home/user/project/a.txt"
    import oellm_autoexp.rl.sandbox as sbmod
    fake = sbmod.Capabilities(bwrap=False, apptainer=True, unshare_net=False, unshare_pid=False,
                              landlock_abi=0)
    monkeypatch.setattr(sbmod, "probe_capabilities", lambda *_: fake)
    sb = ph.make_sandbox(ph.PiConfig(node=str(prefix / "bin/node"), pi_root=str(pi_root),
                                     extensions=cfg.extensions,
                                     sandbox={"backend": "apptainer", "image": "/img/x.sif",
                                              "apptainer_bin": "singularity", "apptainer_network": "host",
                                              "require": ["fs", "pid", "signal"]}))
    assert str(prefix.resolve()) in sb.config.extra_ro_paths


def test_pi_unix_proxy_bridge(tmp_path):
    import asyncio
    from oellm_autoexp.traces import pi_harness as ph

    async def echo(reader, writer):
        data = await reader.read(100)
        writer.write(b"echo:" + data)
        await writer.drain()
        writer.close()

    async def go():
        srv = await asyncio.start_server(echo, "127.0.0.1", 0)
        port = srv.sockets[0].getsockname()[1]
        sock = str(tmp_path / "proxy.sock")
        br = ph._UnixProxyBridge("127.0.0.1", port, sock)
        await br.start()
        r, w = await asyncio.open_unix_connection(sock)
        w.write(b"hi")
        await w.drain()
        resp = await r.read(100)
        w.close()
        await br.close()
        srv.close()
        await srv.wait_closed()
        return resp, os.path.exists(sock)

    resp, exists = asyncio.run(go())
    assert resp == b"echo:hi" and not exists


def test_lumi_tool_config_loads(monkeypatch):
    import yaml
    from oellm_autoexp.traces import pi_harness as ph

    monkeypatch.setenv("OELLM_PI_PLUGINS", "/opt/pi_plugins")
    d = yaml.safe_load((ROOT / "config/posttrain/traces/tool_traces_v0_lumi.yaml").read_text())
    cfg = ph.PiConfig.from_dict(d["pi"])
    assert cfg.tools == "*" and cfg.context_window == 98304
    assert len(cfg.extensions) == 6 and all(x.startswith("/opt/pi_plugins/node_modules/") for x in cfg.extensions)
    assert cfg.sandbox["backend"] == "apptainer" and cfg.sandbox["apptainer_network"] == "none"
    assert cfg.sandbox["apptainer_seccomp"] is True and cfg.sandbox["allow_unix_sockets"] is True
    assert cfg.sandbox["require"] == ["net", "fs", "pid", "signal", "syscalls"]


# ------------------------------------------------------------------------------------------------ host leaks / seeds

def test_scrubber_rewrites_and_rejects_planted_host_details(tmp_path):
    import getpass
    import socket

    from oellm_autoexp.traces.tool_scrub import Scrubber, scrub

    user, host, home = getpass.getuser(), socket.gethostname(), os.path.expanduser("~")
    ws = str(tmp_path / "ep_x")
    planted = (f"drwxr-xr-x 2 {user} {user} 4096 Dec 1 a\n{ws}/notes/a.txt\n{sys.prefix}/lib/python3.11/os.py\n"
               f"{home}/.ssh\nuid=1000({user})\n{host}\n")
    conv = [{"role": "user", "content": "list"}, {"role": "tool", "content": planted},
            {"role": "assistant", "content": f"Found it in {ws}/notes/a.txt (owner {user})."}]
    out, leaks = scrub(conv, {ws: "/workspace"})
    text = "\n".join(m["content"] for m in out)
    assert not leaks, leaks
    assert "drwxr-xr-x 2 user user" in text and "/workspace/notes/a.txt" in text and "/opt/conda/lib" in text
    assert "/home/user/.ssh" in text and "uid=1000(user)" in text
    assert user not in text.split() and home not in text and ws not in text
    # what scrubbing cannot map is a hard reject
    s = Scrubber.for_host()
    for bad in ["/gpfs/projects/ehpc533/users/x/a.py", "eit847786", "alogin2.bsc.es", "/e/scratch/x",
                "/tmp/claude-1000/abc"]:
        assert s.leaks(s.text(f"see {bad}")), bad
    assert s.leaks("/home/korbip/.miniconda3/bin/python")                     # raw (unscrubbed) host path
    # export refuses a record that still leaks
    stats = {}
    rec = {"id": "r", "generator": "env", "teacher": "t", "tools": [], "keep": True,
           "conversation": [{"role": "user", "content": "x"}, {"role": "assistant", "content": "at /gpfs/x"}]}
    assert export_row(rec, stats=stats) is None and stats["host_leak"] == 1


def test_seeds_distinct_per_call_record_and_attempt(mock_client_cls):
    from oellm_autoexp.traces.tool_common import Seeds
    from oellm_autoexp.traces.tool_conversations import FCConfig, run_fc_item
    from oellm_autoexp.traces.user_sim import UserSimulator

    it = next(i for i in td.pool_items(200, seed=5) if i["domain"] == "smart_home")
    seen = []

    def pol(messages, n, sampling, tools):
        seen.append((sampling or {}).get("seed"))
        return _fc_policy({"answer": ["ok", "done"]})(messages, n, sampling, tools)
    client = mock_client_cls(pol)
    asyncio.run(run_fc_item(it, T, client, UserSimulator(client), FCConfig(), seed=0))
    first = list(seen)
    assert first and None not in first and len(set(first)) == len(first)    # every request its own seed
    seen.clear()
    asyncio.run(run_fc_item(it, T, client, UserSimulator(client), FCConfig(), seed=1))
    assert not set(seen) & set(first)                                          # another attempt, other seeds
    a, b = Seeds("x", 0), Seeds("x", 0)
    assert [a("u"), a("u")] == [b("u"), b("u")] and Seeds("y", 0)("u") != Seeds("x", 0)("u")


def test_proxy_injects_distinct_seeds():
    import fake_teacher
    from oellm_autoexp.traces import pi_harness as ph
    from oellm_autoexp.traces.client import OpenAIClient

    srv, url = fake_teacher.serve(lambda body: {"content": "hi"})

    async def go():
        proxy = ph.TeacherProxy(OpenAIClient(url, "teacher"), seed=7)
        purl = await proxy.start()
        c = OpenAIClient(purl, "teacher")
        body = [{"role": "user", "content": "same"}]
        for _ in range(2):
            await c.chat(body)
        await c.chat([{"role": "user", "content": "other"}])
        await c.aclose()
        await proxy.close()
    try:
        asyncio.run(go())
    finally:
        srv.shutdown()
    seeds = [b["seed"] for b in srv.requests_log]
    assert len(seeds) == 3 and len(set(seeds)) == 3                            # a repeated request gets a new seed
