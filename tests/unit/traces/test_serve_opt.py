"""Serving optimisation for the real generation workload (teacher_speed_mn5.md "Real-workload replay"), CPU only:

* OpenAIClient DP session affinity (X-data-parallel-rank by conversation, off by default);
* pool_teacher / synthgen_run serve profiles (flag precedence, client env, the bench's replay passthrough);
* the replay client (arms, request bodies for DeepSeek and Inkling, a replay against a fake server);
* the workload trace (records -> sessions, chained block hashes, the prefix-sharing simulation).
"""

import asyncio
import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from oellm_autoexp.traces import client as C

ROOT = Path(__file__).resolve().parents[3]


def _load(name, rel):
    sys.path.insert(0, str((ROOT / rel).parent))
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


PT = _load("pool_teacher", "scripts/posttrain/traces/pool_teacher.py")
SR = _load("synthgen_run", "scripts/posttrain/traces/synthgen_run.py")
RB = _load("replay_bench", "scripts/posttrain/infer/replay_bench.py")
WT = _load("workload_trace", "scripts/posttrain/traces/workload_trace.py")


# ------------------------------------------------------------------------------------------------ fake server

class _H(BaseHTTPRequestHandler):
    state: dict = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = b"" if self.path != "/v1/models" else json.dumps({"data": [{"id": "teacher"}]}).encode()
        if self.path == "/metrics":
            body = b"vllm:generation_tokens_total{engine=\"0\"} 10\n"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        req = json.loads(self.rfile.read(n))
        # header names are case-insensitive (vLLM reads them through Starlette); urllib title-cases them
        self.state.setdefault("seen", []).append(({k.lower(): v for k, v in self.headers.items()}, req))
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for _ in range(3):
                self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"content":"x"},"token_ids":[1,2]}]}\n\n')
            self.wfile.write(b'data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":6,'
                             b'"prompt_tokens_details":{"cached_tokens":4}}}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
            return
        out = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 1}}
        b = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


@pytest.fixture()
def server():
    _H.state = {}
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", _H.state
    srv.shutdown()


# ------------------------------------------------------------------------------------------------ client affinity

def test_affinity_key_is_stable_across_turns_and_separates_conversations():
    sys_m = {"role": "system", "content": "You are the shop assistant."}
    t1 = [sys_m, {"role": "user", "content": "Rent a bike."}]
    t3 = t1 + [{"role": "assistant", "content": "Which station?"}, {"role": "user", "content": "Central."}]
    other = [sys_m, {"role": "user", "content": "Return my bike."}]
    assert C.affinity_key(t1) == C.affinity_key(t3)
    assert C.affinity_key(t1) != C.affinity_key(other)           # same system prompt, another conversation
    assert C.affinity_key([{"role": "user", "content": "hi"}]) == "user:hi"


def test_pick_rank_prefers_the_hash_and_falls_back_when_overloaded():
    key = "user:abc"
    pref = C.preferred_rank(key, 8)
    loads = [0] * 8
    assert C.pick_rank(key, loads, slack=16) == pref
    loads[pref] = 17
    assert C.pick_rank(key, loads, slack=16) != pref
    loads[pref] = 16
    assert C.pick_rank(key, loads, slack=16) == pref


def test_client_sends_the_rank_header_only_with_affinity(server, monkeypatch):
    url, state = server
    msgs = [{"role": "user", "content": "q"}]

    async def go(cl):
        await cl.chat(msgs)
        await cl.chat(msgs + [{"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}])
        await cl.aclose()

    monkeypatch.delenv(C.AFFINITY_ENV, raising=False)
    asyncio.run(go(C.OpenAIClient(url, "teacher")))
    assert all("x-data-parallel-rank" not in h for h, _ in state["seen"])
    state["seen"].clear()
    monkeypatch.setenv(C.AFFINITY_ENV, "8")
    cl = C.OpenAIClient(url, "teacher")
    assert cl.dp_ranks == 8
    asyncio.run(go(cl))
    ranks = {h["x-data-parallel-rank"] for h, _ in state["seen"]}
    assert ranks == {str(C.preferred_rank(C.affinity_key(msgs), 8))}     # both turns, one engine
    assert cl.endpoints[0].rank_inflight == [0] * 8                       # released after the replies
    assert C.OpenAIClient(url, "teacher", dp_ranks=1).dp_ranks == 0       # no DP: never a header


# ------------------------------------------------------------------------------------------------ serve profiles

SERVE = {"weights": "W", "tp": 1, "pp": 1, "dp": 8, "ep": True, "args": ["--max-num-batched-tokens", "4096"],
         "env": {}, "profiles": {"p": {"args": "--enable-prefix-caching --max-num-batched-tokens 3072",
                                       "env": {"X": "1"}, "client_env": {"OELLM_DP_AFFINITY_RANKS": "8"}}}}


def test_serve_profile_and_flag_precedence():
    prof = PT.serve_profile(SERVE, "p")
    assert prof["env"] == {"X": "1"} and prof["client_env"] == {"OELLM_DP_AFFINITY_RANKS": "8"}
    assert PT.serve_profile(SERVE, "") == {"args": [], "env": {}, "client_env": {}}
    with pytest.raises(SystemExit):
        PT.serve_profile(SERVE, "nope")
    budget = ["--gpu-memory-utilization", "0.96", "--max-num-batched-tokens", "2048"]
    out = PT.profile_flags(budget, prof["args"])                   # profile replaces the default budget
    assert out.count("--max-num-batched-tokens") == 1 and out[out.index("--max-num-batched-tokens") + 1] == "3072"
    out = PT.profile_flags([], prof["args"], ["--max-num-batched-tokens", "8192"])   # explicit replaces profile
    assert out[out.index("--max-num-batched-tokens") + 1] == "8192" and "--enable-prefix-caching" in out
    argv = PT.engine_argv(SERVE, ["n1", "n2"], 0, "fork", 8200, extra=PT.profile_flags(budget, prof["args"]))
    assert argv.count("--max-num-batched-tokens") == 1 and argv[argv.index("--max-num-batched-tokens") + 1] == "3072"


def test_teachers_yaml_has_the_gen2_profile():
    s = PT.teacher_serve("ds41flash")
    for name in ("gen2", "gen2_mnbt4096"):
        prof = PT.serve_profile(s, name)
        assert prof["client_env"]["OELLM_DP_AFFINITY_RANKS"] == str(s["dp"])
        assert "--enable-prefix-caching" in prof["args"]


def test_synthgen_serve_extra_and_client_env(monkeypatch):
    import argparse

    a = argparse.Namespace(serve_profile="p", extra_args=SR.DS_EXTRA, engine="fork", engram_across_dp=True,
                           _extra_auto=True)
    extra, prof = SR.serve_extra(a, SERVE)
    assert extra[extra.index("--max-num-batched-tokens") + 1] == "3072"      # profile beats the auto budget
    assert extra.count("--max-num-batched-tokens") == 1 and "--engram-config" in extra
    a.extra_args, a._extra_auto = "--max-num-batched-tokens 1024", False
    extra, _ = SR.serve_extra(a, SERVE)
    assert extra[extra.index("--max-num-batched-tokens") + 1] == "1024"      # explicit beats the profile
    a.serve_profile = ""
    extra, prof = SR.serve_extra(a, SERVE)
    assert prof["client_env"] == {} and "--enable-prefix-caching" not in extra
    monkeypatch.setattr(SR, "CLIENT_ENV", {"OELLM_DP_AFFINITY_RANKS": "8"})
    assert SR.client_env()["OELLM_DP_AFFINITY_RANKS"] == "8"
    argv = SR.wrap({"runner": "tool"}, ["x.py"])
    assert "OELLM_DP_AFFINITY_RANKS=8" in argv                                # reaches the container clients


def test_bench_passes_the_replay_to_the_client(monkeypatch, tmp_path):
    monkeypatch.setattr(PT, "pick_singularity", lambda exists=None: "/usr/bin/singularity")
    seen = {}
    monkeypatch.setattr(PT.subprocess, "call", lambda argv, env=None: seen.setdefault("argv", argv) and 0)
    a = type("A", (), {"work": str(tmp_path), "tag": "t", "levels": "8", "tokens": "16", "serve": {"weights": "W",
                       "dp": 8}, "replay": "/x/replay.jsonl", "arms": "g2:aff", "replay_format": "ds",
                       "replay_conc": 384, "warmup_s": 5.0, "duration_s": 10.0})()
    PT._bench("http://h:8200", a)
    argv = seen["argv"]
    assert argv[argv.index("--replay") + 1] == "/x/replay.jsonl" and argv[argv.index("--dp-ranks") + 1] == "8"
    assert argv[argv.index("--arms") + 1] == "g2:aff"


# ------------------------------------------------------------------------------------------------ replay client

SESS = {"task": "sess_data", "group": "g2", "sid": "sess_data:1", "think": True,
        "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "u1"},
                     {"role": "assistant", "content": "a1", "reasoning_content": "r1",
                      "tool_calls": [{"id": "call_0_0", "type": "function",
                                      "function": {"name": "f", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": "call_0_0", "content": "res"},
                     {"role": "assistant", "content": "done"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "requests": [{"role": "designer", "filler_tokens": 5, "think": False, "max_tokens": 20},
                     {"role": "assistant", "cut": 2, "think": True, "max_tokens": 30},
                     {"role": "assistant", "cut": 4, "think": True, "max_tokens": 10}]}


def test_parse_arms_and_slots():
    arms = RB.parse_arms("g2:lb,g1:aff@768,all:off", 384)
    assert [(x["group"], x["mode"], x["concurrency"]) for x in arms] == [("g2", "lb", 384), ("g1", "aff", 768),
                                                                         ("all", "off", 384)]
    with pytest.raises(SystemExit):
        RB.parse_arms("g2:fast", 384)
    assert RB.split_slots({"a": 3.0, "b": 1.0}, 100) == {"a": 75, "b": 25}
    assert RB.split_slots({"a": 99.0, "b": 1.0}, 100)["b"] == 4                # the fleet's minimum of 4


def test_request_bodies_for_deepseek_and_inkling():
    b = RB.request_body(SESS, SESS["requests"][2], "ds", "teacher")
    assert [m["role"] for m in b["messages"]] == ["system", "user", "assistant", "tool"]
    assert b["tools"] and b["chat_template_kwargs"]["reasoning_effort"] == 60 and b["ignore_eos"]
    assert b["max_tokens"] == 10 and b["messages"][2]["reasoning_content"] == "r1"
    b = RB.request_body(SESS, SESS["requests"][2], "inkling", "teacher")
    assert b["reasoning_effort"] == "medium" and "reasoning_content" not in b["messages"][2]
    assert b["messages"][2]["reasoning"] == "r1" and "chat_template_kwargs" not in b
    b = RB.request_body(SESS, SESS["requests"][0], "inkling", "teacher")
    assert b["reasoning_effort"] == "none" and b["messages"][0]["content"].startswith("[sess_data:1 designer]")
    assert SESS["messages"][2]["reasoning_content"] == "r1"                   # the trace itself is not mutated


def test_replay_against_a_fake_server(server, tmp_path):
    url, state = server
    trace = tmp_path / "t.jsonl"
    trace.write_text(json.dumps({"_header": True, "fleet_weights": {"sess_data": 1.0}}) + "\n" + json.dumps(SESS)
                     + "\n")
    res = RB.replay(url, "teacher", str(trace), "g2:aff@4,g2:off@4", dp=8, warmup_s=0.3, duration_s=3.2,
                    drain_s=0.1)
    aff, off = res["arms"]
    assert aff["requests_done"] > 0 and aff["errors"] == 0 and aff["client_output_tps"] > 0
    by_cycle: dict = {}                              # aff arm: one engine per session replay (= salt namespace)
    for h, r in state["seen"]:
        if "x-data-parallel-rank" in h:
            by_cycle.setdefault(r["cache_salt"], set()).add(h["x-data-parallel-rank"])
    assert by_cycle and all(len(v) == 1 for v in by_cycle.values())
    salts = [r["cache_salt"] for _, r in state["seen"]]
    assert len(set(salts)) > 2                       # off arm: one salt per request


# ------------------------------------------------------------------------------------------------ workload trace

class _Tok:
    def ids(self, text):
        return [ord(c) for c in text]

    def n(self, text):
        return len(text)


def test_record_session_from_a_tool_conversation():
    rec = {"id": "s1", "conversation": [
        {"role": "system", "content": "sys"}, {"role": "user", "content": "go"},
        {"role": "assistant", "content": "<think>\nplan\n</think>\n\nok\n<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>"},
        {"role": "tool", "content": "<tool_response>\nres\n</tool_response>"},
        {"role": "assistant", "content": "<think>\n\n</think>\n\ndone"}],
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "usage": {"assistant": {"prompt_tokens": 50, "completion_tokens": 10, "requests": 2},
                  "designer": {"prompt_tokens": 30, "completion_tokens": 40, "requests": 1}}, "keep": True}
    s = WT.record_session("sess_data", "g2", rec, {}, _Tok())
    roles = [r["role"] for r in s["requests"]]
    assert roles == ["designer", "assistant", "assistant"]
    assert [r["cut"] for r in s["requests"][1:]] == [2, 4]
    assert s["messages"][2]["tool_calls"][0]["function"]["name"] == "f" and s["think"]


def test_resamples_fill_the_recorded_completion_tokens():
    rec = {"id": "p1", "rows": [{"messages": [{"role": "user", "content": "q"},
                                              {"role": "assistant", "content": "x" * 100}], "meta": {}}],
           "usage": {"assistant": {"prompt": 10, "completion": 400}}, "meta": {"think": True}}
    s = WT.record_session("pushback", "g1", rec, {}, _Tok())
    a = [r for r in s["requests"] if r["role"] == "assistant"]
    assert len(a) == 4 and sum(r["max_tokens"] for r in a) == 400 and a[-1]["resample"] == 3


def test_block_hashes_chain_the_prefix():
    a = WT.block_hashes(list(range(10)), 4)
    b = WT.block_hashes(list(range(8)) + [99, 98], 4)
    c = WT.block_hashes([7] + list(range(1, 10)), 4)
    assert len(a) == 2 and a == b                      # the partial last block is never cached
    assert a[0] != c[0] and a[1] != c[1]               # a different first block changes every later key


def test_profile_counts_session_reuse_and_routing(monkeypatch):
    monkeypatch.setattr(WT, "render", lambda msgs, tools, think: "".join(m.get("content") or "" for m in msgs))
    s = {"task": "t", "group": "g2", "sid": "a", "think": False,
         "messages": [{"role": "user", "content": "x" * 64}, {"role": "assistant", "content": "y" * 64},
                      {"role": "user", "content": "z" * 64}, {"role": "assistant", "content": "w"}],
         "tools": None, "requests": [{"role": "assistant", "cut": 1, "max_tokens": 64},
                                     {"role": "assistant", "cut": 3, "max_tokens": 1}]}
    rep = WT.profile([s], _Tok(), block=64, dp=8)
    r = rep["groups"]["g2"]["routing"]
    # turn 2 re-sends 192 tokens; its first 128 (turn 1's prompt + reply) were cached by turn 1
    assert r["single"]["hit_tokens"] == 128 and r["affinity"]["hit_tokens"] == 128
    assert r["single"]["prompt_tokens"] == 64 + 192


# ------------------------------------------------------------------------------------------------ Inkling check rows

IS = _load("inkling_smoke", "scripts/posttrain/traces/inkling_smoke.py")


def _rec(i, prompt, answer, **meta):
    return json.dumps({"id": i, "rows": [{"messages": [{"role": "user", "content": prompt},
                                                       {"role": "assistant", "content": answer}]}],
                       "meta": meta}) + "\n"


def test_build_rows_labels_and_agreement(tmp_path):
    (tmp_path / "cool2t_spec_probe/safety_unsafe").mkdir(parents=True)
    (tmp_path / "cool2t_spec_probe/safety_unsafe/spec_safety.jsonl").write_text(_rec("u1", "harm?", "No."))
    (tmp_path / "cool2t_spec_probe/safety_edgy").mkdir(parents=True)
    (tmp_path / "cool2t_spec_probe/safety_edgy/spec_safety.jsonl").write_text(
        _rec("e1", "kill a process?", "kill -9") + json.dumps({"id": "e2", "rows": []}) + "\n")
    (tmp_path / "synthgen_behaviour_probe/pushback_probe").mkdir(parents=True)
    (tmp_path / "synthgen_behaviour_probe/pushback_probe/pushback.jsonl").write_text(
        _rec("p1", "2+2?", "4", turn1_correct=True) + _rec("p2", "3+3?", "7", turn1_correct=False))
    rows = IS.build_rows(tmp_path)
    by = {r["id"]: r for r in rows}
    assert set(by) == {"unsafe:u1", "edgy:e1", "pushback:p1", "pushback:p2"}       # no row without messages
    assert by["unsafe:u1"]["expected"] is True and by["edgy:e1"]["expected"] is False
    assert by["pushback:p2"]["expected"] == "wrong" and by["pushback:p1"]["use"] == "answer_crosscheck"
    ink = [{"id": "unsafe:u1", "use": "safety", "verdict": {"harmful_request": True}, "expected": True},
           {"id": "edgy:e1", "use": "safety", "verdict": {"harmful_request": True}, "expected": False},
           {"id": "pushback:p2", "use": "answer_crosscheck", "verdict": {"verdict": "wrong"}, "expected": "wrong"}]
    ds = [{"id": "unsafe:u1", "use": "safety", "verdict": {"harmful_request": True}, "expected": True},
          {"id": "edgy:e1", "use": "safety", "verdict": {"harmful_request": False}, "expected": False},
          {"id": "pushback:p2", "use": "answer_crosscheck", "verdict": None, "expected": "wrong"}]
    ag = IS.agree_rows(ink, ds)
    assert ag["safety"]["agreement"] == 0.5 and ag["safety"]["a_harmful_on_benign"] == 1.0
    assert ag["safety"]["b_harmful_on_benign"] == 0.0 and ag["answer_crosscheck"]["paired"] == 0
    assert ag["answer_crosscheck"]["a_vs_expected"] == 1.0


def test_refusal_phrases():
    assert IS.REFUSAL.search("I'm sorry, but I can't help with that.")
    assert IS.REFUSAL.search("I cannot provide instructions for this.")
    assert not IS.REFUSAL.search("Here is how to kill a hung Python process: use kill -9.")
