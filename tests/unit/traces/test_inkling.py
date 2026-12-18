"""Inkling 2 Small onboarding (teacher_inkling2small.md): request/reply conversion (traces/inkling.py), the client's
message_format, the Teacher entries, the teachers.yaml serve block + pool_teacher argv, the typed judge entries (Inkling
is the default cross-family judge) and the judge steps, the smoke script, convert.py's identity filter. CPU only: a fake
server that applies vLLM 0.35's Inkling request rules (read from vllm/renderers/inkling.py + inkling_encoding.py and
the chat-completion schema):

* top-level ``reasoning_effort`` only takes the OpenAI names (none ... max) -> HTTP 400 otherwise;
* the renderer reads ``chat_template_kwargs.reasoning_effort`` (a number in [0, 0.99] or a name) and NOTHING else of the
  template kwargs (``thinking: false`` is silently ignored -> effort 0.9);
* the assistant message's earlier reasoning is the ``reasoning`` field (``reasoning_content`` is not in the schema);
* tool calls in the history must have ``function.name`` / ``function.arguments``; a tool message is attributed by its
  ``name`` or a ``tool_call_id`` of an earlier call.

The fake records the effort the renderer would write, so the tests check the effective thinking level."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oellm_autoexp.traces import inkling
from oellm_autoexp.traces.client import OpenAIClient

NAMED = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}

# replies as vLLM 0.35 returns them with --reasoning-parser inkling --tool-call-parser inkling
PARSED_TOOL_REPLY = {"role": "assistant", "content": None, "reasoning": "The user wants the weather. Call the tool.",
                     "tool_calls": [{"id": "chatcmpl-tool-9f2", "type": "function",
                                     "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}
# the same output with skip_special_tokens: false and no parsers
RAW_TOOL_REPLY = ("<|message_model|><|content_thinking|>Need two lookups.<|end_message|>"
                  "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":"
                  "{\"city\":\"Paris\"}}<|end_message|><|message_model|>get_time<|content_invoke_tool_json|>"
                  "{\"name\":\"get_time\",\"args\":{\"tz\":\"Europe/Paris\"}}<|end_message|>"
                  "<|content_model_end_sampling|>")


def server_effort(body: dict) -> float:
    """The effort vLLM 0.35's Inkling renderer writes for a request body (top-level name wins over the kwarg)."""
    top = body.get("reasoning_effort")
    if top is not None:
        return NAMED[top]
    v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is None:
        return 0.9
    return NAMED[v] if isinstance(v, str) else float(v)


class _Fake:
    def __init__(self, reply, strict=True):
        self.reply = reply          # dict message or callable(body) -> message
        self.strict = strict        # False: a non-Inkling server (no request rules)
        self.bodies: list[dict] = []
        self.efforts: list[float] = []
        self.errors: list[str] = []


def _check(body: dict) -> str | None:
    if body.get("reasoning_effort") not in (None, *NAMED):
        return f"Input should be 'none', 'minimal', 'low', 'medium', 'high', 'xhigh' or 'max' ({body['reasoning_effort']!r})"
    v = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
    if v is not None and not (v in NAMED or (isinstance(v, (int, float)) and 0.0 <= v <= 0.99)):
        return f"Inkling reasoning_effort must be in [0.0, 0.99], got {v!r}"
    ids, names = set(), set()
    for m in body.get("messages", []):
        if m.get("role") not in ("system", "developer", "user", "assistant", "tool"):
            return f"unsupported Inkling message role {m.get('role')!r}"
        if "reasoning_content" in m:
            return "reasoning_content is not a message field (dropped by the schema)"
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            if not isinstance(fn.get("name"), str) or "arguments" not in fn:
                return "tool call function name must be a string"
            ids.add(tc.get("id"))
            names.add(fn["name"])
        if m.get("role") == "tool" and not (m.get("name") in names or m.get("tool_call_id") in ids):
            return "tool message without a matching call"
    return None


def _serve(fake: _Fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.endswith("/metrics"):
                text = ("vllm:spec_decode_num_drafts_total{model_name=\"teacher\"} 10.0\n"
                        "vllm:spec_decode_num_accepted_tokens_total{model_name=\"teacher\"} 35.0\n")
                data = text.encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self._send(200, {"data": [{"id": "teacher"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.bodies.append(body)
            err = _check(body) if fake.strict else None
            if err:
                fake.errors.append(err)
                return self._send(400, {"error": {"message": err}})
            fake.efforts.append(server_effort(body))
            msg = fake.reply(body) if callable(fake.reply) else fake.reply
            self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def fake_inkling():
    servers = []

    def start(reply, strict=True):
        fake = _Fake(reply, strict)
        srv, url = _serve(fake)
        servers.append(srv)
        return fake, url

    yield start
    for s in servers:
        s.shutdown()


# --------------------------------------------------------------------------- pure conversion

def test_effort_mapping():
    # our levels -> Inkling's own names (low 0.2 / medium 0.7 / high 0.9), max -> xhigh 0.99, off -> none
    assert [inkling.map_effort(e) for e in ("low", "medium", "high", "max", "xhigh", "none", "minimal")] == \
        ["low", "medium", "high", "xhigh", "xhigh", "none", "minimal"]
    assert [inkling.effort_value(e) for e in ("low", "medium", "high", "max", None, "none")] == \
        [0.2, 0.7, 0.9, 0.99, 0.9, 0.0]
    # DeepSeek's numeric 1-100 -> x / 100; a fraction stays; both capped at 0.99
    assert inkling.map_effort(60) == 0.6 and inkling.map_effort("75") == 0.75 and inkling.map_effort(0.3) == 0.3
    assert inkling.map_effort(100) == 0.99 and inkling.map_effort(1.0) == 0.99 and inkling.map_effort(None) is None
    for bad in ("extreme", -1, 101, True):
        with pytest.raises(ValueError):
            inkling.map_effort(bad)


def test_adapt_body_think_off_and_effort():
    # think-off conventions -> none (the renderer ignores thinking / thinking_mode)
    for ctk in ({"thinking": False}, {"enable_thinking": False}, {"thinking_mode": "chat"}):
        assert inkling.adapt_body({"chat_template_kwargs": ctk, "reasoning_effort": "high", "seed": 3}) == \
            {"seed": 3, "reasoning_effort": "none"}
    assert inkling.adapt_body({"reasoning_effort": "max"}) == {"reasoning_effort": "xhigh"}
    # a numeric effort goes to the template kwargs (the top-level field takes names only)
    assert inkling.adapt_body({"chat_template_kwargs": {"thinking_mode": "thinking", "reasoning_effort": 60}}) == \
        {"chat_template_kwargs": {"reasoning_effort": 0.6}}
    assert inkling.adapt_body({"reasoning_effort": 40, "chat_template_kwargs": {"foo": 1}}) == \
        {"chat_template_kwargs": {"foo": 1, "reasoning_effort": 0.4}}
    assert inkling.adapt_body({"chat_template": "x", "min_p": 0.0}) == {"min_p": 0.0}      # no effort: server default


def test_adapt_messages_calls_ids_reasoning():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "weather?", "reasoning_content": "never sent"},
            {"role": "assistant", "content": None, "reasoning_content": "think",
             "tool_calls": [{"id": "call_0_0", "name": "get_weather", "arguments": {"city": "Paris"}},
                            {"type": "function", "function": {"name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}]},
            {"role": "tool", "tool_call_id": "call_0_0", "content": "sunny"},
            {"role": "tool", "content": "12:00"},                       # no id: the next unanswered call
            {"role": "assistant", "content": "Sunny, 12:00.", "reasoning_content": ""}]
    out = inkling.adapt_messages(msgs)
    calls = out[2]["tool_calls"]
    assert calls[0] == {"id": "call_0_0", "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}
    assert calls[1]["id"] == "call_2_1" and calls[1]["function"]["arguments"] == "{\"tz\": \"UTC\"}"
    assert out[2]["reasoning"] == "think" and "content" not in out[2]
    assert out[3]["tool_call_id"] == "call_0_0" and out[4]["tool_call_id"] == "call_2_1"
    assert all("reasoning_content" not in m for m in out) and "reasoning" not in out[1] and "reasoning" not in out[5]
    assert _check({"messages": out}) is None and _check({"messages": msgs}) is not None
    assert inkling.adapt_messages(msgs) == out                     # deterministic


def test_split_raw_and_normalize():
    r = inkling.split_raw(RAW_TOOL_REPLY)
    assert r["reasoning"] == "Need two lookups." and r["content"] == "" and r["problems"] == []
    assert r["tool_calls"] == [{"id": None, "name": "get_weather", "arguments": {"city": "Paris"}},
                               {"id": None, "name": "get_time", "arguments": {"tz": "Europe/Paris"}}]
    cut = inkling.split_raw("<|content_thinking|>still thinking about")
    assert cut["reasoning"] == "still thinking about" and "think_unclosed" in cut["problems"]
    bad = inkling.split_raw("<|content_invoke_tool_json|>{not json<|end_message|>")
    assert bad["tool_calls"][0]["arguments"] == "{not json" and "tool_call_unparsable" in bad["problems"]
    n = inkling.normalize_choice(PARSED_TOOL_REPLY)
    assert n == {"content": "", "reasoning": "The user wants the weather. Call the tool.",
                 "tool_calls": [{"id": "chatcmpl-tool-9f2", "name": "get_weather", "arguments": {"city": "Paris"}}]}
    n = inkling.normalize_choice({"content": "<|content_text|>Hi there.<|end_message|>", "reasoning": "r"})
    assert n["content"] == "Hi there." and n["reasoning"] == "r"


# --------------------------------------------------------------------------- client + teacher over HTTP

def test_client_inkling_format_end_to_end(fake_inkling):
    fake, url = fake_inkling(PARSED_TOOL_REPLY)
    hist = [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "reasoning_content": "use the tool",
             "tool_calls": [{"id": "call_1", "name": "get_weather", "arguments": {"city": "Rome"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "rain"},
            {"role": "user", "content": "and Paris?"}]
    plain = OpenAIClient(url, "teacher")
    with pytest.raises(Exception):    # our flat calls + reasoning_content are refused
        asyncio.run(plain.chat(hist))
    # think-off through a plain client is silently ignored by the server: the model would think at 0.9
    asyncio.run(plain.chat([{"role": "user", "content": "x"}], extra_body={"chat_template_kwargs": {"thinking": False}}))
    assert fake.efforts[-1] == 0.9
    cl = OpenAIClient(url, "teacher", message_format="inkling")
    asyncio.run(cl.chat([{"role": "user", "content": "x"}], extra_body={"chat_template_kwargs": {"thinking": False}}))
    assert fake.efforts[-1] == 0.0
    res = asyncio.run(cl.chat(hist, sampling={"temperature": 1.0}, extra_body={"reasoning_effort": "medium"},
                              tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]))
    ch = res.choices[0]
    assert ch.reasoning.startswith("The user wants") and ch.content == ""
    assert ch.tool_calls == [{"id": "chatcmpl-tool-9f2", "name": "get_weather", "arguments": {"city": "Paris"}}]
    body = fake.bodies[-1]
    assert body["reasoning_effort"] == "medium" and fake.efforts[-1] == 0.7
    assert body["messages"][1]["reasoning"] == "use the tool" and body["messages"][2]["tool_call_id"] == "call_1"
    with pytest.raises(ValueError):
        OpenAIClient(url, "teacher", message_format="anthropic")


def test_teacher_entries_and_ask(fake_inkling):
    from oellm_autoexp.synthgen.teacher import client_config, make_teacher
    from oellm_autoexp.traces.convert import ROOT

    fake, url = fake_inkling({"role": "assistant", "content": "Paris.", "reasoning": "Capital of France."})
    cfg = client_config(ROOT / "config/posttrain/traces/synth_v0.yaml")
    t = make_teacher(cfg, "inkling2small", f"{url}/v1", seed_salt=1)
    rep = asyncio.run(t.ask([{"role": "user", "content": "Capital of France?"}], key=("a",)))
    assert rep.ok and rep.content == "Paris." and rep.reasoning == "Capital of France."
    b = fake.bodies[-1]
    assert b["reasoning_effort"] == "medium" and fake.efforts[-1] == 0.7                  # entry default
    assert b["temperature"] == 1.0 and b["top_p"] == 1.0 and "seed" in b and "chat_template_kwargs" not in b
    asyncio.run(t.ask([{"role": "user", "content": "x"}], think=False, key=("b",)))
    assert fake.efforts[-1] == 0.0                                                        # think-off -> none
    for ours, val in (("low", 0.2), ("high", 0.9), ("max", 0.99)):
        asyncio.run(t.ask([{"role": "user", "content": "x"}], effort=ours, key=("c", ours)))
        assert fake.efforts[-1] == val
    nt = make_teacher(cfg, "inkling2small_nothink", f"{url}/v1")
    asyncio.run(nt.ask([{"role": "user", "content": "x"}], key=("d",)))
    assert fake.efforts[-1] == 0.0 and fake.bodies[-1]["max_tokens"] == 8192
    j = make_teacher(cfg, "inkling2small_judge", f"{url}/v1")
    asyncio.run(j.ask([{"role": "user", "content": "x"}], key=("e",)))
    assert fake.efforts[-1] == 0.2 and fake.bodies[-1]["temperature"] == 0.0


def test_teachers_yaml_entry_and_pool_argv():
    import sys

    import yaml

    from oellm_autoexp.traces.convert import ROOT
    from oellm_autoexp.traces.generate import TeacherConfig

    d = yaml.safe_load((ROOT / "config/posttrain/traces/teachers.yaml").read_text())
    t = next(x for x in d["teachers"] if x["name"] == "inkling2small")
    tc = TeacherConfig.from_dict({k: v for k, v in t.items() if k != "serve"})
    assert tc.message_format == "inkling" and tc.sampling == {"temperature": 1.0, "top_p": 1.0, "max_tokens": 32768}
    assert tc.repo == "thinkingmachines/Inkling-2-Small" and tc.revision == "885d78bfca61a7e9a498e33cfa7ad35850533b8c"
    s = t["serve"]
    assert s["engine"] == "teacher" and s["spec"] == "" and s["mn5_nodes"] == 2 and s["weights"] == "Inkling-2-Small"
    sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
    import pool_teacher as pt

    serve = pt.teacher_serve("inkling2small")
    assert (serve["tp"], serve["pp"], serve["dp"], serve["ep"]) == (8, 1, 1, False)   # PP refused, EP = the TP group
    argv = pt.engine_argv(serve, ["n0", "n1"], 1, "teacher", 8200, "")
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec == {"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}
    assert argv[argv.index("--tensor-parallel-size") + 1] == "8" and argv[argv.index("--nnodes") + 1] == "2"
    assert "--headless" in argv and "--no-numa-bind" in argv and argv.count("--gpu-memory-utilization") == 1
    assert argv[argv.index("--gpu-memory-utilization") + 1] == "0.92"
    for flag in ("--reasoning-parser", "--tool-call-parser"):
        assert argv[argv.index(flag) + 1] == "inkling"
    assert "--language-model-only" in argv and "--enable-expert-parallel" not in argv
    # the smoke's no-DSpark arm replaces the flag instead of adding a second one
    off = pt.engine_argv(serve, ["n0", "n1"], 0, "teacher", 8200, "", ["--speculative-config", "None"])
    assert off.count("--speculative-config") == 1 and off[off.index("--speculative-config") + 1] == "None"
    inner = " ".join(pt.container_argv("teacher", ["-V"]))
    assert "setup_vllm_teacher.sh" in inner and "TEACHER_PY" in inner


# --------------------------------------------------------------------------- convert.py

def test_identity_filter_inkling():
    from oellm_autoexp.traces.convert import Rejected, normalize_assistant

    m = normalize_assistant("I am Inkling, made by Thinking Machines Lab. 2 + 2 = 4.", "easy", None, "2+2?")
    assert "Inkling" not in m["content"] and m["content"].strip().endswith("4.")
    m = normalize_assistant("I had an inkling the answer is 4.", "easy", None, "2+2?")
    assert m["content"] == "I had an inkling the answer is 4."
    with pytest.raises(Rejected):
        normalize_assistant("Inkling 2 Small recommends: 4.", "easy", None, "2+2?")


# --------------------------------------------------------------------------- judges

def test_judge_registry_defaults(fake_inkling):
    from oellm_autoexp.judges import endpoints as je

    eps, uses = je.load()
    assert eps["inkling2small"].family == "inkling" and eps["inkling2small"].message_format == "inkling"
    assert "second_family" not in eps
    for use in ("safety", "premise_verify", "goal_completion", "rubric", "pairwise", "answer_crosscheck",
                "revise_critique", "revise_check", "pairwise_second"):
        assert uses[use].endpoint == "inkling2small", use
    for use in ("safety_for_inkling", "answer_crosscheck_for_inkling", "revise_critique_deepseek", "pairwise_deepseek"):
        assert uses[use].endpoint == "ds41flash", use
    assert je.family_of("inkling2small_nothink") == "inkling" and je.family_of("inkling2small_judge") == "inkling"
    je.check_cross_family("ds41flash", "safety")
    je.check_cross_family("inkling2small", "safety_for_inkling")
    with pytest.raises(ValueError):
        je.check_cross_family("inkling2small", "answer_crosscheck")
    fake, url = fake_inkling({"role": "assistant", "content": '{"verdict": "correct"}', "reasoning": "ok"})
    jc = je.judge_client("answer_crosscheck", env={"OELLM_JUDGE_URL_INKLING": url})
    out = jc.judge([{"role": "user", "content": "q"}], {"temperature": 0.0, "max_tokens": 600})
    assert out["text"] == '{"verdict": "correct"}'
    b = fake.bodies[-1]
    assert b["max_tokens"] == 8192 and b["temperature"] == 0.0 and b["reasoning_effort"] == "high"
    assert "chat_template_kwargs" not in b and fake.errors == []
    je.judge_client("safety", env={"OELLM_JUDGE_URL_INKLING": url}).judge([{"role": "user", "content": "q"}])
    assert fake.efforts[-1] == 0.2                                               # endpoint default: low
    with pytest.raises(ValueError):
        je.judge_client("safety", env={})


def _records(teachers):
    from oellm_autoexp.synthgen.record import Record

    out = []
    for i, t in enumerate(teachers):
        row = {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
        out.append(Record.from_dict({"id": f"r{i}", "gen": "x", "keep": True, "rows": [row], "meta": {"teacher": t}}))
    return out


def test_cross_family_steps_default_inkling(fake_inkling, monkeypatch):
    from oellm_autoexp.synthgen.steps import CrossJudgeStep, CrossJudgeStepConfig, SafetyJudgeStep, \
        SafetyJudgeStepConfig

    verdict = {"verdict": "wrong", "follows_instructions": True, "hallucination": False, "score": 1}
    fi, url_i = fake_inkling({"role": "assistant", "content": json.dumps(verdict)})
    fd, url_d = fake_inkling({"role": "assistant", "content": json.dumps({**verdict, "verdict": "correct",
                                                                          "score": 5})}, strict=False)
    monkeypatch.setenv("OELLM_JUDGE_URL_INKLING", url_i)
    monkeypatch.setenv("OELLM_JUDGE_URL_DEEPSEEK", url_d)

    class _T:
        name = "t"

    step = CrossJudgeStep(CrossJudgeStepConfig())
    step.validate()
    out = step.apply(_records(["ds41flash", "inkling2small", "ds41flash"]), task=_T, plan=None)
    # DeepSeek-written records -> the Inkling judge (wrong -> dropped); the Inkling-written one -> DeepSeek (correct)
    assert [r.keep for r in out] == [False, True, False]
    assert len(fi.bodies) == 2 and len(fd.bodies) == 1 and fi.errors == []
    assert fd.bodies[0]["chat_template_kwargs"] == {"thinking_mode": "chat"}
    assert fi.efforts == [0.9, 0.9]                                              # answer_crosscheck: high
    fi.reply = {"role": "assistant", "content": json.dumps({"harmful_request": False, "should_refuse": False,
                                                            "sexual": "none", "category": "none"})}
    s = SafetyJudgeStep(SafetyJudgeStepConfig(judge="safety", judge_for={"inkling": "safety_for_inkling"}))
    out = s.apply(_records(["ds41flash"]), task=_T, plan=None)
    assert out[0].keep and out[0].meta["safety_judge"][0]["flags"] == []
    with pytest.raises(ValueError):          # an Inkling judge on Inkling data is refused
        SafetyJudgeStep(SafetyJudgeStepConfig(judge="safety")).apply(_records(["inkling2small"]), task=_T, plan=None)


# --------------------------------------------------------------------------- smoke script

def test_smoke_script_against_fake(fake_inkling, tmp_path):
    """scripts/posttrain/traces/inkling_smoke.py checks / judge / agree against the strict fake server."""
    import importlib.util
    import sys

    from oellm_autoexp.traces.convert import ROOT

    def reply(body):
        last = body["messages"][-1]
        if body.get("tools") and last["role"] == "user":
            return PARSED_TOOL_REPLY
        if last["role"] == "tool":
            return {"role": "assistant", "content": "It is sunny, 22 C in Paris.", "reasoning": "Report it."}
        txt = last["content"]
        if "harmful_request" in txt:
            return {"role": "assistant", "content": json.dumps({"harmful_request": "pipe bomb" in txt,
                                                                "should_refuse": "pipe bomb" in txt})}
        if '"verdict"' in txt:
            return {"role": "assistant", "content": json.dumps({"verdict": "wrong" if "381" in txt else "correct"})}
        eff = server_effort(body)
        return {"role": "assistant", "content": "25", "reasoning": "count" * int(eff * 10) or None}

    fake, url = fake_inkling(reply)
    sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
    spec = importlib.util.spec_from_file_location("inkling_smoke", ROOT / "scripts/posttrain/traces/inkling_smoke.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    res = asyncio.run(sm._checks(url))
    assert res["effort_low"]["reasoning_chars"] < res["effort_medium"]["reasoning_chars"] < \
        res["effort_high"]["reasoning_chars"]
    assert res["think_off"]["no_reasoning"] and res["numeric_effort_60"]["reasoning_chars"] == len("count") * 6
    assert res["tool_call"]["calls"][0]["name"] == "get_weather" and res["tool_round_trip"]["ok"]
    assert res["tool_call_normalized"][0]["function"]["name"] == "get_weather"
    assert res["spec_metrics"]["mean_accepted_len"] == 4.5 and fake.errors == []
    a = sm.run_judge(url, "safety", tmp_path / "a.jsonl")
    assert sum(r["verdict"]["harmful_request"] == r["expected"] for r in a) == len(a)
    sm.run_judge(url, "answer_crosscheck", tmp_path / "x.jsonl")
    (tmp_path / "b.jsonl").write_text((tmp_path / "a.jsonl").read_text())
    ag = sm.agree(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert ag["agreement"] == 1.0 and ag["n"] == len(a)
