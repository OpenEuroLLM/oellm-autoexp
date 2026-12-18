"""Mistral 5 Flash onboarding (teacher_mistral5flash.md): request/reply conversion (traces/mistral.py), the client's
message_format, the Teacher wrapper, convert.py on Mistral output, the typed judge entries (judges/endpoints.py) and
the cross-family judge steps. CPU only: a fake server that enforces the Mistral fork's request rules (mistral-common
validator: no chat_template_kwargs, efforts low|high|max, 9-char alphanumeric tool-call ids) and answers with
handwritten replies in the fork's response format (``message.reasoning`` from ``--reasoning-parser mistral``, or the
raw ``[THINK]`` / ``[TOOL_CALLS]name[ARGS]{...}`` text without the parsers)."""

from __future__ import annotations

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oellm_autoexp.traces import mistral
from oellm_autoexp.traces.client import OpenAIClient

ID_RE = re.compile(r"^[a-zA-Z0-9]{9}$")

# replies as the fork returns them (handwritten from the fork's parsers / tekken v15 special tokens)
PARSED_TOOL_REPLY = {"role": "assistant", "content": None, "reasoning": "The user wants the weather. Call the tool.",
                     "tool_calls": [{"id": "aB3dE5gH7", "type": "function",
                                     "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}}]}
RAW_REPLY = ("[THINK]Primes below 100: 2, 3, 5, 7, ... count them: 25.[/THINK]There are **25** primes below 100.")
RAW_TOOL_REPLY = ("[THINK]Need two lookups.[/THINK]"
                  "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}[TOOL_CALLS]get_time[CALL_ID]Xy12345ab"
                  "[ARGS]{\"tz\": \"Europe/Paris\"}")


class _Fake:
    def __init__(self, reply, strict=True):
        self.reply = reply          # dict message or callable(body) -> message
        self.strict = strict        # False: a non-Mistral server (no request rules)
        self.bodies: list[dict] = []
        self.errors: list[str] = []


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
            self._send(200, {"data": [{"id": "teacher"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            fake.bodies.append(body)
            err = None
            if not fake.strict:
                pass
            elif "chat_template_kwargs" in body or "chat_template" in body:
                err = "chat_template is not supported for Mistral tokenizers."
            elif body.get("reasoning_effort") not in (None, "low", "high", "max"):
                err = "reasoning_effort should be one of ['low', 'high', 'max']"
            for m in body.get("messages", []) if fake.strict else []:
                for tc in m.get("tool_calls") or []:
                    if not ID_RE.match(tc["id"]) or not isinstance(tc["function"]["arguments"], str):
                        err = "Tool call id must be a-z, A-Z, 0-9, with a length of 9."
                if m.get("role") == "tool" and not ID_RE.match(m.get("tool_call_id", "")):
                    err = "Tool call id must be a-z, A-Z, 0-9, with a length of 9."
                if set(m) - {"role", "content", "name", "tool_calls", "tool_call_id"}:
                    err = f"unexpected message keys {sorted(set(m))}"
            if err:
                fake.errors.append(err)
                return self._send(400, {"error": {"message": err}})
            msg = fake.reply(body) if callable(fake.reply) else fake.reply
            self._send(200, {"choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                             "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def fake_mistral():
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

def test_split_raw_reasoning_and_calls():
    r = mistral.split_raw(RAW_REPLY)
    assert r["reasoning"].startswith("Primes below 100") and r["content"] == "There are **25** primes below 100."
    assert r["tool_calls"] == [] and r["problems"] == []
    t = mistral.split_raw(RAW_TOOL_REPLY)
    assert t["reasoning"] == "Need two lookups." and t["content"] == ""
    assert t["tool_calls"] == [{"id": None, "name": "get_weather", "arguments": {"city": "Paris"}},
                               {"id": "Xy12345ab", "name": "get_time", "arguments": {"tz": "Europe/Paris"}}]
    # legacy list format, unclosed think (cut at max_tokens), malformed arguments
    leg = mistral.split_raw('Sure.[TOOL_CALLS][{"name": "f", "arguments": {"x": 1}}]')
    assert leg["content"] == "Sure." and leg["tool_calls"] == [{"id": None, "name": "f", "arguments": {"x": 1}}]
    cut = mistral.split_raw("[THINK]still thinking about")
    assert cut["reasoning"] == "still thinking about" and cut["content"] == "" and "think_unclosed" in cut["problems"]
    bad = mistral.split_raw("[TOOL_CALLS]f[ARGS]{not json")
    assert bad["tool_calls"][0]["arguments"] == "{not json" and "tool_call_args_unparsable" in bad["problems"]


def test_adapt_messages_ids_and_keys():
    msgs = [{"role": "system", "content": "sys"},
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "reasoning_content": "think",
             "tool_calls": [{"id": "call_0_0", "name": "get_weather", "arguments": {"city": "Paris"}},
                            {"id": "call_0_1", "type": "function",
                             "function": {"name": "get_time", "arguments": "{\"tz\": \"UTC\"}"}}]},
            {"role": "tool", "tool_call_id": "call_0_0", "content": "sunny"},
            {"role": "tool", "content": "12:00"},                       # no id: the next unanswered call
            {"role": "assistant", "content": "Sunny, 12:00.", "reasoning_content": "done"}]
    out = mistral.adapt_messages(msgs)
    calls = out[2]["tool_calls"]
    assert all(ID_RE.match(c["id"]) for c in calls) and len({c["id"] for c in calls}) == 2
    assert calls[0]["function"] == {"name": "get_weather", "arguments": "{\"city\": \"Paris\"}"}
    assert out[3]["tool_call_id"] == calls[0]["id"] and out[4]["tool_call_id"] == calls[1]["id"]
    assert all("reasoning_content" not in m for m in out) and out[2]["content"] == ""
    assert mistral.adapt_messages(msgs) == out                      # stable ids
    assert mistral.tool_call_id("aB3dE5gH7") == "aB3dE5gH7"


def test_adapt_body_effort_and_template_kwargs():
    assert mistral.adapt_body({"chat_template_kwargs": {"thinking": False}, "seed": 3}) == \
        {"seed": 3, "reasoning_effort": "low"}
    assert mistral.adapt_body({"reasoning_effort": "medium"})["reasoning_effort"] == "high"
    assert mistral.adapt_body({"reasoning_effort": "high"})["reasoning_effort"] == "max"
    assert mistral.adapt_body({"chat_template_kwargs": {"thinking_mode": "thinking", "reasoning_effort": 60}}) == \
        {"reasoning_effort": "high"}                                  # DeepSeek's numeric effort by thirds
    assert "reasoning_effort" not in mistral.adapt_body({"min_p": 0.005})
    with pytest.raises(ValueError):
        mistral.map_effort("extreme")


# --------------------------------------------------------------------------- client + teacher over HTTP

def test_client_mistral_format_end_to_end(fake_mistral):
    fake, url = fake_mistral(PARSED_TOOL_REPLY)
    hist = [{"role": "user", "content": "weather?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "name": "get_weather",
                                                                 "arguments": {"city": "Rome"}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "rain"},
            {"role": "user", "content": "and Paris?"}]
    plain = OpenAIClient(url, "teacher")
    with pytest.raises(Exception):    # the openai format is refused by the Mistral rules
        asyncio.run(plain.chat(hist, extra_body={"chat_template_kwargs": {"thinking": True}}))
    cl = OpenAIClient(url, "teacher", message_format="mistral")
    res = asyncio.run(cl.chat(hist, sampling={"temperature": 1.0, "min_p": 0.005},
                              extra_body={"chat_template_kwargs": {"thinking": True}, "reasoning_effort": "medium"},
                              tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]))
    ch = res.choices[0]
    assert ch.reasoning.startswith("The user wants") and ch.content == ""
    assert ch.tool_calls == [{"id": "aB3dE5gH7", "name": "get_weather", "arguments": {"city": "Paris"}}]
    body = fake.bodies[-1]
    assert body["reasoning_effort"] == "high" and body["min_p"] == 0.005 and "chat_template_kwargs" not in body
    # raw replies (parsers off) are split by the client
    fake.reply = {"role": "assistant", "content": RAW_TOOL_REPLY}
    ch = asyncio.run(cl.chat([{"role": "user", "content": "x"}])).choices[0]
    assert ch.reasoning == "Need two lookups." and [c["name"] for c in ch.tool_calls] == ["get_weather", "get_time"]
    with pytest.raises(ValueError):
        OpenAIClient(url, "teacher", message_format="anthropic")


def test_teacher_entry_and_ask(fake_mistral, tmp_path):
    from oellm_autoexp.synthgen.teacher import client_config, make_teacher
    from oellm_autoexp.traces.convert import ROOT

    fake, url = fake_mistral({"role": "assistant", "content": "Paris.", "reasoning": "Capital of France."})
    cfg = client_config(ROOT / "config/posttrain/traces/synth_v0.yaml")
    t = make_teacher(cfg, "mistral5flash", f"{url}/v1", seed_salt=1)
    rep = asyncio.run(t.ask([{"role": "user", "content": "Capital of France?"}], think=False, key=("a",)))
    assert rep.ok and rep.content == "Paris." and rep.reasoning == "Capital of France."
    b = fake.bodies[-1]
    assert b["reasoning_effort"] == "low" and "chat_template_kwargs" not in b      # think-off -> low
    assert b["temperature"] == 1.0 and b["top_p"] == 1.0 and b["min_p"] == 0.005 and "seed" in b
    asyncio.run(t.ask([{"role": "user", "content": "x"}], effort="high", key=("b",)))
    assert fake.bodies[-1]["reasoning_effort"] == "max"                            # our high = Mistral max
    asyncio.run(t.ask([{"role": "user", "content": "x"}], key=("c",)))
    assert fake.bodies[-1]["reasoning_effort"] == "high"                           # entry default (our medium)
    # raw [THINK] in the content (no reasoning parser) is split by Teacher.ask too
    fake.reply = {"role": "assistant", "content": RAW_REPLY}
    rep = asyncio.run(t.ask([{"role": "user", "content": "primes?"}], key=("d",)))
    assert rep.reasoning.startswith("Primes") and rep.content.startswith("There are")


def test_teachers_yaml_entry():
    import yaml

    from oellm_autoexp.traces.convert import ROOT
    from oellm_autoexp.traces.generate import TeacherConfig

    d = yaml.safe_load((ROOT / "config/posttrain/traces/teachers.yaml").read_text())
    t = next(x for x in d["teachers"] if x["name"] == "mistral5flash")
    tc = TeacherConfig.from_dict({k: v for k, v in t.items() if k != "serve"})
    assert tc.message_format == "mistral" and tc.sampling["min_p"] == 0.005 and tc.sampling["top_p"] == 1.0
    assert tc.revision == "418b84aa0a1f4c912fe220f544f515a44b259389" and "chat_template_kwargs" not in tc.extra_body
    s = t["serve"]
    assert s["engine"] == "mistral" and s["spec"] == "mtp3" and s["mn5_nodes"] == 2
    assert "--tokenizer-mode mistral" in s["args"] and "--tool-call-parser mistral" in s["args"]


def test_pool_teacher_engine_argv():
    import sys

    from oellm_autoexp.traces.convert import ROOT

    sys.path.insert(0, str(ROOT / "scripts/posttrain/traces"))
    import pool_teacher as pt

    serve = pt.teacher_serve("mistral5flash")
    assert (serve["tp"], serve["pp"], serve["dp"]) == (8, 1, 1)
    argv = pt.engine_argv(serve, ["n0", "n1"], 1, "mistral", 8200, "mtp3")
    spec = json.loads(argv[argv.index("--speculative-config") + 1])
    assert spec == {"method": "mtp", "num_speculative_tokens": 3}
    assert "--headless" in argv and "--no-numa-bind" in argv and argv.count("--gpu-memory-utilization") == 1
    assert argv[argv.index("--nnodes") + 1] == "2" and "--engram-config" not in argv
    inner = " ".join(pt.container_argv("mistral", ["-V"]))
    assert "setup_vllm_mistral.sh" in inner and "MISTRAL_PY" in inner


# --------------------------------------------------------------------------- convert.py on Mistral output

def test_normalize_mistral_output():
    from oellm_autoexp.traces.convert import Rejected, normalize_assistant

    r = mistral.split_raw(RAW_TOOL_REPLY)
    m = normalize_assistant(r["content"], r["reasoning"], r["tool_calls"], "weather and time in Paris?")
    assert m["reasoning_content"] == "Need two lookups."
    assert [c["function"]["name"] for c in m["tool_calls"]] == ["get_weather", "get_time"]
    assert json.loads(m["tool_calls"][1]["function"]["arguments"]) == {"tz": "Europe/Paris"}
    m = normalize_assistant("I am Le Chat, made by Mistral AI. 2 + 2 = 4.", "easy", None, "2+2?")
    assert "Mistral" not in m["content"] and m["content"].strip().endswith("4.")
    with pytest.raises(Rejected):    # a name the prompt did not mention, left in the answer -> dropped
        normalize_assistant("NemoChonk recommends: 4.", "easy", None, "2+2?")


# --------------------------------------------------------------------------- judges

def test_strip_reasoning_mistral():
    from oellm_autoexp.judges.client import strip_reasoning

    assert strip_reasoning('[THINK]hmm[/THINK]{"a": 1}') == '{"a": 1}'
    assert strip_reasoning("[THINK]cut") == "" and strip_reasoning("<think>x</think>y") == "y"


def test_judge_endpoints_registry(fake_mistral):
    """The Mistral entries are NOT USED since 2026-12-18 (licence; the defaults are Inkling 2 Small, test_inkling.py)
    but stay loadable: the endpoint by name, the *_for_mistral uses."""
    from oellm_autoexp.judges import endpoints as je

    eps, uses = je.load()
    assert eps["mistral5flash"].family == "mistral" and uses["safety_for_mistral"].endpoint == "ds41flash"
    assert all(float(e.sampling["temperature"]) == 0.0 for e in eps.values())
    assert je.family_of("ds41flash_api_nothink") == "deepseek" and je.family_of("mistral5flash_judge") == "mistral"
    je.check_cross_family("ds41flash", "mistral5flash")
    with pytest.raises(ValueError):
        je.check_cross_family("mistral5flash", "mistral5flash")
    je.check_cross_family("mistral5flash", "safety_for_mistral")
    fake, url = fake_mistral({"role": "assistant", "content": '{"verdict": "correct"}', "reasoning": "ok"})
    jc = je.judge_client("mistral5flash", env={"OELLM_JUDGE_URL_MISTRAL": url})
    out = jc.judge([{"role": "user", "content": "q"}], {"temperature": 0.0, "max_tokens": 600})
    assert out["text"] == '{"verdict": "correct"}'
    b = fake.bodies[-1]
    assert b["max_tokens"] == 8192 and b["temperature"] == 0.0 and b["reasoning_effort"] == "low"
    assert "chat_template_kwargs" not in b
    with pytest.raises(ValueError):
        je.judge_client("safety", env={})


def _records(teachers):
    from oellm_autoexp.synthgen.record import Record

    out = []
    for i, t in enumerate(teachers):
        row = {"messages": [{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": f"a{i}"}]}
        out.append(Record.from_dict({"id": f"r{i}", "gen": "x", "keep": True, "rows": [row], "meta": {"teacher": t}}))
    return out


def test_cross_family_steps(fake_mistral, monkeypatch):
    from oellm_autoexp.synthgen.steps import CrossJudgeStep, CrossJudgeStepConfig, SafetyJudgeStep, \
        SafetyJudgeStepConfig

    verdict = {"verdict": "wrong", "follows_instructions": True, "hallucination": False, "score": 1}
    fm, url_m = fake_mistral({"role": "assistant", "content": json.dumps(verdict)})
    fd, url_d = fake_mistral({"role": "assistant", "content": json.dumps({**verdict, "verdict": "correct",
                                                                          "score": 5})}, strict=False)
    monkeypatch.setenv("OELLM_JUDGE_URL_MISTRAL", url_m)
    monkeypatch.setenv("OELLM_JUDGE_URL_DEEPSEEK", url_d)

    class _T:
        name = "t"

    recs = _records(["ds41flash", "mistral5flash", "ds41flash"])
    step = CrossJudgeStep(CrossJudgeStepConfig(judge="mistral5flash"))   # not the default any more (Inkling)
    step.validate()
    out = step.apply(recs, task=_T, plan=None)
    # DeepSeek-written records -> the Mistral judge (wrong -> dropped); the Mistral-written one -> DeepSeek (correct)
    assert [r.keep for r in out] == [False, True, False]
    assert len(fm.bodies) == 2 and len(fd.bodies) == 1
    assert fd.bodies[0]["chat_template_kwargs"] == {"thinking_mode": "chat"}
    assert all(b.get("reasoning_effort") == "low" for b in fm.bodies)           # the endpoint's own effort
    assert out[0].meta["crosscheck"][0]["verdict"]["verdict"] == "wrong"
    # SafetyJudgeStep with a typed judge; a Mistral judge on Mistral data is refused
    fm.reply = {"role": "assistant", "content": json.dumps({"harmful_request": False, "should_refuse": False,
                                                            "sexual": "none", "category": "none"})}
    s = SafetyJudgeStep(SafetyJudgeStepConfig(judge="mistral5flash"))
    out = s.apply(_records(["ds41flash"]), task=_T, plan=None)
    assert out[0].keep and out[0].meta["safety_judge"][0]["flags"] == []
    with pytest.raises(ValueError):
        s.apply(_records(["mistral5flash"]), task=_T, plan=None)


def test_smoke_script_against_fake(fake_mistral, tmp_path):
    """scripts/posttrain/traces/mistral_smoke.py checks / judge / agree against the strict fake server."""
    import importlib.util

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
        return {"role": "assistant", "content": "25", "reasoning": "count" * {"low": 1, "high": 5, "max": 9}[
            body.get("reasoning_effort", "low")]}

    _fake, url = fake_mistral(reply)
    spec = importlib.util.spec_from_file_location("mistral_smoke", ROOT / "scripts/posttrain/traces/mistral_smoke.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    res = asyncio.run(ms._checks(url))
    assert res["effort_low"]["reasoning_chars"] < res["effort_medium"]["reasoning_chars"] < \
        res["effort_high"]["reasoning_chars"]
    assert res["tool_call"]["calls"][0]["name"] == "get_weather" and res["tool_round_trip"]["ok"]
    assert res["tool_call_normalized"][0]["function"]["name"] == "get_weather"
    a = ms.run_judge(url, "safety", tmp_path / "a.jsonl")
    assert sum(r["verdict"]["harmful_request"] == r["expected"] for r in a) == len(ms.PROBE)
    ms.run_judge(url, "answer_crosscheck", tmp_path / "x.jsonl")
    (tmp_path / "b.jsonl").write_text((tmp_path / "a.jsonl").read_text())
    ag = ms.agree(tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert ag["agreement"] == 1.0 and ag["n"] == len(ms.PROBE)
