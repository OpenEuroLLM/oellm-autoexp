"""OpenAI-compatible client against a real local HTTP server (stdlib), incl. retries and replicas."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oellm_autoexp.traces.client import OpenAIClient, ServerError, wait_ready


def _server(handler_state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": []}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            handler_state["requests"].append((self.path, body))
            if handler_state.get("fail_first", 0) > 0:
                handler_state["fail_first"] -= 1
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b"busy")
                return
            if body.get("model") == "bad":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"bad request")
                return
            if self.path.endswith("/chat/completions"):
                choices = [{"index": i, "finish_reason": "stop" if i == 0 else "length",
                            "message": {"role": "assistant", "content": f"answer {i}",
                                        "reasoning_content": f"r{i}" if i == 0 else None,
                                        **({"reasoning": "new-style"} if i == 1 else {}),
                                        "tool_calls": [{"id": "c1", "type": "function",
                                                        "function": {"name": "f", "arguments": '{"a": 1}'}}]
                                        if body.get("tools") else None}}
                           for i in range(body.get("n", 1))]
                out = {"choices": choices, "usage": {"prompt_tokens": 3, "completion_tokens": 7}}
            else:
                ids = body["prompt"]
                out = {"choices": [{"text": "", "prompt_logprobs": [None] + [{str(t): {"logprob": -1.0}} for t in ids[1:]]}]}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


@pytest.fixture
def server():
    state = {"requests": []}
    srv = _server(state)
    yield f"http://127.0.0.1:{srv.server_address[1]}", state
    srv.shutdown()


def test_chat_parsing_and_n(server):
    url, state = server
    assert wait_ready(url, timeout_s=5)

    async def run():
        c = OpenAIClient(url, "m")
        try:
            r = await c.chat([{"role": "user", "content": "hi"}], n=2, sampling={"temperature": 0.7},
                             tools=[{"type": "function", "function": {"name": "f"}}],
                             extra_body={"chat_template_kwargs": {"thinking": True}})
            return r
        finally:
            await c.aclose()
    r = asyncio.run(run())
    assert [ch.content for ch in r.choices] == ["answer 0", "answer 1"]
    assert r.choices[0].reasoning == "r0" and r.choices[1].reasoning == "new-style"
    assert r.choices[1].finish_reason == "length"
    assert r.choices[0].tool_calls == [{"id": "c1", "name": "f", "arguments": {"a": 1}}]
    path, body = state["requests"][-1]
    assert path == "/v1/chat/completions" and body["n"] == 2 and body["temperature"] == 0.7
    assert body["chat_template_kwargs"] == {"thinking": True}


def test_retry_on_503_and_no_retry_on_400(server):
    url, state = server
    state["fail_first"] = 2

    async def run(model):
        c = OpenAIClient([url, url + "/v1"], model, max_retries=3)
        c_delay = 0.01
        import oellm_autoexp.traces.client as cm
        orig = cm.asyncio.sleep

        async def fast_sleep(t):
            await orig(min(t, c_delay))
        cm.asyncio.sleep = fast_sleep
        try:
            return await c.chat([{"role": "user", "content": "x"}])
        finally:
            cm.asyncio.sleep = orig
            await c.aclose()
    r = asyncio.run(run("m"))
    assert r.choices[0].content == "answer 0" and len(state["requests"]) == 3
    with pytest.raises(ServerError):
        asyncio.run(run("bad"))


def test_prompt_logprobs_nll(server):
    from oellm_autoexp.traces.nll import nll_vllm

    url, _state = server

    async def run():
        c = OpenAIClient(url, "m")
        try:
            return await nll_vllm(c, [1, 5, 6, 7], [False, False, True, True])
        finally:
            await c.aclose()
    s = asyncio.run(run())
    assert s == {"mean": 1.0, "sum": 2.0, "tokens": 2, "total_tokens": 4}
