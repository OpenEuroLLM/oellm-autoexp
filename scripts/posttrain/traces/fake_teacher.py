#!/usr/bin/env python3
"""Scripted OpenAI-compatible chat server for CPU tests of the tool-trace generators (no model).

    python scripts/posttrain/traces/fake_teacher.py --port 8199 [--policy echo|pi_fix]

``/v1/models``, ``/v1/chat/completions`` (``stream`` true or false, ``n``; reasoning in
``reasoning_content``, tool calls in ``tool_calls``). The reply is chosen by a policy function
``policy(body) -> {"content", "reasoning", "tool_calls": [{"name", "arguments"}]}``:

* role prompts are recognised by their text: user simulator (system "role-playing a human USER"), tool simulator
  ("You are the backend"), scenario designer ("Design a realistic"), judge ("VERDICT"), rephrase;
* the assistant: if the last message is a user turn and tools exist, call the first matching tool; after a tool
  result, answer. ``pi_fix`` (for pi tests): run ``python3 run_tests.py`` with bash, apply ``FAKE_FIX`` with edit,
  then answer.
In-process use: ``serve(policy, port=0) -> (server, base_url)``.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

DESIGN = {"system_prompt": "You are the assistant of a bike rental shop. Only rent bikes that are available.",
          "tools": [{"name": "list_bikes", "description": "List bikes.", "read_only": True,
                     "parameters": {"type": "object", "properties": {"station": {"type": "string"}},
                                    "required": ["station"]}},
                    {"name": "rent_bike", "description": "Rent a bike.", "read_only": False,
                     "parameters": {"type": "object", "properties": {"bike_id": {"type": "string"},
                                                                     "hours": {"type": "integer"}},
                                    "required": ["bike_id", "hours"]}}],
          "world": {"bikes": [{"id": "B1", "station": "central", "available": True}]},
          "persona": "a tourist", "user_goal": "Rent a bike at the central station for 2 hours.",
          "user_facts": {"station": "central"}, "follow_ups": [],
          "success_criteria": ["rent_bike is called with bike_id B1 and hours 2"]}


def default_policy(body: dict) -> dict:
    msgs = body.get("messages") or []
    sys = (msgs[0].get("content") or "") if msgs and msgs[0]["role"] == "system" else ""
    last = msgs[-1] if msgs else {"role": "user", "content": ""}
    text = str(last.get("content") or "")
    if "role-playing a human USER" in sys:
        n_user = sum(m["role"] == "assistant" for m in msgs)  # the simulator's own earlier messages
        if n_user >= 2:
            return {"content": "[DONE]"}
        return {"content": "Hi, I need help with my request." if n_user == 0 else "Yes, please go ahead."}
    if "role-playing a human USER" in text:  # rephrase
        req = text.split("asking for the following", 1)[-1].split("\n\n", 1)[-1].rsplit("\n\nWrite only", 1)[0]
        return {"content": req.strip()}
    if sys.startswith("You are the backend"):
        return {"content": json.dumps({"ok": True, "bikes": [{"id": "B1", "available": True}]})}
    if text.startswith("Design a realistic"):
        return {"content": json.dumps(DESIGN)}
    if "VERDICT" in sys:
        return {"content": "All criteria met.\nVERDICT: YES"}
    tools = body.get("tools") or []
    if last["role"] == "user" and tools:
        fn = tools[0]["function"]
        args = {k: ("x" if v.get("type") == "string" else 1) for k, v in
                (fn.get("parameters") or {}).get("properties", {}).items()
                if k in (fn.get("parameters") or {}).get("required", [])}
        return {"reasoning": "I should call a tool.", "content": "",
                "tool_calls": [{"name": fn["name"], "arguments": args}]}
    return {"reasoning": "Done.", "content": "All done."}


def pi_fix_policy(fix: dict) -> Callable[[dict], dict]:
    """pi test: bash run_tests -> edit(path, oldText, newText) -> answer; second request -> answer."""
    def policy(body: dict) -> dict:
        msgs = body.get("messages") or []
        tail = []
        for m in reversed(msgs):
            if m["role"] == "user":
                break
            tail.append(m)
        n_tool = sum(m["role"] == "tool" for m in tail)
        users = sum(m["role"] == "user" for m in msgs)
        if users >= 2:
            return {"reasoning": "Explaining.", "content": "The fix changes the comparison operator."}
        if n_tool == 0:
            return {"reasoning": "Run the tests first.", "content": "",
                    "tool_calls": [{"name": "bash", "arguments": {"command": "python3 run_tests.py"}}]}
        if n_tool == 1:
            return {"reasoning": "Apply the fix.", "content": "",
                    "tool_calls": [{"name": "edit", "arguments": {"path": fix["path"], "edits": [
                        {"oldText": fix["old"], "newText": fix["new"]}]}}]}
        if n_tool == 2:
            return {"reasoning": "Check.", "content": "",
                    "tool_calls": [{"name": "bash", "arguments": {"command": "python3 run_tests.py"}}]}
        return {"reasoning": "Tests pass.", "content": "Fixed the off-by-one comparison."}
    return policy


def _choice(i: int, r: dict) -> dict:
    msg = {"role": "assistant", "content": r.get("content") or ""}
    if r.get("reasoning"):
        msg["reasoning_content"] = r["reasoning"]
    if r.get("tool_calls"):
        msg["tool_calls"] = [{"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                              "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                             for c in r["tool_calls"]]
    return {"index": i, "message": msg, "finish_reason": "tool_calls" if r.get("tool_calls") else "stop"}


def make_handler(policy: Callable[[dict], dict], log: list):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._json(200, {"object": "list", "data": [{"id": "teacher", "object": "model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            log.append(body)
            rs = [policy(body) for _ in range(int(body.get("n") or 1))]
            usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
            if not body.get("stream"):
                self._json(200, {"id": "x", "object": "chat.completion", "created": int(time.time()),
                                 "model": body.get("model"), "choices": [_choice(i, r) for i, r in enumerate(rs)],
                                 "usage": usage})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            r = rs[0]
            base = {"id": "x", "object": "chat.completion.chunk", "created": int(time.time()), "model": body["model"]}

            def send(delta, finish=None, extra=None):
                obj = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **(extra or {})}
                self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
                self.wfile.flush()
            send({"role": "assistant", "content": ""})
            if r.get("reasoning"):
                send({"reasoning_content": r["reasoning"]})
            if r.get("content"):
                send({"content": r["content"]})
            for k, c in enumerate(r.get("tool_calls") or []):
                send({"tool_calls": [{"index": k, "id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                                      "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}]})
            send({}, "tool_calls" if r.get("tool_calls") else "stop")
            obj = {**base, "choices": [], "usage": usage}
            self.wfile.write(f"data: {json.dumps(obj)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()
            self.close_connection = True
    return H


def serve(policy: Callable[[dict], dict] = default_policy, port: int = 0, host: str = "127.0.0.1"):
    log: list = []
    srv = ThreadingHTTPServer((host, port), make_handler(policy, log))
    srv.daemon_threads = True
    srv.requests_log = log
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://{host}:{srv.server_address[1]}/v1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8199)
    a = ap.parse_args()
    srv, url = serve(default_policy, a.port)
    print(url, flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        srv.shutdown()


if __name__ == "__main__":
    main()
