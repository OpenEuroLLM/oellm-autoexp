"""A mock OpenAI-compatible judge server (stdlib http.server in a thread)."""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


def _answers(user: str) -> tuple[str, str]:
    a = re.search(r"(?:Assistant A's Answer\|>|\[Response A\])\n(.*?)\n(?:<\|The End|\[End of Response A)", user, re.S)
    b = re.search(r"(?:Assistant B's Answer\|>|\[Response B\])\n(.*?)\n(?:<\|The End|\[End of Response B)", user, re.S)
    return (a.group(1) if a else ""), (b.group(1) if b else "")


def default_policy(body: dict) -> str:
    """Pairwise: prefers the answer containing GOOD (strongly if the other has BAD); ties otherwise.
    Rubric item: YES iff the criterion's last word occurs in the response. Rubric batch / generation: JSON."""
    sys_msg = body["messages"][0]["content"] if body["messages"][0]["role"] == "system" else ""
    user = body["messages"][-1]["content"]
    if "[Criterion]" in user:
        resp = user.split("[Response]\n", 1)[1].split("\n[End of Response]", 1)[0]
        word = user.split("[Criterion]\n", 1)[1].split("\n", 1)[0].strip(" .").split()[-1]
        return "YES" if word.lower() in resp.lower() else "NO"
    if "[Criteria]" in user:
        resp = user.split("[Response]\n", 1)[1].split("\n[End of Response]", 1)[0]
        crit = user.split("[Criteria]\n", 1)[1].strip().splitlines()
        return json.dumps(["yes" if c.strip(" .").split()[-1].lower() in resp.lower() else "no" for c in crit])
    if "grading rubrics" in sys_msg:
        return ('Here is the rubric:\n```json\n[{"item": "The response mentions Paris", "weight": 5, "kind": "must"},'
                ' {"item": "The response mentions France", "weight": 3}, "The response is polite",'
                ' {"item": "The response does not mention Berlin", "weight": 2, "kind": "must_not"},'
                ' {"item": "The response cites a year", "weight": 1, "kind": "nice"}]\n```')
    if "Rating" in sys_msg:
        return "Fine answer. Rating: [[7]]"
    a, b = _answers(user)
    short = "[[A]]" in sys_msg
    ga, gb = "GOOD" in a, "GOOD" in b
    if ga == gb:
        return "Both similar. My final verdict is tie: " + ("[[C]]" if short else "[[A=B]]")
    if short:
        return "Verdict format is [[A]] or [[B]]. " + ("[[A]]" if ga else "[[B]]")
    strong = "BAD" in (b if ga else a)
    return "I compare. Final verdict: " + ("[[A>>B]]" if ga and strong else "[[A>B]]" if ga
                                           else "[[B>>A]]" if strong else "[[B>A]]")


class MockJudge:
    def __init__(self, policy=default_policy, think: bool = False, fail_first: int = 0):
        self.policy, self.think, self.fail_first = policy, think, fail_first
        self.requests: list[dict] = []
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200, {"data": [{"id": "mock-judge", "max_model_len": 8192}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                mock.requests.append(body)
                if mock.fail_first > 0:
                    mock.fail_first -= 1
                    self._send(503, {"error": "warming up"})
                    return
                text = mock.policy(body)
                if mock.think:
                    text = "<think>\nlet me weigh [[B>>A]] vs [[A>>B]]\n</think>\n\n" + text
                self._send(200, {"choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": 10, "completion_tokens": 5}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def mock_judge():
    servers = []

    def make(**kw):
        m = MockJudge(**kw)
        servers.append(m)
        return m

    yield make
    for m in servers:
        m.close()
