"""Minimal async client for OpenAI-compatible inference servers (vLLM, SGLang, any other
server with ``/v1/chat/completions`` + ``/v1/completions``), so the engine behind a teacher or
the student is swappable.

* chat(): one request with ``n`` samples; returns normalized choices
  {content, reasoning, tool_calls, finish_reason} + usage. ``reasoning`` is read from
  ``message.reasoning_content`` (vLLM <= 0.10 / SGLang) or ``message.reasoning`` (newer vLLM);
  servers without a reasoning parser leave it in ``content`` (convert.py splits it).
* completions(): raw completions, e.g. ``prompt`` = token ids + ``prompt_logprobs`` for the
  student-NLL stage (vLLM extension), ``echo`` + ``logprobs`` elsewhere.
* Several base URLs (replicas) are used round-robin by least in-flight requests; a request
  that fails with a connection error / 5xx is retried on another replica with backoff.

Transport: ``httpx`` when importable (the vLLM env has it), otherwise stdlib urllib in worker
threads (no third-party dependency).

DP session affinity (opt-in, ``dp_ranks`` or ``$OELLM_DP_AFFINITY_RANKS`` > 1): a vLLM server with data parallelism
routes every request to its least-loaded engine, so the turns of one conversation land on different engines and
the history (re-sent with every turn) is prefilled again instead of hitting the prefix cache of the engine that
served the previous turn. With affinity, chat requests carry ``X-data-parallel-rank`` = hash(session key) % dp_ranks
(the key: the first system / non-system message, stable across the turns of a conversation), falling back to this
client's least-loaded rank when the preferred one has ``affinity_slack`` more in-flight requests
(megatron/rl/inference/vllm_remote.py does the same for RL rollouts). Never set it for a server without DP: vLLM
rejects a rank >= its DP size (HTTP 400).
"""

from __future__ import annotations

import asyncio
import contextvars
import dataclasses
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
from typing import Any, Mapping, Sequence

try:  # pragma: no cover - depends on the env
    import httpx

    HAVE_HTTPX = True
except ImportError:  # pragma: no cover
    HAVE_HTTPX = False


# per-teacher request / reply conversions (TeacherConfig.message_format); "openai" = none
MESSAGE_FORMATS = ("openai", "mistral", "inkling")


def _adapter(message_format: str):
    """The conversion module of a message format (``adapt_request`` / ``normalize_choice``), None for openai."""
    if message_format == "mistral":
        from . import mistral

        return mistral
    if message_format == "inkling":
        from . import inkling

        return inkling
    return None


class ServerError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status = status
        self.body = body


@dataclasses.dataclass
class Choice:
    content: str
    reasoning: str | None
    tool_calls: list[dict]
    finish_reason: str
    raw: dict = dataclasses.field(default_factory=dict, repr=False)


@dataclasses.dataclass
class ChatResult:
    choices: list[Choice]
    usage: dict
    latency_s: float
    endpoint: str


def parse_choice(c: Mapping[str, Any]) -> Choice:
    msg = c.get("message") or {}
    calls = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                pass  # kept as the raw string; convert.py records it as invalid
        calls.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": args})
    reasoning = msg.get("reasoning_content")
    if reasoning is None:
        reasoning = msg.get("reasoning")
    return Choice(content=msg.get("content") or "", reasoning=reasoning, tool_calls=calls,
                  finish_reason=c.get("finish_reason") or "stop", raw=dict(c))


class _Endpoint:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        if not self.url.endswith("/v1"):
            self.url += "/v1"
        self.inflight = 0
        self.failures = 0
        self.rank_inflight: list[int] = []


AFFINITY_ENV = "OELLM_DP_AFFINITY_RANKS"


def affinity_key(messages: Sequence[Mapping]) -> str:
    """The session key of a chat request: the first system message and the first non-system message (role + up to
    2048 characters each). Both stay the same across the turns of one conversation (the history is re-sent), and
    the first user / assistant message separates conversations that share a system prompt (sessions of one task)."""
    parts: list[str] = []
    for m in messages:
        role = m.get("role") if isinstance(m, Mapping) else getattr(m, "role", "")
        content = m.get("content") if isinstance(m, Mapping) else getattr(m, "content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, sort_keys=True)
        if role == "system" and not parts:
            parts.append(f"system:{content[:2048]}")
            continue
        parts.append(f"{role}:{content[:2048]}")
        break
    return "\n".join(parts)


def preferred_rank(key: str, dp_ranks: int) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") % dp_ranks


def pick_rank(key: str, loads: Sequence[int], slack: int) -> int:
    """The preferred rank of ``key``, unless it has more than ``slack`` in-flight requests above the least-loaded."""
    pref = preferred_rank(key, len(loads))
    least = min(range(len(loads)), key=lambda j: loads[j])
    return pref if loads[pref] <= loads[least] + slack else least


class OpenAIClient:
    def __init__(self, base_urls: str | Sequence[str], model: str, api_key: str = "EMPTY",
                 timeout_s: float = 3600.0, max_retries: int = 4, max_concurrency: int = 256,
                 message_format: str = "openai", dp_ranks: int | None = None, affinity_slack: int = 16):
        # "mistral": requests / replies go through traces/mistral.py (tool-call ids, effort, raw [THINK] fallback)
        # "inkling": traces/inkling.py (Inkling 2 Small: think-off / effort mapping, reasoning field, tool-call form)
        if message_format not in MESSAGE_FORMATS:
            raise ValueError(f"message_format must be one of {' | '.join(MESSAGE_FORMATS)}, got {message_format!r}")
        self.message_format = message_format
        urls = [base_urls] if isinstance(base_urls, str) else list(base_urls)
        if not urls:
            raise ValueError("no base url")
        self.endpoints = [_Endpoint(u) for u in urls]
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.sem = asyncio.Semaphore(max_concurrency) if max_concurrency else None
        self._http = None
        if dp_ranks is None:
            try:
                dp_ranks = int(os.environ.get(AFFINITY_ENV, "0") or 0)
            except ValueError:
                dp_ranks = 0
        self.dp_ranks = dp_ranks if dp_ranks > 1 else 0
        self.affinity_slack = affinity_slack
        for ep in self.endpoints:
            ep.rank_inflight = [0] * self.dp_ranks

    # ---------------------------------------------------------------- transport
    async def _post(self, ep: _Endpoint, path: str, payload: dict, extra_headers: Mapping[str, str] | None = None) -> dict:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                   **dict(extra_headers or {})}
        if HAVE_HTTPX:
            if self._http is None:
                self._http = httpx.AsyncClient(timeout=self.timeout_s,
                                               limits=httpx.Limits(max_connections=None,
                                                                   max_keepalive_connections=512))
            r = await self._http.post(ep.url + path, json=payload, headers=headers)
            if r.status_code != 200:
                raise ServerError(r.status_code, r.text)
            return r.json()

        def call():
            req = urllib.request.Request(ep.url + path, data=json.dumps(payload).encode(),
                                         headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as e:
                raise ServerError(e.code, e.read().decode("utf-8", "replace")) from None
        return await asyncio.to_thread(call)

    def _pick(self, exclude: set[int]) -> int:
        cands = [i for i in range(len(self.endpoints)) if i not in exclude] or list(range(len(self.endpoints)))
        return min(cands, key=lambda i: (self.endpoints[i].inflight, self.endpoints[i].failures, random.random()))

    async def post(self, path: str, payload: dict, key: str | None = None) -> tuple[dict, str, float]:
        tried: set[int] = set()
        delay = 2.0
        for attempt in range(self.max_retries + 1):
            i = self._pick(tried)
            ep = self.endpoints[i]
            ep.inflight += 1
            rank, hdrs = None, None
            if self.dp_ranks and key is not None:
                rank = pick_rank(key, ep.rank_inflight, self.affinity_slack)
                ep.rank_inflight[rank] += 1
                hdrs = {"X-data-parallel-rank": str(rank)}
            t0 = time.perf_counter()
            args = (ep, path, payload) if hdrs is None else (ep, path, payload, hdrs)   # old 3-arg _post stays valid
            try:
                if self.sem is not None:
                    async with self.sem:
                        out = await self._post(*args)
                else:
                    out = await self._post(*args)
                return out, ep.url, time.perf_counter() - t0
            except ServerError as e:
                if e.status < 500 and e.status != 429:
                    raise  # bad request: retrying will not help
                err = e
            except (OSError, asyncio.TimeoutError) as e:  # connection refused / reset / timeout
                err = e
            except Exception as e:  # httpx transport errors
                if HAVE_HTTPX and isinstance(e, httpx.HTTPError):
                    err = e
                else:
                    raise
            finally:
                ep.inflight -= 1
                if rank is not None:
                    ep.rank_inflight[rank] -= 1
            ep.failures += 1
            tried.add(i)
            if attempt < self.max_retries:
                await asyncio.sleep(delay * (0.5 + random.random()))
                delay = min(delay * 2, 60.0)
        mark_transport_failure()
        raise RuntimeError(f"request failed after {self.max_retries + 1} attempts: {err!r}")

    async def aclose(self):
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    # ---------------------------------------------------------------- API
    async def chat(self, messages: Sequence[Mapping], n: int = 1, sampling: Mapping | None = None,
                   tools: Sequence[Mapping] | None = None, extra_body: Mapping | None = None) -> ChatResult:
        payload: dict[str, Any] = {"model": self.model, "messages": list(messages), "n": n,
                                   **dict(sampling or {}), **dict(extra_body or {})}
        if tools:
            payload["tools"] = list(tools)
        adapter = _adapter(self.message_format)
        if adapter is not None:
            msgs, payload = adapter.adapt_request(payload.pop("messages"), payload)
            payload["messages"] = msgs
        key = affinity_key(payload["messages"]) if self.dp_ranks else None
        out, url, dt = await self.post("/chat/completions", payload, key=key)
        choices = [parse_choice(c) for c in sorted(out.get("choices", []), key=lambda c: c.get("index", 0))]
        if adapter is not None:
            for ch in choices:
                fixed = adapter.normalize_choice((ch.raw or {}).get("message") or {})
                ch.content, ch.reasoning, ch.tool_calls = fixed["content"], fixed["reasoning"], fixed["tool_calls"]
        return ChatResult(choices, out.get("usage") or {}, dt, url)

    async def completions(self, prompt: str | Sequence[int], **kw) -> dict:
        payload = {"model": self.model, "prompt": prompt if isinstance(prompt, str) else list(prompt), **kw}
        out, _url, _dt = await self.post("/completions", payload)
        return out

    async def embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        out, _url, _dt = await self.post("/embeddings", {"model": self.model, "input": list(texts)})
        return [d["embedding"] for d in sorted(out["data"], key=lambda d: d["index"])]


# ------------------------------------------------------------------------------------------------ transport guard

TRANSPORT_FAILED = "request failed after"   # OpenAIClient.post / JudgeClient: every retry of the request failed


class _Taint:
    """Transport failures seen while one item was generated (a ContextVar per item task; nested scopes count
    towards their parents, so a failure deep inside an item's fan-out taints the item)."""

    __slots__ = ("failed", "parent")

    def __init__(self, parent: "_Taint | None" = None) -> None:
        self.failed = 0
        self.parent = parent


_TAINT: "contextvars.ContextVar[_Taint | None]" = contextvars.ContextVar("oellm_transport_taint", default=None)


def item_scope() -> _Taint:
    """Open a transport-failure scope for the current task (one item). Generators turn a failed request into a
    drop (``Reply.error`` -> ``design_invalid:request``, ``request_error``, ...), so the record alone does not show
    that the SERVER failed; the scope does."""
    t = _Taint(_TAINT.get())
    _TAINT.set(t)
    return t


def mark_transport_failure() -> None:
    m = _TAINT.get()
    while m is not None:
        m.failed += 1
        m = m.parent


def transport_tainted() -> bool:
    m = _TAINT.get()
    return bool(m is not None and m.failed)


def is_transport_failure(rec: Mapping[str, Any]) -> bool:
    """An error record whose cause is the SERVER (no reply after all retries: refused, reset, timeout, 5xx), not
    the item. Such a record must not be persisted: the resume skips every id in the output, so a dead or
    restarting server would mark items as attempted for good."""
    meta = rec.get("meta") if isinstance(rec.get("meta"), Mapping) else {}
    text = f"{rec.get('error') or ''} {meta.get('error') or ''}"
    return TRANSPORT_FAILED in text


class TransportGuard:
    """Wraps a record writer: transport-failure records are dropped (the item stays open for the next segment),
    and after ``max_consecutive`` of them in a row (no reply at all: the server is gone) the client process exits
    with ``exit_code`` instead of walking through, and failing, the rest of its items.

    The 2T fleet (synthgen_run.py) runs hundreds of requests per server; with the client's ~30 s of retries a dead
    server would otherwise burn ~3 items / s / 100 in flight as permanent error records."""

    def __init__(self, write, max_consecutive: int | None = None, exit_code: int = 75, exit_fn=None) -> None:
        import os

        self.write = write
        self.max_consecutive = int(max_consecutive if max_consecutive is not None
                                   else os.environ.get("OELLM_TRANSPORT_ABORT", "32"))
        self.exit_code = exit_code
        self.exit_fn = exit_fn
        self.consecutive = 0
        self.dropped = 0

    def __call__(self, rec: Mapping[str, Any]) -> None:
        # an error record of a dead server, or a DROPPED record of an item during which a request got no reply
        # (a kept record is written: the item succeeded despite a retried request)
        if is_transport_failure(rec) or (not rec.get("keep") and transport_tainted()):
            self.consecutive += 1
            self.dropped += 1
            if self.max_consecutive > 0 and self.consecutive >= self.max_consecutive:
                import os
                import sys

                print(f"[transport] {self.consecutive} requests in a row got no reply from the server: exiting "
                      f"({self.dropped} transport-failed item(s) not recorded, retried next segment)",
                      file=sys.stderr, flush=True)
                (self.exit_fn or os._exit)(self.exit_code)
            return
        self.consecutive = 0
        self.write(rec)


def wait_ready(base_url: str, timeout_s: float = 1800.0, poll_s: float = 5.0) -> bool:
    """Block until GET <base>/v1/models answers (server startup)."""
    url = base_url.rstrip("/")
    url = (url if url.endswith("/v1") else url + "/v1") + "/models"
    t_end = time.time() + timeout_s
    while time.time() < t_end:
        try:
            with urllib.request.urlopen(url, timeout=10) as r:
                if r.status == 200:
                    return True
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(poll_s)
    return False
