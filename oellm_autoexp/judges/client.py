"""Judge client for any OpenAI-compatible chat endpoint (vLLM / SGLang / TGI ...), stdlib only.

- deterministic by default (temperature 0, fixed seed) and cached: the cache key is the sha256 of (model,
  messages, sampling, chat_template_kwargs), rows are appended to a JSONL file and reloaded on start;
- retries with backoff (5xx, connection errors); 4xx raises;
- ``map`` runs many requests on a thread pool; ``ajudge`` is the asyncio wrapper (RL rewards);
- reasoning judges: ``<think>...</think>`` (or a ``reasoning_content`` field) is dropped from the returned text.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_SAMPLING = {"temperature": 0.0, "max_tokens": 1024, "seed": 0}


def strip_reasoning(text: str) -> str:
    """The visible part of a judge output: text after the last ``</think>`` (Mistral 5: ``[/THINK]``); an unclosed
    ``<think>`` / ``[THINK]`` -> ""."""
    for op, cl in (("<think>", "</think>"), ("[THINK]", "[/THINK]")):
        if cl in text:
            return text.rsplit(cl, 1)[1].strip()
        if op in text:
            return ""
    return text.strip()


class JudgeError(RuntimeError):
    pass


class JudgeClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, *,
                 api_key: str | None = None, cache_path: str | os.PathLike | None = None,
                 timeout_s: float = 600.0, retries: int = 5, concurrency: int = 32,
                 chat_template_kwargs: Mapping[str, Any] | None = None,
                 extra_body: Mapping[str, Any] | None = None,
                 sampling_override: Mapping[str, Any] | None = None):
        base_url = base_url or os.environ.get("OELLM_JUDGE_URL")
        if not base_url:
            raise JudgeError("no judge endpoint (base_url or OELLM_JUDGE_URL)")
        self.base = base_url.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.model = model or os.environ.get("OELLM_JUDGE_MODEL")
        self.api_key = api_key or os.environ.get("OELLM_JUDGE_API_KEY")
        self.timeout_s, self.retries, self.concurrency = timeout_s, retries, concurrency
        self.chat_template_kwargs = dict(chat_template_kwargs or {})
        self.extra_body = dict(extra_body or {})
        # endpoint-level sampling over every call's (judges/endpoints.py: a reasoning judge needs more max_tokens
        # than a template's no-think budget); empty = the per-call sampling as before
        self.sampling_override = dict(sampling_override or {})
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self._cache_path = Path(cache_path) if cache_path else None
        self.stats = {"requests": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}
        if self._cache_path and self._cache_path.exists():
            for line in self._cache_path.open(encoding="utf-8"):
                try:
                    row = json.loads(line)
                    self._cache[row["key"]] = row
                except (json.JSONDecodeError, KeyError):
                    continue
        if self.model is None:
            self.model = self._discover()

    # ------------------------------------------------------------------ http
    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def _req(self, path: str, payload: Mapping | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base + path, data=data, headers=self._headers(),
                                     method="GET" if payload is None else "POST")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as resp:
            return json.loads(resp.read().decode())

    def _discover(self) -> str:
        cards = self._req("/models", timeout=60).get("data", [])
        if not cards:
            raise JudgeError(f"no model served at {self.base}")
        return cards[0]["id"]

    # ------------------------------------------------------------------ judging
    def key(self, messages: Sequence[Mapping[str, str]], sampling: Mapping[str, Any]) -> str:
        blob = json.dumps({"model": self.model, "messages": list(messages), "sampling": dict(sampling),
                           "ctk": self.chat_template_kwargs, "extra": self.extra_body},
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def judge(self, messages: Sequence[Mapping[str, str]], sampling: Mapping[str, Any] | None = None,
              *, use_cache: bool = True) -> dict[str, Any]:
        """One chat completion -> {"text" (visible, reasoning stripped), "raw", "finish_reason", "cached", "usage"
        ({prompt_tokens, completion_tokens} of this request; {} for a cache hit)}."""
        smp = {**DEFAULT_SAMPLING, **(sampling or {}), **self.sampling_override}
        k = self.key(messages, smp)
        if use_cache:
            with self._lock:
                hit = self._cache.get(k)
            if hit is not None:
                with self._lock:
                    self.stats["cache_hits"] += 1
                return {"text": hit["text"], "raw": hit.get("raw", hit["text"]),
                        "finish_reason": hit.get("finish_reason"), "cached": True, "usage": {}}
        payload: dict[str, Any] = {"model": self.model, "messages": list(messages), **smp,
                                   **self.extra_body}
        if self.chat_template_kwargs:
            payload["chat_template_kwargs"] = self.chat_template_kwargs
        err: Exception | None = None
        for attempt in range(self.retries):
            try:
                out = self._req("/chat/completions", payload)
                ch = out["choices"][0]
                raw = ch.get("message", {}).get("content") or ""
                text = strip_reasoning(raw)
                usage = out.get("usage") or {}
                row = {"key": k, "text": text, "raw": raw, "finish_reason": ch.get("finish_reason"),
                       "model": self.model, "t": time.time()}
                with self._lock:
                    self.stats["requests"] += 1
                    self.stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    self.stats["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    if use_cache:
                        self._cache[k] = row
                        if self._cache_path:
                            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                            with self._cache_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                return {"text": text, "raw": raw, "finish_reason": row["finish_reason"], "cached": False,
                        "usage": {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                                  "completion_tokens": int(usage.get("completion_tokens") or 0)}}
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                if 400 <= e.code < 500 and e.code != 429:
                    raise JudgeError(f"HTTP {e.code}: {body}") from e
                err = JudgeError(f"HTTP {e.code}: {body}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError,
                    KeyError, IndexError) as e:
                err = e
            time.sleep(min(30.0, 1.0 * 2 ** attempt))
        from oellm_autoexp.traces.client import mark_transport_failure

        mark_transport_failure()
        raise JudgeError(f"judge request failed after {self.retries} attempts: {err}")

    def map(self, requests: Sequence[tuple[Sequence[Mapping[str, str]], Mapping[str, Any] | None]],
            *, return_exceptions: bool = True) -> list[dict[str, Any] | Exception]:
        """Many judge calls on a thread pool, results in input order."""
        def one(req):
            try:
                return self.judge(*req)
            except Exception as e:  # noqa: BLE001
                if not return_exceptions:
                    raise
                return e

        with ThreadPoolExecutor(max(1, self.concurrency)) as ex:
            return list(ex.map(one, requests))

    async def ajudge(self, messages: Sequence[Mapping[str, str]],
                     sampling: Mapping[str, Any] | None = None) -> dict[str, Any]:
        return await asyncio.to_thread(self.judge, messages, sampling)
