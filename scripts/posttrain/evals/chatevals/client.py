"""Prompt rendering (HF tokenizer + chat template) and a stdlib client for an OpenAI-compatible
``/v1/completions`` endpoint that takes token-id prompts (vLLM)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence


class Renderer:
    """Chat messages / raw text -> token ids.

    The chat template renders text that already holds the BOS marker where the template wants
    one (ours: ``<bos>``), so it is encoded without special tokens and sent as ids: the server
    then cannot add a second BOS. Raw text goes through the tokenizer's normal special-token
    handling (BOS for our tokenizer, none for Qwen).
    """

    def __init__(self, tokenizer_path: str, chat_template: str | None = None,
                 thinking: bool | None = True, trust_remote_code: bool = True):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=trust_remote_code)
        self.template = Path(chat_template).read_text(encoding="utf-8") if chat_template else None
        self.thinking = thinking

    def chat_text(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict] | None = None
                  ) -> str:
        kw: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
        if self.template:
            kw["chat_template"] = self.template
        if tools:
            kw["tools"] = list(tools)
        if self.thinking is not None:
            kw["enable_thinking"] = bool(self.thinking)
        return self.tok.apply_chat_template(list(messages), **kw)

    def chat(self, messages: Sequence[dict[str, Any]], tools: Sequence[dict] | None = None
             ) -> list[int]:
        return list(self.tok.encode(self.chat_text(messages, tools), add_special_tokens=False))

    def text(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=True))

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))


class CompletionClient:
    def __init__(self, base_url: str, model: str | None = None, timeout_s: float = 4 * 3600,
                 retries: int = 4, api_key: str | None = None):
        self.base = base_url.rstrip("/")
        if not self.base.endswith("/v1"):
            self.base += "/v1"
        self.timeout_s = timeout_s
        self.retries = retries
        self.headers = {"Content-Type": "application/json"}
        if api_key:
            self.headers["Authorization"] = f"Bearer {api_key}"
        self.model = model
        self.max_model_len: int | None = None
        self._discover(model)

    def _req(self, path: str, payload: dict | None = None, timeout: float | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.base + path, data=data, headers=self.headers,
                                     method="GET" if payload is None else "POST")
        with urllib.request.urlopen(req, timeout=timeout or self.timeout_s) as resp:
            return json.loads(resp.read().decode())

    def healthy(self, timeout: float = 10.0) -> bool:
        """Whether the server still answers (``/models``; ``/health`` is not under /v1)."""
        try:
            self._req("/models", timeout=timeout)
            return True
        except Exception:  # noqa: BLE001
            return False

    def _discover(self, model: str | None) -> None:
        cards = self._req("/models", timeout=60).get("data", [])
        card = next((c for c in cards if c.get("id") == model), cards[0] if cards else None)
        if card is None:
            raise RuntimeError(f"no models served at {self.base}")
        self.model = model or card["id"]
        self.max_model_len = card.get("max_model_len")

    def complete(self, prompt_ids: Sequence[int], *, n: int, max_tokens: int, temperature: float,
                 top_p: float = 1.0, top_k: int | None = None, min_p: float | None = None,
                 seed: int | None = None, stop: Sequence[str] | None = None,
                 extra: dict | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model, "prompt": list(prompt_ids), "n": n, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "skip_special_tokens": False,
            "spaces_between_special_tokens": False,
        }
        if top_k is not None:
            payload["top_k"] = top_k
        if min_p is not None:
            payload["min_p"] = min_p
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = list(stop)
        if extra:
            payload.update(extra)
        err: Exception | None = None
        for attempt in range(self.retries):
            try:
                out = self._req("/completions", payload)
                choices = sorted(out["choices"], key=lambda c: c.get("index", 0))
                return {"samples": [{"text": c.get("text", ""),
                                     "finish_reason": c.get("finish_reason"),
                                     **({"token_ids": c["token_ids"]} if c.get("token_ids") is not None
                                        else {})} for c in choices],
                        "usage": out.get("usage", {})}
            except urllib.error.HTTPError as e:
                body = e.read().decode(errors="replace")[:500]
                if 400 <= e.code < 500:  # a bad request does not get better by retrying
                    raise RuntimeError(f"HTTP {e.code}: {body}") from e
                err = RuntimeError(f"HTTP {e.code}: {body}")
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as e:
                err = e
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"completion failed after {self.retries} attempts: {err}")
