"""OpenAI-compatible vLLM ``/v1/completions`` backend.

One request per proposal: prompt = token ids, sampling at temperature tau with top_p = 1, top_k = -1,
``logprobs = K`` and ``return_tokens_as_token_ids``. With the server default ``logprobs_mode =
raw_logprobs`` vLLM returns the *raw* (temperature-1) log-probability of each sampled token plus the
raw top-K. Hence log p is exact, and the temperature-tau normaliser is recovered from the top-K:

    log q(v) = log p(v) / tau - log Z,   Z = sum_u p(u)^(1/tau)

    S = sum over the returned top-K (+ sampled) tokens of p^(1/tau)  <=  Z
      <=  S + R * p_min^(1/tau - 1),   R = 1 - sum_topK p,  p_min = smallest returned p

(each tail token has p <= p_min). With tau = 1/4 and K = 20 the gap is ~1e-8 relative in practice; the
per-sequence upper bound on |log Z error| is tracked in ``max_logz_gap``. No second scoring call and no
server flag are needed. The alternative -- a server started with ``--logprobs-mode processed_logprobs``
(exact log q from the sampler) plus a ``prompt_logprobs`` re-score for log p -- costs a second prefill
of every proposal and a dedicated server.

Prefix reuse: vLLM's automatic prefix caching serves the shared prefix x[:t] from cache (full blocks
only), so a proposal costs ~ its own decode tokens. For hybrid models with recurrent (CKDA / Mamba)
layers the cache needs the recurrent state at the block boundary; see power_sampling.md for what we
measured.
"""

from __future__ import annotations

import asyncio
import math
from typing import Sequence

import httpx

from .power import Segment


def _tok_id(s: str) -> int:
    # return_tokens_as_token_ids: "token_id:123"
    return int(s.rsplit(":", 1)[1])


def logq_from_topk(logp: float, top: dict[int, float], temperature: float) -> tuple[float, float]:
    """(log q of the sampled token, upper bound of the log-normaliser error) from raw top-K logprobs."""
    inv = 1.0 / temperature
    vals = list(top.values())
    m = max(vals) * inv
    s = sum(math.exp(v * inv - m) for v in vals)  # scaled by e^-m
    mass = sum(math.exp(v) for v in vals)
    rest = max(0.0, 1.0 - mass)
    p_min = math.exp(min(vals))
    tail = rest * p_min ** (inv - 1.0) * math.exp(-m)
    log_s = m + math.log(s)
    gap = math.log1p(tail / s)
    # midpoint of [S, S + tail]: error <= gap / 2
    return logp * inv - (log_s + math.log1p(0.5 * tail / s)), 0.5 * gap


def parse_choice(choice: dict, temperature: float, eos_ids: Sequence[int]) -> tuple[Segment, float]:
    lp = choice["logprobs"]
    toks = [_tok_id(t) for t in lp["tokens"]]
    logp = [float(x) for x in lp["token_logprobs"]]
    logq, gap = [], 0.0
    for tok, p, top in zip(toks, logp, lp["top_logprobs"]):
        if temperature == 0:
            logq.append(0.0)
            continue
        d = {_tok_id(k): float(v) for k, v in top.items()}
        d[tok] = p
        q, g = logq_from_topk(p, d, temperature)
        logq.append(q)
        gap = max(gap, g)
    eos = bool(toks) and toks[-1] in set(eos_ids)
    return Segment(toks, logp, logq, eos), gap


class OpenAIBackend:
    def __init__(self, base_url: str, model: str, eos_ids: Sequence[int], top_logprobs: int = 20,
                 max_concurrency: int = 256, timeout: float = 3600.0, extra: dict | None = None):
        self.url = base_url.rstrip("/") + "/completions"
        self.model, self.eos_ids, self.k = model, list(eos_ids), top_logprobs
        self.client = httpx.AsyncClient(timeout=timeout, limits=httpx.Limits(max_connections=max_concurrency))
        self.sem = asyncio.Semaphore(max_concurrency)
        self.extra = extra or {}
        self.calls = self.tokens = self.prefill_tokens = 0
        self.max_logz_gap = 0.0

    async def sample(self, prefix: Sequence[int], max_new_tokens: int, temperature: float) -> Segment:
        body = {
            "model": self.model,
            "prompt": list(prefix),
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": 1.0,
            "top_k": -1,
            "logprobs": 0 if temperature == 0 else self.k,
            "return_tokens_as_token_ids": True,
            "skip_special_tokens": False,
            **self.extra,
        }
        async with self.sem:
            for attempt in range(5):
                try:
                    r = await self.client.post(self.url, json=body)
                    r.raise_for_status()
                    break
                except (httpx.TransportError, httpx.HTTPStatusError):
                    if attempt == 4:
                        raise
                    await asyncio.sleep(2.0 * (attempt + 1))
        choice = r.json()["choices"][0]
        seg, gap = parse_choice(choice, temperature, self.eos_ids)
        if choice.get("finish_reason") == "stop" and not seg.eos:
            raise RuntimeError("generation stopped without an EOS token in the logprobs; check stop settings")
        self.calls += 1
        self.tokens += len(seg.tokens)
        self.prefill_tokens += len(prefix)
        if temperature < 1:  # only sharpened proposals need the normaliser (the bound is loose at T = 1)
            self.max_logz_gap = max(self.max_logz_gap, gap)
        return seg

    async def aclose(self) -> None:
        await self.client.aclose()
