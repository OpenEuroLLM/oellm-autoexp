"""Hugging Face transformers backend: exact log p (T = 1) and log q (T = tau) from the same logits.

Concurrent ``sample`` calls of many chains are gathered into one batch (left padding, one prefill, then a
KV-cached decode loop with per-row caps / EOS). Each call recomputes its prefix in the batched prefill;
the decode loop dominates (one forward per generated token vs one prefill), so cross-call KV reuse is
not worth the bookkeeping here -- the vLLM backend gets it from automatic prefix caching.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Sequence

import torch

from .power import Segment


@dataclass
class _Req:
    prefix: list[int]
    max_new: int
    temperature: float
    fut: asyncio.Future


class HFBackend:
    def __init__(self, model, eos_ids: Sequence[int], pad_id: int = 0, max_batch: int = 64,
                 generator: torch.Generator | None = None, max_batch_tokens: int = 400_000):
        self.model, self.eos_ids, self.pad_id = model, list(eos_ids), pad_id
        self.max_batch, self.max_batch_tokens = max_batch, max_batch_tokens
        self.gen = generator
        self.device = next(model.parameters()).device
        self._pending: list[_Req] = []
        self._worker: asyncio.Task | None = None
        self.calls = self.tokens = self.prefill_tokens = self.batches = 0

    async def sample(self, prefix: Sequence[int], max_new_tokens: int, temperature: float) -> Segment:
        fut = asyncio.get_running_loop().create_future()
        self._pending.append(_Req(list(prefix), max_new_tokens, temperature, fut))
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._drain())
        return await fut

    async def _drain(self) -> None:
        while self._pending:
            for _ in range(4):  # let every runnable chain enqueue its next request
                await asyncio.sleep(0)
            batch, rest, toks = [], [], 0
            for r in sorted(self._pending, key=lambda r: len(r.prefix)):
                cost = len(r.prefix) + r.max_new
                if len(batch) < self.max_batch and (not batch or toks + cost <= self.max_batch_tokens):
                    batch.append(r)
                    toks += cost
                else:
                    rest.append(r)
            self._pending = rest
            try:
                segs = self.generate([r.prefix for r in batch], [r.max_new for r in batch],
                                     [r.temperature for r in batch])
            except Exception as e:  # pragma: no cover - surfaced to the callers
                for r in batch:
                    r.fut.set_exception(e)
                continue
            for r, s in zip(batch, segs):
                r.fut.set_result(s)

    @torch.no_grad()
    def generate(self, prefixes: list[list[int]], max_new: list[int], temps: list[float]) -> list[Segment]:
        """Batched sampling; returns per-row tokens with raw and temperature-normalised log-probs."""
        b = len(prefixes)
        self.calls += b
        self.batches += 1
        dev = self.device
        lens = torch.tensor([len(p) for p in prefixes], device=dev)
        L = int(lens.max())
        ids = torch.full((b, L), self.pad_id, dtype=torch.long, device=dev)
        mask = torch.zeros((b, L), dtype=torch.long, device=dev)
        for i, p in enumerate(prefixes):
            ids[i, L - len(p):] = torch.tensor(p, device=dev)
            mask[i, L - len(p):] = 1
        self.prefill_tokens += int(lens.sum())
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        temp = torch.tensor(temps, device=dev, dtype=torch.float32)
        greedy = temp == 0
        inv_t = torch.where(greedy, torch.ones_like(temp), 1.0 / temp.clamp(min=1e-6))
        caps = torch.tensor(max_new, device=dev)
        eos = torch.tensor(self.eos_ids, device=dev)
        out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1].float()
        done = caps <= 0
        steps = int(caps.max())
        toks, lps, lqs = [], [], []
        n_out = torch.zeros(b, dtype=torch.long, device=dev)
        for step in range(steps):
            logp = torch.log_softmax(logits, -1)
            logq = torch.log_softmax(logits * inv_t[:, None], -1)
            sampled = torch.multinomial(logq.exp(), 1, generator=self.gen).squeeze(-1)
            tok = torch.where(greedy, logits.argmax(-1), sampled)
            tok = torch.where(done, torch.full_like(tok, self.pad_id), tok)
            lp = logp.gather(-1, tok[:, None]).squeeze(-1)
            lq = torch.where(greedy, torch.zeros_like(lp), logq.gather(-1, tok[:, None]).squeeze(-1))
            toks.append(tok)
            lps.append(lp)
            lqs.append(lq)
            n_out += (~done).long()
            done = done | torch.isin(tok, eos) | (n_out >= caps)
            if bool(done.all()) or step == steps - 1:
                break
            mask = torch.cat([mask, torch.ones_like(mask[:, :1])], -1)  # finished rows: outputs ignored
            pos = pos[:, -1:] + 1
            out = self.model(input_ids=tok[:, None], attention_mask=mask, position_ids=pos,
                             past_key_values=past, use_cache=True)
            past, logits = out.past_key_values, out.logits[:, -1].float()
        T = torch.stack(toks, 1).tolist()
        P = torch.stack(lps, 1).tolist()
        Q = torch.stack(lqs, 1).tolist()
        n_out = n_out.tolist()
        segs = []
        eos_set = set(self.eos_ids)
        for i in range(b):
            n = n_out[i]
            t = T[i][:n]
            segs.append(Segment(t, P[i][:n], Q[i][:n], eos=bool(t) and t[-1] in eos_set))
            self.tokens += n
        return segs
