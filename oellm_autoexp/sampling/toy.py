"""Toy autoregressive "model" with exactly known next-token distributions (for tests and the docs)."""

from __future__ import annotations

import itertools
import math
import random
from typing import Sequence

from .power import Segment


class ToyModel:
    """Next-token logits are a fixed pseudo-random function of the whole prefix."""

    def __init__(self, vocab: int = 3, eos: int = 0, seed: int = 0, scale: float = 1.5):
        self.vocab, self.eos, self.seed, self.scale = vocab, eos, seed, scale
        self._cache: dict[tuple[int, ...], list[float]] = {}

    def logprobs(self, prefix: Sequence[int], temperature: float = 1.0) -> list[float]:
        key = tuple(prefix)
        if key not in self._cache:
            r = random.Random(hash((self.seed,) + key))
            self._cache[key] = [self.scale * r.gauss(0.0, 1.0) for _ in range(self.vocab)]
        logits = [x / temperature for x in self._cache[key]]
        m = max(logits)
        lse = m + math.log(sum(math.exp(x - m) for x in logits))
        return [x - lse for x in logits]

    def seq_logp(self, prompt: Sequence[int], gen: Sequence[int]) -> float:
        prefix = list(prompt)
        total = 0.0
        for tok in gen:
            total += self.logprobs(prefix)[tok]
            prefix.append(tok)
        return total

    def support(self, max_len: int) -> list[tuple[int, ...]]:
        """All completions with <= max_len tokens that end with EOS or have exactly max_len tokens."""
        non_eos = [v for v in range(self.vocab) if v != self.eos]
        out = []
        for n in range(max_len):
            out += [body + (self.eos,) for body in itertools.product(non_eos, repeat=n)]
        out += list(itertools.product(non_eos, repeat=max_len))
        return out

    def power_target(self, prompt: Sequence[int], max_len: int, alpha: float) -> dict[tuple[int, ...], float]:
        """Exact p^alpha / Z over :meth:`support`."""
        seqs = self.support(max_len)
        logw = [alpha * self.seq_logp(prompt, s) for s in seqs]
        m = max(logw)
        w = [math.exp(x - m) for x in logw]
        z = sum(w)
        return {s: x / z for s, x in zip(seqs, w)}


class ToyBackend:
    """:class:`SampleBackend` over a :class:`ToyModel` (exact logp / logq, counts calls and tokens)."""

    def __init__(self, model: ToyModel, rng: random.Random):
        self.model, self.rng = model, rng
        self.calls = self.tokens = 0

    async def sample(self, prefix: Sequence[int], max_new_tokens: int, temperature: float) -> Segment:
        self.calls += 1
        ctx = list(prefix)
        toks, lp, lq = [], [], []
        eos = False
        for _ in range(max_new_tokens):
            raw = self.model.logprobs(ctx)
            if temperature == 0:
                tok = max(range(len(raw)), key=raw.__getitem__)
                q = 0.0
            else:
                scaled = self.model.logprobs(ctx, temperature)
                tok = self.rng.choices(range(len(scaled)), weights=[math.exp(x) for x in scaled])[0]
                q = scaled[tok]
            toks.append(tok)
            lp.append(raw[tok])
            lq.append(q)
            ctx.append(tok)
            if tok == self.model.eos:
                eos = True
                break
        self.tokens += len(toks)
        return Segment(toks, lp, lq, eos)
