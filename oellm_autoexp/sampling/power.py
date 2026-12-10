"""Power-distribution sampling with block-wise Metropolis-Hastings.

Karan & Du, "Reasoning with Sampling: Your Base Model is Smarter Than You Think"
(arXiv 2510.14901, https://github.com/aakaran/reasoning-with-sampling).

Target: pi(x) ~ p(x)^alpha over completions x of a prompt, where p is the base model at temperature 1.
Proposal: choose a position t of the generated part uniformly, keep x[:t], and resample the suffix
x[t:] from the base model at temperature tau = 1/alpha until EOS or the current length cap. The shared
prefix cancels in the Metropolis-Hastings ratio:

    log A = alpha * (sum log p(x'[t:]) - sum log p(x[t:]))       target ratio
          + (sum log q(x[t:])  - sum log q(x'[t:]))              proposal correction
          + log n(x) - log n(x')                                 position-choice correction

q is the per-token probability at temperature tau, normalised at that temperature. n(x) is the number
of generated tokens of x: t is drawn uniformly from range(n(x)), so a move x -> x' has weight 1/n(x)
and its reverse 1/n(x'). The reference implementation drops this factor and, when the proposal ends
earlier (EOS), compares only the first len(x') - t tokens of the current suffix; both only matter when
lengths differ, but without them the chain does not leave p^alpha invariant
(tests/unit/sampling shows the bias on a toy model). ``reference_compat=True`` reproduces the reference
ratio for comparison.

Block schedule (Algorithm 1): generation proceeds in blocks of B tokens. Block k first extends the
current sequence by up to B tokens from the proposal, then runs ``n_mcmc`` MH steps whose target is
p^alpha restricted to completions of at most k*B generated tokens (t ranges over the whole generated
part, not only the new block). The chain stops after the first block whose final state contains EOS.
Expected proposal tokens: n_mcmc * sum_k (k B / 2) ~ n_mcmc T^2 / (4 B) for an output of T tokens.

Backends implement :class:`SampleBackend` (``hf_backend.HFBackend``, ``openai_backend.OpenAIBackend``,
``toy.ToyBackend``). Chains are coroutines so many of them share one backend batch.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol, Sequence


@dataclass
class Segment:
    """Tokens sampled after a prefix, with per-token log-probabilities.

    logp: base model at temperature 1 (raw). logq: the sampling distribution (temperature T,
    normalised at T); for greedy (T = 0) logq is 0. eos: the segment ends with an EOS token
    (which is included in ``tokens``/``logp``/``logq``).
    """

    tokens: list[int]
    logp: list[float]
    logq: list[float]
    eos: bool


class SampleBackend(Protocol):
    async def sample(self, prefix: Sequence[int], max_new_tokens: int, temperature: float) -> Segment:
        """Sample up to ``max_new_tokens`` tokens after ``prefix`` (stop at EOS)."""
        ...


@dataclass
class PowerConfig:
    alpha: float = 4.0
    max_new_tokens: int = 3072
    block_size: int = 192  # paper: T_max / 16
    n_mcmc: int = 10
    reference_compat: bool = False  # reproduce the reference repo's acceptance ratio (see module doc)

    @property
    def n_blocks(self) -> int:
        return math.ceil(self.max_new_tokens / self.block_size)

    def block_caps(self) -> list[int]:
        """Generated-length cap of each block: B, 2B, ..., max_new_tokens."""
        return [min((k + 1) * self.block_size, self.max_new_tokens) for k in range(self.n_blocks)]


@dataclass
class ChainState:
    """Generated part of one chain (the prompt is kept separately)."""

    tokens: list[int] = field(default_factory=list)
    logp: list[float] = field(default_factory=list)
    logq: list[float] = field(default_factory=list)
    eos: bool = False

    def __len__(self) -> int:
        return len(self.tokens)

    def replace_suffix(self, t: int, seg: Segment) -> None:
        self.tokens[t:] = seg.tokens
        self.logp[t:] = seg.logp
        self.logq[t:] = seg.logq
        self.eos = seg.eos

    def extend(self, seg: Segment) -> None:
        self.replace_suffix(len(self.tokens), seg)


@dataclass
class PowerResult:
    tokens: list[int]
    logp: list[float]
    logq: list[float]
    eos: bool
    attempts: int
    accepts: int
    proposal_tokens: int  # tokens sampled by MH proposals
    init_tokens: int  # tokens sampled by block extensions
    blocks: int
    partial: bool = False  # stopped at ``stop_at``; pass ``asdict(result)`` as ``resume`` to continue
    block_steps: int = 0  # MH steps done in the last (current) block when partial

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def acceptance(self) -> float:
        return self.accepts / max(self.attempts, 1)

    @property
    def total_tokens(self) -> int:
        return self.proposal_tokens + self.init_tokens


def log_accept_ratio(
    alpha: float,
    cur: ChainState,
    t: int,
    prop: Segment,
    reference_compat: bool = False,
) -> float:
    """log of the MH acceptance ratio for replacing ``cur[t:]`` by ``prop`` (module doc)."""
    if reference_compat:
        # reference: current suffix truncated to the proposal's length, no position-choice factor
        m = len(prop.tokens)
        cur_p = sum(cur.logp[t : t + m])
        cur_q = sum(cur.logq[t : t + m])
        return alpha * (sum(prop.logp) - cur_p) + cur_q - sum(prop.logq)
    n_cur = len(cur.tokens)
    n_prop = t + len(prop.tokens)
    return (
        alpha * (sum(prop.logp) - sum(cur.logp[t:]))
        + (sum(cur.logq[t:]) - sum(prop.logq))
        + math.log(n_cur)
        - math.log(n_prop)
    )


async def mh_step(
    backend: SampleBackend,
    prompt: Sequence[int],
    state: ChainState,
    cap: int,
    cfg: PowerConfig,
    rng: random.Random,
) -> tuple[bool, int]:
    """One MH step on ``state`` (generated length <= cap). Returns (accepted, proposal tokens)."""
    n = len(state)
    t = rng.randrange(n)
    prop = await backend.sample(list(prompt) + state.tokens[:t], cap - t, 1.0 / cfg.alpha)
    if not prop.tokens:  # empty proposal (cap reached): nothing to do
        return False, 0
    log_a = log_accept_ratio(cfg.alpha, state, t, prop, cfg.reference_compat)
    if log_a >= 0 or rng.random() < math.exp(log_a):
        state.replace_suffix(t, prop)
        return True, len(prop.tokens)
    return False, len(prop.tokens)


async def power_sample(
    backend: SampleBackend,
    prompt: Sequence[int],
    cfg: PowerConfig,
    rng: random.Random | None = None,
    resume: dict | None = None,
    stop_at: float | None = None,
) -> PowerResult:
    """Block-wise power sampling of one completion (Algorithm 1 of the paper).

    ``stop_at`` (a time.time() deadline) makes the chain return a ``partial`` result before its next MH
    step once the deadline has passed; ``resume=partial.to_dict()`` continues it (time-limited jobs).
    """
    rng = rng or random.Random()
    tau = 1.0 / cfg.alpha
    r = resume or {}
    state = ChainState(list(r.get("tokens", [])), list(r.get("logp", [])), list(r.get("logq", [])),
                       bool(r.get("eos", False)))
    attempts, accepts = r.get("attempts", 0), r.get("accepts", 0)
    prop_tokens, init_tokens = r.get("proposal_tokens", 0), r.get("init_tokens", 0)
    first_block = max(r.get("blocks", 1), 1) - 1 if resume else 0
    first_step = r.get("block_steps", 0) if resume else 0
    blocks = first_block

    def result(partial: bool = False, steps: int = 0) -> PowerResult:
        return PowerResult(
            tokens=state.tokens, logp=state.logp, logq=state.logq, eos=state.eos, attempts=attempts,
            accepts=accepts, proposal_tokens=prop_tokens, init_tokens=init_tokens, blocks=blocks,
            partial=partial, block_steps=steps,
        )

    for k, cap in enumerate(cfg.block_caps()):
        if k < first_block:
            continue
        blocks = k + 1
        # idempotent on resume: after an extension or any MH step the state has EOS or length == cap
        if not state.eos and len(state) < cap:
            seg = await backend.sample(list(prompt) + state.tokens, cap - len(state), tau)
            state.extend(seg)
            init_tokens += len(seg.tokens)
        if len(state) == 0:
            break
        for j in range(first_step if k == first_block else 0, cfg.n_mcmc):
            if stop_at is not None and time.time() > stop_at:
                return result(True, j)
            ok, n_tok = await mh_step(backend, prompt, state, cap, cfg, rng)
            attempts += 1
            accepts += ok
            prop_tokens += n_tok
        if state.eos:
            break
    return result()


async def run_chains(
    backend: SampleBackend,
    prompts: Sequence[Sequence[int]],
    cfg: PowerConfig,
    seeds: Sequence[int],
    concurrency: int = 64,
) -> list[PowerResult]:
    """Power-sample one completion per (prompt, seed), at most ``concurrency`` chains at a time."""
    sem = asyncio.Semaphore(concurrency)

    async def one(p: Sequence[int], s: int) -> PowerResult:
        async with sem:
            return await power_sample(backend, p, cfg, random.Random(s))

    return list(await asyncio.gather(*(one(p, s) for p, s in zip(prompts, seeds))))


def expected_tokens(cfg: PowerConfig, output_len: int) -> float:
    """Expected sampled tokens for an output of ``output_len`` tokens (uniform t, no early EOS in proposals).

    Block k (cap c_k) costs n_mcmc * c_k / 2 proposal tokens on average plus its extension; the chain
    stops after the block containing the end of the output. The paper's closed form is
    n_mcmc * T^2 / (4 B).
    """
    total = 0.0
    for cap in cfg.block_caps():
        n = min(cap, output_len)
        total += cfg.n_mcmc * (n + 1) / 2
        if cap >= output_len:
            break
    return total + output_len
