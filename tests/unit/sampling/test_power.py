"""Power sampling (oellm_autoexp/sampling): MH correctness on an exactly known toy model."""

import asyncio
import collections
import math
import random

import pytest

from oellm_autoexp.sampling.power import (
    ChainState,
    PowerConfig,
    Segment,
    expected_tokens,
    log_accept_ratio,
    mh_step,
    power_sample,
    run_chains,
)
from oellm_autoexp.sampling.toy import ToyBackend, ToyModel

PROMPT = [1]


def _stationary_tv(model_seed: int, alpha: float, cap: int, steps: int, compat: bool, seed: int = 0) -> float:
    """TV distance between the visited states of one MH chain at a fixed cap and the exact p^alpha."""

    async def run():
        model = ToyModel(vocab=3, seed=model_seed)
        be = ToyBackend(model, random.Random(seed))
        rng = random.Random(seed + 1)
        cfg = PowerConfig(alpha=alpha, reference_compat=compat)
        st = ChainState()
        st.extend(await be.sample(PROMPT, cap, 1 / alpha))
        counts = collections.Counter()
        for i in range(steps):
            await mh_step(be, PROMPT, st, cap, cfg, rng)
            if i >= 1000:
                counts[tuple(st.tokens)] += 1
        target = model.power_target(PROMPT, cap, alpha)
        assert set(counts) <= set(target)  # the chain never leaves the support
        n = sum(counts.values())
        return 0.5 * sum(abs(counts[s] / n - p) for s, p in target.items())

    return asyncio.run(run())


@pytest.mark.parametrize("model_seed,alpha", [(0, 2.0), (2, 2.0), (2, 4.0), (1, 4.0)])
def test_stationary_distribution_is_p_alpha(model_seed, alpha):
    # 31 completions (<= 4 tokens, EOS-terminated or capped); Monte-Carlo noise is ~0.003 at 60k steps
    assert _stationary_tv(model_seed, alpha, cap=4, steps=60_000, compat=False) < 0.015


def test_reference_ratio_is_biased_when_lengths_differ():
    # the reference repo's ratio (truncated current suffix, no 1/n factor) misses p^alpha by a wide margin
    assert _stationary_tv(2, 2.0, cap=4, steps=60_000, compat=True) > 0.08


def test_log_accept_ratio_terms():
    cur = ChainState(tokens=[5, 6, 7, 8], logp=[-1.0, -2.0, -3.0, -4.0], logq=[-0.5, -0.6, -0.7, -0.8])
    same_len = Segment([9, 9], [-1.0, -1.5], [-0.2, -0.3], eos=False)
    want = 4.0 * ((-2.5) - (-7.0)) + ((-1.5) - (-0.5)) + math.log(4) - math.log(4)
    assert log_accept_ratio(4.0, cur, 2, same_len) == pytest.approx(want)
    shorter = Segment([0], [-0.1], [-0.05], eos=True)  # EOS right away: x' has 3 generated tokens
    want = 4.0 * ((-0.1) - (-7.0)) + ((-1.5) - (-0.05)) + math.log(4) - math.log(3)
    assert log_accept_ratio(4.0, cur, 2, shorter) == pytest.approx(want)
    # reference: only the first len(x') - t current tokens enter, no position factor
    want = 4.0 * ((-0.1) - (-3.0)) + ((-0.7) - (-0.05))
    assert log_accept_ratio(4.0, cur, 2, shorter, reference_compat=True) == pytest.approx(want)


def test_block_caps():
    assert PowerConfig(max_new_tokens=3072, block_size=192).block_caps() == [192 * k for k in range(1, 17)]
    assert PowerConfig(max_new_tokens=100, block_size=32).block_caps() == [32, 64, 96, 100]


def test_power_sample_bookkeeping():
    model = ToyModel(vocab=6, seed=4, scale=0.7)  # mild: long outputs, several blocks
    be = ToyBackend(model, random.Random(0))
    cfg = PowerConfig(alpha=4.0, max_new_tokens=24, block_size=6, n_mcmc=3)
    for seed in range(20):
        be.tokens = 0
        res = asyncio.run(power_sample(be, PROMPT, cfg, random.Random(seed)))
        assert 0 < len(res.tokens) <= cfg.max_new_tokens
        assert res.eos == (res.tokens[-1] == model.eos) and model.eos not in res.tokens[:-1]
        # stored per-token log-probs are the model's, at T = 1 (logp) and T = 1/alpha (logq)
        ctx = list(PROMPT)
        for tok, lp, lq in zip(res.tokens, res.logp, res.logq):
            assert lp == pytest.approx(model.logprobs(ctx)[tok])
            assert lq == pytest.approx(model.logprobs(ctx, 1 / cfg.alpha)[tok])
            ctx.append(tok)
        assert res.attempts == res.blocks * cfg.n_mcmc
        assert res.total_tokens == be.tokens
        # stops after the first block whose state holds EOS; otherwise runs all blocks
        if res.eos:
            assert len(res.tokens) <= cfg.block_caps()[res.blocks - 1]
        else:
            assert res.blocks == cfg.n_blocks and len(res.tokens) == cfg.max_new_tokens


def test_run_chains_concurrent():
    model = ToyModel(vocab=5, seed=1, scale=0.7)
    be = ToyBackend(model, random.Random(0))
    cfg = PowerConfig(alpha=4.0, max_new_tokens=12, block_size=4, n_mcmc=2)
    res = asyncio.run(run_chains(be, [PROMPT, [2], [3, 4]], cfg, seeds=[0, 1, 2], concurrency=2))
    assert len(res) == 3 and all(r.attempts > 0 for r in res)


def test_expected_tokens_matches_paper_form():
    cfg = PowerConfig(alpha=4.0, max_new_tokens=3072, block_size=192, n_mcmc=10)
    # paper eq. 12: n_mcmc T^2 / (4 B); exact block sum is a bit larger (blocks are discrete)
    for T in (679, 3072):
        approx = cfg.n_mcmc * T**2 / (4 * cfg.block_size)
        assert approx < expected_tokens(cfg, T) - T < 1.6 * approx


def test_partial_and_resume_matches_bookkeeping():
    model = ToyModel(vocab=6, seed=4, scale=0.7)
    cfg = PowerConfig(alpha=4.0, max_new_tokens=24, block_size=6, n_mcmc=3)

    async def run(seed):
        be = ToyBackend(model, random.Random(seed))
        part = await power_sample(be, PROMPT, cfg, random.Random(seed), stop_at=0.0)  # stops at once
        assert part.partial and part.attempts == 0 and part.blocks == 1 and part.block_steps == 0
        res = await power_sample(be, PROMPT, cfg, random.Random(seed), resume=part.to_dict())
        return part, res, be

    for seed in range(10):
        part, res, be = asyncio.run(run(seed))
        assert not res.partial and res.attempts == res.blocks * cfg.n_mcmc
        assert res.total_tokens == be.tokens  # the extension of block 1 is not repeated
        ctx = list(PROMPT)
        for tok, lp in zip(res.tokens, res.logp):
            assert lp == pytest.approx(model.logprobs(ctx)[tok])
            ctx.append(tok)
