"""HF backend: batched, left-padded sampling returns the model's own per-token log p / log q."""

import asyncio
import random

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from oellm_autoexp.sampling.hf_backend import HFBackend  # noqa: E402
from oellm_autoexp.sampling.power import PowerConfig, power_sample  # noqa: E402

EOS = 3


@pytest.fixture(scope="module")
def tiny_model():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    return transformers.Qwen2ForCausalLM(cfg).eval().float()


def _reference(model, prefix, toks, temp):
    with torch.no_grad():
        logits = model(torch.tensor([prefix + toks])).logits[0, len(prefix) - 1 : -1].double()
    idx = torch.tensor(toks)[:, None]
    lp = torch.log_softmax(logits, -1).gather(-1, idx).squeeze(-1)
    lq = torch.log_softmax(logits / temp, -1).gather(-1, idx).squeeze(-1) if temp > 0 else torch.zeros_like(lp)
    return lp.tolist(), lq.tolist(), logits.argmax(-1).tolist()


def test_batched_logprobs_match_full_forward(tiny_model):
    be = HFBackend(tiny_model, eos_ids=[EOS], pad_id=0, generator=torch.Generator().manual_seed(1))
    prefixes = [[5, 6, 7], [8, 9, 10, 11, 12, 13, 14], [15], [16, 17]]
    temps = [0.25, 1.0, 0.0, 0.5]
    caps = [12, 5, 9, 1]
    segs = be.generate(prefixes, caps, temps)
    for p, s, t, c in zip(prefixes, segs, temps, caps):
        assert 1 <= len(s.tokens) <= c
        assert s.eos == (s.tokens[-1] == EOS) and EOS not in s.tokens[:-1]
        assert s.eos or len(s.tokens) == c
        lp, lq, am = _reference(tiny_model, p, s.tokens, t)
        assert s.logp == pytest.approx(lp, abs=2e-4)
        assert s.logq == pytest.approx(lq, abs=2e-4)
        if t == 0:
            assert s.tokens == am


def test_power_sample_through_hf_backend(tiny_model):
    be = HFBackend(tiny_model, eos_ids=[EOS], pad_id=0, generator=torch.Generator().manual_seed(2))
    cfg = PowerConfig(alpha=4.0, max_new_tokens=16, block_size=4, n_mcmc=3)

    async def run():
        return await asyncio.gather(*(power_sample(be, [5 + i, 6], cfg, random.Random(i)) for i in range(6)))

    res = asyncio.run(run())
    assert be.batches < be.calls  # concurrent chains shared batches
    for i, r in enumerate(res):
        lp, lq, _ = _reference(tiny_model, [5 + i, 6], r.tokens, 0.25)
        assert r.logp == pytest.approx(lp, abs=2e-4) and r.logq == pytest.approx(lq, abs=2e-4)
