"""OpenAI/vLLM backend: log q at temperature tau from raw top-K logprobs, response parsing, request body."""

import asyncio
import json
import math
import random

import httpx
import pytest

from oellm_autoexp.sampling.openai_backend import OpenAIBackend, logq_from_topk, parse_choice


def _dist(seed=0, vocab=200):
    r = random.Random(seed)
    logits = [3 * r.gauss(0, 1) for _ in range(vocab)]
    lse = math.log(sum(math.exp(x) for x in logits))
    return [x - lse for x in logits]


@pytest.mark.parametrize("tau", [0.25, 0.5, 1.0])
def test_logq_from_topk_close_to_exact(tau):
    for seed in range(5):
        lp = _dist(seed)
        exact_lse = math.log(sum(math.exp(x / tau) for x in lp))
        top = dict(sorted(enumerate(lp), key=lambda kv: -kv[1])[:20])
        for tok in list(top)[:3]:
            q, bound = logq_from_topk(lp[tok], top, tau)
            exact = lp[tok] / tau - exact_lse
            assert abs(q - exact) <= bound + 1e-12
            if tau == 0.25:  # the power-sampling proposal: the top-20 pins Z down tightly
                assert bound < 1e-3


def _choice(toks, lps, tops, finish="stop"):
    return {
        "finish_reason": finish,
        "logprobs": {
            "tokens": [f"token_id:{t}" for t in toks],
            "token_logprobs": lps,
            "top_logprobs": [{f"token_id:{k}": v for k, v in d.items()} for d in tops],
        },
    }


def test_parse_choice_eos_and_sampled_token_outside_topk():
    lp = _dist(1, vocab=50)
    top = dict(sorted(enumerate(lp), key=lambda kv: -kv[1])[:5])
    rare = min(range(50), key=lambda i: lp[i])  # sampled token not in the returned top-K
    seg, _ = parse_choice(_choice([rare, 0], [lp[rare], lp[0]], [top, top]), 0.25, eos_ids=[0])
    assert seg.tokens == [rare, 0] and seg.eos
    assert seg.logp == [lp[rare], lp[0]]
    d = dict(top)
    d[rare] = lp[rare]
    assert seg.logq[0] == pytest.approx(logq_from_topk(lp[rare], d, 0.25)[0])


def test_backend_request_and_stop_check():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        lp = {7: -0.1, 8: -2.5}
        finish = "stop" if body["max_tokens"] > 1 else "length"
        toks = [8, 7] if finish == "stop" else [8]
        return httpx.Response(200, json={"choices": [_choice(toks, [lp[t] for t in toks], [lp] * len(toks), finish)]})

    async def run():
        be = OpenAIBackend("http://x/v1", "m", eos_ids=[7])
        be.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        a = await be.sample([1, 2, 3], 5, 0.25)
        b = await be.sample([1, 2, 3], 1, 0.25)
        bad = OpenAIBackend("http://x/v1", "m", eos_ids=[99])
        bad.client = be.client
        with pytest.raises(RuntimeError):
            await bad.sample([1], 5, 0.25)
        return a, b, be

    a, b, be = asyncio.run(run())
    assert a.eos and a.tokens == [8, 7] and not b.eos and b.tokens == [8]
    assert seen[0]["prompt"] == [1, 2, 3] and seen[0]["top_k"] == -1 and seen[0]["top_p"] == 1.0
    assert seen[0]["return_tokens_as_token_ids"] and seen[0]["logprobs"] == 20
    assert be.calls == 2 and be.tokens == 3
