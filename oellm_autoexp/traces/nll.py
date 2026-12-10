"""Student per-token NLL of a trace ("how learnable is this trace for our model").

The trace is rendered exactly as SFT will train on it: convert.py's normalized messages ->
Megatron's ``render_oellm_chatml`` (the SFT tokenizer's own renderer, also returning the loss
spans = assistant turns incl. think block and tool calls) -> ``<bos>`` + text, tokenized with
the student's HF tokenizer (offsets map the loss spans to tokens). The per-token logprobs of
that token sequence come from

* ``vllm``: the student served by vLLM (our fork for the ambitious export), ``/v1/completions``
  with the token ids as prompt, ``max_tokens 1`` and ``prompt_logprobs 0`` (vLLM returns the
  logprob of each prompt token; one forward pass, batched by the server), or
* ``hf``: transformers forward pass (small models, tests, the local GPU).

Result per trace: mean NLL over loss tokens (the selection key), sum, token count.
"""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
SFT_TOKENIZER_PY = ROOT / "submodules/Megatron-LM/megatron/core/tokenizers/text/libraries/sft_tokenizer.py"
_SFT = None


def sft_module():
    global _SFT
    if _SFT is None:
        spec = importlib.util.spec_from_file_location("oellm_sft_tokenizer", SFT_TOKENIZER_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SFT = mod
    return _SFT


def render(messages: Sequence[Mapping]) -> tuple[str, list[tuple[int, int]]]:
    return sft_module().render_oellm_chatml(list(messages))


def tokenize_with_mask(tokenizer, messages: Sequence[Mapping], bos: bool = True) -> tuple[list[int], list[bool]]:
    """Token ids of <bos> + rendering, and per token whether it is in a loss span (a token is a
    loss token when its character span overlaps an assistant span)."""
    text, spans = render(messages)
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    mask = []
    si = 0
    for (a, b) in offs:
        while si < len(spans) and spans[si][1] <= a:
            si += 1
        mask.append(si < len(spans) and a < spans[si][1] and b > spans[si][0])
    if bos and getattr(tokenizer, "bos_token_id", None) is not None:
        ids = [tokenizer.bos_token_id] + ids
        mask = [False] + mask
    return ids, mask


def _token_lp(entry: Any, tok: int) -> float | None:
    if entry is None:
        return None
    d = entry.get(str(tok)) if isinstance(entry, Mapping) else None
    if d is None and isinstance(entry, Mapping):
        d = entry.get(tok)
    if d is None:
        return None
    return float(d["logprob"] if isinstance(d, Mapping) else d)


def summarize(logprobs: Sequence[float | None], mask: Sequence[bool]) -> dict:
    vals = [-lp for lp, m in zip(logprobs, mask) if m and lp is not None]
    n = len(vals)
    return {"mean": (sum(vals) / n) if n else None, "sum": sum(vals), "tokens": n,
            "total_tokens": len(mask)}


async def nll_vllm(client, ids: Sequence[int], mask: Sequence[bool]) -> dict:
    out = await client.completions(list(ids), max_tokens=1, temperature=0.0, prompt_logprobs=0)
    plp = out["choices"][0].get("prompt_logprobs")
    if plp is None:
        raise RuntimeError("server returned no prompt_logprobs (vLLM needed)")
    lps = [None] + [_token_lp(e, t) for e, t in zip(plp[1:], ids[1:])]
    return summarize(lps, mask)


class HFScorer:
    """transformers forward pass; batch of one (traces are long), bf16 on the given device."""

    def __init__(self, model_path: str, device: str = "cuda", dtype: str = "bfloat16", max_len: int = 32768):
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=getattr(torch, dtype),
                                                          trust_remote_code=True).to(device).eval()
        self.device = device
        self.max_len = max_len

    def __call__(self, ids: Sequence[int], mask: Sequence[bool]) -> dict:
        torch = self.torch
        ids, mask = list(ids)[: self.max_len], list(mask)[: self.max_len]
        x = torch.tensor([ids], device=self.device)
        with torch.no_grad():
            logits = self.model(x).logits[0, :-1].float()
            lp = torch.log_softmax(logits, -1).gather(1, x[0, 1:, None])[:, 0]
        return summarize([None] + lp.tolist(), mask)


async def score_conversations(convs: Sequence[Sequence[Mapping]], tokenizer, client=None, hf: HFScorer | None = None,
                              concurrency: int = 64) -> list[dict]:
    sem = asyncio.Semaphore(1 if hf is not None else concurrency)  # one GPU forward at a time for hf

    async def one(msgs):
        ids, mask = tokenize_with_mask(tokenizer, msgs)
        async with sem:
            if hf is not None:
                return await asyncio.to_thread(hf, ids, mask)
            return await nll_vllm(client, ids, mask)
    return await asyncio.gather(*(one(c) for c in convs))
