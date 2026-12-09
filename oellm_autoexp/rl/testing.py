"""Fake ChatML inference interface + toy tokenizer for CPU tests and offline dry runs.

The fake renders the conversation with the reference ChatML renderer, tokenizes it with a
byte-level toy tokenizer (special tokens <|im_start|>, <|im_end|>, <|endoftext|>), asks a
scripted ``policy(conversation, turn_idx) -> text | (text, finish_reason)`` for the reply,
and returns token_ids = prompt + generated (+ <|im_end|>), prompt_length and one logprob per
generated token: ``logprob(position p) = -1e-3 * p`` so alignment is checkable.

With Megatron importable it subclasses ``ReturnsLogProbs``/``ReturnsRaw`` and returns real
``InferenceResponse`` objects, so it can drive ``GroupedRolloutGenerator``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from .chat import IM_END, IM_START, render_chatml

SPECIALS = {"<|endoftext|>": 0, IM_START: 1, IM_END: 2}
_OFFSET = 3


class ToyTokenizer:
    eod = SPECIALS[IM_END]
    bos = None
    pad = SPECIALS["<|endoftext|>"]

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            for tok, tid in SPECIALS.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    break
            else:
                ids.extend(b + _OFFSET for b in text[i].encode("utf-8"))
                i += 1
        return ids

    def decode(self, ids) -> str:
        inv = {v: k for k, v in SPECIALS.items()}
        out, buf = [], bytearray()
        for t in ids:
            if t in inv:
                out.append(buf.decode("utf-8", "replace"))
                buf = bytearray()
                out.append(inv[t])
            else:
                buf.append(t - _OFFSET)
        out.append(buf.decode("utf-8", "replace"))
        return "".join(out)

    # Megatron tokenizer surface used by rl_utils
    def detokenize(self, ids) -> str:
        return self.decode(ids)

    def tokenize(self, text):
        return self.encode(text)


Policy = Callable[[list, int], "str | tuple[str, str]"]


def _generate(policy: Policy, tok: ToyTokenizer, request: Any, epoch: int) -> dict:
    prompt = list(request.prompt)
    prompt_text = render_chatml(prompt, add_generation_prompt=True)
    prompt_ids = tok.encode(prompt_text)
    n_assistant = sum(1 for m in prompt if (m["role"] if isinstance(m, dict) else m.role) == "assistant")
    out = policy(prompt, n_assistant)
    text, finish = (out, "stop") if isinstance(out, str) else out
    gen_ids = tok.encode(text)
    gen_args = request.generation_args
    max_tokens = gen_args.get("max_tokens") if isinstance(gen_args, dict) else getattr(
        gen_args, "max_tokens", None)
    if finish == "stop":
        gen_ids = gen_ids + [tok.eod]
    if max_tokens is not None and len(gen_ids) > max_tokens:
        gen_ids = gen_ids[:max_tokens]
        finish = "length"
        text = tok.decode([t for t in gen_ids if t != tok.eod])
    token_ids = prompt_ids + gen_ids
    return dict(
        text=text,
        raw_text=prompt_text + tok.decode(gen_ids),
        token_ids=token_ids,
        prompt_length=len(prompt_ids),
        logprobs=[-1e-3 * p for p in range(len(prompt_ids), len(token_ids))],
        finish_reason=finish,
        policy_epoch=[(0, epoch)],
        kv_cache_epoch=[(0, epoch)],
        num_evictions=0,
    )


try:
    from megatron.rl.inference.api import InferenceResponse, LLMChatMessage
    from megatron.rl.inference.inference_interface import ReturnsLogProbs, ReturnsRaw

    HAVE_MEGATRON = True

    class FakeChatMLInterface(ReturnsLogProbs, ReturnsRaw):
        policy: Any = None
        tokenizer: Any = None
        epoch: int = 0
        requests: list = []

        def __init__(self, policy: Policy, tokenizer: ToyTokenizer | None = None, **kw):
            super().__init__(policy=policy, tokenizer=tokenizer or ToyTokenizer(), **kw)

        async def base_generate(self, request):
            self.requests.append(request)
            f = _generate(self.policy, self.tokenizer, request, self.epoch)
            return InferenceResponse(
                response=LLMChatMessage(role="assistant", content=f.pop("text")), **f)

except ImportError:  # pragma: no cover - exercised only without Megatron on the path
    HAVE_MEGATRON = False

    @dataclasses.dataclass
    class LLMChatMessage:  # type: ignore[no-redef]
        role: str
        content: str

    @dataclasses.dataclass
    class _Request:
        prompt: list
        generation_args: Any = None

    @dataclasses.dataclass
    class InferenceResponse:  # type: ignore[no-redef]
        response: Any
        raw_text: str | None = None
        token_ids: list | None = None
        prompt_length: int | None = None
        logprobs: list | None = None
        finish_reason: str = "stop"
        policy_epoch: list = dataclasses.field(default_factory=list)
        kv_cache_epoch: list = dataclasses.field(default_factory=list)
        num_evictions: int = 0

    class FakeChatMLInterface:  # type: ignore[no-redef]
        def __init__(self, policy: Policy, tokenizer: ToyTokenizer | None = None, epoch: int = 0):
            self.policy, self.tokenizer, self.epoch = policy, tokenizer or ToyTokenizer(), epoch
            self.requests: list = []

        def prepare_request(self, prompt, generation_args):
            if isinstance(prompt, str):
                prompt = [LLMChatMessage("user", prompt)]
            return _Request(list(prompt), generation_args)

        async def agenerate(self, request):
            self.requests.append(request)
            f = _generate(self.policy, self.tokenizer, request, self.epoch)
            return InferenceResponse(response=LLMChatMessage("assistant", f.pop("text")), **f)


def scripted_policy(turns: list[str]) -> Policy:
    """Policy replying with ``turns[k]`` at assistant turn k (last one repeated)."""

    def policy(_conversation, turn_idx):
        return turns[min(turn_idx, len(turns) - 1)]

    return policy
