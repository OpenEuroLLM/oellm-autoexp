"""Batched greedy decoding with a KV cache for every method, answer scoring and latency measurement."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
from transformers import DynamicCache

from .coconut import left_pad, run_head_and_thoughts
from .data import Pieces, answers_match, extract_boxed
from .layout import Special, rim_prompt
from .model import LatentLM


@dataclass
class Request:
    head: list[int]  # prompt ids (may contain special tokens)
    n_latent: int = 0  # Coconut thoughts after head
    tail: list[int] | None = None  # ids fed after the thoughts (Coconut: <eot> + answer prefix)
    forced: str = ""  # text that precedes the generation (answer prefix), for scoring


def build_requests(method: str, pcs: list[Pieces], sp: Special, *, num_blocks: int = 8, m: int = 2, n_latent: int = 6) -> list[Request]:
    if method == "nocot":
        return [Request(pc.q + pc.prefix, forced="\\boxed{") for pc in pcs]
    if method == "cot":
        return [Request(pc.q) for pc in pcs]
    if method == "rim":
        return [Request(rim_prompt(pc, sp, num_blocks, m), forced="\\boxed{") for pc in pcs]
    if method == "coconut":
        return [Request(pc.q + [sp.bot], n_latent=n_latent, tail=[sp.eot] + pc.prefix, forced="\\boxed{") for pc in pcs]
    raise ValueError(method)


def stop_token_ids(tokenizer) -> torch.Tensor:
    """Token ids whose text contains '}' (end of the boxed answer) plus EOS."""
    ids = [i for t, i in tokenizer.get_vocab().items() if "}" in tokenizer.convert_tokens_to_string([t])]
    ids.append(tokenizer.eos_token_id)
    return torch.tensor(sorted(set(ids)))


@torch.no_grad()
def generate(model: LatentLM, reqs: list[Request], pad_id: int, stop_ids: torch.Tensor, max_new: int, device) -> tuple[list[list[int]], dict]:
    """Greedy decode a batch of requests that share n_latent and tail length. Returns ids + timings (s)."""
    sync = torch.cuda.synchronize if torch.device(device).type == "cuda" else (lambda: None)
    sync()
    t0 = time.perf_counter()
    n_latent = reqs[0].n_latent
    if n_latent or reqs[0].tail is not None:
        _, cache, mask, nxt = run_head_and_thoughts(model, [r.head for r in reqs], n_latent, pad_id, device)
        tail = torch.tensor([r.tail for r in reqs], device=device)
        mask = torch.cat([mask, torch.ones_like(tail)], 1)
        pos = nxt + torch.arange(tail.shape[1], device=device)[None]
        h, cache = model.hidden(model.embed(tail), position_ids=pos, attention_mask=mask, past_key_values=cache, use_cache=True)
        nxt = pos[:, -1:] + 1
    else:
        ids, mask = left_pad([r.head for r in reqs], pad_id)
        ids, mask = ids.to(device), mask.to(device)
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        h, cache = model.hidden(model.embed(ids), position_ids=pos, attention_mask=mask, past_key_values=DynamicCache(), use_cache=True)
        nxt = pos[:, -1:] + 1
    stop_ids = stop_ids.to(device)
    out = torch.zeros((len(reqs), 0), dtype=torch.long, device=device)
    done = torch.zeros(len(reqs), dtype=torch.bool, device=device)
    t_first = None
    for step in range(max_new):
        tok = model.logits(h[:, -1]).argmax(-1)
        tok = torch.where(done, torch.full_like(tok, pad_id), tok)
        out = torch.cat([out, tok[:, None]], 1)
        if t_first is None:
            sync()
            t_first = time.perf_counter() - t0
        done = done | torch.isin(tok, stop_ids)
        if bool(done.all()):
            break
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        h, cache = model.hidden(model.embed(tok[:, None]), position_ids=nxt, attention_mask=mask, past_key_values=cache, use_cache=True)
        nxt = nxt + 1
    sync()
    total = time.perf_counter() - t0
    res = []
    stops = set(stop_ids.tolist())
    for b in range(len(reqs)):
        row = out[b].tolist()
        cut = len(row)
        for i, t in enumerate(row):
            if t in stops:
                cut = i + 1
                break
        res.append(row[:cut])
    return res, {"t_first": t_first, "t_total": total}


def score(texts: list[str], forced: list[str], golds: list[str]) -> list[bool]:
    return [answers_match(extract_boxed(f + t), g) for t, f, g in zip(texts, forced, golds)]


def evaluate(model, tokenizer, method, pcs, golds, sp, *, batch_size=64, max_new=None, device="cuda", **kw) -> dict:
    """Accuracy of greedy decoding on a split. Requests are bucketed by length to limit padding."""
    reqs = build_requests(method, pcs, sp, **kw)
    max_new = max_new or (320 if method == "cot" else 24)
    stop = stop_token_ids(tokenizer)
    pad = tokenizer.eos_token_id
    order = sorted(range(len(reqs)), key=lambda i: len(reqs[i].head))
    texts = [""] * len(reqs)
    ntok = [0] * len(reqs)
    for s in range(0, len(order), batch_size):
        idx = order[s : s + batch_size]
        gen, _ = generate(model, [reqs[i] for i in idx], pad, stop, max_new, device)
        for i, g in zip(idx, gen):
            texts[i] = tokenizer.decode(g)
            ntok[i] = len(g)
    ok = score(texts, [r.forced for r in reqs], golds)
    return {"acc": sum(ok) / max(1, len(ok)), "n": len(ok), "gen_tokens_mean": sum(ntok) / max(1, len(ntok)), "correct": ok, "texts": texts}


def latency(model, tokenizer, method, pcs, sp, *, n=100, warmup=5, device="cuda", **kw) -> dict:
    """Batch-1 latency on n prompts: time to first generated token, end-to-end time, generated tokens."""
    reqs = build_requests(method, pcs[: n + warmup], sp, **kw)
    stop = stop_token_ids(tokenizer)
    pad = tokenizer.eos_token_id
    max_new = 320 if method == "cot" else 24
    tf, tt, nt, ta = [], [], [], []
    for i, r in enumerate(reqs):
        gen, t = generate(model, [r], pad, stop, max_new, device)
        if i < warmup:
            continue
        tf.append(t["t_first"])
        tt.append(t["t_total"])
        nt.append(len(gen[0]))
        if method == "cot":  # time to the first answer token ~ t_total * (tokens up to \boxed{) / tokens
            txt = tokenizer.decode(gen[0])
            k = txt.find("\\boxed{")
            frac = len(tokenizer(txt[: k + 7], add_special_tokens=False).input_ids) / max(1, len(gen[0])) if k >= 0 else 1.0
            ta.append(t["t_first"] + (t["t_total"] - t["t_first"]) * min(frac, 1.0))
        else:
            ta.append(t["t_first"])
    mean = lambda x: sum(x) / max(1, len(x))
    return {"ttft_ms": 1e3 * mean(tf), "t_answer_ms": 1e3 * mean(ta), "latency_ms": 1e3 * mean(tt), "gen_tokens": mean(nt), "n": len(tf)}
