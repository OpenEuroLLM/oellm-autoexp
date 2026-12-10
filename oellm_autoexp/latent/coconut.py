"""Coconut-style continuous thoughts (arXiv 2412.06769) on the LatentLM wrapper.

head = question + <bot> (left-padded, so every row's thoughts sit at the same step), then ``n_latent`` sequential
single-token passes that feed the last final-norm hidden state back as the next input embedding (gradients flow
through all of them, as in Coconut), then tail = <eot> + remaining language steps + answer (right-padded) with the
LM loss. One KV cache across the passes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .model import LatentLM


def left_pad(seqs: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, L - len(s) :] = torch.tensor(s)
        mask[b, L - len(s) :] = 1
    return ids, mask


def run_head_and_thoughts(model: LatentLM, heads: list[list[int]], n_latent: int, pad_id: int, device):
    """Prefill head, then n_latent continuous thoughts. Returns (last hidden (B,1,D), cache, attn mask, next pos)."""
    ids, mask = left_pad(heads, pad_id)
    ids, mask = ids.to(device), mask.to(device)
    pos = (mask.cumsum(1) - 1).clamp(min=0)
    cache = DynamicCache()
    h, cache = model.hidden(model.embed(ids), position_ids=pos, attention_mask=mask, past_key_values=cache, use_cache=True)
    h = h[:, -1:]
    nxt = pos[:, -1:] + 1
    for _ in range(n_latent):
        mask = torch.cat([mask, torch.ones_like(mask[:, :1])], 1)
        h, cache = model.hidden(h, position_ids=nxt, attention_mask=mask, past_key_values=cache, use_cache=True)
        nxt = nxt + 1
    return h, cache, mask, nxt


def coconut_loss(model: LatentLM, samples: list[dict], pad_id: int, denom: float, device) -> tuple[torch.Tensor, dict]:
    n_latent = samples[0]["n_latent"]
    assert all(s["n_latent"] == n_latent for s in samples)
    _, cache, mask, nxt = run_head_and_thoughts(model, [s["head"] for s in samples], n_latent, pad_id, device)
    L = max(len(s["tail"]) for s in samples)
    B = len(samples)
    tail = torch.full((B, L), pad_id, dtype=torch.long)
    tmask = torch.zeros((B, L), dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    for b, s in enumerate(samples):
        t = s["tail"]
        tail[b, : len(t)] = torch.tensor(t)
        tmask[b, : len(t)] = 1
        labels[b, : len(t) - 1] = torch.tensor(t[1:])
    tail, tmask, labels = tail.to(device), tmask.to(device), labels.to(device)
    pos = nxt + torch.arange(L, device=device)[None]
    h, _ = model.hidden(model.embed(tail), position_ids=pos, attention_mask=torch.cat([mask, tmask], 1), past_key_values=cache, use_cache=True)
    sel = labels != -100
    ce = F.cross_entropy(model.logits(h[sel]).float(), labels[sel], reduction="none")
    loss = ce.sum() / denom
    return loss, {"ce_sum": float(ce.detach().sum()), "w_sum": float(sel.sum()), "tokens": int(sel.sum())}
