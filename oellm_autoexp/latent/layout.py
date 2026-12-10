"""Sequence layouts, loss weights and the block-causal attention mask.

A training sample is a packed token list with per-token fields:

  ids     token id (new special tokens have ids >= base vocab size; see model.LatentLM.embed)
  pos     position id (RoPE)
  labels  the token to predict AT this position (already shifted; -100 = no loss)
  weights loss weight of that label
  limit   the last main-stream index this token may attend to
  rid     -1 for the main stream (question + memory blocks), else the readout id

The main stream comes first, so a main token's tensor index is its main-stream index; main tokens have
``limit = own index`` (causal). Readout tokens sit after the main stream, attend to the main stream up to
``limit`` (the end of their memory block) and causally to the earlier tokens of their own readout -- never to
another readout. Their position ids continue right after their block, so the packed forward pass equals one
separate forward pass per readout (tests/unit/latent checks this against a real HF model).

RiM (arXiv 2605.30343), memory block = [<b>, <m> x M, </b>]:

* Stage 1 (T = number of reasoning steps, T blocks): readout 0 (attached to the last question token) predicts
  step 1, readout t (after block t) predicts step t+1, readout T predicts the final answer. Step readouts carry
  lambda_j(p) (j = step index, p = stage progress), annealed 1 -> 0 with earlier steps first; the answer keeps
  weight 1. Readouts at weight 0 are dropped from the sequence.
* Stage 2 (K fixed blocks): after every block the final answer, weight alpha_k proportional to k.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import Pieces


@dataclass(frozen=True)
class Special:
    """Ids of the new special tokens (>= base vocab size)."""

    b: int
    m: int
    eb: int  # </b>
    bot: int
    eot: int

    @classmethod
    def from_vocab(cls, vocab_size: int) -> "Special":
        return cls(*(vocab_size + i for i in range(5)))

    @property
    def count(self) -> int:
        return 5


def stage1_lambda(step_index: int, num_steps: int, progress: float, anneal_end: float = 1.0) -> float:
    """Weight of reasoning step ``step_index`` (1-based) of ``num_steps`` at stage-1 progress in [0, 1].

    Step j fades linearly while the (rescaled) progress p' = min(p / anneal_end, 1) crosses
    [(j-1)/T, j/T]: all steps start at 1, all are 0 at p' = 1, earlier steps fade first.
    """
    p = min(max(progress, 0.0) / max(anneal_end, 1e-9), 1.0)
    return float(min(max(step_index - p * num_steps, 0.0), 1.0))


def stage2_alpha(num_blocks: int) -> list[float]:
    """Linearly increasing answer weights alpha_k = k / sum(1..K) for blocks k = 1..K."""
    tot = num_blocks * (num_blocks + 1) / 2
    return [k / tot for k in range(1, num_blocks + 1)]


def memory_block(sp: Special, m: int) -> list[int]:
    return [sp.b] + [sp.m] * m + [sp.eb]


def _empty() -> dict[str, list]:
    return {"ids": [], "pos": [], "labels": [], "weights": [], "limit": [], "rid": []}


def _push_main(s: dict, ids: list[int]) -> None:
    for t in ids:
        i = len(s["ids"])
        s["ids"].append(t)
        s["pos"].append(i)
        s["labels"].append(-100)
        s["weights"].append(0.0)
        s["limit"].append(i)
        s["rid"].append(-1)


def _attach_readout(s: dict, attach: int, target: list[int], weight: float, rid: int) -> None:
    """Readout predicting ``target`` from main index ``attach``: the first target token is the label of the
    attach position, the rest are predicted by readout tokens target[:-1] placed at the end."""
    assert s["labels"][attach] == -100, "two readouts on one attach point"
    s["labels"][attach] = target[0]
    s["weights"][attach] = weight
    base_pos = s["pos"][attach]
    for i, t in enumerate(target[:-1]):
        s["ids"].append(t)
        s["pos"].append(base_pos + 1 + i)
        s["labels"].append(target[i + 1])
        s["weights"].append(weight)
        s["limit"].append(attach)
        s["rid"].append(rid)


def sft_sample(pc: Pieces, cot: bool) -> dict[str, list]:
    """Plain causal SFT: question -> [steps] -> prefix + answer. Loss on everything after the question."""
    s = _empty()
    tgt = [t for st in pc.steps for t in st] if cot else []
    tgt = tgt + pc.prefix + pc.answer
    _push_main(s, pc.q + tgt)
    q = len(pc.q)
    for i in range(q - 1, len(s["ids"]) - 1):
        s["labels"][i] = s["ids"][i + 1]
        s["weights"][i] = 1.0
    return s


def rim_sample(
    pc: Pieces,
    sp: Special,
    stage: int,
    *,
    progress: float = 0.0,
    num_blocks: int = 8,
    m: int = 2,
    anneal_end: float = 1.0,
    max_stage1_blocks: int = 13,
) -> dict[str, list]:
    s = _empty()
    _push_main(s, pc.q)
    answer = pc.prefix + pc.answer
    if stage == 1:
        steps = pc.steps[:max_stage1_blocks]
        T = len(steps)
        attach = [len(pc.q) - 1]
        for _ in range(T):
            _push_main(s, memory_block(sp, m))
            attach.append(len(s["ids"]) - 1)
        for t in range(T):  # readout t predicts step t+1
            w = stage1_lambda(t + 1, T, progress, anneal_end)
            if w > 0:
                _attach_readout(s, attach[t], steps[t], w, rid=t)
        _attach_readout(s, attach[T], answer, 1.0, rid=T)
    elif stage == 2:
        alphas = stage2_alpha(num_blocks)
        attach = []
        for _ in range(num_blocks):
            _push_main(s, memory_block(sp, m))
            attach.append(len(s["ids"]) - 1)
        for k in range(num_blocks):
            _attach_readout(s, attach[k], answer, alphas[k], rid=k)
    else:
        raise ValueError(stage)
    return s


def rim_prompt(pc: Pieces, sp: Special, num_blocks: int, m: int = 2) -> list[int]:
    """Inference prompt: question + K memory blocks + the forced answer prefix (plain causal, one prefill)."""
    out = list(pc.q)
    for _ in range(num_blocks):
        out += memory_block(sp, m)
    return out + pc.prefix


def block_mask(limit: torch.Tensor, rid: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Boolean (B, 1, L, L) mask, True = may attend. Padding rows attend only to themselves (no NaN)."""
    L = limit.shape[1]
    j = torch.arange(L, device=limit.device)
    i = j[:, None]
    main_j = (rid == -1)[:, None, :]
    see_main = main_j & (j[None, None, :] <= limit[:, :, None])
    same_ro = (rid[:, :, None] == rid[:, None, :]) & (rid[:, :, None] >= 0) & (j[None, None, :] <= i[None])
    allowed = (see_main | same_ro) & valid[:, None, :] & valid[:, :, None]
    allowed = allowed | (~valid[:, :, None] & (i == j)[None])
    return allowed[:, None]


def collate(samples: list[dict[str, list]], pad_id: int) -> dict[str, torch.Tensor]:
    """Right-pad packed samples into tensors + the boolean block mask."""
    L = max(len(s["ids"]) for s in samples)
    B = len(samples)
    ids = torch.full((B, L), pad_id, dtype=torch.long)
    pos = torch.zeros((B, L), dtype=torch.long)
    labels = torch.full((B, L), -100, dtype=torch.long)
    weights = torch.zeros((B, L), dtype=torch.float32)
    limit = torch.full((B, L), -1, dtype=torch.long)
    rid = torch.full((B, L), -2, dtype=torch.long)
    valid = torch.zeros((B, L), dtype=torch.bool)
    for b, s in enumerate(samples):
        n = len(s["ids"])
        ids[b, :n] = torch.tensor(s["ids"])
        pos[b, :n] = torch.tensor(s["pos"])
        labels[b, :n] = torch.tensor(s["labels"])
        weights[b, :n] = torch.tensor(s["weights"])
        limit[b, :n] = torch.tensor(s["limit"])
        rid[b, :n] = torch.tensor(s["rid"])
        valid[b, :n] = True
    return {
        "ids": ids,
        "pos": pos,
        "labels": labels,
        "weights": weights,
        "mask": block_mask(limit, rid, valid),
        "causal": bool((rid[valid] == -1).all()),
        "valid": valid,
    }


def coconut_sample(pc: Pieces, sp: Special, stage: int, c: int = 2, max_stage: int = 3) -> dict:
    """Coconut (arXiv 2412.06769) stage-k sample: question + <bot> | k*c thoughts | <eot> + rest.

    Stage k <= max_stage replaces the first k language steps by k*c continuous thoughts (every sample in the
    batch gets k*c thoughts); beyond max_stage all language steps are dropped (max_stage*c thoughts)."""
    k = min(stage, max_stage)
    n_drop = len(pc.steps) if stage > max_stage else min(k, len(pc.steps))
    rest = [t for st in pc.steps[n_drop:] for t in st] + pc.prefix + pc.answer
    return {"head": pc.q + [sp.bot], "n_latent": k * c, "tail": [sp.eot] + rest, "tail_loss_from": 1}
