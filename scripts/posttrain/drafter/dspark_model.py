#!/usr/bin/env python3
"""A DSpark drafter (DFlash block backbone + low-rank Markov head + confidence head) for the oellm_ambitious target,
in the checkpoint format of vLLM's ``Qwen3DSparkModel`` (``vllm/model_executor/models/qwen3_dspark.py``; served with
``--speculative-config '{"method": "dspark", "model": <dir with "dspark" in its name>, "num_speculative_tokens": N}'``
by the V2 model runner's ``DSparkSpeculator``). Design: docs/nucleus_hybrid_posttraining/drafter.md, part II.

What vLLM computes per draft step (and this module reproduces for training):

* **Context.** For every verified token t < a: ``c_t = hidden_norm(fc(concat_j aux_j[t]))``, where ``aux_j`` is the
  target's residual stream after layer j (mHC: the mean of the streams) for j in ``target_layer_ids``. Every drafter
  layer turns ``c_t`` into its own K / V (k_proj, k_norm, RoPE at t; v_proj). Optional sliding window
  (``dflash_config.use_swa`` + ``swa_window_size``): a query at position p sees context t > p - W.
* **Query block (anchor-first, ``sample_from_anchor``).** N tokens at positions a .. a+N-1: the anchor x_a (the last
  verified / bonus token, the target's own embedding) and N-1 noise tokens (the embedding row of ``mask_token_id``).
  Bidirectional within the block. Query i predicts x_{a+i+1}: N drafts per pass.
* **Head.** ``norm`` -> the drafter's own ``lm_head`` over the draft vocabulary (``d2t`` maps draft ids to target
  ids; ``draft_id = target_id - d2t[draft_id]``), plus the Markov bias ``markov_w2(markov_w1[prev])`` of the previous
  token (the anchor for i = 0, else the token drafted at i - 1), sampled left to right.
* **Confidence.** ``sigmoid(proj([hidden_i ; markov_w1[prev_i]]))``: the per-position acceptance estimate for vLLM's
  adaptive verification.

Training (teacher forcing): prev_i = the true x_{a+i}; the loss is the cross-entropy of the drafter against the
target's own next-token distribution at T = 1 (soft labels from the target's final hidden state, restricted to the
draft vocabulary), weighted exp(-i / gamma) over the block; the confidence head regresses the acceptance
probability sum_v min(p_v, q_v) of each position (detached).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class DraftArch:
    """The drafter's shape (everything vLLM's config.json needs, plus the training-only fields)."""

    hidden_size: int = 2048            # = the target's hidden size (shared embedding)
    num_layers: int = 5
    num_heads: int = 16
    num_kv_heads: int = 4
    head_dim: int = 128
    intermediate_size: int = 6144
    block_size: int = 7                # N: queries per draft pass = drafts per pass (anchor-first)
    markov_rank: int = 256
    swa_window: int = 2048             # 0 = full attention over the context
    target_layer_ids: list[int] = field(default_factory=lambda: [1, 27, 52, 78, 104])
    mask_token_id: int = 112           # <unused_99> of the 262k agent tokenizer (a constant embedding row)
    vocab_size: int = 262144           # target vocabulary (markov_w1 rows, the shared embedding)
    draft_vocab_size: int = 65536      # 0 or = vocab_size: full vocabulary head, no d2t
    target_hidden_size: int = 2048
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6
    confidence_head: bool = True
    max_position_embeddings: int = 131072

    @property
    def n_aux(self) -> int:
        return len(self.target_layer_ids)

    @property
    def vd(self) -> int:
        return self.draft_vocab_size if 0 < self.draft_vocab_size < self.vocab_size else self.vocab_size


def default_target_layers(num_layers: int, n: int = 5) -> list[int]:
    """n layers spread from layer 1 to the last one (whose output is the final pre-norm hidden state)."""
    if n == 1:
        return [num_layers - 1]
    return sorted({round(1 + i * (num_layers - 2) / (n - 1)) for i in range(n)})


def vllm_config(arch: DraftArch) -> dict:
    """config.json of the vLLM Qwen3DSparkModel checkpoint."""
    c = {
        "architectures": ["Qwen3DSparkModel"], "model_type": "qwen3", "torch_dtype": "bfloat16",
        "hidden_size": arch.hidden_size, "num_hidden_layers": arch.num_layers,
        "num_attention_heads": arch.num_heads, "num_key_value_heads": arch.num_kv_heads, "head_dim": arch.head_dim,
        "intermediate_size": arch.intermediate_size, "hidden_act": "silu", "rms_norm_eps": arch.rms_norm_eps,
        "max_position_embeddings": arch.max_position_embeddings, "rope_theta": arch.rope_theta,
        "attention_bias": False, "tie_word_embeddings": False,
        "vocab_size": arch.vocab_size, "draft_vocab_size": arch.vd, "target_hidden_size": arch.target_hidden_size,
        "dflash_config": {"mask_token_id": arch.mask_token_id, "target_layer_ids": list(arch.target_layer_ids),
                          "use_aux_hidden_state": True},
        "block_size": arch.block_size, "num_speculative_tokens": arch.block_size,
        "markov_rank": arch.markov_rank, "markov_head_type": "vanilla",
        "sample_from_anchor": True, "dspark_bonus_anchor": False,
        "enable_confidence_head": bool(arch.confidence_head), "confidence_head_with_markov": True,
        "oellm_drafter_arch": asdict(arch),
    }
    if arch.swa_window > 0:
        c["dflash_config"].update({"use_swa": True, "swa_window_size": arch.swa_window, "causal": False})
        c["sliding_window"] = arch.swa_window
    return c


# ------------------------------------------------------------------------------------------------ building blocks
def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w.to(x.dtype)


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """neox-style RoPE (vLLM's default for Qwen3), x [B, T, heads, d], pos [B, T]."""
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos.float()[..., None] * inv
    cos, sin = ang.cos()[..., None, :], ang.sin()[..., None, :]
    x1, x2 = x[..., : d // 2].float(), x[..., d // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class Layer(nn.Module):
    def __init__(self, a: DraftArch):
        super().__init__()
        h, nh, nkv, hd = a.hidden_size, a.num_heads, a.num_kv_heads, a.head_dim
        self.nh, self.nkv, self.hd, self.eps, self.theta = nh, nkv, hd, a.rms_norm_eps, a.rope_theta
        self.q_proj, self.k_proj = nn.Linear(h, nh * hd, bias=False), nn.Linear(h, nkv * hd, bias=False)
        self.v_proj, self.o_proj = nn.Linear(h, nkv * hd, bias=False), nn.Linear(nh * hd, h, bias=False)
        self.gate_proj = nn.Linear(h, a.intermediate_size, bias=False)
        self.up_proj = nn.Linear(h, a.intermediate_size, bias=False)
        self.down_proj = nn.Linear(a.intermediate_size, h, bias=False)
        self.input_layernorm, self.post_attention_layernorm = nn.Parameter(torch.ones(h)), nn.Parameter(torch.ones(h))
        self.q_norm, self.k_norm = nn.Parameter(torch.ones(hd)), nn.Parameter(torch.ones(hd))

    def kv(self, x: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """K / V of already normed inputs x [B, T, h] at positions pos [B, T]."""
        B, T, _ = x.shape
        k = rms(self.k_proj(x).view(B, T, self.nkv, self.hd), self.k_norm, self.eps)
        return rope(k, pos, self.theta), self.v_proj(x).view(B, T, self.nkv, self.hd)

    def forward(self, x, pos, ctx_k, ctx_v, mask):
        """x [B, Q, h] query tokens at pos [B, Q]; ctx_k / ctx_v [B, C, nkv, hd]; mask [B, Q, C + Q] (True = see)."""
        B, Q, _ = x.shape
        y = rms(x, self.input_layernorm, self.eps)
        q = rope(rms(self.q_proj(y).view(B, Q, self.nh, self.hd), self.q_norm, self.eps), pos, self.theta)
        k, v = self.kv(y, pos)
        k, v = torch.cat([ctx_k, k], 1), torch.cat([ctx_v, v], 1)
        if self.nh != self.nkv:  # explicit GQA repeat: keeps SDPA on the memory-efficient (masked) kernel
            k, v = k.repeat_interleave(self.nh // self.nkv, 2), v.repeat_interleave(self.nh // self.nkv, 2)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask[:, None])
        x = x + self.o_proj(o.transpose(1, 2).reshape(B, Q, -1))
        y = rms(x, self.post_attention_layernorm, self.eps)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class DSparkDrafter(nn.Module):
    """The trainable drafter. The token embedding (and the target's head / final norm used for the soft labels) are
    the target's, frozen, and passed in; they are not part of the checkpoint."""

    def __init__(self, a: DraftArch):
        super().__init__()
        self.a = a
        h = a.hidden_size
        self.fc = nn.Linear(a.target_hidden_size * a.n_aux, h, bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(h))
        self.layers = nn.ModuleList(Layer(a) for _ in range(a.num_layers))
        self.norm = nn.Parameter(torch.ones(h))
        self.lm_head = nn.Linear(h, a.vd, bias=False)
        self.markov_w1 = nn.Embedding(a.vocab_size, a.markov_rank)
        self.markov_w2 = nn.Linear(a.markov_rank, a.vd, bias=False)
        self.conf = nn.Linear(h + a.markov_rank, 1, bias=True) if a.confidence_head else None
        # draft id -> target id (identity for a full-vocabulary head); a buffer, saved as d2t (target - draft)
        self.register_buffer("draft_ids", torch.arange(a.vd, dtype=torch.long), persistent=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for L in self.layers:  # residual branches start small (GPT-2 style)
            for lin in (L.o_proj, L.down_proj):
                nn.init.normal_(lin.weight, std=0.02 / math.sqrt(2 * self.a.num_layers))
        nn.init.normal_(self.markov_w1.weight, std=0.02)
        nn.init.zeros_(self.markov_w2.weight)  # the Markov bias starts at 0

    @torch.no_grad()
    def init_from_target(self, lm_head: torch.Tensor, draft_ids: torch.Tensor | None = None) -> None:
        """lm_head rows of the target for the draft vocabulary (draft_ids: target ids, ascending)."""
        if draft_ids is not None:
            self.draft_ids.copy_(draft_ids.to(self.draft_ids))
        self.lm_head.weight.copy_(lm_head[self.draft_ids.to(lm_head.device)].to(self.lm_head.weight))

    # -------------------------------------------------------------------------------------------- forward
    def backbone(self, feats, q_emb, ctx_pos, q_pos, mask) -> torch.Tensor:
        """feats [B, S, n_aux * h_t] -> context; q_emb [B, Q, h] at q_pos [B, Q]; mask [B, Q, S + Q]."""
        ctx = rms(self.fc(feats), self.hidden_norm, self.a.rms_norm_eps)
        x = q_emb
        for layer in self.layers:
            ck, cv = layer.kv(ctx, ctx_pos)
            x = layer(x, q_pos, ck, cv, mask)
        return rms(x, self.norm, self.a.rms_norm_eps)

    def head(self, hidden: torch.Tensor, prev_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft-vocabulary logits with the Markov bias of the previous (target-vocabulary) token, and the Markov
        embedding (for the confidence head)."""
        me = self.markov_w1(prev_ids)
        return self.lm_head(hidden) + self.markov_w2(me), me

    def confidence(self, hidden: torch.Tensor, me: torch.Tensor) -> torch.Tensor:
        assert self.conf is not None
        return self.conf(torch.cat([hidden, me], -1).float()).squeeze(-1)

    # -------------------------------------------------------------------------------------------- export
    def state_dict_vllm(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {"fc.weight": self.fc.weight, "hidden_norm.weight": self.hidden_norm,
                                        "norm.weight": self.norm}
        for i, L in enumerate(self.layers):
            p = f"layers.{i}."
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out[p + f"self_attn.{n}.weight"] = getattr(L, n).weight
            out[p + "self_attn.q_norm.weight"], out[p + "self_attn.k_norm.weight"] = L.q_norm, L.k_norm
            for n in ("gate_proj", "up_proj", "down_proj"):
                out[p + f"mlp.{n}.weight"] = getattr(L, n).weight
            out[p + "input_layernorm.weight"] = L.input_layernorm
            out[p + "post_attention_layernorm.weight"] = L.post_attention_layernorm
        out["lm_head.weight"] = self.lm_head.weight
        out["markov_head.markov_w1.weight"] = self.markov_w1.weight
        out["markov_head.markov_w2.weight"] = self.markov_w2.weight
        res = {k: v.detach().to(torch.bfloat16).contiguous().cpu() for k, v in out.items()}
        if self.conf is not None:  # fp32 (vLLM keeps the confidence projection in fp32)
            res["confidence_head.proj.weight"] = self.conf.weight.detach().float().contiguous().cpu()
            res["confidence_head.proj.bias"] = self.conf.bias.detach().float().contiguous().cpu()
        if self.a.vd < self.a.vocab_size:
            ids = self.draft_ids.detach().cpu()
            res["d2t"] = (ids - torch.arange(len(ids))).to(torch.int64).contiguous()
        return res

    def save_vllm(self, out_dir: str, extra_meta: dict | None = None) -> None:
        """Write a servable checkpoint (config.json + model.safetensors); the directory name must contain
        "dspark" for vLLM's method detection."""
        from safetensors.torch import save_file

        os.makedirs(out_dir, exist_ok=True)
        tmp = os.path.join(out_dir, "model.safetensors.tmp")
        save_file(self.state_dict_vllm(), tmp)
        os.replace(tmp, os.path.join(out_dir, "model.safetensors"))
        cfg = vllm_config(self.a)
        if extra_meta:
            cfg["oellm_drafter_meta"] = extra_meta
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=1)


# ------------------------------------------------------------------------------------------------ batching
def make_batch(seqs: list[dict], a: DraftArch, anchors: int, gen: torch.Generator, block_min: int | None = None,
               anchor_frac: float = 0.0) -> dict:
    """B sequences {"tokens": [S] long, "feats": [S, n_aux * h_t], "final": [S, h_t] or None, "prompt_len": P}
    -> the anchor-first training batch.

    Anchors a are drawn in the generated part (a >= P - 1: the anchor itself may be the last prompt token), each with
    a block of n_a ~ U[block_min, N] queries at positions a .. a+n_a-1 (query i predicts x_{a+i+1}; positions past
    the sequence end are masked out). ``anchor_frac`` > 0 sets the anchors per sequence to that fraction of its
    generated tokens (at least ``anchors``)."""
    N = a.block_size
    block_min = N if block_min is None else max(1, min(block_min, N))
    B = len(seqs)
    S = max(len(s["tokens"]) for s in seqs)
    D = seqs[0]["feats"].shape[-1]
    feats = torch.zeros(B, S, D, dtype=seqs[0]["feats"].dtype)
    has_final = seqs[0].get("final") is not None
    final = torch.zeros(B, S, seqs[0]["final"].shape[-1], dtype=seqs[0]["final"].dtype) if has_final else None
    toks = torch.zeros(B, S, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    A = anchors
    if anchor_frac > 0:
        A = max(anchors, max(int(anchor_frac * max(1, len(s["tokens"]) - s["prompt_len"])) for s in seqs))
    anc = torch.zeros(B, A, dtype=torch.long)
    nblk = torch.zeros(B, A, dtype=torch.long)
    valid_anchor = torch.zeros(B, A, dtype=torch.bool)
    for b, s in enumerate(seqs):
        n = len(s["tokens"])
        feats[b, :n], toks[b, :n], lens[b] = s["feats"], s["tokens"].long(), n
        if has_final:
            final[b, :n] = s["final"]
        lo, hi = max(1, int(s["prompt_len"]) - 1), n - 2  # the last anchor still has one label
        if hi < lo:
            continue
        cand = torch.arange(lo, hi + 1)
        k = min(A, len(cand))
        pick = cand[torch.randperm(len(cand), generator=gen)[:k]]
        anc[b, :k] = pick.sort().values
        valid_anchor[b, :k] = True
        nblk[b, :k] = torch.randint(block_min, N + 1, (k,), generator=gen)
    Q = A * N
    off = torch.arange(N)
    q_pos = anc[:, :, None] + off  # [B, A, N]
    slot_ok = (off[None, None] < nblk[:, :, None]) & valid_anchor[:, :, None]
    lab_pos = q_pos + 1
    lab_ok = slot_ok & (lab_pos < lens[:, None, None])
    labels = toks.gather(1, lab_pos.clamp(max=S - 1).view(B, -1)).view(B, A, N)
    prev = toks.gather(1, q_pos.clamp(max=S - 1).view(B, -1)).view(B, A, N)  # x_{a+i}: the Markov context
    anchor_tok = prev[:, :, 0]
    # attention: context positions t < a and (sliding window) q_pos - t < W; within the own block's valid slots
    ctx_pos = torch.arange(S)[None].expand(B, S)
    qp = q_pos.view(B, Q)
    a_of_q = anc[:, :, None].expand(B, A, N).reshape(B, Q)
    ctx_mask = (ctx_pos[:, None, :] < a_of_q[:, :, None]) & (ctx_pos[:, None, :] < lens[:, None, None])
    if a.swa_window > 0:
        ctx_mask &= (qp[:, :, None] - ctx_pos[:, None, :]) < a.swa_window
    blk_of_q = torch.arange(A)[:, None].expand(A, N).reshape(Q)
    same = (blk_of_q[:, None] == blk_of_q[None, :])[None]
    key_ok = slot_ok.view(B, 1, Q)
    blk_mask = same & key_ok
    q_ok = slot_ok.view(B, Q, 1)
    blk_mask = blk_mask | (~q_ok & torch.eye(Q, dtype=torch.bool)[None])  # dead queries see themselves (no NaN)
    mask = torch.cat([ctx_mask & q_ok, blk_mask], dim=2)
    out = dict(feats=feats, toks=toks, anchor_tok=anchor_tok, prev=prev, labels=labels, lab_ok=lab_ok,
               lab_pos=lab_pos.clamp(max=S - 1), ctx_pos=ctx_pos, q_pos=qp, mask=mask)
    if has_final:
        out["final"] = final
    return out


# ------------------------------------------------------------------------------------------------ the loss
@dataclass
class LossCfg:
    gamma: float = 4.0            # position weight exp(-i / gamma), i = 0 .. N-1
    soft_weight: float = 1.0      # cross-entropy against the target's distribution (soft labels at T = 1)
    hard_weight: float = 0.0      # cross-entropy against the sampled next token (the only signal without "final")
    conf_weight: float = 0.1      # BCE of the confidence head against sum_v min(p_v, q_v) (or the greedy hit)
    chunk_rows: int = 1024        # rows of the 262k-vocabulary target head per chunk


def drafter_loss(model: DSparkDrafter, bt: dict, embed: torch.Tensor, target: dict | None, cfg: LossCfg,
                 dtype=torch.bfloat16) -> tuple[torch.Tensor, dict]:
    """Forward + loss with a chunked head (the target's 262k head for the soft labels is never materialised for all
    rows at once). Returns (loss to backprop, stats). ``target`` = {"norm": [h], "head": [V, h], "eps": float} or
    None (hard labels only). The caller runs ``loss.backward()``; the head chunks were already back-propagated into
    the backbone's output by the time this returns (see the two-stage backward below)."""
    a = model.a
    B, A, N = bt["labels"].shape
    h = a.hidden_size
    dev = embed.device
    q_emb = embed[bt["anchor_tok"]][:, :, None].expand(B, A, N, h).clone()
    q_emb[:, :, 1:] = embed[a.mask_token_id]
    with torch.autocast("cuda", dtype=dtype, enabled=dev.type == "cuda"):
        hid = model.backbone(bt["feats"], q_emb.view(B, A * N, h), bt["ctx_pos"], bt["q_pos"], bt["mask"])
    hid = hid.view(B, A, N, h)
    ok = bt["lab_ok"]
    rows = ok.nonzero(as_tuple=False)  # [R, 3] (b, anchor, i)
    if rows.numel() == 0:
        return hid.sum() * 0.0, {"rows": 0}
    w_pos = torch.exp(-torch.arange(N, device=dev, dtype=torch.float32) / cfg.gamma)
    w = w_pos[rows[:, 2]]
    wsum = w.sum()
    hid_rows = hid[rows[:, 0], rows[:, 1], rows[:, 2]]
    prev_rows = bt["prev"][rows[:, 0], rows[:, 1], rows[:, 2]]
    lab_rows = bt["labels"][rows[:, 0], rows[:, 1], rows[:, 2]]
    lpos_rows = bt["lab_pos"][rows[:, 0], rows[:, 1], rows[:, 2]] - 1  # the target's distribution at x_{a+i}
    t2d = torch.full((a.vocab_size,), -1, dtype=torch.long, device=dev)
    t2d[model.draft_ids] = torch.arange(a.vd, device=dev)
    lab_d = t2d[lab_rows]
    # stage 1: the head + losses per chunk on a detached copy of the backbone output, gradients collected
    hd = hid_rows.detach().requires_grad_(True)
    tot = torch.zeros((), device=dev)
    st = {"rows": int(rows.shape[0]), "soft": 0.0, "hard": 0.0, "conf": 0.0}
    hit = torch.zeros(N, device=dev)
    acc_p = torch.zeros(N, device=dev)
    cnt = torch.zeros(N, device=dev)
    for s0 in range(0, rows.shape[0], cfg.chunk_rows):
        sl = slice(s0, s0 + cfg.chunk_rows)
        with torch.autocast("cuda", dtype=dtype, enabled=dev.type == "cuda"):
            logits, me = model.head(hd[sl], prev_rows[sl])
        logq = F.log_softmax(logits.float(), -1)
        loss_c = torch.zeros((), device=dev)
        wc = w[sl]
        p_d = None
        if target is not None and cfg.soft_weight > 0:
            with torch.no_grad():
                fin = bt["final"][rows[sl, 0], lpos_rows[sl]]
                tl = (rms(fin.to(dtype), target["norm"], target["eps"]) @ target["head"].T).float()
                p_d = torch.softmax(tl, -1)[:, model.draft_ids]  # the target's mass on the draft vocabulary
            soft = -(p_d * logq).sum(-1)
            loss_c = loss_c + cfg.soft_weight * (soft * wc).sum() / wsum
            st["soft"] += float((soft * wc).sum().detach() / wsum)
        if cfg.hard_weight > 0 or target is None:
            hw = cfg.hard_weight if target is not None else max(cfg.hard_weight, 1.0)
            ld = lab_d[sl]
            hard = -logq.gather(1, ld.clamp(min=0)[:, None]).squeeze(1) * (ld >= 0)
            loss_c = loss_c + hw * (hard * wc).sum() / wsum
            st["hard"] += float((hard * wc).sum().detach() / wsum)
        with torch.no_grad():
            q = logq.exp()
            pos = rows[sl, 2]
            g = (logq.argmax(-1) == lab_d[sl]).float()
            hit.index_add_(0, pos, g)
            cnt.index_add_(0, pos, torch.ones_like(g))
            accept = torch.minimum(p_d, q).sum(-1) if p_d is not None else g
            acc_p.index_add_(0, pos, accept)
        if model.conf is not None and cfg.conf_weight > 0:
            c = model.confidence(hd[sl].to(me.dtype), me)
            bce = F.binary_cross_entropy_with_logits(c, accept.clamp(0, 1), reduction="none")
            loss_c = loss_c + cfg.conf_weight * (bce * wc).sum() / wsum
            st["conf"] += float((bce * wc).sum().detach() / wsum)
        loss_c.backward()
        tot = tot + loss_c.detach()
    # stage 2: the backbone's surrogate loss <hid_rows, dL/dhid_rows> carries the head's gradient into the drafter
    surrogate = (hid_rows * hd.grad.to(hid_rows.dtype)).sum()
    st["loss"] = float(tot)
    st["top1"] = (hit / cnt.clamp(min=1)).tolist()
    st["accept"] = (acc_p / cnt.clamp(min=1)).tolist()
    # the accepted length of a chain with these per-position (conditional) rates: 1 + sum_k prod_{i<k} r_i
    r = (acc_p / cnt.clamp(min=1)).tolist()
    run, al = 1.0, 1.0
    for x in r:
        run *= x
        al += run
    st["al_est"] = al
    return surrogate, st
