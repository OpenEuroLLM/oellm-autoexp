#!/usr/bin/env python3
"""A DFlash drafter (block-diffusion draft model, z-lab) for an oellm_ambitious target, trained post hoc on the
target's own generations and hidden states, in the checkpoint format of vLLM's ``qwen3_dflash`` drafter
(``--speculative-config '{"method": "dflash", "model": <out>, "num_speculative_tokens": K}'``).

Stages (each a process of its own; MN5 login nodes allow 300 s CPU per process):

  gen    the target generates continuations of real-text prompts in vLLM (half greedy, half temperature 1):
         <work>/gen.json = [{"prompt": [...], "gen": [...]}]
  feats  the target's EAGLE-3 / DFlash aux hidden states of every prompt + continuation, from vLLM itself (the
         exact tensors the drafter sees at inference: the residual stream entering layer j + 1 = the output of layer
         j, for j in --target-layers; mHC: the streams' mean), by one prefill per sequence in an eager in-process
         engine: <work>/feats_<i>.pt shards {"tokens": [N] int32, "feats": [N, n * h] bf16, "prompt_len": P}
  train  the drafter: K mask slots after an anchor token, bidirectional within the block, attending to the context
         K/V that every drafter layer computes from fc(concat aux) (vLLM precompute_and_store_context_kv: hidden_norm,
         the layer's k / v projections, k_norm and RoPE on K); loss on the K slots against the target's next K
         tokens, weighted exp(-(k-1)/gamma). Embedding and output head are the target's (frozen, shared in vLLM, not
         shipped); a trained mask embedding ships as mask_embedding.pt. Resumable (<out>/train_state.pt), stops
         after --minutes.

    python dflash_train.py gen   --model <export> --prompts prompts.json --work W [--num 3000 --max-tokens 128]
    python dflash_train.py feats --model <export> --work W --target-layers 1,7,13
    python dflash_train.py train --model <export> --work W --out W/dflash [--block 4 --layers 2 --minutes 3]

The 84B version of this pipeline is the same three stages on a compute node: gen / feats with DP over the node's
GPUs (one engine per GPU, a shard of the prompts each), train with a 2048-wide drafter on the saved features.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch import nn


# ------------------------------------------------------------------------------------------------ gen / feats
def _engine(model: str, **kw):
    from vllm import LLM

    base = dict(model=model, trust_remote_code=True, skip_tokenizer_init=True, max_model_len=2048,
                gpu_memory_utilization=0.3, enable_prefix_caching=False, seed=0)
    base.update(kw)
    return LLM(**base)


def cmd_gen(a) -> None:
    from vllm import SamplingParams

    prompts = [list(map(int, p)) for p in json.load(open(a.prompts))][: a.num]
    llm = _engine(a.model, max_num_seqs=256, max_num_batched_tokens=8192,
                  compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"})
    half = len(prompts) // 2
    out = []
    for temp, ps in ((0.0, prompts[:half]), (1.0, prompts[half:])):
        sp = SamplingParams(temperature=temp, max_tokens=a.max_tokens, detokenize=False, seed=None)
        t0 = time.time()
        res = llm.generate([{"prompt_token_ids": p} for p in ps], sp, use_tqdm=False)
        out += [{"prompt": p, "gen": list(r.outputs[0].token_ids), "temperature": temp} for p, r in zip(ps, res)]
        print(f"gen T={temp}: {len(ps)} sequences in {time.time() - t0:.1f} s", flush=True)
    json.dump(out, open(os.path.join(a.work, "gen.json"), "w"))


def cmd_feats(a) -> None:
    # the engine in this process (so the patched forward runs here), eager (one prefill = one forward)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import SamplingParams
    from vllm.model_executor.models import oellm_ambitious as M

    aux_ids = tuple(int(j) + 1 for j in a.target_layers.split(","))  # aux id j+1 = the output of layer j
    stash: list[torch.Tensor] = []
    orig = M.OellmAmbitiousModel.forward

    def forward(self, *args, **kwargs):
        self.aux_hidden_state_layers = aux_ids
        out = orig(self, *args, **kwargs)
        if isinstance(out, tuple):
            h, aux = out
            stash.append(torch.cat(aux, dim=-1).to(torch.bfloat16).cpu())
            return h
        return out

    M.OellmAmbitiousModel.forward = forward
    data = json.load(open(os.path.join(a.work, "gen.json")))
    seqs = [d["prompt"] + d["gen"] for d in data]
    llm = _engine(a.model, max_num_seqs=1, max_num_batched_tokens=4096, enforce_eager=True)
    sp = SamplingParams(temperature=0.0, max_tokens=1, detokenize=False)
    shard, rows, t0 = [], 0, time.time()
    for i, (d, s) in enumerate(zip(data, seqs)):
        stash.clear()
        llm.generate([{"prompt_token_ids": s}], sp, use_tqdm=False)
        f = next(x for x in stash if x.shape[0] == len(s))  # the prefill (not the profile / dummy runs)
        shard.append({"tokens": torch.tensor(s, dtype=torch.int32), "feats": f, "prompt_len": len(d["prompt"])})
        rows += len(s)
        if len(shard) == 500 or i == len(seqs) - 1:
            torch.save(shard, os.path.join(a.work, f"feats_{i // 500:03d}.pt"))
            shard = []
    meta = {"target_layers": [int(j) for j in a.target_layers.split(",")], "sequences": len(seqs), "tokens": rows}
    json.dump(meta, open(os.path.join(a.work, "feats_meta.json"), "w"))
    print(f"feats: {len(seqs)} sequences, {rows} tokens, {time.time() - t0:.1f} s", flush=True)


# ------------------------------------------------------------------------------------------------ the drafter
def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    """neox-style (rotate_half) RoPE, x [..., T, heads, d], pos [..., T]."""
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos.float()[..., None] * inv  # [..., T, d/2]
    cos, sin = ang.cos()[..., None, :], ang.sin()[..., None, :]
    x1, x2 = x[..., : d // 2].float(), x[..., d // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class Layer(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        h, nh, nkv, hd, inter = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"], \
            c["intermediate_size"]
        self.nh, self.nkv, self.hd, self.eps, self.theta = nh, nkv, hd, c["rms_norm_eps"], c["rope_theta"]
        self.q_proj, self.k_proj = nn.Linear(h, nh * hd, bias=False), nn.Linear(h, nkv * hd, bias=False)
        self.v_proj, self.o_proj = nn.Linear(h, nkv * hd, bias=False), nn.Linear(nh * hd, h, bias=False)
        self.gate_proj, self.up_proj = nn.Linear(h, inter, bias=False), nn.Linear(h, inter, bias=False)
        self.down_proj = nn.Linear(inter, h, bias=False)
        for n in ("input_layernorm", "post_attention_layernorm"):
            setattr(self, n, nn.Parameter(torch.ones(h)))
        self.q_norm, self.k_norm = nn.Parameter(torch.ones(hd)), nn.Parameter(torch.ones(hd))

    def kv(self, x: torch.Tensor, pos: torch.Tensor):
        """K / V of already normed inputs x [B, T, h] at pos [B, T] (context: hidden_norm(fc(aux)); block: LN1)."""
        B, T, _ = x.shape
        k = rms(self.k_proj(x).view(B, T, self.nkv, self.hd), self.k_norm, self.eps)
        return rope(k, pos, self.theta), self.v_proj(x).view(B, T, self.nkv, self.hd)

    def forward(self, x, pos, ctx_k, ctx_v, mask):
        """x [B, Q, h] block tokens; ctx_k / ctx_v [B, C, nkv, hd]; mask [B, Q, C + Q] (True = attend)."""
        B, Q, _ = x.shape
        y = rms(x, self.input_layernorm, self.eps)
        q = rope(rms(self.q_proj(y).view(B, Q, self.nh, self.hd), self.q_norm, self.eps), pos, self.theta)
        k, v = self.kv(y, pos)
        k, v = torch.cat([ctx_k, k], 1), torch.cat([ctx_v, v], 1)
        rep = self.nh // self.nkv
        k, v = k.repeat_interleave(rep, 2), v.repeat_interleave(rep, 2)
        o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                           attn_mask=mask[:, None])
        x = x + self.o_proj(o.transpose(1, 2).reshape(B, Q, -1))
        y = rms(x, self.post_attention_layernorm, self.eps)
        return x + self.down_proj(F.silu(self.gate_proj(y)) * self.up_proj(y))


class DFlash(nn.Module):
    def __init__(self, c: dict, n_aux: int):
        super().__init__()
        self.c = c
        self.fc = nn.Linear(c["target_hidden_size"] * n_aux, c["hidden_size"], bias=False)
        self.hidden_norm = nn.Parameter(torch.ones(c["hidden_size"]))
        self.layers = nn.ModuleList(Layer(c) for _ in range(c["num_hidden_layers"]))
        self.norm = nn.Parameter(torch.ones(c["hidden_size"]))
        self.mask_embedding = nn.Parameter(torch.zeros(c["hidden_size"]))

    def forward(self, feats, block_emb, ctx_pos, blk_pos, mask):
        ctx = rms(self.fc(feats), self.hidden_norm, self.c["rms_norm_eps"])
        x = block_emb
        for layer in self.layers:
            ck, cv = layer.kv(ctx, ctx_pos)
            x = layer(x, blk_pos, ck, cv, mask)
        return rms(x, self.norm, self.c["rms_norm_eps"])

    def state_dict_vllm(self) -> dict[str, torch.Tensor]:
        out = {"fc.weight": self.fc.weight, "hidden_norm.weight": self.hidden_norm, "norm.weight": self.norm}
        for i, L in enumerate(self.layers):
            p = f"layers.{i}."
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                out[p + f"self_attn.{n}.weight"] = getattr(L, n).weight
            out[p + "self_attn.q_norm.weight"], out[p + "self_attn.k_norm.weight"] = L.q_norm, L.k_norm
            for n in ("gate_proj", "up_proj", "down_proj"):
                out[p + f"mlp.{n}.weight"] = getattr(L, n).weight
            out[p + "input_layernorm.weight"] = L.input_layernorm
            out[p + "post_attention_layernorm.weight"] = L.post_attention_layernorm
        return {k: v.detach().to(torch.bfloat16).contiguous() for k, v in out.items()}


def target_tensor(model: str, name: str) -> torch.Tensor:
    from safetensors import safe_open

    idx = json.load(open(os.path.join(model, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(model, idx[name]), "pt") as f:
        return f.get_tensor(name)


def batch(seqs: list[dict], K: int, anchors: int, device, gen) -> dict:
    """B sequences x `anchors` anchors each (in the continuation): context = the features of positions < a,
    block = [x_a, MASK x K] at positions a .. a + K, labels x_{a+1} .. x_{a+K}."""
    B, N = len(seqs), max(len(s["tokens"]) for s in seqs)
    D = seqs[0]["feats"].shape[1]
    feats = torch.zeros(B, N, D, dtype=torch.bfloat16)
    toks = torch.zeros(B, N, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    anc = torch.zeros(B, anchors, dtype=torch.long)
    for b, s in enumerate(seqs):
        n = len(s["tokens"])
        feats[b, :n], toks[b, :n], lens[b] = s["feats"], s["tokens"].long(), n
        lo, hi = max(1, s["prompt_len"]), n - K - 1  # the anchor token itself is generated (or the last prompt token)
        lo = min(lo, hi)
        anc[b] = torch.randint(lo, hi + 1, (anchors,), generator=gen)
    Q = anchors * (K + 1)
    off = torch.arange(K + 1)
    blk_pos = (anc[:, :, None] + off).reshape(B, Q)  # [B, Q]
    blk_tok = toks.gather(1, blk_pos.clamp(max=N - 1))
    labels = blk_tok.view(B, anchors, K + 1)[:, :, 1:]  # x_{a+1..a+K}
    first = blk_tok.view(B, anchors, K + 1)[:, :, 0]  # x_a
    ctx_pos = torch.arange(N)[None].expand(B, N)
    a_of_q = anc[:, :, None].expand(B, anchors, K + 1).reshape(B, Q)
    blk_of_q = torch.arange(anchors)[:, None].expand(anchors, K + 1).reshape(Q)
    ctx_mask = ctx_pos[:, None, :] < a_of_q[:, :, None]  # context positions < a
    blk_mask = (blk_of_q[:, None] == blk_of_q[None, :])[None].expand(B, Q, Q)  # within the own block, bidirectional
    mask = torch.cat([ctx_mask, blk_mask], dim=2)
    return {k: v.to(device) for k, v in dict(feats=feats, first=first, labels=labels, ctx_pos=ctx_pos,
                                               blk_pos=blk_pos, mask=mask).items()}


def cmd_train(a) -> None:
    dev = "cuda"
    torch.manual_seed(0)
    tcfg = json.load(open(os.path.join(a.model, "config.json")))
    meta = json.load(open(os.path.join(a.work, "feats_meta.json")))
    h = tcfg["hidden_size"]
    n_aux = len(meta["target_layers"])
    vocab = tcfg["vocab_size"]
    mask_id = a.mask_token_id if a.mask_token_id >= 0 else vocab - 1
    c = {
        "architectures": ["DFlashDraftModel"], "model_type": "qwen3", "hidden_size": h,
        "num_hidden_layers": a.layers, "num_attention_heads": a.heads, "num_key_value_heads": a.kv_heads,
        "head_dim": a.head_dim, "intermediate_size": a.inter or 3 * h, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32768, "rope_theta": 1000000.0, "attention_bias": False, "vocab_size": vocab,
        "target_hidden_size": h, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
        "dflash_config": {"mask_token_id": mask_id, "target_layer_ids": meta["target_layers"]},
        "num_speculative_tokens": a.block,
    }
    shards = [s for f in sorted(glob.glob(os.path.join(a.work, "feats_*.pt"))) for s in torch.load(f)]
    hold = max(1, len(shards) // 20)
    train, valid = shards[:-hold], shards[-hold:]
    embed = target_tensor(a.model, "model.embed_tokens.weight").to(dev, torch.bfloat16)
    head = target_tensor(a.model, "lm_head.weight" if not tcfg.get("tie_word_embeddings") else
                         "model.embed_tokens.weight").to(dev, torch.bfloat16)
    model = DFlash(c, n_aux).to(dev)
    with torch.no_grad():
        model.mask_embedding.copy_(embed.float().mean(0))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    os.makedirs(a.out, exist_ok=True)
    state_path = os.path.join(a.out, "train_state.pt")
    step = 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=dev)
        model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"])
        step = st["step"]
    K = a.block
    w = torch.exp(-torch.arange(K, device=dev, dtype=torch.float32) / a.gamma)
    gen = torch.Generator().manual_seed(1000 + step)
    t_end = time.time() + a.minutes * 60

    def loss_of(bt, acc=False):
        B, A = bt["first"].shape
        emb = embed[bt["first"]][:, :, None].expand(B, A, K + 1, h).clone()
        emb[:, :, 1:] = model.mask_embedding.to(emb.dtype)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(bt["feats"], emb.reshape(B, A * (K + 1), h), bt["ctx_pos"], bt["blk_pos"], bt["mask"])
        out = out.view(B, A, K + 1, h)[:, :, 1:]
        logits = (out.to(torch.bfloat16) @ head.T).float()
        ce = F.cross_entropy(logits.reshape(-1, vocab), bt["labels"].reshape(-1), reduction="none").view(B, A, K)
        loss = (ce * w).sum(-1).mean() / w.sum()
        if not acc:
            return loss
        hit = (logits.argmax(-1) == bt["labels"]).float()
        # the accepted length of a greedy chain: the leading run of hits per block (+1 for the bonus token)
        run = torch.cumprod(hit, dim=-1).sum(-1)
        return loss, hit.mean((0, 1)), run.mean() + 1

    model.train()
    while time.time() < t_end and step < a.steps:
        idx = torch.randint(0, len(train), (a.batch,), generator=gen)
        bt = batch([train[i] for i in idx], K, a.anchors, dev, gen)
        lr = a.lr * min(1.0, (step + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / a.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        loss = loss_of(bt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 100 == 0:
            print(f"step {step} loss {loss.item():.3f} lr {lr:.2e}", flush=True)
    model.eval()
    with torch.no_grad():
        vg = torch.Generator().manual_seed(7)
        bt = batch(valid[: a.batch], K, a.anchors, dev, vg)
        vl, per_pos, acc_len = loss_of(bt, acc=True)
    print(f"DFLASH_VALID step {step} loss {vl.item():.3f} top1 per position {[round(x, 3) for x in per_pos.tolist()]} "
          f"greedy accepted length (teacher-forced estimate) {acc_len.item():.3f}", flush=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, state_path)
    from safetensors.torch import save_file

    save_file(model.state_dict_vllm(), os.path.join(a.out, "model.safetensors"))
    torch.save({"mask_token_id": mask_id, "embedding": model.mask_embedding.detach().to(torch.bfloat16).cpu()},
               os.path.join(a.out, "mask_embedding.pt"))
    json.dump(c, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    print(f"wrote {a.out} (step {step})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--model", required=True)
    g.add_argument("--prompts", required=True)
    g.add_argument("--work", required=True)
    g.add_argument("--num", type=int, default=3000)
    g.add_argument("--max-tokens", type=int, default=128)
    f = sub.add_parser("feats")
    f.add_argument("--model", required=True)
    f.add_argument("--work", required=True)
    f.add_argument("--target-layers", default="1,7,13")
    t = sub.add_parser("train")
    t.add_argument("--model", required=True)
    t.add_argument("--work", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--block", type=int, default=4, help="K mask slots (= num_speculative_tokens)")
    t.add_argument("--layers", type=int, default=2)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--kv-heads", type=int, default=2)
    t.add_argument("--head-dim", type=int, default=64)
    t.add_argument("--inter", type=int, default=0)
    t.add_argument("--mask-token-id", type=int, default=-1, help="default: vocab - 1 (a padded id)")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--gamma", type=float, default=4.0, help="position weight exp(-(k-1)/gamma)")
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--anchors", type=int, default=16)
    t.add_argument("--steps", type=int, default=4000)
    t.add_argument("--minutes", type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(getattr(a, "work"), exist_ok=True)
    {"gen": cmd_gen, "feats": cmd_feats, "train": cmd_train}[a.cmd](a)


if __name__ == "__main__":
    main()
