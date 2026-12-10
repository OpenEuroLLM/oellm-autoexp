#!/usr/bin/env python3
"""Rollout-server capacity and decode-speed model of the ambitious export in our vLLM port (one H100 64 GB per
DP rank, DP x EP over a node), for docs/nucleus_hybrid_posttraining/inference_speed.md.

From the export's config.json (default: the 84B v4b layout, numbers below) it prints
  1. per-GPU memory: replicated weights, routed experts (bf16 / fp8 w8a16) under EP, KV cache per token,
     CKDA / Engram state per sequence (x (1 + k) slots with speculative decoding), and the sequences that fit;
  2. a decode step-time model T(B) = t0 + bytes(B) / BW_eff (B = requests per GPU, bytes = replicated weights +
     the distinct experts the step touches + KV / state traffic), calibrated on experiment 012 (fp8 experts,
     ~256-token contexts: 10.0 / 16.4 / 31.0 ms per step at 1 / 8 / 32 requests per GPU);
  3. layerwise expert offload: PCIe bytes per step vs the step time;
  4. speculative decoding: tokens per step and speedup for k drafts at a mean accepted length.

    python rollout_capacity.py [--config <export>/config.json] [--ctx 8192] [--k 3]

Everything is an estimate; the measured numbers belong to scripts/posttrain/infer/bench_rollout_84b.sh.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

GiB = 2**30
MiB = 2**20

V4B = dict(  # ambitious_v4b_fork_bg_fp8_105000/config.json (the RL policy's architecture)
    hidden_size=2048, vocab_size=262144, num_attention_heads=16, num_key_value_heads=2, head_dim=256,
    num_experts=360, num_experts_per_tok=5, moe_intermediate_size=768, shared_expert_intermediate_size=768,
    mhc_expansion_rate=4, engram_conv_kernel_size=4, engram_ngram_orders=[2, 3, 4], engram_branch_gates=True,
    engram_embed_dim=64, engram_num_heads=8, expert_scale_block=128,
    fla_layer={"kwargs": {"num_heads": 16, "head_dim": 128, "conv_size": 4, "output_gate": "lowrank"}},
    block_types=(["attention"] * 6 + ["kvshare"] * 6 + ["ckda"] * 42 + ["moe"] * 48 + ["engram"] * 2),
)


def weights(c: dict, ep: int) -> dict:
    h, v = c["hidden_size"], c["vocab_size"]
    nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    kw = c["fla_layer"]["kwargs"]
    ch, cd = kw.get("num_heads", 16), kw.get("head_dim", 128)
    e, i = c["num_experts"], c["moe_intermediate_size"]
    cnt = Counter(c["block_types"])
    n = len(c["block_types"])
    b = {}
    b["embed + lm_head"] = 2 * v * h * 2
    b["attention"] = cnt["attention"] * ((2 * nh * hd + 2 * nkv * hd) * h + h * nh * hd) * 2
    b["kvshare"] = cnt["kvshare"] * (3 * nh * hd * h) * 2
    b["ckda"] = cnt["ckda"] * (4 * ch * cd * h + 4 * cd * h + ch * h) * 2
    si = c.get("shared_expert_intermediate_size") or 0
    b["shared experts + router"] = cnt["moe"] * (3 * si * h * 2 + e * h * 4)
    r = c["mhc_expansion_rate"]
    b["mhc phi"] = n * (r * h) * (r * r + 2 * r) * 4
    g = c["mhc_expansion_rate"] if c.get("engram_branch_gates") else 1
    mem = c["engram_embed_dim"] * len(c["engram_ngram_orders"]) * c["engram_num_heads"]
    b["engram projections"] = cnt["engram"] * (g + 1) * mem * h * 2
    repl = sum(b.values())
    per_expert_bf16 = 3 * h * i * 2
    blk = c.get("expert_scale_block", 128)
    per_expert_fp8 = 3 * h * i + (2 * i * (h // blk) + h * (i // blk)) * 4
    local = cnt["moe"] * e // ep
    return dict(parts=b, replicated=repl, per_expert_bf16=per_expert_bf16, per_expert_fp8=per_expert_fp8,
                experts_bf16=local * per_expert_bf16, experts_fp8=local * per_expert_fp8, n_moe=cnt["moe"],
                n_attn=cnt["attention"], n_ckda=cnt["ckda"], n_engram=cnt["engram"])


def states(c: dict, k: int) -> dict:
    kw = c["fla_layer"]["kwargs"]
    ch, cd, cs = kw.get("num_heads", 16), kw.get("head_dim", 128), kw.get("conv_size", 4)
    h = c["hidden_size"]
    kv_tok = Counter(c["block_types"])["attention"] * 2 * c["num_key_value_heads"] * c["head_dim"] * 2
    ckda_page = ch * cd * cd * 4 + 3 * ch * cd * (cs - 1 + k) * 2
    g = c["mhc_expansion_rate"] if c.get("engram_branch_gates") else 1
    pad = (c["engram_conv_kernel_size"] - 1) * max(c["engram_ngram_orders"])
    engram_page = g * h * pad * 2 + (max(c["engram_ngram_orders"]) - 1) * 8
    page = max(ckda_page, engram_page)  # vLLM pads every mamba page to the largest
    n_mamba = Counter(c["block_types"])["ckda"] + Counter(c["block_types"])["engram"]
    return dict(kv_per_token=kv_tok, mamba_page=page, mamba_per_seq=n_mamba * (1 + k) * page,
                ckda_state=ch * cd * cd * 4)


def distinct_experts(c: dict, tokens_node: float, ep: int) -> float:
    """Expected experts per GPU that receive at least one token (uniform routing: expert-bias balancing)."""
    e, top = c["num_experts"], c["num_experts_per_tok"]
    return e / ep * (1 - (1 - top / e) ** tokens_node)


def step_bytes(c, w, s, b_req, tok_per_req, ctx, ep, fp8, k):
    """Bytes one GPU reads / writes in one decode step with b_req requests of tok_per_req tokens each."""
    per_e = w["per_expert_fp8"] if fp8 else w["per_expert_bf16"]
    ex = distinct_experts(c, b_req * tok_per_req * ep, ep) * w["n_moe"] * per_e
    kv = b_req * ctx * s["kv_per_token"]
    st = b_req * w["n_ckda"] * s["ckda_state"] * (1 + tok_per_req)  # read once, write per token
    return w["replicated"] + ex, ex, kv + st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--ep", type=int, default=4)
    ap.add_argument("--gpu-gib", type=float, default=63.29)  # what vLLM reports on MN5's H100 64 GB
    ap.add_argument("--util", type=float, default=0.85)
    ap.add_argument("--activation-gib", type=float, default=3.4)  # 012: 2.3-3.4 GiB peak activation
    ap.add_argument("--ctx", type=int, default=8192, help="mean context of the running sequences")
    ap.add_argument("--max-ctx", type=int, default=16384)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--pcie-gbs", type=float, default=50.0)
    ap.add_argument("--t0-ms", type=float, default=2.5)
    ap.add_argument("--bw-tbs", type=float, default=0.80, help="effective decode bandwidth (fit to 012)")
    a = ap.parse_args()
    c = dict(V4B)
    if a.config:
        c.update(json.load(open(a.config)))
    w = weights(c, a.ep)
    print("== 1. memory per GPU (EP%d)" % a.ep)
    for kname, v in w["parts"].items():
        print(f"  {kname:28s} {v / GiB:6.2f} GiB")
    print(f"  {'replicated total':28s} {w['replicated'] / GiB:6.2f} GiB")
    print(f"  routed experts bf16 {w['experts_bf16'] / GiB:.2f} GiB, fp8 w8a16 {w['experts_fp8'] / GiB:.2f} GiB "
          f"({w['per_expert_fp8'] / 1e6:.2f} MB per fp8 expert)")
    budget = a.util * a.gpu_gib
    for k in (0, a.k):
        s = states(c, k)
        per_seq = s["mamba_per_seq"] + a.max_ctx * s["kv_per_token"]
        per_seq_mean = s["mamba_per_seq"] + a.ctx * s["kv_per_token"]
        for name, ew in (("bf16", w["experts_bf16"]), ("fp8", w["experts_fp8"])):
            kv_gib = budget - (w["replicated"] + ew) / GiB - a.activation_gib
            print(f"  k={k} experts {name}: KV budget {kv_gib:5.1f} GiB; per sequence {s['mamba_per_seq'] / MiB:.0f} "
                  f"MiB state + {s['kv_per_token'] / 1024:.0f} KiB/token KV -> {kv_gib * GiB / per_seq:4.0f} seqs "
                  f"at {a.max_ctx} tokens, {kv_gib * GiB / per_seq_mean:4.0f} at {a.ctx}")
    print(f"== 2. decode step model T = {a.t0_ms} ms + bytes / {a.bw_tbs} TB/s (fp8 experts)")
    s0 = states(c, 0)
    for ctx in (256, a.ctx):
        row = []
        for b in (1, 4, 8, 16, 32, 64, 128):
            wb, ex, kvst = step_bytes(c, w, s0, b, 1, ctx, a.ep, True, 0)
            t = a.t0_ms + (wb + kvst) / (a.bw_tbs * 1e9)
            row.append(f"B={b}: {t:5.1f} ms {b / t * 1e3:5.0f} tok/s")
        print(f"  ctx {ctx}: " + " | ".join(row))
    print(f"== 3. layerwise expert offload over PCIe ({a.pcie_gbs} GB/s per GPU), fp8 experts")
    for b in (1, 4, 16, 64):
        wb, ex, kvst = step_bytes(c, w, s0, b, 1, a.ctx, a.ep, True, 0)
        t = a.t0_ms + (wb + kvst) / (a.bw_tbs * 1e9)
        print(f"  B={b:3d}: {distinct_experts(c, b * a.ep, a.ep):5.1f} experts/layer/GPU -> {ex / 1e9:5.1f} GB/step "
              f"= {ex / (a.pcie_gbs * 1e9) * 1e3:6.0f} ms transfer vs {t:5.1f} ms step "
              f"(x{ex / (a.pcie_gbs * 1e9) * 1e3 / t:.1f}); per layer {ex / w['n_moe'] / 1e6:.0f} MB")
    print(f"== 4. speculative decoding, k={a.k}, ctx {a.ctx} (step processes B(1+k) tokens)")
    for b in (1, 4, 16, 32, 64):
        wb, ex, kvst = step_bytes(c, w, s0, b, 1, a.ctx, a.ep, True, 0)
        t1 = a.t0_ms + (wb + kvst) / (a.bw_tbs * 1e9)
        wb, ex, kvst = step_bytes(c, w, s0, b, 1 + a.k, a.ctx, a.ep, True, a.k)
        tk = a.t0_ms + (wb + kvst) / (a.bw_tbs * 1e9) + 0.0
        cells = []
        for acc in (1.5, 2.0, 2.5, 3.0):
            cells.append(f"acc {acc}: x{acc * t1 / tk:.2f}")
        print(f"  B={b:3d}: step {t1:5.1f} -> {tk:5.1f} ms; " + ", ".join(cells))
    # drafter scenarios: (name, k, mean accepted length incl. the bonus token, drafter ms per step).
    # Drafter cost: an MTP step reads its depth (~0.1 GB) + the shared 262k x 2048 head (1.07 GB) -> ~1.8 ms
    # per draft token at 0.8 TB/s incl. launch latency; with a 32k draft vocabulary (EAGLE-3 / DFlash d2t)
    # ~0.5 ms; a DFlash-style drafter drafts the whole block in one pass (~2 ms with the full head).
    print(f"== 5. drafter scenarios (ctx {a.ctx}; speedup = acc x T(B) / (T(B (1 + k)) + drafter time))")
    scen = [
        ("ngram k=3, reasoning at T=1 (acc ~1.3)", 3, 1.3, 0.0),
        ("ngram k=3, copy-heavy tool / code (acc ~2.5)", 3, 2.5, 0.0),
        ("MTP 1 depth, k=1, shared head (acc ~1.7)", 1, 1.7, 1.8),
        ("MTP chained k=3, shared head (acc ~2.3)", 3, 2.3, 5.4),
        ("MTP chained k=3, 32k draft vocab (acc ~2.3)", 3, 2.3, 1.5),
        ("DFlash block 8 (k=7), one pass (acc ~3.5)", 7, 3.5, 2.0),
    ]
    for name, k, acc, dms in scen:
        cells = []
        for b in (1, 4, 16, 64):
            wb, ex, kvst = step_bytes(c, w, s0, b, 1, a.ctx, a.ep, True, 0)
            t1 = a.t0_ms + (wb + kvst) / (a.bw_tbs * 1e9)
            wb, ex, kvst = step_bytes(c, w, s0, b, 1 + k, a.ctx, a.ep, True, k)
            tk = a.t0_ms + (wb + kvst) / (a.bw_tbs * 1e9) + dms
            cells.append(f"B={b}: x{acc * t1 / tk:.2f}")
        print(f"  {name:48s} " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
