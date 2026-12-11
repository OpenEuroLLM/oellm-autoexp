"""Export the ambitious hybrid main runs (Megatron HybridModel: CKDA + gated NoPE XSA attention,
mHC-4 or Linear Depth Memory, MoE with expert-bias or quantile balancing and the optional bounded
post-activation norm, Engram with the optional sign hash; ``fsdp_dtensor`` checkpoints) as a HF
model (``oellm_ambitious/``, trust_remote_code). One HF layer per Megatron pattern symbol; see the
modeling file.

    python -m oellm_autoexp.hf_export.export_ambitious --ckpt-dir <run>/ckpt_eval/iter_0000500 \\
        --config <run>/config-<job>.yaml --out-dir <exports>/ambitious_500 --tokenizer <tok>
"""

from __future__ import annotations

import argparse
import os
import sys
import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np
import torch

from .chat_template import install_chat_template
from .convert_megatron_to_hf import _fla_layer_spec
from .export_q35 import megatron_args, split_gated_qkv, write_config
from .fsdp_dtensor import ShardedSafetensorsWriter, iter_layers

LOGGER = logging.getLogger(__name__)
_HERE = Path(__file__).resolve().parent
_PKG = _HERE / "oellm_ambitious"
_KINDS = {"*": "attention", "L": "ckda", "E": "moe", "N": "engram", "K": "kronlstm",  # K: a ckda_branch KronLSTM
          "-": "mlp",  # -: a dense SwiGLU MLP (the small-scale testbeds, docs/recall_surgery_ambitious.md §14)
          "S": "kvshare",  # S: a ckda_branch kvshare attention (an earlier attention layer's keys / values)
          "A": "ckda_attn",  # A: an additive ckda_branch layer (CKDA + a parallel attention branch)
          "Q": "ckda_kvshare",  # Q: an additive kvshare ckda_branch layer (CKDA + a kvshare attention branch)
          "V": "kvshare"}  # V: a first-class shared-KV attention layer
_MHC = ("phi", "b_pre", "b_post", "b_res", "alpha_pre", "alpha_post", "alpha_res")

# megatron/core/ssm/engram.py
_HASH_SEED = 0x5EED_E46A
_SIGN_HASH_SEED = 0x516E_0BAD
_SIGN_TABLE_SEED = 0x516E_7AB1
_LDM_NET = ("net.norm_weight", "net.w1.weight", "net.w1.bias", "net.address.weight", "net.address.bias",
            "net.gate.weight", "net.gate.bias")


def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def engram_table_sizes(m: dict) -> list[int]:
    sizes, c = [], int(m["engram_table_size"])
    for _ in range(len(m["engram_ngram_orders"]) * int(m["engram_num_heads"])):
        while not _is_prime(c):
            c += 1
        sizes.append(c)
        c += 1
    return sizes


def engram_hash_multipliers(m: dict, layer_number: int, seed: int = _HASH_SEED) -> list[list[int]]:
    seed = seed + (10007 * int(layer_number) if m.get("engram_hash_per_layer") else 0)
    rng = np.random.default_rng(seed)
    n = len(m["engram_ngram_orders"]) * int(m["engram_num_heads"])
    mult = rng.integers(1 << 20, 1 << 31, size=(n, max(m["engram_ngram_orders"])))
    return (mult | 1).astype(np.int64).tolist()


def engram_sign_multipliers(m: dict, layer_number: int) -> list[list[int]]:
    """Megatron ``engram_hash_multipliers(config, layer_number, seed=_SIGN_HASH_SEED)``."""
    return engram_hash_multipliers(m, layer_number, seed=_SIGN_HASH_SEED)


def engram_hash_layer_number(m: dict, index: int) -> int:
    """Megatron ``engram_hash_layer_number``: V layers are insertions and do not renumber the
    Engram hash seeds. ``index`` is the 0-based decoder index; the result is the 0-based
    position whose seeds the layer uses (docs/recall_surgery_ambitious.md §22)."""
    inserted = {int(i) for i in (m.get("kv_share_layers") or [])}
    return index - sum(1 for i in inserted if i < index)


def engram_sign_table_np(m: dict) -> np.ndarray:
    """Megatron ``engram_sign_table``: the fixed +-1 table [sign_table_size, embed_dim] (fp32)."""
    rng = np.random.default_rng(_SIGN_TABLE_SEED)
    bits = rng.integers(0, 2, size=(int(m.get("engram_sign_table_size", 8192)), int(m["engram_embed_dim"])))
    return (2.0 * bits - 1.0).astype(np.float32)


FP8_BLOCK = 128
FP8_MAX = 448.0  # E4M3 (float8_e4m3fn) largest finite value


def fp8_tiles(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Megatron's fsdp_fp8_param_gather quantization of a bf16 weight (fp8_param_gather.quantize_pack):
    1 x 128 tiles along the last dim, scale = amax / 448 (1 for an all-zero tile), E4M3 of
    clamp(w / scale). The gathered shards' tiles are these rows' tiles: every expert tensor and every
    rank shard starts at a multiple of 128 elements, and the rows (2048 / 768) are multiples of 128.
    Returns (E4M3 bytes as uint8, fp32 scales [..., last / 128])."""
    if w.dtype != torch.bfloat16 or w.shape[-1] % FP8_BLOCK:
        raise ValueError(f"expects bf16 rows of a multiple of {FP8_BLOCK}, got {w.dtype} {tuple(w.shape)}")
    xb = w.float().reshape(-1, FP8_BLOCK)
    amax = xb.abs().amax(dim=1, keepdim=True)
    scale = torch.where(amax > 0, amax / FP8_MAX, torch.ones_like(amax))
    q = (xb / scale).clamp_(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.view(w.shape), scale.view(*w.shape[:-1], w.shape[-1] // FP8_BLOCK)


def _balancing(m: dict) -> str:
    lb = m.get("moe_router_load_balancing_type")
    types = lb if isinstance(lb, (list, tuple)) else [lb]
    if "quantile_balancing" in types:  # the listed aux losses act in training only
        return "quantile"
    if not m.get("moe_router_enable_expert_bias"):
        raise ValueError("expects quantile balancing or the expert bias")
    return "expert_bias"


def _additive(m: dict) -> bool:
    """An ADDITIVE ckda_branch run: complex_kda stays at full weight (no crossfade, alpha ends at 1) and the
    attention (or kvshare attention) branch is added on top -- out = alpha * ckda + m * gamma_scale * gamma * calib
    * branch."""
    return (m.get("ckda_branch") in ("attention", "kvshare") and not m.get("ckda_branch_crossfade")
            and float(m.get("ckda_branch_alpha_end", 0.0)) == 1.0)


def _schedule(m: dict, it: int) -> tuple[float, float]:
    """(alpha, m) of megatron/core/ssm/ckda_branch.py schedule at iteration ``it``."""
    t = max(0, it - int(m.get("ckda_branch_start_iteration", 0)))
    hold, ramp = int(m.get("ckda_branch_alpha_hold", 25)), int(m.get("ckda_branch_alpha_ramp", 175))
    end = float(m.get("ckda_branch_alpha_end", 0.0))
    if t <= hold:
        alpha = 1.0
    elif ramp <= 0 or t >= hold + ramp:
        alpha = end
    else:
        alpha = 1.0 + (end - 1.0) * (t - hold) / ramp
    m0, mramp = float(m.get("ckda_branch_m_start", 4.0)), int(m.get("ckda_branch_m_ramp", 200))
    mult = 1.0 if mramp <= 0 or t >= mramp else m0 + (1.0 - m0) * t / mramp
    return alpha, mult


def branch_add(m: dict) -> tuple[set[int], float, float]:
    """An additive ckda_branch run: (layers that export as "ckda_attn" / "ckda_kvshare", alpha on complex_kda, the
    factor on gamma * calib of the branch) at the checkpoint's iteration (``m["_ckpt_iteration"]``)."""
    if not _additive(m):
        return set(), 1.0, 1.0
    it = m.get("_ckpt_iteration")
    if it is None:
        raise ValueError("ckda_branch (additive): the checkpoint iteration is needed for the branch scale")
    groups = int(m.get("ckda_branch_num_query_groups", 2))
    stack = m["num_query_groups"] if m.get("group_query_attention") else m["num_attention_heads"]
    if m["ckda_branch"] == "attention" and groups != stack:  # a kvshare branch has the source's KV groups
        raise ValueError(f"ckda_branch: {groups} KV groups in the branch, {stack} in the stack's attention: "
                         "per-layer KV groups are not in the HF model")
    alpha, mult = _schedule(m, int(it))
    return (set(int(i) for i in m.get("ckda_branch_layers") or []), alpha,
            mult * float(m.get("ckda_branch_gamma_scale", 1.0)))


def branch_fold(m: dict) -> tuple[set[int], float]:
    """A ckda_branch run (megatron/core/ssm/ckda_branch.py) past its hand-over: the decoder layers whose
    complex_kda mixer is weighted 0 (alpha_end 0) and whose attention branch is the mixer, and the
    factor on gamma: the branch's output is scaled by factor * gamma (additive) or 1 + factor * gamma
    (ckda_branch_crossfade). Those layers export as standard attention layers.
    ``m["_ckpt_iteration"]``: the checkpoint's iteration."""
    if not m.get("ckda_branch") or _additive(m):  # additive branches export as ckda_attn (branch_add)
        return set(), 1.0
    if m["ckda_branch"] not in ("attention", "kronlstm", "kvshare"):
        raise ValueError(f"ckda_branch {m['ckda_branch']!r}: attention, kronlstm or kvshare branches export")
    if float(m.get("ckda_branch_alpha_end", 0.0)) != 0.0:
        raise ValueError("ckda_branch: complex_kda still weighted after the ramp (alpha_end != 0): not exportable")
    it = m.get("_ckpt_iteration")
    start = int(m.get("ckda_branch_start_iteration", 0))
    hold, ramp = int(m.get("ckda_branch_alpha_hold", 25)), int(m.get("ckda_branch_alpha_ramp", 175))
    if it is None or it - start < hold + ramp:
        raise ValueError(f"ckda_branch: checkpoint {it} is inside the hand-over ({start} + {hold} + {ramp}): "
                         "complex_kda still contributes")
    groups = int(m.get("ckda_branch_num_query_groups", 2))
    stack = m["num_query_groups"] if m.get("group_query_attention") else m["num_attention_heads"]
    if m["ckda_branch"] == "attention" and groups != stack:
        raise ValueError(f"ckda_branch: {groups} KV groups in the branch, {stack} in the stack's attention: "
                         "per-layer KV groups are not in the HF model")
    t = it - start
    m0, mramp = float(m.get("ckda_branch_m_start", 4.0)), int(m.get("ckda_branch_m_ramp", 200))
    mult = 1.0 if mramp <= 0 or t >= mramp else m0 + (1.0 - m0) * t / mramp
    if m.get("ckda_branch_crossfade"):
        mult = 1.0  # the branch's weight 1 - alpha_end = 1, times (1 + scale * gamma)
    return set(int(i) for i in m.get("ckda_branch_layers") or []), mult * float(m.get("ckda_branch_gamma_scale", 1.0))


def _kronlstm_layer_spec(m: dict) -> dict:
    """The FLA KronLSTM layer a ckda_branch builds (Megatron fla_hybrid.KronLSTM._build, with
    ckda_branch_from_ckda: the convolution without SiLU when complex_kda has none)."""
    head_dim, heads = int(m["linear_key_head_dim"]), int(m["linear_num_key_heads"])
    expand_v = float(m.get("linear_fla_expand_v") or 1.0)
    kw = dict(
        hidden_size=int(m["hidden_size"]), k_head_dim=head_dim, v_head_dim=int(head_dim * expand_v),
        num_k_heads=heads, num_v_heads=heads, mode="chunk", use_short_conv=True,
        conv_size=int(m.get("linear_conv_kernel_dim") or 4), conv_bias=False,
        normalize_v=bool(m.get("linear_kronlstm_normalize_v", True)),
        allow_neg_eigval=bool(m.get("linear_fla_allow_neg_eigval")),
        use_target_gate=bool(m.get("linear_kronlstm_target_gate", True)),
        decouple_erase=bool(m.get("linear_kronlstm_decouple_erase", True)),
        neg_eigval_init_bias=bool(m.get("linear_kronlstm_neg_eigval_init_bias")),
        unit_write=bool(m.get("linear_kronlstm_unit_write")),
        forget_offset=float(m.get("linear_kronlstm_forget_offset") or 0.0),
        forget_angle=bool(m.get("linear_kronlstm_forget_angle")),
        forget_angle_init=str(m.get("linear_kronlstm_forget_angle_init") or "narrow"),
        erase_angle=bool(m.get("linear_kronlstm_erase_angle")),
        signed_write=bool(m.get("linear_kronlstm_signed_write")),
        drop_silu=bool(m.get("linear_drop_qkv_silu")),
        output_gate_rank={"linear": "full", "lowrank": "lowrank"}[m.get("linear_kronlstm_output_gate") or "linear"],
        decay_gate="vector", gate=str(m.get("linear_fla_gate") or "softplus"),
        lower_bound=float(m.get("linear_fla_lower_bound") if m.get("linear_fla_lower_bound") is not None else -5.0),
        norm_eps=float(m["layernorm_epsilon"]),
    )
    return {"class": "fla.layers.kronlstm.KronLSTM", "kwargs": kw}


def _sparse_attention_cfg(m: dict):
    """The run's page_sparse_* arguments (None without a page_sparse_selector). Training-only settings (the indexer
    loss, dense warm-up forward, selector-on-Adam) are left out."""
    if not m.get("page_sparse_selector"):
        return None
    skip = {"page_sparse_indexer_loss_coeff", "page_sparse_dense_forward", "page_sparse_selector_adam",
            "page_sparse_backend", "page_sparse_packed_flex", "page_sparse_share_source"}
    if m.get("page_sparse_share_source"):
        raise ValueError("sparse_attention export: page_sparse_share_source (cross-layer shared selection) is not "
                         "supported by the HF model")
    return {k: v for k, v in sorted(m.items()) if k.startswith("page_sparse_") and k not in skip}


def _sparse_params(t: dict, p: str, hp: str, add) -> None:
    """The trained sparse-attention parameters (NSA / CSA2 / D-LSA variant, learned page indexer) of an attention or
    V layer: core_attention.{variant,indexer}.* -> mixer.sparse.{variant,indexer}.* (fp32, as trained)."""
    pre = p + "self_attention.core_attention."
    for k in sorted(k for k in t if k.startswith(pre)):
        rest = k[len(pre):]
        if not rest.startswith(("variant.", "indexer.")):
            raise KeyError(f"unexpected core_attention tensor {k}")
        add(hp + "mixer.sparse." + rest, t.pop(k).float())


def mtp_pattern(m: dict) -> tuple[str, list[str]]:
    """Megatron's unified hybrid pattern ``<main>/<mtp depth>/<mtp depth>...`` -> (main pattern, the depths'
    layer kinds). Every depth must have the same kinds; only stateless kinds (attention, moe, mlp) are
    servable as an MTP drafter (vLLM gives a drafter KV-cache layers, no recurrent state)."""
    main, *depths = m["hybrid_layer_pattern"].split("/")
    kinds = [[_KINDS[c] for c in d if c != "|"] for d in depths]
    if kinds and any(k != kinds[0] for k in kinds):
        raise ValueError(f"MTP depths with different layer kinds: {depths}")
    if kinds and set(kinds[0]) - {"attention", "moe", "mlp"}:
        raise ValueError(f"MTP layers with a recurrent state cannot be served as a drafter: {depths[0]}")
    return main, (kinds[0] if kinds else [])


def hf_config(m: dict, vocab: int) -> dict:
    syms = [c for c in mtp_pattern(m)[0] if c != "|"]
    bad = sorted({c for c in syms if c not in _KINDS})
    if bad:
        raise ValueError(f"unsupported pattern symbols {bad}")
    folded, _ = branch_fold(m)
    if any(syms[i] != "L" for i in folded):
        raise ValueError(f"ckda_branch layers {sorted(folded)} must be complex_kda (L) layers")
    new = {"attention": "*", "kronlstm": "K", "kvshare": "S"}.get(m.get("ckda_branch"), "K")
    syms = [new if i in folded else c for i, c in enumerate(syms)]
    added, _, _ = branch_add(m)
    if any(syms[i] != "L" for i in added):
        raise ValueError(f"additive ckda_branch layers {sorted(added)} must be complex_kda (L) layers")
    syms = [("Q" if m.get("ckda_branch") == "kvshare" else "A") if i in added else c for i, c in enumerate(syms)]
    kv_sources = {
        str(int(l)): int(src)
        for l, src in zip(m.get("kv_share_layers") or [], m.get("kv_share_source_layers") or [])
    }
    if (folded or added) and m.get("ckda_branch") == "kvshare":
        # per kvshare layer, the attention layer whose keys / values it reads (ckda_branch_kv_source_layers)
        layers, sources = list(m["ckda_branch_layers"]), list(m["ckda_branch_kv_source_layers"])
        kv_sources = {str(l): int(src) for l, src in zip(layers, sources)}
        if any(syms[src] != "*" or src >= l for l, src in zip(layers, sources)):
            raise ValueError(f"ckda_branch kvshare: sources {sources} must be earlier attention layers")
    ldm = bool(m.get("depth_memory"))
    if ldm:
        if m.get("mhc"):
            raise ValueError("depth_memory and mhc together")
        if m.get("depth_memory_lerp") or m.get("depth_memory_sites", "all") != "all":
            raise ValueError("expects LDM on every sublayer, additive residual (no lerp)")
    elif not m.get("mhc") or m.get("mhc_routed_topk") or m.get("mhc_internal_attention", "none") != "none" or m.get("mhc_lerp"):
        raise ValueError("expects plain mHC (no routed / internal-attention / lerp variants) or LDM")
    has_moe = "E" in syms
    if has_moe and m.get("moe_router_score_function") != "sigmoid":
        raise ValueError("expects the sigmoid router")
    balancing = _balancing(m) if has_moe else "expert_bias"
    if m.get("moe_shared_expert_gate"):
        raise ValueError("gated shared expert not ported")
    pos = m.get("position_embedding_type") or "none"
    if pos not in ("none", "rope"):
        raise ValueError(f"position_embedding_type {pos}: only NoPE / plain RoPE ported")
    if pos == "rope" and (m.get("rotary_interleaved") or float(m.get("rotary_percent") or 1.0) != 1.0
                          or m.get("rope_scaling") or m.get("rotary_scaling_factor") not in (None, 1, 1.0)):
        raise ValueError("RoPE: only non-interleaved, full head dim, unscaled is ported")
    if m.get("use_mup"):
        raise ValueError("muP embedding / output scaling not ported")
    if m.get("linear_xsa"):
        raise ValueError("linear XSA in CKDA not ported")
    if m.get("engram_gate_scale"):
        raise ValueError("engram_gate_scale not ported")
    heads = m["num_attention_heads"]
    types = [_KINDS[c] for c in syms]
    engram_layers = [i for i, t in enumerate(types) if t == "engram"]
    # the seeds stay those of the layer's pre-insertion position (V layers do not count)
    engram_seed_numbers = {i: engram_hash_layer_number(m, i) + 1 for i in engram_layers}
    sign = bool(engram_layers and m.get("engram_sign_hash"))
    return {
        "architectures": ["OellmAmbitiousForCausalLM"],
        "model_type": "oellm_ambitious",
        "auto_map": {
            "AutoConfig": "configuration_oellm_ambitious.OellmAmbitiousConfig",
            "AutoModelForCausalLM": "modeling_oellm_ambitious.OellmAmbitiousForCausalLM",
        },
        "vocab_size": vocab,
        "hidden_size": m["hidden_size"],
        "block_types": types,
        "rms_norm_eps": float(m["layernorm_epsilon"]),
        "layernorm_zero_centered_gamma": bool(m.get("layernorm_zero_centered_gamma", False)),
        "residual": "ldm" if ldm else "mhc",
        "ldm_groups": int(m.get("depth_memory_groups", 16)),
        "ldm_key_dim": int(m.get("depth_memory_key_dim", 8)),
        "ldm_hidden_dim": int(m.get("depth_memory_hidden_dim", 32)),
        "ldm_alpha": float(m.get("depth_memory_alpha", 1.0)),
        "mhc_expansion_rate": int(m["mhc_expansion_rate"]),
        "mhc_sinkhorn_iters": int(m.get("mhc_sinkhorn_iters", 20)),
        "mhc_eps": float(m["layernorm_epsilon"]),
        "num_attention_heads": heads,
        # Megatron applies num_query_groups only with --group-query-attention
        "num_key_value_heads": m["num_query_groups"] if m.get("group_query_attention") else heads,
        "head_dim": m["kv_channels"],
        "qk_layernorm": bool(m.get("qk_layernorm")),
        "attention_output_gate": bool(m.get("attention_output_gate")),
        "attention_head_temperature": bool(m.get("attention_head_temperature")),
        "rope_theta": float(m.get("rotary_base") or 10000) if pos == "rope" else None,
        "exclusive_self_attention": bool(m.get("exclusive_self_attention")),
        "xsa_eps": 1e-6,
        # page_sparse_selector (Megatron PageSparseCoreAttention): its arguments under their Megatron names, read by
        # oellm_ambitious/sparse_attention.py; None = dense attention
        "sparse_attention": _sparse_attention_cfg(m),
        "kv_share_sources": kv_sources,
        # the kvshare layers' input norm (plan() reads it from the checkpoint: the V layer spec before
        # 2026-11-17 built none, docs/recall_surgery_ambitious.md §22.18)
        "kv_share_input_norm": True,
        # the V layers' learnable residual gates {str(layer): rho} (v_block_learnable_gate); filled from
        # the checkpoint's own v_gate.res_gate tensors, empty for a checkpoint without them
        "kv_share_res_gate": {},
        "ckda_branch_serial": bool(m.get("ckda_branch_serial", False)),
        "fla_layer": _fla_layer_spec(m),
        "fla_layer_kronlstm": _kronlstm_layer_spec(m) if "kronlstm" in types else None,
        "num_experts": m["num_experts"] if has_moe else 0,
        "num_experts_per_tok": m["moe_router_topk"] if has_moe else 0,
        "moe_intermediate_size": m["moe_ffn_hidden_size"] if has_moe else 0,
        "shared_expert_intermediate_size": (m.get("moe_shared_expert_intermediate_size") or 0) if has_moe else 0,
        # dense MLP layers (kind "mlp"): Megatron's ffn_hidden_size
        "mlp_intermediate_size": int(m["ffn_hidden_size"]) if "mlp" in types else 0,
        "router_scaling_factor": float(m.get("moe_router_topk_scaling_factor") or 1.0),
        "activation_clamp_value": m.get("activation_func_clamp_value"),
        "router_balancing": balancing,
        "moe_expert_post_act_norm": bool(m.get("moe_expert_post_act_norm")),
        "mlp_post_act_norm": bool(m.get("mlp_post_act_norm")),
        "post_act_norm_floor": float(m.get("post_act_norm_floor") or 0.0),
        "post_act_norm_smooth": bool(m.get("post_act_norm_smooth")),
        "engram_ngram_orders": list(m["engram_ngram_orders"]),
        "engram_num_heads": int(m["engram_num_heads"]),
        "engram_embed_dim": int(m["engram_embed_dim"]),
        "engram_conv_kernel_size": int(m.get("engram_conv_kernel_size", 4)),
        "engram_table_sizes": engram_table_sizes(m) if engram_layers else None,
        # HybridModel layer_number = pattern index + 1
        "engram_hash_multipliers": {str(i): engram_hash_multipliers(m, engram_seed_numbers[i]) for i in engram_layers},
        "engram_token_map": bool(m.get("engram_token_map")),
        "engram_gate_signed_sqrt": bool(m.get("engram_gate_signed_sqrt")),
        "engram_conv_prenorm": bool(m.get("engram_conv_prenorm")),
        "engram_sign_hash": sign,
        "engram_sign_table_size": int(m.get("engram_sign_table_size", 8192)),
        "engram_sign_multipliers": {str(i): engram_sign_multipliers(m, engram_seed_numbers[i]) for i in engram_layers} if sign else {},
        # the per-stream gate trial (docs/engram_main_run_trial_plan.md); a run without the keys: the single gate,
        # its query norm at the layernorm eps
        "engram_branch_gates": bool(m.get("engram_branch_gates")),
        "engram_branch_query": str(m.get("engram_branch_query") or "read"),
        "engram_gate_logit_scale": bool(m.get("engram_gate_logit_scale")),
        "engram_gate_query_eps": (float(m["engram_gate_query_eps"]) if m.get("engram_gate_query_eps") is not None
                                  else None),
        "embedding_multiplier": float(m.get("embedding_multiplier") or 1.0),
        "embedding_norm": bool(m.get("embedding_norm")),
        "tie_word_embeddings": not m.get("untie_embeddings_and_output_weights", False),
        "torch_dtype": "bfloat16",
        # the context window: vLLM falls back to 2048 when a config names none (every eval of
        # these exports ran with 2048 until 2026-11-06: few-shot contexts cut from the left,
        # generations capped). No position embeddings (NoPE + CKDA): no positional limit, 100M
        # (vLLM auto-fits max_model_len to its KV cache for these exports, submodules/vllm
        # config/model.py); a run with RoPE / learned positions keeps its own.
        "max_position_embeddings": max_positions(m),
    }


def max_positions(m: dict) -> int:
    """The exported context window: the run's own for position embeddings with a range, else
    OELLM_EXPORT_MAX_POSITIONS (default 100M: the model length-extrapolates; vLLM auto-fits)."""
    if str(m.get("position_embedding_type") or "none") == "none":
        return int(os.environ.get("OELLM_EXPORT_MAX_POSITIONS", "100000000"))
    return int(m.get("max_position_embeddings") or m.get("seq_length"))


def export_hf_config(m: dict, vocab: int, dtype: str = "bf16", engram_table_dtype: str = "bf16",
                     expert_dtype: str = "bf16") -> dict:
    cfg = hf_config(m, vocab)
    cfg["engram_table_dtype"] = engram_table_dtype
    cfg["expert_weight_dtype"] = expert_dtype
    if expert_dtype == "fp8" and dtype != "bf16":
        raise ValueError("fp8 experts are the bf16 weights' tiles: --dtype bf16")
    return cfg


def convert_nonlayer(t: dict, cfg: dict, add, cast: torch.dtype) -> None:
    """The non-layer tensors (embedding, final norm, LDM boundary, output layer) -> ``add(name, tensor)``."""
    add("model.embed_tokens.weight", t.pop("embedding.word_embeddings.weight").to(cast))
    if cfg["embedding_norm"]:
        add("model.embed_norm.weight", t.pop("embedding.embedding_norm_weight").to(cast))
    if cfg["residual"] == "ldm":  # the embedding write and the first query
        for site in ("embed_write", "first_query"):
            names = _LDM_NET + (("forget_logit",) if site == "embed_write" else ("read_gain",))
            for n in names:
                add(f"model.ldm_boundary.{site}.{n}", t.pop(f"decoder.ldm_stream_boundary.{site}.{n}").to(cast))
    add("model.norm.weight", t.pop("decoder.final_norm.weight").to(cast))
    if not cfg["tie_word_embeddings"]:
        add("lm_head.weight", t.pop("output_layer.weight").to(cast))
    if t:
        raise KeyError(f"unmapped non-layer tensors {sorted(t)}")


def _expert_ids(t: dict, prefix: str, suffix: str = "") -> list[str]:
    """The keys ``{prefix}{e}{suffix}``, e = 0..E-1 (a contiguous set)."""
    pat = re.compile(re.escape(prefix) + r"(\d+)" + re.escape(suffix) + "$")
    found = sorted((int(mm.group(1)), k) for k in t if (mm := pat.match(k)))
    if not found or [e for e, _ in found] != list(range(len(found))):
        raise KeyError(f"experts {prefix}N{suffix}: not a contiguous 0..E-1 set ({len(found)} found)")
    return [k for _, k in found]


def routed_experts(t: dict, p: str, cast: torch.dtype, expert_dtype: str) -> dict[str, torch.Tensor]:
    """The routed experts as [E, ...] tensors, one expert at a time (host memory: the stacked fp32 copies
    of 360 experts were ~15 GB per layer). Megatron's linear_fc1 rows: gate then up, as here. The fp8
    tiles are 1 x 128 along the last dim, so per expert = per stacked tensor."""
    fc1 = p + "mlp.experts.linear_fc1.weight"
    gates, ups = _expert_ids(t, fc1, "_w"), _expert_ids(t, fc1, "_v")
    downs = _expert_ids(t, p + "mlp.experts.linear_fc2.weight")
    if not len(gates) == len(ups) == len(downs):
        raise KeyError(f"{p}: {len(gates)} / {len(ups)} / {len(downs)} expert gate / up / down weights")
    parts = {
        "gate_up_proj": [lambda g=g, u=u: torch.cat([t.pop(g), t.pop(u)], dim=0) for g, u in zip(gates, ups)],
        "down_proj": [lambda d=d: t.pop(d) for d in downs],
    }
    out = {}
    for n, fetch in parts.items():
        for e, f in enumerate(fetch):
            w = f().to(cast)
            pieces = {n: w} if expert_dtype != "fp8" else dict(zip((n, n + "_scale"), fp8_tiles(w)))
            for k, v in pieces.items():
                if e == 0:
                    out[k] = torch.empty((len(fetch), *v.shape), dtype=v.dtype)
                out[k][e] = v
    return out


V_GATE_MIN_EXPORT = 0.05
"""A V layer's learnable output gate below this is still nearly closed (an almost-v4 readout)."""


def kv_share_input_norm(keys, cfg) -> bool:
    """Do the kvshare layers have their input norm? Every one of them, or (the V layer spec before
    2026-11-17) none: ``TransformerLayerSubmodules`` defaults ``input_layernorm`` to ``IdentityOp``
    and the V layer spec only set it on 2026-11-17 (docs/recall_surgery_ambitious.md §22.18). A
    checkpoint where only some kvshare layers have one comes from no spec: fail loudly."""
    v = [i for i, c in enumerate(cfg["block_types"]) if c == "kvshare"]
    have = [i for i in v if f"decoder.layers.{i}.input_layernorm.weight" in keys]
    if have and len(have) != len(v):
        raise ValueError(f"kvshare layers {v}: input norm on {have} only (a mixed checkpoint)")
    return bool(have) or not v


def convert_layer(i: int, t: dict, cfg: dict, m: dict, add, cast: torch.dtype, tcast: torch.dtype,
                  expert_dtype: str, table: bool = True) -> None:
    """Decoder layer ``i``'s tensors (training names) -> ``add(hf name, tensor)``. ``table=False``: the
    Engram table is converted elsewhere (export_parallel's row ranges), see :func:`engram_table_rows`."""
    kind = cfg["block_types"][i]
    p, hp = f"decoder.layers.{i}.", f"model.layers.{i}."
    g = lambda name: t.pop(p + name)  # noqa: E731
    mixer = {"attention": "mhc_attn_mixer", "ckda": "mhc_attn_mixer", "kronlstm": "mhc_attn_mixer",
             "kvshare": "mhc_attn_mixer", "ckda_attn": "mhc_attn_mixer", "ckda_kvshare": "mhc_attn_mixer",
             "moe": "mhc_mlp_mixer", "mlp": "mhc_mlp_mixer",
             "engram": "residual_scheme.mhc_mixer"}[kind]
    if cfg["residual"] == "ldm":  # this layer's write and the next read's query
        for n in _LDM_NET + ("forget_logit",):
            add(hp + f"ldm_mixer.write_site.{n}", g(f"{mixer}.write_site.{n}").to(cast))
        for n in _LDM_NET + ("read_gain",):
            add(hp + f"ldm_mixer.next_query.{n}", g(f"{mixer}.next_query.{n}").to(cast))
    else:
        for n in _MHC:  # mHC coefficients stay fp32 (Megatron computes them in fp32)
            add(hp + f"mhc.{n}", g(f"{mixer}.{n}").float())
    folded, scale = branch_fold(m)
    if kind == "attention" and i in folded:
        # a ckda_branch layer past its hand-over: the branch is the mixer (complex_kda weighted 0), its
        # input norm the layer's, the branch's output weight folded into the output projection
        b = "self_attention.branch."
        q, z, kk, v = _split_attention(g(b + "linear_qkv.weight"), cfg)
        for n, w in (("q_proj", q), ("gate_proj", z), ("k_proj", kk), ("v_proj", v)):
            add(hp + f"mixer.{n}.weight", w.to(cast))
        gamma = float(g("self_attention.branch_mix.gamma").float().reshape(-1)[0])
        weight = 1.0 + scale * gamma if m.get("ckda_branch_crossfade") else scale * gamma
        if p + "self_attention.branch_mix.calib" in t:  # ckda_branch_calibrate's measured scale
            weight *= float(g("self_attention.branch_mix.calib").float().reshape(-1)[0])
        add(hp + "mixer.o_proj.weight", (g(b + "linear_proj.weight").float() * weight).to(cast))
        add(hp + "mixer.q_norm.weight", g(b + "q_layernorm.weight").to(cast))
        add(hp + "mixer.k_norm.weight", g(b + "k_layernorm.weight").to(cast))
        add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        for k in [k for k in t if k.startswith(p + "self_attention.layer.")]:  # the weight-0 complex_kda
            t.pop(k)
    elif kind == "ckda_attn":
        # an additive ckda_branch layer: the complex_kda mixer at weight alpha (folded into its o_proj) plus the
        # attention branch on the same normalised input, its weight m * gamma_scale * gamma * calib folded into
        # the branch's o_proj
        _, alpha, scale_add = branch_add(m)
        add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        pre = p + "self_attention.layer."
        for k in sorted(k for k in t if k.startswith(pre)):
            w = t.pop(k)
            if alpha != 1.0 and k == pre + "o_proj.weight":
                w = w.float() * alpha
            add(hp + "mixer.ckda.layer." + k[len(pre):], w.to(cast))
        b = "self_attention.branch."
        q, z, kk, v = _split_attention(g(b + "linear_qkv.weight"), cfg)
        for n, w in (("q_proj", q), ("gate_proj", z), ("k_proj", kk), ("v_proj", v)):
            if w is not None:
                add(hp + f"mixer.attn.{n}.weight", w.to(cast))
        gamma = float(g("self_attention.branch_mix.gamma").float().reshape(-1)[0])
        weight = scale_add * gamma
        if p + "self_attention.branch_mix.calib" in t:  # ckda_branch_calibrate's measured scale
            weight *= float(g("self_attention.branch_mix.calib").float().reshape(-1)[0])
        add(hp + "mixer.attn.o_proj.weight", (g(b + "linear_proj.weight").float() * weight).to(cast))
        if p + "self_attention.branch.q_layernorm.weight" in t:
            add(hp + "mixer.attn.q_norm.weight", g(b + "q_layernorm.weight").to(cast))
            add(hp + "mixer.attn.k_norm.weight", g(b + "k_layernorm.weight").to(cast))
    elif kind == "ckda_kvshare":
        # an additive kvshare ckda_branch layer: the complex_kda mixer at weight alpha (folded into its o_proj) plus
        # the kvshare branch (q / gate / o / q norm of its own, the source layer's keys / values at run time) on the
        # same normalised input, its weight m * gamma_scale * gamma * calib folded into the branch's o_proj
        _, alpha, scale_add = branch_add(m)
        add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        pre = p + "self_attention.layer."
        for k in sorted(k for k in t if k.startswith(pre)):
            w = t.pop(k)
            if alpha != 1.0 and k == pre + "o_proj.weight":
                w = w.float() * alpha
            add(hp + "mixer.ckda.layer." + k[len(pre):], w.to(cast))
        b = "self_attention.branch."
        q, z = _split_kvshare(g(b + "linear_qkv.weight"), cfg)
        add(hp + "mixer.attn.q_proj.weight", q.to(cast))
        add(hp + "mixer.attn.gate_proj.weight", z.to(cast))
        gamma = float(g("self_attention.branch_mix.gamma").float().reshape(-1)[0])
        weight = scale_add * gamma
        if p + "self_attention.branch_mix.calib" in t:  # ckda_branch_calibrate's measured scale
            weight *= float(g("self_attention.branch_mix.calib").float().reshape(-1)[0])
        add(hp + "mixer.attn.o_proj.weight", (g(b + "linear_proj.weight").float() * weight).to(cast))
        add(hp + "mixer.attn.q_norm.weight", g(b + "q_layernorm.weight").to(cast))
    elif kind == "kvshare" and i not in folded:
        # a first-class V hybrid layer: q / gate / o / q norm of its own on the layer's input; the source
        # attention layer's keys / values are wired by cfg["kv_share_sources"]. The input norm is the V
        # layer spec's: the pre-2026-11-17 spec built none, and cfg says which checkpoint this is (§22.18)
        q, z = _split_kvshare(g("self_attention.linear_qkv.weight"), cfg)
        add(hp + "mixer.q_proj.weight", q.to(cast))
        add(hp + "mixer.gate_proj.weight", z.to(cast))
        # v_block_learnable_gate (docs/v4b_plan.md): g_v is the branch's weight and folds into the output
        # projection exactly as a ckda_branch's gamma does. rho cannot fold into the mixer's logits (it
        # pulls h_res toward the identity after the sinkhorn), so it travels in config.json as
        # kv_share_res_gate and the model applies it to h_res.
        weight = 1.0
        iteration = m.get("_ckpt_iteration")
        if p + "v_gate.out_gate" in t:
            weight = float(g("v_gate.out_gate").float().reshape(-1)[0])
            # the learnable gate exports faithfully at any value, but a nearly closed branch makes the
            # export an almost-v4 readout: warn (a readout, not a refusal -- the numbers stay valid for
            # the model as it is), docs/v4b_plan.md §9
            if abs(weight) < V_GATE_MIN_EXPORT:
                print(
                    f"[export] WARNING layer {i} (iter {iteration}): g_v = {weight:g} < "
                    f"{V_GATE_MIN_EXPORT:g}, so this export is an almost-v4 readout: the branch is at "
                    f"{100 * abs(weight):.1f} % of its full weight",
                    file=sys.stderr,
                )
        add(hp + "mixer.o_proj.weight", (g("self_attention.linear_proj.weight").float() * weight).to(cast))
        add(hp + "mixer.q_norm.weight", g("self_attention.q_layernorm.weight").to(cast))
        if cfg.get("kv_share_input_norm", True):
            add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        # the schedule ramp's window: the layer is only partly inserted inside it, so an export there
        # would measure a different model than the arm trained (docs/v4b_plan.md §9). Read from the run's
        # config, so a 100-step ramp (v4c) and a 300-step one (v4b_gate) are both handled.
        ramp = int(m.get("v_block_gate_ramp") or 0)
        ramp_start = int(m.get("v_block_gate_start_iteration") or 0)
        if ramp > 0 and iteration is not None and ramp_start <= iteration < ramp_start + ramp:
            raise ValueError(
                f"layer {i}: refusing to export iter {iteration}: the V layers' schedule ramp runs "
                f"[{ramp_start}, {ramp_start + ramp}), so the export would measure a partially "
                "inserted model, not this arm (docs/v4b_plan.md §9). Export at or after the ramp's end."
            )
        if p + "v_gate.res_gate" in t:
            rho = float(g("v_gate.res_gate").float().reshape(-1)[0])
            gates = cfg.setdefault("kv_share_res_gate", {})
            if str(i) in gates and abs(float(gates[str(i)]) - rho) > 1e-9:
                raise ValueError(f"layer {i}: kv_share_res_gate {gates[str(i)]} != checkpoint's rho {rho}")
            gates[str(i)] = rho
        _sparse_params(t, p, hp, add)
    elif kind == "kvshare" and i in folded:
        # a ckda_branch kvshare attention past its hand-over: q / gate / o / q norm of its own, the keys / values
        # of the source attention layer at run time (cfg kv_share_sources); the branch's output weight folded into
        # o_proj, the layer's input norm
        b = "self_attention.branch."
        q, z = _split_kvshare(g(b + "linear_qkv.weight"), cfg)
        add(hp + "mixer.q_proj.weight", q.to(cast))
        add(hp + "mixer.gate_proj.weight", z.to(cast))
        gamma = float(g("self_attention.branch_mix.gamma").float().reshape(-1)[0])
        weight = 1.0 + scale * gamma if m.get("ckda_branch_crossfade") else scale * gamma
        if p + "self_attention.branch_mix.calib" in t:
            weight *= float(g("self_attention.branch_mix.calib").float().reshape(-1)[0])
        add(hp + "mixer.o_proj.weight", (g(b + "linear_proj.weight").float() * weight).to(cast))
        add(hp + "mixer.q_norm.weight", g(b + "q_layernorm.weight").to(cast))
        add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        for k in [k for k in t if k.startswith(p + "self_attention.layer.")]:  # the weight-0 complex_kda
            t.pop(k)
    elif kind == "kronlstm" and i in folded:
        # a ckda_branch KronLSTM past its hand-over: the branch's layer is the mixer (complex_kda weighted 0),
        # the layer's input norm, the branch's output weight folded into its o_proj
        gamma = float(g("self_attention.branch_mix.gamma").float().reshape(-1)[0])
        weight = 1.0 + scale * gamma if m.get("ckda_branch_crossfade") else scale * gamma
        if p + "self_attention.branch_mix.calib" in t:
            weight *= float(g("self_attention.branch_mix.calib").float().reshape(-1)[0])
        add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        pre = p + "self_attention.branch.layer."
        for k in sorted(k for k in t if k.startswith(pre)):
            w = t.pop(k)
            if k == pre + "o_proj.weight":
                w = w.float() * weight
            add(hp + "mixer.layer." + k[len(pre):], w.to(cast))
        for k in [k for k in t if k.startswith(p + "self_attention.layer.")]:  # the weight-0 complex_kda
            t.pop(k)
    elif kind == "attention":
        q, z, kk, v = _split_attention(g("self_attention.linear_qkv.weight"), cfg)
        for n, w in (("q_proj", q), ("gate_proj", z), ("k_proj", kk), ("v_proj", v)):
            add(hp + f"mixer.{n}.weight", w.to(cast))
        add(hp + "mixer.o_proj.weight", g("self_attention.linear_proj.weight").to(cast))
        add(hp + "mixer.q_norm.weight", g("self_attention.q_layernorm.weight").to(cast))
        add(hp + "mixer.k_norm.weight", g("self_attention.k_layernorm.weight").to(cast))
        add(hp + "input_layernorm.weight", g("self_attention.linear_qkv.layer_norm_weight").to(cast))
        if p + "self_attention.head_temperature" in t:  # attention_head_temperature: one logit scale per head
            add(hp + "mixer.head_temperature", g("self_attention.head_temperature").float())
        _sparse_params(t, p, hp, add)  # page_sparse_selector nsa / csa2 / lsa latent / indexer
    elif kind == "ckda":
        add(hp + "input_layernorm.weight", g("input_layernorm.weight").to(cast))
        pre = p + "self_attention.layer."
        for k in sorted(k for k in t if k.startswith(pre)):
            add(hp + "mixer.layer." + k[len(pre):], t.pop(k).to(cast))
    elif kind == "moe":
        add(hp + "input_layernorm.weight", g("pre_mlp_layernorm.weight").to(cast))
        add(hp + "mixer.gate", g("mlp.router.weight").float())
        if cfg["router_balancing"] == "quantile":
            add(hp + "mixer.qb_beta", g("mlp.router.qb_beta").float())
        else:
            add(hp + "mixer.e_score_correction_bias", g("mlp.router.expert_bias").float())
        experts = routed_experts(t, p, cast, expert_dtype)
        for n in list(experts):
            add(hp + f"mixer.{n}", experts.pop(n))
        if cfg["shared_expert_intermediate_size"]:
            add(hp + "mixer.shared_gate_proj.weight", g("mlp.shared_experts.linear_fc1.weight_w").to(cast))
            add(hp + "mixer.shared_up_proj.weight", g("mlp.shared_experts.linear_fc1.weight_v").to(cast))
            add(hp + "mixer.shared_down_proj.weight", g("mlp.shared_experts.linear_fc2.weight").to(cast))
    elif kind == "mlp":
        # a dense SwiGLU MLP (MLPLayer: TELayerNormColumnParallelLinear fc1 with the fused input norm); the
        # fsdp_dtensor checkpoint stores fc1 split into weight_w (gate) / weight_v (up)
        if p + "mlp.linear_fc1.layer_norm_weight" in t:
            add(hp + "input_layernorm.weight", g("mlp.linear_fc1.layer_norm_weight").to(cast))
        else:
            add(hp + "input_layernorm.weight", g("pre_mlp_layernorm.weight").to(cast))
        if p + "mlp.linear_fc1.weight_w" in t:
            gate, up = g("mlp.linear_fc1.weight_w"), g("mlp.linear_fc1.weight_v")
        else:
            gate, up = g("mlp.linear_fc1.weight").chunk(2, dim=0)
        add(hp + "mixer.gate_proj.weight", gate.to(cast))
        add(hp + "mixer.up_proj.weight", up.to(cast))
        add(hp + "mixer.down_proj.weight", g("mlp.linear_fc2.weight").to(cast))
    else:  # engram: drop the 4096-row alignment padding
        if table:
            rows = sum(cfg["engram_table_sizes"])
            tab = g("table")
            if tab.shape[0] < rows:
                raise ValueError(f"layer {i}: table has {tab.shape[0]} rows < {rows}")
            # host memory: the fp32 table (160 GB for v3 / v4) goes before the cast copy is written
            # (the writer's serialization copies it once more); peak ~385 -> ~240 GB
            cast_table = tab[:rows].to(tcast)
            del tab
            add(hp + "mixer.table", cast_table)
            del cast_table
        for n in ("key_proj.weight", "value_proj.weight", "hidden_norm.weight", "key_norm.weight", "conv1d.weight"):
            add(hp + f"mixer.{n}", g(n).to(cast))
        if cfg["engram_conv_prenorm"]:
            add(hp + "mixer.conv_norm.weight", g("conv_norm.weight").to(cast))
        # engram_branch_gates: streams 1 .. n-1's key projections and norms (stream 0 keeps the names above)
        extra = ("key_proj_extra.", "key_norm_extra.", "hidden_norm_extra.")
        for k in sorted(k for k in t if k[len(p):].startswith(extra)):
            add(hp + "mixer." + k[len(p):], t.pop(k).to(cast))
        for n in ("query_mix", "logit_scale"):  # gate scalars: fp32, as the model applies them
            if p + f"gate_terms.{n}" in t:
                add(hp + f"mixer.gate_terms.{n}", g(f"gate_terms.{n}").float())
        if cfg["engram_sign_hash"]:  # not in the checkpoint: a function of Megatron's fixed seed
            add(hp + "mixer.sign_table", torch.from_numpy(engram_sign_table_np(m)))
        if cfg["engram_token_map"]:
            # the map covers the padded tokenizer vocabulary; ids >= vocab never reach the model
            tmap = np.load(m["engram_token_map"]).astype(np.int64)[: cfg["vocab_size"]]
            add(hp + "mixer.token_map", torch.from_numpy(tmap))
    if t:
        raise KeyError(f"layer {i} ({kind}): unmapped tensors {sorted(t)}")


def convert_mtp(t: dict, cfg: dict, m: dict, add, cast: torch.dtype, tcast: torch.dtype, expert_dtype: str,
                table: bool = True) -> None:
    """Megatron's MTP depths (``mtp.layers.<d>.{enorm, hnorm, eh_proj, final_layernorm}`` and the nested hybrid
    stack ``mtp.layers.<d>.mtp_model_layer.layers.<j>.*``) -> the vLLM drafter's names (models/oellm_ambitious_mtp.py):
    ``mtp.layers.<d>.<norms / eh_proj>`` and ``mtp.layers.<d>.blocks.<j>.<the main model's layer tensor names>``.
    A block converts like a decoder layer of its kind (layer index n + d * blocks + j, n the main layers); sets
    ``mtp_num_layers`` / ``mtp_block_types`` in cfg. The embedding and output head are shared with the main model."""
    kinds = mtp_pattern(m)[1]
    depths = sorted({int(mm.group(1)) for k in t if (mm := re.match(r"mtp\.layers\.(\d+)\.", k))})
    if not kinds or depths != list(range(len(depths))):
        raise KeyError(f"MTP tensors {sorted(t)[:5]} do not match the pattern {m['hybrid_layer_pattern']}")
    base, n, nb = list(cfg["block_types"]), len(cfg["block_types"]), len(kinds)
    cfg["block_types"] = base + kinds * len(depths)  # convert_layer reads a block's kind by its index
    try:
        for d in depths:
            pre = f"mtp.layers.{d}."
            for name in ("enorm.weight", "hnorm.weight", "eh_proj.weight", "final_layernorm.weight"):
                add(pre + name, t.pop(pre + name).to(cast))
            for j in range(nb):
                idx, lp, hp = n + d * nb + j, f"{pre}mtp_model_layer.layers.{j}.", f"model.layers.{n + d * nb + j}."
                lt = {f"decoder.layers.{idx}." + k[len(lp):]: t.pop(k) for k in list(t) if k.startswith(lp)}

                def renamed(name, w, hp=hp, bp=f"{pre}blocks.{j}."):
                    if not name.startswith(hp):
                        raise KeyError(f"MTP block tensor outside its layer: {name}")
                    add(bp + name[len(hp):], w)

                convert_layer(idx, lt, cfg, m, renamed, cast, tcast, expert_dtype, table=table)
    finally:
        cfg["block_types"] = base
    if t:
        raise KeyError(f"unmapped MTP tensors {sorted(t)}")
    cfg["mtp_num_layers"], cfg["mtp_block_types"] = len(depths), kinds
    LOGGER.info("MTP: %d depths of %s", len(depths), kinds)


# the model code an export carries (page_sparse.py / sparse_variants.py: Megatron's, linked into the package)
MODEL_CODE = ("configuration_oellm_ambitious.py", "modeling_oellm_ambitious.py", "mhc_kernels.py", "oellm_kernels.py",
              "sparse_attention.py", "page_sparse.py", "sparse_variants.py")


def finish_export(out_dir: Path, cfg: dict, tokenizer: Path | None, ckpt_dir: Path, config_yaml: Path) -> None:
    """config.json, the model code, the tokenizer and megatron_source.json next to the weights."""
    write_config(out_dir, cfg, tokenizer)
    for f in MODEL_CODE:
        shutil.copyfile((_PKG / f).resolve(), out_dir / f)
    # the reused modules (CKDA wrapper, Engram base, norm, cache) and their config
    for f in ("modeling_oellm_hybrid.py", "configuration_oellm_hybrid.py"):
        shutil.copy2(_HERE / "oellm_hybrid" / f, out_dir / f)
    if tokenizer is not None:
        for name in ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
            if (Path(tokenizer) / name).exists():
                shutil.copy2(Path(tokenizer) / name, out_dir / name)
        # the SFT / pretraining ChatML (Megatron --sft-tokenizer-prompt-format chatml) as the chat template
        if (out_dir / "tokenizer_config.json").exists():
            install_chat_template(out_dir)
    (out_dir / "megatron_source.json").write_text(json.dumps({"checkpoint": str(ckpt_dir), "config": str(config_yaml)}, indent=2) + "\n")


def convert(ckpt_dir: Path, config_yaml: Path, out_dir: Path, tokenizer: Path | None, dtype: str = "bf16",
            engram_table_dtype: str = "bf16", expert_dtype: str = "bf16") -> Path:
    m = megatron_args(config_yaml)
    it = re.search(r"iter_(\d+)", Path(ckpt_dir).name)
    m["_ckpt_iteration"] = int(it.group(1)) if it else None  # ckda_branch folding (branch_fold)
    cast = {"bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
    tcast = {"bf16": torch.bfloat16, "fp32": torch.float32}[engram_table_dtype]
    out_dir = Path(out_dir)
    writer = ShardedSafetensorsWriter(out_dir)
    cfg = None
    mtp = {}
    for i, t in iter_layers(Path(ckpt_dir)):
        if i is None:
            mtp = {k: t.pop(k) for k in list(t) if k.startswith("mtp.")}
            cfg = export_hf_config(m, t["embedding.word_embeddings.weight"].shape[0], dtype, engram_table_dtype, expert_dtype)
            convert_nonlayer(t, cfg, writer.add, cast)
            continue
        convert_layer(i, t, cfg, m, writer.add, cast, tcast, expert_dtype)
        LOGGER.info("layer %d (%s) done", i, cfg["block_types"][i])
    if mtp:
        convert_mtp(mtp, cfg, m, writer.add, cast, tcast, expert_dtype)
    writer.close()
    finish_export(out_dir, cfg, tokenizer, ckpt_dir, config_yaml)
    return out_dir


def _split_attention(qkv: torch.Tensor, cfg: dict):
    """Megatron's gated linear_qkv -> q, gate, k, v (HF keeps the gate as its own projection)."""
    heads, groups, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    if not cfg["attention_output_gate"]:
        raise ValueError("expects the gated attention")
    qz, k, v = split_gated_qkv(qkv, heads, groups, d)
    qz = qz.view(heads, 2 * d, -1)
    return qz[:, :d].reshape(heads * d, -1), qz[:, d:].reshape(heads * d, -1), k, v


def _split_kvshare(w: torch.Tensor, cfg: dict):
    """A kvshare branch's linear_qkv, per query group [q heads | gate heads] (ckda_branch.py), -> q, gate."""
    heads, groups, d = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"]
    if not cfg["attention_output_gate"]:
        raise ValueError("expects the gated attention")
    hpg = heads // groups
    rows = w.view(groups * 2 * hpg, d, -1)
    q = torch.cat([torch.arange(2 * hpg * gi, 2 * hpg * gi + hpg) for gi in range(groups)])
    z = q + hpg
    return rows[q].reshape(heads * d, -1), rows[z].reshape(heads * d, -1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True, help="the run's resolved config-<job>.yaml")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--engram-table-dtype", default="bf16", choices=["bf16", "fp32"])
    p.add_argument("--expert-dtype", default="bf16", choices=["bf16", "fp8"],
                   help="routed experts; fp8 = the run's fsdp_fp8_param_gather tiles (E4M3, 1 x 128 fp32 scales)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    convert(a.ckpt_dir, a.config, a.out_dir, a.tokenizer, a.dtype, a.engram_table_dtype, a.expert_dtype)


if __name__ == "__main__":
    main()
