"""Replay a captured CKDA NaN offline (one GPU) and find the operation that goes non-finite.

Input: a --nan-watch-capture-dir file (nan_capture_r<rank>_f<forward>.pt, Megatron nan_watch.py) whose origin is a
TransformerLayer holding a ComplexKDA mixer as `self_attention`. The capture has the mixer's input
(s, b, h), its kwargs (packed_seq_params with the document boundaries), its gathered parameters and its output.

Steps (all printed, and summarised in --out/summary.json):
1. rebuild the fla ComplexKimiDeltaAttention with the run's settings, load the captured weights, run the
   training kernel (bf16, chunk mode) and compare with the captured output: does the NaN reproduce, from which
   token?
2. the intermediates of that forward (q / k / v after the short convs, the gate log|alpha| and its sign, beta,
   the l2 norms the kernel divides by), each checked for non-finite values and range;
3. around the first non-finite token: its document, the 16-token kernel sub-chunk, the exponent span
   -sum(g) per channel there (the kernel's safe-gate path relies on 16 * |lower_bound| < ~88), beta, |v|;
4. the same document through fla's fp32 naive recurrence (no chunking, no exponent spans): finite there means
   a numerics problem of the chunk kernel, non-finite means the recurrence itself blows up.

    python scripts/korbi/recall_surgery/ckda_nan_replay.py --capture <file> --out <dir> [--kda-backend cudnn]
"""

import argparse
import json
import math
import os

import torch
import torch.nn.functional as F
from einops import rearrange


def first_nonfinite_token(t, token_dim):
    """(first token index with any non-finite value, number of such tokens)."""
    bad = ~torch.isfinite(t)
    rows = bad.movedim(token_dim, 0).reshape(bad.shape[token_dim], -1).any(-1)
    idx = torch.nonzero(rows).flatten()
    return (int(idx[0]) if idx.numel() else None), int(rows.sum())


def stats(name, t, out):
    tf = t.float()
    fin = torch.isfinite(tf)
    entry = {
        "shape": list(t.shape),
        "nonfinite": int((~fin).sum()),
        "absmax": float(tf[fin].abs().max()) if fin.any() else None,
        "min": float(tf[fin].min()) if fin.any() else None,
        "max": float(tf[fin].max()) if fin.any() else None,
    }
    out[name] = entry
    print(f"  {name:<22} {str(tuple(t.shape)):<24} nonfinite {entry['nonfinite']:>10}  "
          f"min {entry['min']}  max {entry['max']}  absmax {entry['absmax']}")
    return entry


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--gate", default="signed_sigmoid2")
    ap.add_argument("--gate-init-style", default="shipped")
    ap.add_argument("--lower-bound", type=float, default=-5.0)
    ap.add_argument("--output-gate", default="linear")
    ap.add_argument("--conv", type=int, default=4)
    ap.add_argument("--norm-eps", type=float, default=1e-5)
    ap.add_argument("--no-neg-eigval", action="store_true")
    ap.add_argument("--xsa", action="store_true")
    ap.add_argument("--kda-backend", choices=["fla", "cudnn"], default="fla",
                    help="chunk kernel of steps 1 and 5 (cudnn: megatron/core/ssm/cudnn_kda.py, as "
                         "--linear-fla-kda-backend cudnn)")
    ap.add_argument("--naive-max-tokens", type=int, default=24576,
                    help="longest document run through the fp32 naive recurrence")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    summary = {"capture": args.capture, "kda_backend": args.kda_backend}
    dev = "cuda"

    from fla.layers.complex_kda_layer import (
        ComplexKimiDeltaAttention, compute_gate, naive_kda_call, running_sign, apply_sign,
    )
    if args.kda_backend == "cudnn":
        from megatron.core.ssm import cudnn_kda

        if not cudnn_kda.is_available():
            raise SystemExit("--kda-backend cudnn needs an sm90 GPU and submodules/cudnn-frontend")
        cudnn_kda.install()

    rec = torch.load(args.capture, mmap=True, weights_only=False)
    print(f"capture: origin {rec['origin']} rank {rec['rank']} forward {rec['forward']}")
    mods = rec["modules"]
    key = next(k for k in mods if k.endswith(".self_attention"))
    entry = mods[key]
    summary["mixer"] = key
    x = entry["args"][0] if entry.get("args") else entry["kwargs"]["hidden_states"]
    psp = entry["kwargs"].get("packed_seq_params") or {}
    cu = psp.get("cu_seqlens_q_padded") if torch.is_tensor(psp.get("cu_seqlens_q_padded")) else psp.get("cu_seqlens_q")
    print(f"mixer input {tuple(x.shape)} {x.dtype}; cu_seqlens {None if cu is None else tuple(cu.shape)}")
    params = {k[len("layer."):]: v for k, v in entry["params"].items() if k.startswith("layer.")}
    print("params:", {k: tuple(v.shape) for k, v in params.items()})

    # the output gate's shape from the captured weights (low-rank g_proj.0 / g_proj.1 vs one full-rank g_proj)
    output_gate = "lowrank" if "g_proj.0.weight" in params else "linear"
    if output_gate != args.output_gate:
        print(f"output gate from the capture: {output_gate} (not --output-gate {args.output_gate})")
    args.output_gate = output_gate
    layer = ComplexKimiDeltaAttention(
        **({"xsa": True} if args.xsa else {}),
        hidden_size=args.hidden, num_heads=args.heads, head_dim=args.head_dim,
        allow_neg_eigval=not args.no_neg_eigval, gate=args.gate, gate_init_style=args.gate_init_style,
        lower_bound=args.lower_bound, output_gate=args.output_gate, drop_silu=True,
        conv_size=args.conv, norm_eps=args.norm_eps, layer_idx=0,
    )
    missing, unexpected = layer.load_state_dict(params, strict=False)
    print(f"load_state_dict: missing {missing} unexpected {unexpected}")
    summary["missing"], summary["unexpected"] = list(missing), list(unexpected)
    if missing or unexpected:
        raise SystemExit("the rebuilt layer does not match the captured weights: fix the layer settings")
    layer = layer.to(dev)
    for name, p in layer.named_parameters():  # the captured dtypes (bf16 as the forward saw them)
        p.data = p.data.to(params[name].dtype) if name in params else p.data.to(torch.bfloat16)
    layer.eval()

    xb = x.to(dev).transpose(0, 1).contiguous()  # (b, s, h)
    cu_d = cu.to(dev, torch.int32).flatten() if cu is not None else None
    T = xb.shape[1]

    print("\n1. training kernel replay")
    with torch.no_grad():
        y = layer(xb, cu_seqlens=cu_d)[0]
    t_rep, n_rep = first_nonfinite_token(y, token_dim=1)
    cap_out = entry.get("output")
    cap_out = cap_out[0] if isinstance(cap_out, (tuple, list)) else cap_out
    t_cap, n_cap = first_nonfinite_token(cap_out, token_dim=0) if torch.is_tensor(cap_out) else (None, None)
    both = torch.isfinite(y[0].float()) & torch.isfinite(cap_out.to(dev).transpose(0, 1)[0].float()) \
        if torch.is_tensor(cap_out) else None
    diff = float((y[0].float() - cap_out.to(dev).transpose(0, 1)[0].float())[both].abs().max()) if both is not None and both.any() else None
    ref_max = float(cap_out.float()[torch.isfinite(cap_out.float())].abs().max()) if torch.is_tensor(cap_out) else None
    print(f"  replay: first non-finite token {t_rep} ({n_rep} tokens); captured: {t_cap} ({n_cap}); "
          f"max |diff| on finite tokens {diff} (captured |y| max {ref_max})")
    summary["replay"] = {"first_bad_token": t_rep, "bad_tokens": n_rep, "captured_first_bad": t_cap,
                         "captured_bad_tokens": n_cap, "max_abs_diff_finite": diff}

    print("\n2. intermediates (non-fused path, same parameters)")
    inter = {}
    with torch.no_grad():
        q, _ = layer.q_conv1d(x=layer.q_proj(xb), cu_seqlens=cu_d)
        k, _ = layer.k_conv1d(x=layer.k_proj(xb), cu_seqlens=cu_d)
        v, _ = layer.v_conv1d(x=layer.v_proj(xb), cu_seqlens=cu_d)
        g_raw = layer.f_proj(xb)
        beta = layer.b_proj(xb)
        q, k = (rearrange(t, "... (h d) -> ... h d", d=layer.head_k_dim) for t in (q, k))
        g_raw = rearrange(g_raw, "... (h d) -> ... h d", d=layer.head_k_dim)
        v = rearrange(v, "... (h d) -> ... h d", d=layer.head_v_dim)
        sign, g = compute_gate(layer.gate, g_raw, layer.A_log, layer.dt_bias, layer.lower_bound)
        for name, t in (("x", xb), ("q", q), ("k", k), ("v", v), ("g_raw (f_proj)", g_raw), ("g = log|alpha|", g),
                        ("beta (pre-sigmoid)", beta)):
            stats(name, t, inter)
        qn, kn = q.float().norm(dim=-1), k.float().norm(dim=-1)
        stats("|q| per head", qn, inter)
        stats("|k| per head", kn, inter)
        stats("A_log", layer.A_log, inter)
        stats("dt_bias", layer.dt_bias, inter)
    summary["intermediates"] = inter
    near_lb = (g.float() <= args.lower_bound + 0.05)
    print(f"  g within 0.05 of lower_bound {args.lower_bound}: {float(near_lb.float().mean()):.4%} of entries")
    per_head_lb = near_lb.float().mean(dim=(0, 1, 3)).tolist()
    print("  per head:", [f"{v:.3%}" for v in per_head_lb])
    summary["g_near_lower_bound_frac"] = float(near_lb.float().mean())
    summary["g_near_lower_bound_per_head"] = per_head_lb

    print("\n5. candidate counter-measures on the same input (kernel path): NaN gone? output change?")
    trials = {}
    base_y = y
    orig_lb, orig_off = layer.lower_bound, getattr(layer, "forget_offset", 0.0)
    orig_b = layer.b_proj.forward

    def run_trial(name, setup, teardown):
        setup()
        try:
            with torch.no_grad():
                yt = layer(xb, cu_seqlens=cu_d)[0]
            t_bad, n_bad = first_nonfinite_token(yt, token_dim=1)
            fin = torch.isfinite(yt[0].float()) & torch.isfinite(base_y[0].float())
            rel = (float((yt[0].float() - base_y[0].float())[fin].norm() / base_y[0].float()[fin].norm())
                   if fin.any() else None)
            trials[name] = {"first_bad_token": t_bad, "bad_tokens": n_bad, "rel_change_on_finite": rel}
            print(f"  {name:<34} first non-finite {t_bad} ({n_bad} tokens)  rel. output change {rel}")
        except Exception as err:
            trials[name] = {"error": repr(err)}
            print(f"  {name:<34} ERROR {err!r}")
        finally:
            teardown()

    def set_attr(attr, value):
        return lambda: setattr(layer, attr, value)

    for off in (1e-4, 1e-3, 1e-2):  # |alpha| <= exp(-off): strictly contractive
        run_trial(f"forget_offset {off:g}", set_attr("forget_offset", off), set_attr("forget_offset", orig_off))
    for cap in (1.98, 1.9):  # beta = 2 sigmoid(b) <= cap: no exact reflection
        lim = math.log((cap / 2) / (1 - cap / 2))
        run_trial(f"beta cap {cap}",
                  lambda lim=lim: setattr(layer.b_proj, "forward", lambda t, lim=lim: orig_b(t).clamp(max=lim)),
                  lambda: setattr(layer.b_proj, "forward", orig_b))
    for lb in (-4.0, -6.0):  # the forgetting-side clamp
        run_trial(f"lower_bound {lb:g}", set_attr("lower_bound", lb), set_attr("lower_bound", orig_lb))
    summary["trials"] = trials

    if t_rep is None:
        print("\nno non-finite output in the replay: stop here")
        json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
        return

    print(f"\n3. around the first non-finite token {t_rep}")
    bounds = [0, T] if cu_d is None else cu_d.tolist()
    seg = next(i for i in range(len(bounds) - 1) if bounds[i] <= t_rep < bounds[i + 1])
    s0, s1 = bounds[seg], bounds[seg + 1]
    off = t_rep - s0
    sub0 = s0 + (off // 16) * 16
    ch0 = s0 + (off // 64) * 64
    print(f"  document {seg}: tokens [{s0}, {s1}) (length {s1 - s0}); offset {off}; "
          f"16-sub-chunk [{sub0}, {sub0 + 16}); 64-chunk [{ch0}, {ch0 + 64})")
    win = {}
    with torch.no_grad():
        gs = g[0, sub0:sub0 + 16].float()          # (16, H, K)
        span16 = (-gs.sum(0))                      # per (H, K)
        gc = g[0, ch0:ch0 + 64].float()
        span64 = (-gc.sum(0))
        win["span16_max"] = float(span16.max())
        win["span64_max"] = float(span64.max())
        hk = torch.nonzero(span16 == span16.max())[0].tolist()
        win["span16_argmax_head_dim"] = hk
        bt = torch.sigmoid(beta[0, sub0:sub0 + 16].float()) * (1.0 if args.no_neg_eigval else 2.0)
        win["beta_window_min_max"] = [float(bt.min()), float(bt.max())]
        win["v_window_absmax"] = float(v[0, sub0:sub0 + 16].float().abs().max())
        win["k_norm_window_min"] = float(kn[0, sub0:sub0 + 16].min())
        win["q_norm_window_min"] = float(qn[0, sub0:sub0 + 16].min())
        win["first_bad_heads"] = torch.nonzero(
            (~torch.isfinite(y[0, t_rep].float())).view(args.heads, -1).any(-1)).flatten().tolist()
    for k_, v_ in win.items():
        print(f"  {k_}: {v_}")
    print(f"  (the safe-gate kernel path assumes span16 <= 16*|lower_bound| = {16 * abs(args.lower_bound):.0f}, "
          f"fp32 exp overflows past ~88)")
    summary["window"] = win

    print("\n4. the document through the fp32 naive recurrence")
    L = s1 - s0
    if L > args.naive_max_tokens:
        print(f"  document length {L} > --naive-max-tokens {args.naive_max_tokens}: running its last "
              f"{args.naive_max_tokens} tokens before {t_rep + 1}")
        s0n = max(s0, t_rep + 1 - args.naive_max_tokens)
    else:
        s0n = s0
    e = min(s1, t_rep + 64)
    with torch.no_grad():
        qd, kd, vd = q[:, s0n:e].float(), k[:, s0n:e].float(), v[:, s0n:e].float()
        gd, bd = g[:, s0n:e].float(), beta[:, s0n:e].float()
        if sign is not None:
            P = running_sign(sign[:, s0n:e])
            qd, kd = apply_sign(qd, P), apply_sign(kd, P)
        qd = F.normalize(qd, dim=-1, eps=1e-6)
        kd = F.normalize(kd, dim=-1, eps=1e-6)
        bt = torch.sigmoid(bd) * (1.0 if args.no_neg_eigval else 2.0)
        o_ref, _ = naive_kda_call(qd, kd, vd, gd, bt, scale=args.head_dim ** -0.5, chunkwise=False)
    t_ref, n_ref = first_nonfinite_token(o_ref, token_dim=1)
    print(f"  fp32 naive recurrence over [{s0n}, {e}): first non-finite token "
          f"{None if t_ref is None else s0n + t_ref} ({n_ref} tokens); |o| max "
          f"{float(o_ref[torch.isfinite(o_ref)].abs().max()) if torch.isfinite(o_ref).any() else None}")
    summary["naive_fp32"] = {"range": [s0n, e], "first_bad_token": None if t_ref is None else s0n + t_ref,
                             "bad_tokens": n_ref}
    verdict = ("the chunk KERNEL produces the non-finite value (the fp32 recurrence stays finite): a numerics "
               "problem of the kernel path" if t_ref is None else
               "the recurrence itself goes non-finite in fp32: the state blows up (parameters / inputs)")
    print(f"\nverdict: {verdict}")
    summary["verdict"] = verdict
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
