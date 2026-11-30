"""Where does fla's chunked KDA forward blow up on a kda_check capture, and which input regime causes it?

1. fla's chunk_kda_fwd on the captured call (inference mode: its intermediates) -> the first 64-token chunk whose
   output leaves the plausible range.
2. the exact recurrence in fp64 from the document start: chunk-start states vs fla's h (state propagation across
   chunks) and the output inside the first bad chunk (intra-chunk part).
3. the magnitudes of fla's intra-chunk quantities (Akk, Aqk, w, u, v_new, qg, kg) in the chunks around it.
4. trials, one change each (g floor -4 / -3, beta cap 1.98 / 1.9, safe_gate flipped, chunk size 32), each against
   the fp32 recurrence of the same changed inputs over the bad window.

    python scripts/korbi/hybrid_speed/kda_explosion_analysis.py <capture.pt> [--out summary.json]
"""

import argparse
import json

import torch
import torch.nn.functional as F


def recurrence(qn, kn, v, g, beta, scale, t_end, dtype, keep=()):
    """Token-by-token KDA from a zero state over [0, t_end): outputs [t_end, H, V] and the states at ``keep``."""
    H, D = qn.shape[1], qn.shape[2]
    S = torch.zeros(H, D, v.shape[-1], dtype=dtype, device=qn.device)
    o = torch.empty(t_end, H, v.shape[-1], dtype=dtype, device=qn.device)
    states = {}
    keep = set(keep)
    for t in range(t_end):
        if t in keep:
            states[t] = S.clone()
        S = S * torch.exp(g[t].to(dtype)).unsqueeze(-1)
        kt = kn[t].to(dtype)
        S = S + beta[t].to(dtype)[:, None, None] * kt.unsqueeze(-1) * (
            v[t].to(dtype) - torch.einsum("hk,hkv->hv", kt, S)).unsqueeze(1)
        o[t] = torch.einsum("hk,hkv->hv", qn[t].to(dtype) * scale, S)
    return o, states


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bad", type=float, default=1e3, help="|o| above this counts as exploded")
    args = ap.parse_args()
    from fla.ops.kda import chunk_kda
    from fla.ops.kda.chunk_fwd import chunk_kda_fwd
    from fla.ops.kda.gauge import kda_sign_cumprod
    from fla.ops.utils.index import prepare_chunk_indices

    rec = torch.load(args.capture, weights_only=False, mmap=True)
    dev = "cuda"
    inp = {k: v.to(dev) for k, v in rec["inputs"].items()}
    kw = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in rec["kwargs"].items()}
    summary = {"capture": args.capture, "layer": rec["layer"], "iteration": rec["iteration"], "hits": rec["hits"],
               "kwargs": {k: v for k, v in kw.items() if not torch.is_tensor(v)}}
    print(f"{args.capture}: layer {rec['layer']} iteration {rec['iteration']}; {rec['hits']}")
    print("kwargs:", summary["kwargs"])
    cu = kw.get("cu_seqlens")
    q, k, v, g, beta_raw = (inp[n] for n in ("q", "k", "v", "g", "beta"))
    sign = kw.get("sign")
    T, H, D = q.shape[1], q.shape[2], q.shape[3]
    scale = kw.get("scale") or D ** -0.5
    bscale = 2.0 if kw.get("allow_neg_eigval") else 1.0
    assert cu is None or cu.numel() == 2, "expects a single-document capture"

    # the layer's preprocessing (ChunkKDAFunction): sign gauge, l2norm, beta sigmoid
    p = kda_sign_cumprod(sign, cu.long() if cu is not None else None).float() if sign is not None else None
    qg_, kg_ = (q.float() * p, k.float() * p) if p is not None else (q.float(), k.float())
    qn, kn = F.normalize(qg_, dim=-1, eps=1e-6), F.normalize(kg_, dim=-1, eps=1e-6)
    beta = torch.sigmoid(beta_raw.float()) * bscale

    def fla_fwd(gg, bb, safe_gate, chunk_size=64):
        ci = prepare_chunk_indices(cu.long(), chunk_size) if cu is not None else None
        with torch.inference_mode():
            return chunk_kda_fwd(q=qn.to(q.dtype), k=kn.to(k.dtype), v=v, g=gg.float(), beta=bb.float(), scale=scale,
                                 initial_state=None, output_final_state=False, cu_seqlens=cu.long() if cu is not None else None,
                                 chunk_indices=ci, chunk_size=chunk_size, safe_gate=safe_gate,
                                 lower_bound=kw.get("lower_bound"), return_intermediate_states=True,
                                 state_v_first=kw.get("state_v_first", False))

    safe = bool(kw.get("safe_gate", False))
    o, _, g_cs, Aqk, Akk, w, u, qgi, kgi, v_new, h, _ = fla_fwd(g, beta, safe)
    o0 = o[0].float()
    amax_t = o0.abs().flatten(1).amax(1)
    bad = torch.nonzero(~torch.isfinite(amax_t) | (amax_t > args.bad)).flatten()
    t_bad = int(bad[0]) if bad.numel() else None
    print(f"\n1. fla (safe_gate={safe}): |o| max {float(amax_t[torch.isfinite(amax_t)].max()):.4g}; first token with "
          f"|o| > {args.bad:g}: {t_bad} ({bad.numel()} tokens)")
    summary["fla_first_bad"] = t_bad
    if t_bad is None:
        print("nothing exploded: stop")
        return
    c = t_bad // 64
    print(f"   first bad chunk {c} (tokens [{c * 64}, {c * 64 + 64}))")

    # 2. exact recurrence (fp64) to the end of the bad chunk; states at chunk starts
    t_end = min(T, (c + 2) * 64)
    starts = [j * 64 for j in range(c + 2) if j * 64 < t_end]
    o_ref, S_ref = recurrence(qn[0], kn[0], v[0], g[0], beta[0], scale, t_end, torch.float64, keep=starts)
    print(f"\n2. fp64 recurrence over [0, {t_end}): |o| max {float(o_ref.abs().max()):.4g}; finite "
          f"{bool(torch.isfinite(o_ref).all())}")
    hs = h[0] if h.dim() == 5 else h  # [NT, H, K, V] (or V-first)
    v_first = kw.get("state_v_first", False)
    rows = []
    for j in range(max(0, c - 4), min(c + 2, hs.shape[0])):
        hj = hs[j].double()
        if v_first:
            hj = hj.transpose(-1, -2)
        ref = S_ref[j * 64]
        err = float((hj - ref).norm() / ref.norm().clamp_min(1e-30))
        rows.append((j, float(ref.norm()), float(hj.norm()) if torch.isfinite(hj).all() else float("inf"), err))
        print(f"   chunk {j} start: |S_ref| {rows[-1][1]:.4g}  |h_fla| {rows[-1][2]:.4g}  rel err {err:.3g}")
    summary["states"] = rows
    oc = o0[c * 64:(c + 1) * 64].double()
    rc = o_ref[c * 64:(c + 1) * 64]
    print(f"   chunk {c} output: |o_ref| max {float(rc.abs().max()):.4g}, |o_fla| max {float(oc.abs().max()):.4g}")

    # 3. intra-chunk magnitudes around the bad chunk
    def chunk_amax(x, j, axis=1):
        return float(x[0, j * 64:(j + 1) * 64].float().abs().max()) if x is not None else None

    print("\n3. intra-chunk magnitudes (|max| per chunk)")
    names = {"g_cumsum(log2)": g_cs, "Akk": Akk, "Aqk": Aqk, "w": w, "u": u, "v_new": v_new, "qg": qgi, "kg": kgi}
    summary["intra"] = {}
    for j in range(max(0, c - 2), min(c + 2, (T + 63) // 64)):
        line = {n: chunk_amax(x, j) for n, x in names.items() if x is not None}
        summary["intra"][j] = line
        print(f"   chunk {j}: " + "  ".join(f"{n} {val:.3g}" for n, val in line.items()))

    # 4. trials on the bad window: fla vs the fp32 recurrence of the same inputs
    print("\n4. trials (fla vs the fp32 recurrence of the same inputs, tokens < end of the bad chunk + 64)")
    trials = {
        "as captured": (g[0], beta[0], safe, 64),
        "g floor -4": (g[0].clamp(min=-4.0), beta[0], safe, 64),
        "g floor -3": (g[0].clamp(min=-3.0), beta[0], safe, 64),
        "beta cap 1.98": (g[0], beta[0].clamp(max=1.98), safe, 64),
        "beta cap 1.9": (g[0], beta[0].clamp(max=1.9), safe, 64),
        f"safe_gate {not safe}": (g[0], beta[0], not safe, 64),
        "chunk 32": (g[0], beta[0], safe, 32),
    }
    summary["trials"] = {}
    for name, (gg, bb, sg, cs) in trials.items():
        try:
            ot = fla_fwd(gg[None], bb[None], sg, cs)[0][0, :t_end].float()
            ref, _ = recurrence(qn[0], kn[0], v[0], gg, bb, scale, t_end, torch.float32)
            fin = torch.isfinite(ot)
            err = float((ot - ref)[fin].norm() / ref.norm()) if fin.all() else float("inf")
            res = {"fla_absmax": float(ot[fin].abs().max()) if fin.any() else None, "ref_absmax": float(ref.abs().max()),
                   "rel_err": err}
        except Exception as e:  # noqa: BLE001
            res = {"error": repr(e)}
        summary["trials"][name] = res
        print(f"   {name:<16} {res}")
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
