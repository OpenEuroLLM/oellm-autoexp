"""Replay a kda_check capture (megatron/core/ssm/kda_check.py, kda_<fwd|bwd>_it<i>_l<layer>_r<rank>_<n>.pt) on one H100.

1. fla's chunk kernels and cuDNN's (megatron/core/ssm/cudnn_kda.py) on the captured inputs + upstream gradient:
   non-finite? absolute maxima? (the captured call ran with one of them)
2. the document of the first bad token through an fp32 token-by-token recurrence (no chunking): finite? state norm?
3. that token's 64-token chunk: the chunked kernels' within-chunk inverse T = (I + tril(beta K K^T decay, -1))^-1 in
   fp64 (its largest entry; beta ~ 2 with near-identical keys makes it grow like 2^n), beta, the cosine of
   consecutive keys, the decay.

    python scripts/korbi/hybrid_speed/kda_check_replay.py <capture.pt> [--out summary.json] [--naive-max 16384]
"""

import argparse
import json

import torch
import torch.nn.functional as F


def bad_rows(t):
    x = t[0] if t.dim() >= 3 and t.shape[0] == 1 else t
    rows = (~torch.isfinite(x.float())).reshape(x.shape[0], -1).any(-1)
    idx = torch.nonzero(rows).flatten()
    return (int(idx[0]) if idx.numel() else None), int(rows.sum())


def amax(t):
    t = t.float()
    f = torch.isfinite(t)
    return float(t[f].abs().max()) if f.any() else None


def run(fn, inp, kw, do):
    leaf = {k: v.detach().clone().requires_grad_(v.is_floating_point()) for k, v in inp.items()}
    o, _ = fn(q=leaf["q"], k=leaf["k"], v=leaf["v"], g=leaf["g"], beta=leaf["beta"], **kw)
    res = {"o": o.detach()}
    if do is not None:
        names = ["q", "k", "v", "g", "beta"]
        grads = torch.autograd.grad(o, [leaf[n] for n in names], do)
        res.update({"d" + n: gr for n, gr in zip(names, grads)})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--out", default=None)
    ap.add_argument("--naive-max", type=int, default=16384, help="longest stretch of the fp32 recurrence")
    args = ap.parse_args()
    from fla.ops.kda import chunk_kda as fla_chunk_kda
    from fla.ops.kda.gauge import kda_sign_cumprod

    from megatron.core.ssm import cudnn_kda

    rec = torch.load(args.capture, weights_only=False)
    dev = "cuda"
    inp = {k: v.to(dev) for k, v in rec["inputs"].items()}
    kw = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in rec["kwargs"].items()}
    do = rec.get("do")
    do = do.to(dev) if do is not None else None
    print(f"{args.capture}: {rec['kind']} iteration {rec['iteration']} layer {rec['layer']} rank {rec['rank']}")
    print(f"  in the run: {rec['hits']}")
    summary = {"capture": args.capture, "kind": rec["kind"], "iteration": rec["iteration"], "layer": rec["layer"],
               "hits": rec["hits"]}

    print("\n1. the chunk kernels on the captured call")
    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    backends = {"fla": fla_chunk_kda}
    if cudnn_kda.is_available():
        backends["cudnn"] = cudnn_kda.chunk_kda
    out = {}
    for name, fn in backends.items():
        try:
            out[name] = res = run(fn, inp, kw, do)
            print(f"  {name:<6} " + "  ".join(f"{k}: bad {bad_rows(v)} max {amax(v):.4g}" if amax(v) is not None
                                             else f"{k}: bad {bad_rows(v)}" for k, v in res.items()))
            summary[name] = {k: {"bad": bad_rows(v), "absmax": amax(v)} for k, v in res.items()}
        except Exception as err:  # noqa: BLE001
            print(f"  {name:<6} ERROR {err!r}")
            summary[name] = {"error": repr(err)}

    t0 = min((h[1][0] for h in rec["hits"].values() if h[1][0] is not None), default=None)
    doc_start = rec.get("document", (0, None))[0]  # the capture holds the flagged document only
    if t0 is not None:
        t0 -= doc_start
        print(f"  (document [{doc_start}, {rec.get('document', (0, None))[1]}) of the row; token indices below are "
              f"relative to its start)")
    cu = kw.get("cu_seqlens")
    T = inp["q"].shape[1]
    bounds = cu.tolist() if cu is not None else [0, T]
    if t0 is None:
        print("no token located: stop")
        return
    d = next(i for i in range(len(bounds) - 1) if bounds[i] <= t0 < bounds[i + 1])
    s0, s1 = bounds[d], bounds[d + 1]
    print(f"\n2. document {d} [{s0}, {s1}) length {s1 - s0}; first flagged token {t0} (offset {t0 - s0})")
    q, k, v, g, beta = (inp[n][0] for n in ("q", "k", "v", "g", "beta"))
    sign = kw.get("sign")
    H, D = q.shape[1], q.shape[2]
    beta_s = torch.sigmoid(beta.float()) * (2.0 if kw.get("allow_neg_eigval") else 1.0)
    p = None
    if sign is not None:
        p = kda_sign_cumprod(sign, cu)[0].float() if cu is not None else kda_sign_cumprod(sign, None)[0].float()
    qg = q.float() * (p if p is not None else 1.0)
    kg = k.float() * (p if p is not None else 1.0)
    qn, kn = F.normalize(qg, dim=-1, eps=1e-6), F.normalize(kg, dim=-1, eps=1e-6)
    a = max(s0, t0 + 1 - args.naive_max)
    e = min(s1, t0 + 64)
    S = torch.zeros(H, D, D, device=dev, dtype=torch.float32)  # [H, K, V]
    smax, o_bad, scale = 0.0, None, kw.get("scale") or D ** -0.5
    for t in range(a, e):
        S = S * torch.exp(g[t].float()).unsqueeze(-1)
        kt, vt, bt = kn[t], v[t].float(), beta_s[t]
        S = S + bt[:, None, None] * kt.unsqueeze(-1) * (vt - torch.einsum("hk,hkv->hv", kt, S)).unsqueeze(1)
        ot = torch.einsum("hk,hkv->hv", qn[t] * scale, S)
        smax = max(smax, float(S.norm(dim=(1, 2)).max()))
        if o_bad is None and not bool(torch.isfinite(ot).all()):
            o_bad = t
    print(f"  fp32 recurrence over [{a}, {e}){' (from a zero state, not the document start)' if a > s0 else ''}: "
          f"first non-finite output {o_bad}; largest state norm {smax:.4g}")
    summary["fp32_recurrence"] = {"range": [a, e], "first_bad": o_bad, "state_norm_max": smax}

    c0 = s0 + ((t0 - s0) // 64) * 64
    c1 = min(c0 + 64, s1)
    print(f"\n3. chunk [{c0}, {c1})")
    Kc, Bc, Gc = kn[c0:c1].double(), beta_s[c0:c1].double(), g[c0:c1].double().cumsum(0)  # [L,H,D], [L,H], [L,H,D]
    tmax, worst = 0.0, None
    for h in range(H):
        kd = Kc[:, h] * torch.exp(Gc[:, h])          # k_i * exp(G_i)
        ku = Kc[:, h] * torch.exp(-Gc[:, h])         # k_j * exp(-G_j)
        A = torch.tril(Bc[:, h, None] * (kd @ ku.T), -1)
        Tm = torch.linalg.solve_triangular(torch.eye(c1 - c0, dtype=A.dtype, device=dev) + A,
                                           torch.eye(c1 - c0, dtype=A.dtype, device=dev), upper=False,
                                           unitriangular=True)
        m = float(Tm.abs().max())
        if m > tmax:
            tmax, worst = m, h
    cos = (kn[c0 + 1:c1] * kn[c0:c1 - 1]).sum(-1)  # [L-1, H]
    win = {"T_absmax": tmax, "T_worst_head": worst,
           "beta_min_max": [float(beta_s[c0:c1].min()), float(beta_s[c0:c1].max())],
           "beta_gt_1.9_frac": float((beta_s[c0:c1] > 1.9).float().mean()),
           "cos_consecutive_k_max": float(cos.max()), "cos_gt_0.99_frac": float((cos > 0.99).float().mean()),
           "g_min_max": [float(g[c0:c1].min()), float(g[c0:c1].max())],
           "decay_span_max": float((-g[c0:c1].float().sum(0)).max()),
           "v_absmax": float(v[c0:c1].float().abs().max())}
    if worst is not None:
        win["worst_head_beta_mean"] = float(beta_s[c0:c1, worst].mean())
        win["worst_head_cos_mean"] = float(cos[:, worst].mean())
    for k_, v_ in win.items():
        print(f"  {k_}: {v_}")
    summary["chunk"] = win
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
