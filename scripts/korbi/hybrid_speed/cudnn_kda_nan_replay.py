"""Replay a --linear-fla-kda-check-dir dump (megatron/core/ssm/cudnn_kda.py, cudnn_kda_<fwd|bwd>_r<rank>_<n>.pt) on one
H100: the cuDNN kernel again on the saved operands (deterministic?), fla's chunk kernels on the same operands (finite
there?), and the inputs around the first non-finite token (document, 64-token chunk, decay span, beta, |v|).

    python scripts/korbi/hybrid_speed/cudnn_kda_nan_replay.py <dump.pt> [--out summary.json]
"""

import argparse
import json

import torch


def first_bad(t):
    rows = (~torch.isfinite(t.float())).reshape(t.shape[0], -1).any(-1)
    idx = torch.nonzero(rows).flatten()
    return (int(idx[0]) if idx.numel() else None), int(rows.sum())


def rel(a, b, mask_rows=None):
    a, b = a.float(), b.float()
    fin = torch.isfinite(a) & torch.isfinite(b)
    return float((a - b)[fin].norm() / b[fin].norm().clamp_min(1e-12)) if fin.any() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from megatron.core.ssm import cudnn_kda
    from fla.ops.kda import chunk_kda

    rec = torch.load(args.dump, weights_only=False)
    ops = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in rec["operands"].items()}
    print(f"{args.dump}: {rec['kind']} rank {rec['rank']}; non-finite in the run {rec['first_bad']}; document {rec['doc']}")
    summary = {"dump": args.dump, "kind": rec["kind"], "run_first_bad": rec["first_bad"], "doc": rec["doc"]}
    q, k, v, g, beta, cu = ops["q"], ops["k"], ops["v"], ops["g"], ops["beta"], ops["cu_seqlens"]
    scale, init = ops["scale"], ops.get("initial_state")
    T, H, D = q.shape

    print("\n1. cuDNN again on the saved operands")
    o_c, fs_c = cudnn_kda.kda_fwd(q, k, v, g, beta, cu, scale, init)
    print(f"  fwd: o first non-finite {first_bad(o_c)}; final state finite {bool(torch.isfinite(fs_c).all())}")
    summary["cudnn_fwd"] = {"o": first_bad(o_c)}
    if rec["kind"] == "bwd":
        outs = cudnn_kda.kda_bwd(ops["do"], q, k, v, g, beta, cu, scale, init, ops.get("d_final_state"))
        names = ["dq", "dk", "dv", "dg", "dbeta"]
        summary["cudnn_bwd"] = {}
        for n, t in zip(names, outs):
            same = None
            if n in rec["outputs"]:
                r = rec["outputs"][n].cuda()
                same = bool(torch.equal(torch.nan_to_num(t, 7.0), torch.nan_to_num(r, 7.0)))
            print(f"  bwd {n:<6} first non-finite {first_bad(t)}; bitwise as in the run: {same}")
            summary["cudnn_bwd"][n] = {"first_bad": first_bad(t), "same_as_run": same}

    print("\n2. fla's chunk kernels on the same operands (q / k normalized, g = log-decay, beta post-sigmoid)")
    leaf = [x.detach().clone().unsqueeze(0).requires_grad_(True) for x in (q, k, v, g, beta)]
    o_f, _ = chunk_kda(q=leaf[0], k=leaf[1], v=leaf[2], g=leaf[3], beta=leaf[4], scale=scale,
                       initial_state=None if init is None else init.clone(), output_final_state=False,
                       use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                       allow_neg_eigval=False, state_v_first=True, cu_seqlens=cu.long())  # beta: already scaled
    print(f"  fwd: o first non-finite {first_bad(o_f[0])}; rel. diff to cuDNN (finite) {rel(o_c, o_f[0])}")
    summary["fla_fwd"] = {"o": first_bad(o_f[0]), "rel_vs_cudnn": rel(o_c, o_f[0])}
    if rec["kind"] == "bwd":
        grads = torch.autograd.grad(o_f, leaf, ops["do"].unsqueeze(0))
        summary["fla_bwd"] = {}
        for n, gf, gc in zip(names, grads, outs):
            print(f"  bwd {n:<6} first non-finite {first_bad(gf[0])}; rel. diff to cuDNN (finite) {rel(gc, gf[0])}")
            summary["fla_bwd"][n] = {"first_bad": first_bad(gf[0]), "rel_vs_cudnn": rel(gc, gf[0])}

    t0 = min(v_[0] for v_ in rec["first_bad"].values())
    bounds = cu.tolist()
    d = next(i for i in range(len(bounds) - 1) if bounds[i] <= t0 < bounds[i + 1])
    s0, s1 = bounds[d], bounds[d + 1]
    c0 = s0 + ((t0 - s0) // 64) * 64
    print(f"\n3. around token {t0}: document {d} [{s0}, {s1}) length {s1 - s0}, offset {t0 - s0}; "
          f"64-chunk [{c0}, {c0 + 64})")
    win = {}
    gc_ = g[c0:c0 + 64].float()
    win["g_min"] = float(gc_.min())
    win["g_max"] = float(gc_.max())
    win["span64_max"] = float((-gc_.sum(0)).max())
    win["span64_within_doc"] = float((-g[max(c0, s0):min(c0 + 64, s1)].float().sum(0)).max())
    win["beta_min_max"] = [float(beta[c0:c0 + 64].min()), float(beta[c0:c0 + 64].max())]
    win["v_absmax"] = float(v[c0:c0 + 64].float().abs().max())
    win["q_norm_min_max"] = [float(q[c0:c0 + 64].float().norm(dim=-1).min()), float(q[c0:c0 + 64].float().norm(dim=-1).max())]
    win["k_norm_min_max"] = [float(k[c0:c0 + 64].float().norm(dim=-1).min()), float(k[c0:c0 + 64].float().norm(dim=-1).max())]
    if rec["kind"] == "bwd":
        win["do_absmax"] = float(ops["do"][c0:c0 + 64].float().abs().max())
        win["do_absmax_all"] = float(ops["do"].float().abs().max())
    win["g_min_all"] = float(g.min())
    win["span64_max_all"] = float((-g[: (T // 64) * 64].float().view(-1, 64, H, D).sum(1)).max())
    for k_, v_ in win.items():
        print(f"  {k_}: {v_}")
    summary["window"] = win
    if args.out:
        json.dump(summary, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
