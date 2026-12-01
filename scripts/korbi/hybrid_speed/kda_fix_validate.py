"""The CKDA NaN fixes on real kda_check captures (one H100): each captured call through fla and cuDNN, as run
(in-kernel l2norm), with --linear-fla-kda-exact-key-norm, and (fla) + --linear-fla-kda-akk-fp32, against the
fp64 token-by-token recurrence with exact unit keys up to the first exploding token + 1 chunk. Per head relative
error; the exploding heads separately.

    python scripts/korbi/hybrid_speed/kda_fix_validate.py <capture.pt> [<capture.pt> ...]
"""

import sys

import torch
import torch.nn.functional as F


def main(paths):
    from fla.ops.kda import chunk_kda as fla_chunk_kda
    from fla.ops.kda.akk_precision import set_akk_dtype
    from fla.ops.kda.gauge import kda_sign_cumprod

    from megatron.core.ssm import cudnn_kda, kda_exact_norm

    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    for path in paths:
        rec = torch.load(path, weights_only=False, mmap=True)
        inp = {n: rec["inputs"][n].cuda() for n in ("q", "k", "v", "g", "beta")}
        kw = {k_: (v_.cuda() if torch.is_tensor(v_) else v_) for k_, v_ in rec["kwargs"].items()}
        q, k, v, g, b = (inp[n] for n in ("q", "k", "v", "g", "beta"))
        cu = kw["cu_seqlens"].long()
        H, D = q.shape[2], q.shape[3]
        t_bad = min(h[1][0] for h in rec["hits"].values() if h[1][0] is not None)
        t_end = min(q.shape[1], (t_bad // 64 + 2) * 64)
        print(f"\n{path}: layer {rec['layer']} iteration {rec['iteration']}, flagged from token {t_bad}; fp64 "
              f"reference over [0, {t_end})", flush=True)
        p = kda_sign_cumprod(kw["sign"], cu).float() if kw.get("sign") is not None else 1.0
        qn = F.normalize(q.float() * p, dim=-1, eps=1e-6)[0]
        kn = F.normalize((k.float() * p).bfloat16().float(), dim=-1, eps=1e-6)[0]
        beta = (torch.sigmoid(b.float()) * (2.0 if kw.get("allow_neg_eigval") else 1.0))[0]
        S = torch.zeros(H, D, D, dtype=torch.float64, device="cuda")
        ref = torch.empty(t_end, H, D, dtype=torch.float64, device="cuda")
        for t in range(t_end):
            S = S * torch.exp(g[0, t].double()).unsqueeze(-1)
            kt = kn[t].double()
            S = S + beta[t].double()[:, None, None] * kt.unsqueeze(-1) * (
                v[0, t].double() - torch.einsum("hk,hkv->hv", kt, S)).unsqueeze(1)
            ref[t] = torch.einsum("hk,hkv->hv", qn[t].double() * kw["scale"], S)
        variants = [("fla", fla_chunk_kda, False, False), ("fla exact-norm", fla_chunk_kda, True, False),
                    ("fla exact-norm + fp32 Akk", fla_chunk_kda, True, True)]
        if cudnn_kda.is_available():
            variants += [("cudnn", cudnn_kda.chunk_kda, False, False),
                         ("cudnn exact-norm", cudnn_kda.chunk_kda, True, False),
                         ("cudnn exact-norm + fp32 Akk", cudnn_kda.chunk_kda, True, True)]
        for name, fn, exact, akk in variants:
            set_akk_dtype(torch.float32 if akk else None)
            kda_exact_norm._ORIGINAL = fn
            f = kda_exact_norm.exact_norm_chunk_kda if exact else fn
            with torch.no_grad():
                o = f(q=q, k=k, v=v, g=g, beta=b, **kw)[0][0, :t_end].double()
            set_akk_dtype(None)
            errs = [float((o[:, h] - ref[:, h]).norm() / ref[:, h].norm()) for h in range(H)]
            fin = torch.isfinite(o)
            worst = max(range(H), key=lambda h: errs[h] if errs[h] == errs[h] else float("inf"))
            print(f"  {name:<27} |o| max {float(o[fin].abs().max()):9.3g}  finite {bool(fin.all())!s:<5}  worst head "
                  f"{worst}: {errs[worst]:.3g}  median head {sorted(errs)[H // 2]:.3g}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
