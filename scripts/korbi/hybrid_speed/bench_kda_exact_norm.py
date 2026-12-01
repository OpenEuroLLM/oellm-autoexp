"""Cost of --linear-fla-kda-exact-key-norm (megatron/core/ssm/kda_exact_norm.py): Complex KDA fwd + bwd at the v4b
shape (T = 65536 packed into 9 documents, 16 heads x 128, sign gauge) through fla and cuDNN, with and without the
exact-norm wrapper. One H100.

    python scripts/korbi/hybrid_speed/bench_kda_exact_norm.py
"""

import torch


def main():
    from fla.ops.kda import chunk_kda as fla_chunk_kda

    from megatron.core.ssm import cudnn_kda, kda_exact_norm

    cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
    T, H, D = 65536, 16, 128
    gen = torch.Generator(device="cuda").manual_seed(0)
    r = lambda *s: torch.randn(*s, device="cuda", generator=gen)  # noqa: E731
    xs = [r(1, T, H, D).bfloat16().requires_grad_() for _ in range(3)]
    g = (-5 * torch.sigmoid(r(1, T, H, D))).requires_grad_()
    beta = r(1, T, H).bfloat16().requires_grad_()
    sign = torch.where(torch.rand(1, T, H, D, device="cuda", generator=gen) < 0.25, -1, 1).to(torch.int8)
    cu = torch.linspace(0, T, 10, device="cuda").long()
    w = r(1, T, H, D)
    leaves = xs + [g, beta]

    def step(fn):
        o, _ = fn(q=xs[0], k=xs[1], v=xs[2], g=g, beta=beta, sign=sign, scale=None, initial_state=None,
                  output_final_state=False, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
                  use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, safe_gate=True, lower_bound=-5.0,
                  state_v_first=True, cu_seqlens=cu)
        torch.autograd.grad((o.float() * w).sum(), leaves)

    from fla.ops.kda.akk_precision import set_akk_dtype

    backends = {"fla": fla_chunk_kda}
    if cudnn_kda.is_available():
        backends["cudnn"] = cudnn_kda.chunk_kda
    runs = [(name, fn, exact, False) for name, fn in backends.items() for exact in (False, True)]
    runs += [(name, fn, True, True) for name, fn in backends.items()]  # + --linear-fla-kda-akk-fp32
    for name, fn, exact, akk in runs:
        set_akk_dtype(torch.float32 if akk else None)
        kda_exact_norm._ORIGINAL = fn
        f = kda_exact_norm.exact_norm_chunk_kda if exact else fn
        for _ in range(3):
            step(f)
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            step(f)
        end.record()
        torch.cuda.synchronize()
        print(f"{name:<6} exact_key_norm={exact!s:<5} akk_fp32={akk!s:<5} fwd+bwd {start.elapsed_time(end) / 10:7.2f} ms",
              flush=True)
    set_akk_dtype(None)


if __name__ == "__main__":
    main()
