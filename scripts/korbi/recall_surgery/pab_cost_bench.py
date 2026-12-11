"""Microbenchmark: the cost of the pab activation chain vs the plain fused SwiGLU.

Two questions, two shapes:
  * decode (M small: few rows per MoE layer, latency-bound) -- launch overhead dominates;
  * prefill / training (M large: bandwidth-bound) -- the extra fp32 passes dominate.

Runs inside the training container (torch + Megatron), so the "compiled" column is the real
megatron.core.fusions.fused_bias_swiglu.normed_swiglu_impl the training path calls.

  singularity exec --nv <image>.sif python pab_cost_bench.py
"""
import os
import sys
import time

import torch
import torch.nn.functional as F

DEV = "cuda"
D = 768  # expert intermediate size (moe_ffn_hidden_size)
LIMIT, EPS, FLOOR = 10.0, 1e-6, 1.0

sys.path.insert(0, os.environ.get("MEGATRON_DIR", "."))
from megatron.core.fusions.fused_bias_swiglu import normed_swiglu_impl  # noqa: E402


def bench(fn, n=300, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6  # microseconds


def make(M):
    gate = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
    up = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
    out = torch.empty(M, D, device=DEV, dtype=torch.bfloat16)
    # the training path's fc1 output is already one contiguous [rows, 2 * ffn] tensor: no cat
    fused_in = torch.cat((gate, up), -1)
    return gate, up, out, fused_in


def plain(gate, up):
    return F.silu(gate) * up  # one fused kernel, what SwiGLU alone costs


def reference(gate, up, out):
    """vLLM's reference chain: clamp, silu(fp32), mul, square, mean, rsqrt, clamp, mul, copy."""
    g = gate.clamp(max=LIMIT)
    u = up.clamp(min=-LIMIT, max=LIMIT)
    act = F.silu(g.float()) * u.float()
    ms = act.square().mean(-1, keepdim=True)
    scale = torch.rsqrt((ms + EPS).clamp(min=FLOOR * FLOOR))
    out.copy_(act * scale)


def compiled(fused_in):
    """The training path: SwiGLU + clamp + bound + (no probs), one torch.compile'd kernel."""
    return normed_swiglu_impl(fused_in, None, False, LIMIT, EPS, FLOOR)


def main():
    if not torch.cuda.is_available():
        print("no CUDA visible")
        return
    print(f"torch {torch.__version__}  {torch.cuda.get_device_name(0)}")
    for M, label in ((8, "decode   M=8"), (64, "decode   M=64"), (4096, "prefill  M=4096"),
                     (81920, "training M=81920 (one rank's dispatched rows, 64k tokens x top5 / EP4)")):
        gate, up, out, fused_in = make(M)
        t_plain = bench(lambda: plain(gate, up))
        t_ref = bench(lambda: reference(gate, up, out))
        try:
            t_cmp = bench(lambda: compiled(fused_in))
            cmp_s = f"{t_cmp:8.1f} us"
        except Exception as exc:  # torch.compile unavailable / failed
            t_cmp, cmp_s = float("nan"), f"   n/a ({type(exc).__name__})"
        per_step = (t_ref - t_plain) * 48 / 1000.0  # 48 MoE layers
        print(
            f"{label:70s} plain {t_plain:8.1f} us | reference {t_ref:8.1f} us "
            f"(+{t_ref - t_plain:6.1f}) | compiled {cmp_s} | ref overhead x48 layers "
            f"{per_step:6.2f} ms/step"
        )


if __name__ == "__main__":
    main()
