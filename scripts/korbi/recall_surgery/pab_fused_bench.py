"""Marginal cost of the pab bound *inside* the fused Triton kernel (no fp32 tensor anywhere).

The question: the reference path materialises fp32 tensors (clamp, silu, mul, square, mean,
rsqrt, mul, copy) -- 8-9 HBM passes. A fused kernel keeps everything in registers, so the
bound should cost one block reduction and nothing else. Measure exactly that: the same
kernel, NORM off vs on, at decode and prefill/training shapes.

  singularity exec --nv <image>.sif python pab_fused_bench.py
"""
import importlib.util
import os
import sys
import time
import types

import torch
import torch.nn.functional as F

REPO = os.environ.get("REPO", ".")
KERNEL = os.path.join(
    REPO, "submodules/vllm/vllm/model_executor/layers/oellm_decode_kernels.py"
)

# oellm_decode_kernels imports `from vllm.triton_utils import tl, triton`; stub that package so
# the kernel can be exercised without a vLLM install.
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

_pkg = types.ModuleType("vllm")
_pkg.__path__ = []
_tu = types.ModuleType("vllm.triton_utils")
_tu.tl, _tu.triton = tl, triton
sys.modules.setdefault("vllm", _pkg)
sys.modules["vllm.triton_utils"] = _tu

_spec = importlib.util.spec_from_file_location("oellm_decode_kernels", KERNEL)
kern = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kern)

DEV, D, LIMIT, EPS = "cuda", 768, 10.0, 1e-6
LAYERS = 48


def bench(fn, n=500, warmup=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6  # us per call, launch included


def main():
    print(f"torch {torch.__version__}  triton {triton.__version__}  {torch.cuda.get_device_name(0)}")
    print(f"{'shape':>28} | {'silu*up':>9} | {'kernel NORM=off':>15} | "
          f"{'NORM=on (pab)':>13} | {'pab delta':>9} | {'x48 layers':>10}")
    for M, label in ((5, "decode  M=5 (one token, top5)"), (8, "decode  M=8"),
                     (64, "decode  M=64"), (4096, "prefill M=4096"),
                     (81920, "training M=81920")):
        gate = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
        up = torch.randn(M, D, device=DEV, dtype=torch.bfloat16)
        out = torch.empty(M, D, device=DEV, dtype=torch.bfloat16)
        t_plain = bench(lambda: F.silu(gate) * up)
        t_off = bench(lambda: kern.swiglu_post_act_norm(gate, up, LIMIT, None, out=out))
        t_on = bench(lambda: kern.swiglu_post_act_norm(gate, up, LIMIT, (EPS, 1.0, False), out=out))
        d = t_on - t_off
        print(f"{label:>28} | {t_plain:7.1f}us | {t_off:13.1f}us | {t_on:11.1f}us | "
              f"{d:+8.1f}us | {d * LAYERS / 1000:8.3f}ms")
    # the same bound with the floor at 0 (a full rms norm) costs the same reduction
    gate = torch.randn(8, D, device=DEV, dtype=torch.bfloat16)
    up = torch.randn(8, D, device=DEV, dtype=torch.bfloat16)
    out = torch.empty(8, D, device=DEV, dtype=torch.bfloat16)
    for floor in (0.0, 1.0, 2.0):
        t = bench(lambda: kern.swiglu_post_act_norm(gate, up, LIMIT, (EPS, floor, False), out=out))
        print(f"  floor {floor}: {t:.1f} us at M=8")


if __name__ == "__main__":
    main()
