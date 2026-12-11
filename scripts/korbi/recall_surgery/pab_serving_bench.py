"""The serving-path cost of the pab bound, against a real epilogue-fused GEMM.

Without the bound, SwiGLU (and its clamp) fuses into the fc1 GEMM epilogue -- Transformer
Engine's fusible ops (``ops.Sequential(ops.Linear, ops.ClampedSwiGLU)``), which is the same
structure the fused-MoE kernels use per expert tile: the activation tensor never exists in
HBM. With the bound it cannot fuse (the epilogue would need the row's mean square before it
can store the row), so fc1's output goes to HBM, a separate Triton kernel bounds it, and fc2
reads it back.

  singularity exec --nv <image>.sif python pab_serving_bench.py
"""
import importlib.util
import os
import sys
import time
import types

import torch

REPO = os.environ.get("REPO", ".")
KERNEL = os.path.join(
    REPO, "submodules/vllm/vllm/model_executor/layers/oellm_decode_kernels.py"
)
H, FFN, LIMIT, EPS, LAYERS = 2048, 768, 10.0, 1e-6, 48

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

import transformer_engine.pytorch as te  # noqa: E402

DEV = "cuda"


def bench(fn, n=200, warmup=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e6  # us


def build_fused():
    """fc1 + clamp + SwiGLU as one GEMM whose epilogue does the activation."""
    lin = te.ops.Linear(H, 2 * FFN, bias=False, dtype=torch.bfloat16, device=DEV)
    act_cls = getattr(te.ops, "ClampedSwiGLU", None)
    act = act_cls(limit=LIMIT) if act_cls is not None else te.ops.SwiGLU()
    seq = te.ops.Sequential(lin, act)
    return seq, lin


def main():
    import transformer_engine as _te

    print(f"torch {torch.__version__}  TE {getattr(_te, '__version__', '?')}  "
          f"triton {triton.__version__}")
    torch.manual_seed(0)
    seq, lin = build_fused()
    lin_plain = te.ops.Linear(H, 2 * FFN, bias=False, dtype=torch.bfloat16, device=DEV)

    print(f"{'rows':>8} | {'fused GEMM+act':>15} | {'GEMM + separate pab':>20} | "
          f"{'pab costs':>10} | {'x48 layers':>10}   (per layer per rank)")
    for M in (320, 2048, 40960):
        x = torch.randn(M, H, device=DEV, dtype=torch.bfloat16)
        act = torch.empty(M, FFN, device=DEV, dtype=torch.bfloat16)

        def fused():
            return seq(x)

        def with_pab():
            y = lin_plain(x)  # [M, 2*FFN] in HBM
            kern.swiglu_post_act_norm(y[..., :FFN], y[..., FFN:], LIMIT,
                                      (EPS, 1.0, False), out=act)
            return act

        try:
            out = fused()
            assert out.shape == (M, FFN), out.shape
        except Exception as exc:
            print(f"M={M}: fused path failed: {type(exc).__name__}: {exc}")
            continue
        t_f = bench(fused)
        t_p = bench(with_pab)
        d = t_p - t_f
        print(f"{M:8d} | {t_f:13.1f}us | {t_p:18.1f}us | {d:+9.1f}us | "
              f"{d * LAYERS / 1000:8.3f}ms")
        del x, act, out
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
