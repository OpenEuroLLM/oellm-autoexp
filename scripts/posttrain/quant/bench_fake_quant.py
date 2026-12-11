#!/usr/bin/env python3
"""Time the QAT fake quantization of one FSDP expert bucket at the 84B's shapes on one GPU.

The 84B main-run layout (256 nodes x 4 H100, EP 4, mbs 1, full recompute): each rank all-gathers the
experts of its EP group, 1.70 B / 4 = 425 M bf16 elements per MoE layer, once in the forward and once in
the backward (recompute and the backward GEMMs use the same gathered bucket): 2 x 48 fake quantizations per
step. Prints ms per bucket for the Triton Q4_K kernel (super-blocks per program 2 / 4 / 8) and the torch
references of the cheaper formats.

    python bench_fake_quant.py [--elements 425e6] [--reps 5]
"""

import argparse
import os
import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location(
    "int4_fake_quant", ROOT / "submodules/Megatron-LM/megatron/core/quantization/int4_fake_quant.py"
)
fq = importlib.util.module_from_spec(_spec)
sys.modules["int4_fake_quant"] = fq
_spec.loader.exec_module(fq)


def timeit(fn, reps):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--elements", type=float, default=425e6)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    n = int(a.elements) // 256 * 256
    torch.manual_seed(0)
    buf = (torch.randn(n, device="cuda") * 0.02).to(torch.bfloat16)
    offs = fq.super_block_offsets(0, n, "cuda")
    gb = 2 * n * 2 / 1e9  # read + write bf16
    chk = buf[: 1 << 22].view(-1, 2048)
    ref = fq.fake_quant(chk, "q4_k").float()
    for impl in ("cuda", "triton"):
        os.environ["OELLM_Q4K_IMPL"] = impl
        got = fq.fake_quant_(chk.clone(), "q4_k").float()
        e_ref, e_got = (ref - chk.float()).pow(2).mean(), (got - chk.float()).pow(2).mean()
        print(f"check {impl}: != torch reference on {float((got != ref).float().mean()):.2e} of the elements, "
              f"MSE ratio {float(e_got / e_ref):.5f}", flush=True)
    os.environ["OELLM_Q4K_IMPL"] = "cuda"
    print(f"{n / 1e6:.0f} M bf16 elements ({torch.cuda.get_device_name()})")
    sweep = [tuple(map(int, c.split("x"))) for c in os.environ.get("Q4K_SWEEP", "1x4,4x4").split(",")]
    work = buf.clone()
    ms = timeit(lambda: fq.q4_k_inplace_offsets(work, offs), a.reps)
    print(f"q4_k CUDA kernel: {ms:.2f} ms ({gb / ms * 1e3:.0f} GB/s effective)", flush=True)
    os.environ["OELLM_Q4K_IMPL"] = "triton"
    for sb, nw in sweep:
        if True:
            work = buf.clone()
            ms = timeit(lambda: fq.q4_k_inplace_offsets(work, offs, sb_per_program=sb, num_warps=nw), a.reps)
            print(f"q4_k triton SB={sb} warps={nw}: {ms:.2f} ms ({gb / ms * 1e3:.0f} GB/s effective)", flush=True)
    small = buf[: n // 8 // 2048 * 2048].view(-1, 2048)
    for fmt in os.environ.get("BENCH_TORCH_FORMATS", "sym128,asym32,q6_k").split(","):
        ms = timeit(lambda: fq.fake_quant(small, fmt), max(1, a.reps // 2)) * 8
        print(f"{fmt} torch reference: {ms:.1f} ms (extrapolated from 1/8)")


if __name__ == "__main__":
    main()
