#!/usr/bin/env python3
"""The prefill mHC coefficient kernel (oellm_fusion._mhc_coeffs_rows, used from OELLM_MHC_COEFFS_ROWS_MIN tokens)
vs the per-(token, coefficient) kernel (_mhc_coeffs, decode): bit-identical bf16 outputs, plus timing.

    python test_mhc_coeffs.py        (one GPU, vLLM runtime; prints MHC_COEFFS PASS|FAIL)
"""
import sys

import torch

from vllm.model_executor.layers import oellm_fusion as F


def tm(fn):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(20):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / 20


def main() -> int:
    torch.manual_seed(0)
    K, NC = 4 * 2048, 24
    pt = (torch.randn(NC, K, device="cuda") * 0.02).to(torch.bfloat16).contiguous()
    ok = True
    for T in (1, 7, 512, 2048, 8192):
        s = torch.randn(T, K, device="cuda", dtype=torch.bfloat16)
        a = torch.empty(T, NC, device="cuda", dtype=torch.bfloat16)
        b = torch.empty_like(a)
        t_old = tm(lambda: F._mhc_coeffs[(T, NC)](s, pt, a, K, NC, 2048, num_warps=4))
        t_new = tm(lambda: F._mhc_coeffs_rows[(T,)](s, pt, b, K, NC, 2048, 1, num_warps=4))
        same = torch.equal(a.view(torch.int16), b.view(torch.int16))
        ok &= same
        print(f"T={T:5d}: bit-identical {same}; {t_old:.3f} ms -> {t_new:.3f} ms")
    print("MHC_COEFFS", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
