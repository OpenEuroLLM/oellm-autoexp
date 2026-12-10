#!/usr/bin/env python3
"""GPU check of the speculative-decode CKDA recurrence (vllm oellm_ckda_spec.ckda_spec_recurrent).

Ragged runs of 1..1+k tokens per request, initial state from slot num_accepted - 1 of each request's 1 + k slots,
the state after token i into slot i. Compared with
  (a) FLA's one-token in-place decode kernel (fused_recurrent_kda_fwd sign_decode, what oellm_ambitious runs
      without speculative decoding) applied token by token: outputs and every per-token state bit-exact;
  (b) FLA's public fused_recurrent_kda (sign gauge outside the kernel) over each run: fp32 tolerance.

    python test_ckda_spec_kernel.py            (one GPU; prints CKDA_SPEC_KERNEL PASS|FAIL)
"""

import importlib.util
import sys
import types
from pathlib import Path

import torch

from fla.ops.kda import fused_recurrent_kda
from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

try:
    from vllm.model_executor.layers.oellm_ckda_spec import ckda_spec_recurrent
except ImportError:  # no vLLM installed (e.g. a workstation GPU): load the kernel file with a triton shim
    import triton
    import triton.language as tl

    shim = types.ModuleType("vllm.triton_utils")
    shim.tl, shim.triton = tl, triton
    sys.modules.setdefault("vllm", types.ModuleType("vllm"))
    sys.modules["vllm.triton_utils"] = shim
    src = Path(__file__).resolve().parents[3] / "submodules/vllm/vllm/model_executor/layers/oellm_ckda_spec.py"
    spec = importlib.util.spec_from_file_location("oellm_ckda_spec", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ckda_spec_recurrent = mod.ckda_spec_recurrent


def main() -> int:
    torch.manual_seed(0)
    dev = "cuda"
    H, D, k = 16, 128, 3
    L = 1 + k
    lens = [4, 1, 3, 4, 2, 4, 1, 4]
    acc = [1, 3, 2, 4, 1, 2, 1, 3]  # accepted in the previous step: the initial slot acc - 1
    N = len(lens)
    T = sum(lens)
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
    slots = torch.randperm(4 * N * L, device=dev)[: N * L].view(N, L).to(torch.int32) + 1
    state = torch.randn(4 * N * L + 1, H, D, D, device=dev) * 0.1  # [slots, H, V, K] fp32
    q = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)
    kk = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, T, H, D, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(1, T, H, D, device=dev) * 2  # log |alpha|
    sign = torch.where(torch.rand(1, T, H, D, device=dev) < 0.3, -1, 1).to(torch.int8)
    beta = torch.randn(1, T, H, device=dev, dtype=torch.bfloat16)
    nacc = torch.tensor(acc, device=dev, dtype=torch.int32)
    scale = D**-0.5
    ok = True
    for use_sign in (True, False):
        sg = sign if use_sign else None
        st_spec = state.clone()
        o_spec = ckda_spec_recurrent(q, kk, v, g, beta, sg, st_spec, cu, slots, nacc, scale, True)
        # (a) token by token through FLA's in-place decode kernel, on a scratch slot per request
        st_ref = state.clone()
        o_ref = torch.empty_like(o_spec)
        maxdiff_state = 0.0
        for n in range(N):
            a, b = int(cu[n]), int(cu[n + 1])
            scratch = st_ref[slots[n, acc[n] - 1]].clone()
            buf = scratch.unsqueeze(0).contiguous()
            for i, tok in enumerate(range(a, b)):
                sl = slice(tok, tok + 1)
                kw = dict(sign_decode=sg[:, sl].contiguous()) if use_sign else {}
                o, _ = fused_recurrent_kda_fwd(
                    q=q[:, sl].contiguous(), k=kk[:, sl].contiguous(), v=v[:, sl].contiguous(),
                    g=g[:, sl].contiguous(), beta=beta[:, sl].contiguous(), scale=scale, initial_state=buf,
                    inplace_final_state=True, state_v_first=True,
                    cu_seqlens=torch.tensor([0, 1], device=dev, dtype=torch.long),
                    ssm_state_indices=torch.zeros(1, device=dev, dtype=torch.int32),
                    use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
                    allow_neg_eigval=True, **kw)
                o_ref[:, sl] = o
                d = (st_spec[slots[n, i]] - buf[0]).abs().max().item()
                maxdiff_state = max(maxdiff_state, d)
        do = (o_spec.float() - o_ref.float()).abs().max().item()
        exact = do == 0.0 and maxdiff_state == 0.0
        print(f"[sign={use_sign}] vs token-by-token decode kernel: max|do| {do:.3g}, max|dstate| {maxdiff_state:.3g}"
              f" -> {'bit-exact' if exact else 'DIFFERENT'}")
        ok &= exact
        # (b) the public op with the gauge outside the kernel, per run from the same initial state
        maxd = 0.0
        for n in range(N):
            a, b = int(cu[n]), int(cu[n + 1])
            h0 = state[slots[n, acc[n] - 1]].unsqueeze(0)
            o, ht = fused_recurrent_kda(
                q[:, a:b], kk[:, a:b], v[:, a:b], g[:, a:b], beta[:, a:b], sign=None if sg is None else sg[:, a:b],
                scale=scale, initial_state=h0, output_final_state=True, use_qk_l2norm_in_kernel=True,
                use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, state_v_first=True)
            maxd = max(maxd, (o.float() - o_spec[:, a:b].float()).abs().max().item(),
                       (ht[0] - st_spec[slots[n, b - a - 1]]).abs().max().item())
        print(f"[sign={use_sign}] vs fused_recurrent_kda (gauge outside): max diff {maxd:.3g}")
        ok &= maxd < 2e-2
        # untouched slots: a request's slots past its run keep their old content
        for n in range(N):
            for i in range(lens[n], L):
                ok &= bool(torch.equal(st_spec[slots[n, i]], state[slots[n, i]]))
    print("CKDA_SPEC_KERNEL", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
