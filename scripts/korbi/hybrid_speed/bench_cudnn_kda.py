"""Complex KDA recurrence at v4b's per-GPU shape: fla's Triton chunk_kda vs cuDNN's sm90 kernels
(megatron/core/ssm/cudnn_kda.py), forward and forward + backward, single 64k sequence and packed documents.

    python scripts/korbi/hybrid_speed/bench_cudnn_kda.py   (from the repo root, PYTHONPATH with Megatron + fla)
"""

import torch

from megatron.core.ssm import cudnn_kda
from fla.ops.kda import chunk_kda as fla_chunk_kda

cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
T, H, D = 65536, 16, 128


def inputs(seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    q, k, v = (r(1, T, H, D).to(torch.bfloat16).requires_grad_() for _ in range(3))
    gate = (-5.0 * torch.sigmoid(r(1, T, H, D))).float().requires_grad_()
    beta = r(1, T, H).to(torch.bfloat16).requires_grad_()
    sign = torch.where(torch.rand(1, T, H, D, device="cuda", generator=g) < 0.25, -1, 1).to(torch.int8)
    return q, k, v, gate, beta, sign


def call(fn, xs, cu):
    q, k, v, gate, beta, sign = xs
    return fn(q=q, k=k, v=v, g=gate, beta=beta, sign=sign, scale=None, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=True,
              allow_neg_eigval=True, safe_gate=False, lower_bound=-5.0, state_v_first=True, cu_seqlens=cu)[0]


def timed(f, n=10):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(n):
        f()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / n


xs = inputs()
docs = torch.tensor([0, 900, 2100, 6000, 6500, 14000, 30000, 31000, 47000, 65536], dtype=torch.long, device="cuda")
for name, cu in (("one 64k sequence", torch.tensor([0, T], dtype=torch.long, device="cuda")), ("9 documents", docs)):
    for label, fn in (("fla", fla_chunk_kda), ("cudnn", cudnn_kda.chunk_kda)):
        f = lambda: call(fn, xs, cu)  # noqa: E731
        do = torch.randn(1, T, H, D, device="cuda", dtype=torch.bfloat16)

        def fb():
            o = call(fn, xs, cu)
            torch.autograd.backward(o, do)

        with torch.no_grad():
            tf = timed(f)
        tfb = timed(fb)
        print(f"{name:18s} {label:6s} forward {tf:7.2f} ms   forward+backward {tfb:7.2f} ms", flush=True)

# --- decode: B sequences of one token with a cached state, fla's fused_recurrent_kda vs the cuDNN forward ---------
from fla.ops.kda import fused_recurrent_kda as fla_recurrent  # noqa: E402

cudnn_kda._ORIGINAL_FUSED_RECURRENT_KDA = fla_recurrent
for B in (1, 16, 64, 256):
    g = torch.Generator(device="cuda").manual_seed(1)
    r = lambda *s: torch.randn(*s, device="cuda", generator=g)  # noqa: E731
    q, k, v = (r(B, 1, H, D).to(torch.bfloat16) for _ in range(3))
    gate = (-5.0 * torch.sigmoid(r(B, 1, H, D))).float()
    beta = r(B, 1, H).to(torch.bfloat16)
    sign = torch.where(torch.rand(B, 1, H, D, device="cuda", generator=g) < 0.25, -1, 1).to(torch.int8)
    h0 = 0.1 * r(B, H, D, D)
    for label, fn in (("fla", fla_recurrent), ("cudnn", cudnn_kda.fused_recurrent_kda)):
        f = lambda: fn(q=q, k=k, v=v, g=gate, beta=beta, sign=sign, scale=None, initial_state=h0,  # noqa: E731
                       output_final_state=True, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
                       use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, lower_bound=-5.0,
                       state_v_first=True)
        with torch.no_grad():
            t = timed(f, n=50)
        print(f"decode B={B:4d} {label:6s} {t * 1000:8.1f} us per step", flush=True)
