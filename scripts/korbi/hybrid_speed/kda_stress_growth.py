"""Error growth of an exactly marginal reflection chain (one key repeated, beta = 2, no decay) over 16k tokens, per 2k
window, for fla and cuDNN with exact key norm + fp32 Akk: does the error grow slowly or exponentially?"""
import torch, torch.nn.functional as F
from fla.ops.kda import chunk_kda as fla_chunk_kda
from fla.ops.kda.akk_precision import set_akk_dtype
from megatron.core.ssm import cudnn_kda, kda_exact_norm
cudnn_kda._ORIGINAL_CHUNK_KDA = fla_chunk_kda
T, H, D = 16384, 1, 128
for seed in (1, 2):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    u = F.normalize(torch.randn(D, device="cuda", generator=gen), dim=0)
    k = u.expand(1, T, H, D).bfloat16().contiguous()
    q = F.normalize(torch.randn(1, T, H, D, device="cuda", generator=gen), dim=-1).bfloat16()
    v = torch.randn(1, T, H, D, device="cuda", generator=gen).bfloat16()
    g = torch.zeros(1, T, H, D, device="cuda"); beta = torch.full((1, T, H), 30.0, device="cuda").bfloat16()
    kk, S = F.normalize(k[0, 0, 0].double(), dim=0), torch.zeros(D, D, dtype=torch.float64, device="cuda")
    ref = torch.empty(T, D, dtype=torch.float64, device="cuda")
    for t in range(T):
        S = S + 2.0 * torch.outer(kk, v[0, t, 0].double() - kk @ S)
        ref[t] = (q[0, t, 0].double() * D ** -0.5) @ S
    for name, fn in (("fla", fla_chunk_kda), ("cudnn", cudnn_kda.chunk_kda)):
        set_akk_dtype(torch.float32); kda_exact_norm._ORIGINAL = fn
        with torch.no_grad():
            o, _ = kda_exact_norm.exact_norm_chunk_kda(q=q, k=k, v=v, g=g, beta=beta, sign=None, scale=None,
                initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=True, use_gate_in_kernel=False,
                use_beta_sigmoid_in_kernel=True, allow_neg_eigval=True, safe_gate=True, lower_bound=-5.0,
                state_v_first=True, cu_seqlens=torch.tensor([0, T], device="cuda"))
        set_akk_dtype(None)
        o = o[0, :, 0].double()
        win = [float((o[a:a + 2048] - ref[a:a + 2048]).norm() / ref[a:a + 2048].norm()) for a in range(0, T, 2048)]
        print(f"seed {seed} {name:<5} rel err per 2k window: " + " ".join(f"{e:.3g}" for e in win)
              + f"   |o| max {float(o.abs().max()):.3g} vs ref {float(ref.abs().max()):.3g}", flush=True)
