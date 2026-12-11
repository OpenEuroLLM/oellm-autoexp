#!/usr/bin/env python3
"""Tile configs of the fused-MoE Triton kernel on the w8a16 path (E4M3 experts, bf16 activations), 84B shapes.

The 84B ambitious MoE: 360 experts, top 5, hidden 2048, expert intermediate 768, fp8 experts with 1x128 scales
(OELLM_MOE_FP8=w8a16). Under DP4 x EP4 every rank holds E=90 local experts and sees the all-gathered tokens of
the 4 DP ranks (M = all requests of the server), so the kernel reads ``E=90,N=768,device_name=NVIDIA_H100.json``;
one GPU with all experts (the 18-layer slice, or no EP) reads ``E=360,...``. For each M this times the vLLM
config file's entry (or vLLM's default config when there is no file) against a few candidates (CUDA graphs of 20 calls, median of 5), and checks the outputs
agree.

    python moe_tile_bench.py --experts 90 --ms 1,4,16,64,128,256,512,1024
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

CANDIDATES = [
    dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=w, num_stages=s)
    for w in (4, 8) for s in (2, 3, 4)
] + [
    dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=4, num_stages=3),
    dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=8, num_stages=4),
    dict(BLOCK_SIZE_M=32, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=4, num_stages=2),
    dict(BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=128, GROUP_SIZE_M=1, num_warps=4, num_stages=3),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=90, help="local experts (90 = EP4 of 360)")
    ap.add_argument("--global-experts", type=int, default=360)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=768)
    ap.add_argument("--ms", default="1,4,16,64,128,256,512,1024")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import override_config
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts_impl, get_default_config, get_moe_configs, register_fp8_w8a16)

    torch.manual_seed(0)
    dev = "cuda"
    E, H, N, G = a.experts, a.hidden, a.inter, 128
    w1 = (torch.randn(E, 2 * N, H, device=dev) * 0.05).to(torch.float8_e4m3fn)
    w2 = (torch.randn(E, H, N, device=dev) * 0.05).to(torch.float8_e4m3fn)
    register_fp8_w8a16(w1, torch.rand(E, 2 * N, H // G, device=dev) + 0.5, G)
    register_fp8_w8a16(w2, torch.rand(E, H, N // G, device=dev) + 0.5, G)
    expert_map = None
    if E < a.global_experts:  # this rank's experts: the first E of the global ids
        expert_map = torch.full((a.global_experts,), -1, dtype=torch.int32, device=dev)
        expert_map[:E] = torch.arange(E, dtype=torch.int32, device=dev)
    file_cfgs = get_moe_configs(E, N, None) or {}
    res = []
    with set_current_vllm_config(VllmConfig()):
        for m in [int(x) for x in a.ms.split(",")]:
            x = torch.randn(m, H, device=dev, dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(a.global_experts, device=dev)[: a.top_k] for _ in range(m)]).int()
            wts = torch.rand(m, a.top_k, device=dev)

            def run():
                return fused_experts_impl(x, w1, w2, wts, ids, global_num_experts=a.global_experts,
                                          expert_map=expert_map)

            cfgs = []
            if file_cfgs:
                key = min(file_cfgs, key=lambda k: abs(k - m))
                cfgs.append(("file[%d]" % key, file_cfgs[key]))
            else:  # what vLLM runs without a config file
                cfgs.append(("default", get_default_config(m, E, N, H, a.top_k, None, None)))
            cfgs += [("cand%d" % i, c) for i, c in enumerate(CANDIDATES)]
            ref = None
            row = {"M": m, "times_us": {}}
            for name, cfg in cfgs:
                with override_config(dict(cfg)):
                    out = run()
                    if ref is None:
                        ref = out.float()
                    err = (out.float() - ref).abs().max().item()
                    torch.cuda.synchronize()
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        for _ in range(20):
                            run()
                    ts = []
                    for _ in range(5):
                        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                        s.record(); g.replay(); e.record(); torch.cuda.synchronize()
                        ts.append(s.elapsed_time(e) * 1000 / 20)
                    del g
                row["times_us"][name] = (round(statistics.median(ts), 2), err, cfg)
            best = min(row["times_us"].items(), key=lambda kv: kv[1][0])
            fname = cfgs[0][0]
            ft = row["times_us"][fname][0]
            print(f"E={E} M={m:5d}  file {fname} {ft:8.1f} us   best {best[0]} {best[1][0]:8.1f} us "
                  f"({ft / best[1][0]:.3f}x)  {json.dumps({k: best[1][2][k] for k in ('BLOCK_SIZE_M', 'BLOCK_SIZE_N', 'num_warps', 'num_stages')})}"
                  f"  max|diff| {max(v[1] for v in row['times_us'].values()):.3g}", flush=True)
            res.append(row)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
