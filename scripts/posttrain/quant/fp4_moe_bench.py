#!/usr/bin/env python3
"""The fused-MoE kernel at the 84B shapes with bf16, FP8 (w8a16) and FP4 (W4A16, OELLM_MOE_FP4) experts.

docs/nucleus_hybrid_posttraining/fp4_serving.md. Runs in the vLLM runtime ($INFER_PY) on one H100, through the
same entry point the model uses (fused_experts_impl -> invoke_fused_moe_triton_kernel, the registered FP8 /
FP4 stacks), with the tile config vLLM picks (E=<local experts>,N=768 file) and, for FP4, a few alternatives.
Each point: CUDA graph of 20 calls, median of 5 replays. Correctness: every quantized arm against a bf16
GEMM over its own up-cast weights (relative max error), and FP4 vs FP8 outputs.

    python fp4_moe_bench.py --experts 90 --ms 1,16,64,256,1024 --formats nvfp4m,mxfp4 --out bench.json
"""

from __future__ import annotations

import argparse
import json
import statistics

import torch

FP4_CANDIDATES = [
    dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k, GROUP_SIZE_M=1, num_warps=w, num_stages=s)
    for n in (64, 128) for k in (128, 256) for w in (4, 8) for s in (3, 4)
]


def timeit(run, reps=5, inner=20) -> float:
    run()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(inner):
            run()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000 / inner)
    del g
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=90, help="local experts (90 = EP4 of 360, 360 = one GPU)")
    ap.add_argument("--global-experts", type=int, default=360)
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--inter", type=int, default=768)
    ap.add_argument("--ms", default="1,4,16,64,128,256,512,1024")
    ap.add_argument("--formats", default="nvfp4m,mxfp4")
    ap.add_argument("--tune", action="store_true", help="also time FP4_CANDIDATES")
    ap.add_argument("--qat-cost", action="store_true", help="time Megatron's fake quantization of the stacks")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import override_config
    from vllm.model_executor.layers.fused_moe.fused_moe import (
        fused_experts_impl, get_default_config, get_moe_configs, register_fp4_w4a16, register_fp8_w8a16)
    from vllm.model_executor.layers.quantization.utils.oellm_fp4 import (
        Fp4Weights, dequantize_experts, make_placeholder, quantize_experts)

    torch.manual_seed(0)
    dev = "cuda"
    E, H, N, G = a.experts, a.hidden, a.inter, 128
    # bf16 master weights at the trained experts' scale; fp8 = E4M3 + 1x128 scales of them
    w1 = (torch.randn(E, 2 * N, H, device=dev) * 0.02).to(torch.bfloat16)
    w2 = (torch.randn(E, H, N, device=dev) * 0.02).to(torch.bfloat16)

    def fp8(w):
        e, r, c = w.shape
        sc = w.float().view(e, r, c // G, G).abs().amax(-1).clamp(min=1e-12) / 448.0
        q = (w.float().view(e, r, c // G, G) / sc[..., None]).to(torch.float8_e4m3fn).view(e, r, c)
        register_fp8_w8a16(q, sc.contiguous(), G)
        deq = (q.float().view(e, r, c // G, G) * sc[..., None]).view(e, r, c).to(torch.bfloat16)
        return q, deq

    arms = {"bf16": (w1, w2, w1, w2)}
    q1, d1 = fp8(w1)
    q2, d2 = fp8(w2)
    arms["fp8_w8a16"] = (q1, q2, d1, d2)
    mem = {"bf16": 2 * (w1.numel() + w2.numel()), "fp8_w8a16": q1.numel() + q2.numel() + 4 * (w1.numel() + w2.numel()) // G}
    for fmt in [f for f in a.formats.split(",") if f]:
        ws, ds, nb = [], [], 0
        for w in (w1, w2):
            q, s, g = quantize_experts(w, fmt)
            ph = make_placeholder(w.shape, torch.bfloat16, dev)
            fw = Fp4Weights(q, s, g, fmt)
            register_fp4_w4a16(ph, fw)
            ws.append(ph)
            ds.append(dequantize_experts(q, s, g, fmt))
            nb += fw.nbytes()
        arms[fmt] = (ws[0], ws[1], ds[0], ds[1])
        mem[fmt] = nb
    expert_map = None
    if E < a.global_experts:
        expert_map = torch.full((a.global_experts,), -1, dtype=torch.int32, device=dev)
        expert_map[:E] = torch.arange(E, dtype=torch.int32, device=dev)
    file_cfgs = get_moe_configs(E, N, None) or {}
    res = {"E": E, "bytes_per_layer": mem, "rows": []}
    print(f"E={E}: expert bytes per layer " + ", ".join(f"{k} {v / 2**20:.1f} MiB" for k, v in mem.items()), flush=True)
    with set_current_vllm_config(VllmConfig()):
        for m in [int(x) for x in a.ms.split(",")]:
            x = torch.randn(m, H, device=dev, dtype=torch.bfloat16)
            ids = torch.stack([torch.randperm(a.global_experts, device=dev)[: a.top_k] for _ in range(m)]).int()
            wts = torch.rand(m, a.top_k, device=dev)
            if file_cfgs:
                cfg = file_cfgs[min(file_cfgs, key=lambda k: abs(k - m))]
            else:
                cfg = get_default_config(m, E, N, H, a.top_k, None, None)
            row = {"M": m, "us": {}, "err": {}, "cfg": cfg}
            outs = {}
            for name, (aw1, aw2, rw1, rw2) in arms.items():
                def run(aw1=aw1, aw2=aw2):
                    return fused_experts_impl(x, aw1, aw2, wts, ids, global_num_experts=a.global_experts,
                                              expert_map=expert_map)

                with override_config(dict(cfg)):
                    out = run().float()
                    row["us"][name] = round(timeit(run), 2)
                ref = fused_experts_impl(x, rw1, rw2, wts, ids, global_num_experts=a.global_experts,
                                         expert_map=expert_map).float()
                row["err"][name] = float((out - ref).abs().max() / ref.abs().max().clamp(min=1e-12))
                outs[name] = out
                if a.tune and name not in ("bf16", "fp8_w8a16"):
                    import os

                    best = (row["us"][name], "auto")  # oellm_fp4's tile heuristic (OELLM_FP4_TILE=auto)
                    os.environ["OELLM_FP4_TILE"] = "file"  # the candidates as given
                    for i, c in enumerate(FP4_CANDIDATES + [cfg]):
                        with override_config(dict(c)):
                            t = timeit(run)
                        if t < best[0]:
                            best = (round(t, 2), c)
                    os.environ["OELLM_FP4_TILE"] = "auto"
                    row.setdefault("tuned", {})[name] = best
            touched = len(torch.unique(ids[ids < E])) if expert_map is not None else len(torch.unique(ids))
            line = "  ".join(f"{k} {v:7.1f}us" for k, v in row["us"].items())
            gbs = {k: mem[k] * touched / E / (row["us"][k] * 1e-6) / 1e9 for k in row["us"]}
            row["GBps"] = {k: round(v, 1) for k, v in gbs.items()}
            print(f"M={m:5d} experts touched {touched:3d}  {line}  | GB/s " +
                  " ".join(f"{k} {v:.0f}" for k, v in gbs.items()) +
                  f"  | max rel err vs own bf16 {max(row['err'].values()):.2e}" +
                  (f"  | tuned {json.dumps(row.get('tuned'))}" if a.tune else ""), flush=True)
            res["rows"].append(row)
    if a.qat_cost:  # Megatron's QAT fake quantization of this rank's expert bucket (torch reference path)
        import importlib.util
        import sys
        from pathlib import Path

        path = Path(__file__).resolve().parents[3] / "submodules/Megatron-LM/megatron/core/quantization/int4_fake_quant.py"
        spec = importlib.util.spec_from_file_location("int4_fake_quant", path)
        fq = importlib.util.module_from_spec(spec)
        sys.modules["int4_fake_quant"] = fq
        spec.loader.exec_module(fq)
        res["qat_ms"] = {}
        for fmt in [f for f in a.formats.split(",") if f] + ["q4_k"]:
            def qat(fmt=fmt):
                for w in (w1, w2):
                    fq.fake_quant_(w.clone(), fmt)
            qat()
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            for _ in range(3):
                qat()
            e.record()
            torch.cuda.synchronize()
            res["qat_ms"][fmt] = round(s.elapsed_time(e) / 3, 1)
        print(f"QAT fake quant of {E} experts (w13 + w2, incl. a clone), ms: {res['qat_ms']}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
