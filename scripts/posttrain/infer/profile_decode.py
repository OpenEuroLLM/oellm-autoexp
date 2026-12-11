#!/usr/bin/env python3
"""Decode / prefill throughput and a per-op GPU time breakdown of oellm_ambitious in vLLM (one GPU, in-process
engine), for the rollout-speed analysis (docs/nucleus_hybrid_posttraining/inference_speed.md).

  timing     (CUDA graphs, FULL_DECODE_ONLY) per batch B: prefill tok/s (B prompts of --prompt-len, 1 new token),
             decode step time and tok/s (B requests x --gen tokens, ignore_eos), with and without logprobs.
  breakdown  (eager: kernels attributable to modules) per batch B: device time per decode step by module
             (record_function ranges wrapped around the model's classes), plus the total GPU busy time.

Use on a realistic-width slice of the 84B (make_slice_export.py: first 18 layers, real weights) so kernel shapes
are the production ones. On one GPU all experts are local: the MoE cost of B requests here ~ the per-GPU cost of
B/4 requests per GPU under EP4 (x 4 the tokens over 4 x the experts), plus EP all-to-all, which this omits.

    VLLM_ENABLE_V1_MULTIPROCESSING=0 python profile_decode.py --model <slice> --mode timing --batches 1,8,32,128
    VLLM_ENABLE_V1_MULTIPROCESSING=0 python profile_decode.py --model <slice> --mode breakdown --batches 32,128
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import random
import re
import sys
import time
from collections import defaultdict

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")


def wrap_modules() -> None:
    """record_function ranges around the model's building blocks (eager breakdown)."""
    import torch

    from vllm.model_executor.models import oellm_ambitious as M
    from vllm.v1.sample import sampler as smp

    def wrap(cls, meth, label):
        fn = getattr(cls, meth)

        @functools.wraps(fn)
        def inner(*a, **k):
            with torch.profiler.record_function(f"oellm::{label}"):
                return fn(*a, **k)

        setattr(cls, meth, inner)

    wrap(M.OellmCKDA, "forward", "ckda")
    wrap(M.OellmXSAAttention, "forward", "attention")
    wrap(M.OellmKVShareAttention, "forward", "attention_kvshare")
    wrap(M.OellmEngram, "forward", "engram")
    wrap(M.OellmEngram, "_lookup", "engram.table_gather")
    wrap(M.OellmMoE, "forward", "moe")
    wrap(M.OellmMoE, "_shared_forward", "moe.shared_expert")
    wrap(M.OellmMHC, "read", "mhc.read")
    wrap(M.OellmMHC, "write", "mhc.write")
    wrap(M.OellmMHC, "write_streams", "mhc.write")
    wrap(M.OellmAmbitiousForCausalLM, "compute_logits", "lm_head")
    wrap(M.OellmAmbitiousModel, "forward", "model")
    wrap(smp.Sampler, "forward", "sampler")


def seed_of(mode: str, i: int) -> int | None:
    """--seed none: unseeded (RL); req: seed i per request (per-request generators); an int: one seed for all."""
    return None if mode == "none" else i if mode == "req" else int(mode)


def make_prompts(b: int, n: int, vocab: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    return [{"prompt_token_ids": [1] + [rng.randint(1000, vocab - 1) for _ in range(n - 1)]} for _ in range(b)]


def engine(a, eager: bool):
    from vllm import LLM

    kw = dict(model=a.model, trust_remote_code=True, skip_tokenizer_init=True,
              max_model_len=a.prompt_len + a.gen + 64, gpu_memory_utilization=a.gpu_mem,
              max_num_seqs=max(int(x) for x in a.batches.split(",")), max_num_batched_tokens=a.max_batched,
              enable_prefix_caching=False, seed=0, disable_log_stats=False)
    if a.spec:
        if a.spec.startswith(("repeat:", "ngram:", "ngram_gpu:")):  # shorthand (no quoting through ssh)
            m, k = a.spec.split(":")
            spec = {"method": m, "num_speculative_tokens": int(k)}
            if m == "repeat":
                spec.update(method="custom_class", model="oracle_proposer.RepeatProposer")
            else:
                spec.update(prompt_lookup_min=2, prompt_lookup_max=4)
            kw["speculative_config"] = spec
        else:
            kw["speculative_config"] = json.loads(a.spec)
        here = os.path.dirname(os.path.abspath(__file__))  # oracle_proposer.RepeatProposer
        sys.path.insert(0, here)
        os.environ["PYTHONPATH"] = here + ":" + os.environ.get("PYTHONPATH", "")
    if eager:
        kw["enforce_eager"] = True
    else:
        kw["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
        if a.capture_max:
            sizes = [1, 2, 4] + list(range(8, a.capture_max + 1, 8))
            kw["compilation_config"]["cudagraph_capture_sizes"] = sizes
    return LLM(**kw)


def spec_counters(llm) -> dict:
    out = {}
    try:
        for m in llm.get_metrics():
            if m.name == "vllm:spec_decode_num_drafts":
                out["drafts"] = m.value
            elif m.name == "vllm:spec_decode_num_accepted_tokens":
                out["accepted"] = m.value
    except Exception:
        pass
    return out


def timing(a) -> dict:
    from vllm import SamplingParams

    llm = engine(a, eager=a.eager)
    vocab = llm.llm_engine.model_config.hf_config.vocab_size
    out = {}
    llm.generate(make_prompts(4, 64, vocab, 9), SamplingParams(max_tokens=8, ignore_eos=True, detokenize=False),
                 use_tqdm=False)  # warm-up
    for b in [int(x) for x in a.batches.split(",")]:
        row = {}
        for dup in [int(x) for x in str(a.dup).split(",")]:
            # --dup n: every prompt n times (GRPO groups); with one shared --seed the copies sample the same tokens
            ps = [p for p in make_prompts(-(-b // dup), a.prompt_len, vocab, b) for _ in range(dup)][:b]
            if "prefill_s" not in row:
                t0 = time.time()
                llm.generate(ps, SamplingParams(max_tokens=1, detokenize=False), use_tqdm=False)
                tp = time.time() - t0
                row["prefill_s"] = tp
                row["prefill_tok_s"] = b * a.prompt_len / tp
            # pure decode: the difference of two runs that both cover the prefill and the mixed (decode + prefill
            # chunk) steps, so only steady-state decode steps remain
            g0 = -(-b * a.prompt_len // a.max_batched) + 4
            for seed in a.seed.split(","):
                for lp in ((None, 0) if a.logprob_ab else (0,)):
                    c0 = spec_counters(llm)
                    tt = {}
                    for g in (g0, g0 + a.gen):
                        sp = [SamplingParams(max_tokens=g, ignore_eos=True, detokenize=False,
                                             temperature=a.temperature, seed=seed_of(seed, i), logprobs=lp)
                              for i in range(len(ps))]
                        best = 1e9
                        for _ in range(2):  # the first pass also warms new graph sizes / caches
                            t0 = time.time()
                            llm.generate(ps, sp, use_tqdm=False)
                            best = min(best, time.time() - t0)
                        tt[g] = best
                    dec = max(1e-6, tt[g0 + a.gen] - tt[g0])
                    key = "logprobs" if lp == 0 else "no_logprobs"
                    if a.seed != "7" or a.dup != "1":  # the arms of a sampling comparison
                        key += f"_seed-{seed}_dup{dup}"
                    row[key] = {"step_ms": dec / a.gen * 1e3, "decode_tok_s": b * a.gen / dec,
                                "per_request_tok_s": a.gen / dec, "e2e_short_s": tt[g0], "e2e_s": tt[g0 + a.gen]}
                    c1 = spec_counters(llm)
                    drafts = c1.get("drafts", 0) - c0.get("drafts", 0)
                    if drafts:  # tokens per verify step (incl. the bonus token) and the real step time
                        acc = 1 + (c1["accepted"] - c0["accepted"]) / drafts
                        row[key].update(mean_accepted_len=acc, verify_step_ms=row[key]["step_ms"] * acc)
        out[b] = row
        print(f"B={b:4d}: prefill {row['prefill_tok_s']:8.0f} tok/s ({tp:.2f} s); decode "
              + ", ".join(f"{k}: {v['step_ms']:.2f} ms/step {v['decode_tok_s']:.0f} tok/s, "
                          f"prefill+mixed run {v['e2e_short_s']:.2f} s"
                          + (f", accepted len {v['mean_accepted_len']:.2f} -> verify step {v['verify_step_ms']:.2f} ms"
                             if "mean_accepted_len" in v else "")
                          for k, v in row.items() if isinstance(v, dict)), flush=True)
    return out


KERNEL_GROUPS = [  # first match wins; kernel names as CUPTI reports them (also inside CUDA graphs)
    ("moe.route", r"_route_kernel|topk|grouped_topk"),
    ("moe.act", r"swiglu|silu_and_mul|act_and_mul"),
    ("moe.experts", r"fused_moe|moe_align|moe_sum|moe_|expert"),
    ("ckda", r"kda|recurrent|chunk_|causal_conv1d|delta|l2norm|gate|rms_gate|gauge|solve_tril|wy_"),
    ("attention", r"flash|fmha|attn|attention|paged"),
    ("mhc", r"mhc|sinkhorn"),
    ("engram", r"engram|gather_rows|_rows"),
    ("gemm (proj / head)", r"gemm|nvjet|cutlass|xmma|cublas|Kernel2|splitK|matmul|dot"),
    ("sampling / logprobs", r"sampl|softmax|argmax|log_prob|gumbel|exponential|multinomial"),
    ("nccl", r"nccl"),
    ("norm / elementwise / copy", r"."),
]


def breakdown(a) -> dict:
    """CUDA graphs on (the production path); per-kernel device time by name group, per decode step."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from vllm import SamplingParams

    llm = engine(a, eager=a.eager)
    vocab = llm.llm_engine.model_config.hf_config.vocab_size
    out = {}
    for b in [int(x) for x in a.batches.split(",")]:
        ps = make_prompts(b, a.prompt_len, vocab, b)
        res = {}
        g0 = -(-b * a.prompt_len // a.max_batched) + 4  # past the prefill and mixed steps
        for phase, ntok in (("prefill", g0), ("prefill+decode", g0 + a.prof_steps)):
            sp = SamplingParams(max_tokens=ntok, ignore_eos=True, detokenize=False, logprobs=0, temperature=1.0,
                                seed=3)
            llm.generate(ps, sp, use_tqdm=False)  # warm-up: graph sizes, Triton autotune / JIT
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                t0 = time.time()
                llm.generate(ps, sp, use_tqdm=False)
                torch.cuda.synchronize()
                wall = time.time() - t0
            groups = defaultdict(float)
            names = defaultdict(float)
            for ev in prof.events():
                if ev.device_type is None or not str(ev.device_type).endswith("CUDA"):
                    continue
                if "memcpy" in ev.name.lower() or "memset" in ev.name.lower():
                    g = "memcpy / memset"
                else:
                    g = next(k for k, pat in KERNEL_GROUPS if re.search(pat, ev.name, re.I))
                us = ev.device_time_total if hasattr(ev, "device_time_total") else ev.cuda_time_total
                groups[g] += us / 1e3
                names[ev.name[:90]] += us / 1e3
            res[phase] = {"wall_ms": wall * 1e3, "groups_ms": dict(groups),
                          "top_kernels_ms": dict(sorted(names.items(), key=lambda x: -x[1])[:25])}
        pre, both = res["prefill"], res["prefill+decode"]
        n = a.prof_steps
        per = {k: (both["groups_ms"].get(k, 0) - pre["groups_ms"].get(k, 0)) / n for k in both["groups_ms"]}
        busy = sum(per.values())
        wall = (both["wall_ms"] - pre["wall_ms"]) / n
        out[b] = {"decode_per_step_ms": per, "decode_busy_ms": busy, "decode_wall_ms": wall, "prefill": pre,
                  "prefill_decode": both}
        print(f"B={b}: decode step wall {wall:.2f} ms, GPU kernel time {busy:.2f} ms "
              f"({100 * busy / max(wall, 1e-9):.0f} % busy)", flush=True)
        for k, v in sorted(per.items(), key=lambda x: -x[1]):
            print(f"    {k:28s} {v:7.3f} ms  ({100 * v / max(busy, 1e-9):5.1f} %)", flush=True)
        pb = sum(pre["groups_ms"].values())
        print(f"  prefill + {g0 - 1} steps ({b} x {a.prompt_len}): wall {pre['wall_ms']:.0f} ms, kernels {pb:.0f} ms: "
              + ", ".join(f"{k} {v:.0f}" for k, v in sorted(pre["groups_ms"].items(), key=lambda x: -x[1])[:7]),
              flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=["timing", "breakdown"], default="timing")
    ap.add_argument("--batches", default="1,8,32,128")
    ap.add_argument("--prompt-len", type=int, default=1024)
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--prof-steps", type=int, default=8)
    ap.add_argument("--max-batched", type=int, default=8192)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--logprob-ab", action="store_true", help="timing: decode with and without logprobs")
    ap.add_argument("--spec", default="", help="a speculative_config json, or repeat:K / ngram:K / ngram_gpu:K")
    ap.add_argument("--eager", action="store_true", help="timing without CUDA graphs")
    ap.add_argument("--seed", default="7",
                    help="timing: comma list of none (unseeded), req (seed i per request), an int (one seed for all)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--dup", default="1", help="timing: comma list; each prompt this many times (GRPO groups)")
    ap.add_argument("--capture-max", type=int, default=0, help="largest CUDA graph batch (0: vLLM default)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = {"args": vars(a), "env": {k: v for k, v in os.environ.items() if k.startswith(("OELLM_", "VLLM_"))}}
    res[a.mode] = timing(a) if a.mode == "timing" else breakdown(a)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
