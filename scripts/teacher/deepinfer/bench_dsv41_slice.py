#!/usr/bin/env python3
"""Decode / prefill throughput of a DeepSeek-V4.1-Flash real-weight slice (make_dsv41_slice.py) in vLLM on one
GPU, with and without DSpark speculative decoding.

Per batch size B: B random-token prompts of --prompt-len tokens; generate --short and --long tokens (ignore_eos)
in two calls; decode step time = (t_long - t_short) / (long - short) engine steps. With DSpark the acceptance on a
slice is meaningless (the drafter was trained against all 40 layers), so --synthetic-al fixes the accepted length
(vLLM's synthetic_acceptance_length, as InferenceX does with the golden AL 3.51) and the step count is
tokens / AL; what is measured is the cost of a verify step + the drafter, i.e. the spec-decode speedup at that AL.

    $TEACHER_PY bench_dsv41_slice.py --model <slice dir> --batches 1,8,32,64,128 [--dspark 5 --synthetic-al 3.51]
"""
import argparse
import json
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--batches", default="1,8,32,64,128")
    p.add_argument("--prompt-len", type=int, default=1024)
    p.add_argument("--short", type=int, default=8)
    p.add_argument("--long", type=int, default=72)
    p.add_argument("--dspark", type=int, default=0, help="num_speculative_tokens (0 = no spec decoding)")
    p.add_argument("--synthetic-al", type=float, default=None)
    p.add_argument("--adaptive", action="store_true", help="enable_adaptive_verification")
    p.add_argument("--max-num-seqs", type=int, default=128)
    p.add_argument("--max-model-len", type=int, default=4096)
    p.add_argument("--mem", type=float, default=0.92)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--pp", type=int, default=1)
    p.add_argument("--ep", action="store_true", help="enable_expert_parallel (EP over the TP ranks)")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--lm-only", action="store_true", help="language_model_only (skip the vision tower)")
    p.add_argument("--extra", default="{}", help="more LLM(...) kwargs as json")
    p.add_argument("--out", default=None, help="append one json line per batch size")
    p.add_argument("--tag", default="", help="free-form label stored in each row")
    a = p.parse_args()

    import numpy as np
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    kw = dict(model=a.model, trust_remote_code=True, tensor_parallel_size=a.tp, pipeline_parallel_size=a.pp, max_model_len=a.max_model_len,
              gpu_memory_utilization=a.mem, max_num_seqs=a.max_num_seqs, enforce_eager=a.eager,
              enable_prefix_caching=False, max_num_batched_tokens=8192)
    if a.dspark:
        spec = {"method": "dspark", "num_speculative_tokens": a.dspark,
                "enable_adaptive_verification": bool(a.adaptive)}
        if a.synthetic_al:
            spec["synthetic_acceptance_length"] = a.synthetic_al
            spec["rejection_sample_method"] = "synthetic"
        kw["speculative_config"] = spec
    if a.ep:
        kw["enable_expert_parallel"] = True
    if a.lm_only:
        kw["language_model_only"] = True
    kw.update(json.loads(a.extra))
    t0 = time.time()
    llm = LLM(**kw)
    up = time.time() - t0
    print(f"BENCH engine up {up:.0f} s (vllm {vllm.__version__}, dspark={a.dspark}, al={a.synthetic_al})", flush=True)

    rng = np.random.default_rng(0)
    vocab = 120000
    rows = []
    for B in [int(x) for x in a.batches.split(",")]:
        prompts = [TokensPrompt(prompt_token_ids=rng.integers(1000, vocab, a.prompt_len).tolist()) for _ in range(B)]
        times = {}
        for T in (a.short, a.long, a.short, a.long):  # second pair is the measurement (first is warm-up)
            sp = SamplingParams(max_tokens=T, temperature=0.0, ignore_eos=True)
            t = time.perf_counter()
            outs = llm.generate(prompts, sp, use_tqdm=False)
            times[T] = time.perf_counter() - t
            assert all(len(o.outputs[0].token_ids) == T for o in outs)
        dt = times[a.long] - times[a.short]
        ntok = a.long - a.short
        tok_s = B * ntok / dt
        step_ms = dt / ntok * 1e3 * (a.synthetic_al or 1.0) if a.dspark else dt / ntok * 1e3
        row = dict(tag=a.tag, vllm=vllm.__version__, tp=a.tp, pp=a.pp, ep=a.ep, model=a.model, B=B, prompt_len=a.prompt_len, dspark=a.dspark,
                   synthetic_al=a.synthetic_al, adaptive=a.adaptive, decode_tok_s=round(tok_s, 1),
                   ms_per_token_per_req=round(dt / ntok * 1e3, 3), engine_step_ms=round(step_ms, 3),
                   prefill_plus_short_s=round(times[a.short], 3), prefill_tok_s=round(B * a.prompt_len / times[a.short], 0))
        rows.append(row)
        print("BENCH " + json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
    print("BENCH DONE", flush=True)


if __name__ == "__main__":
    main()
