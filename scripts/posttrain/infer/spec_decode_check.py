#!/usr/bin/env python3
"""Speculative decoding with oellm_ambitious in vLLM: correctness run + comparison (any export, tiny or 84B).

One engine per call (vllm.LLM, token-id prompts, no tokenizer):

  run      greedy (and optionally temperature-1) generation of --num-prompts prompts with repeated segments (so
           the n-gram proposer finds drafts), --max-tokens each, all submitted at once (max_num_seqs below the
           prompt count, a small max_num_batched_tokens: prefills interleave with speculative decode steps, long
           prompts are chunked). Then every generated sequence is re-scored by prefill (prompt_logprobs) in the
           same engine: the logprob vLLM returned for each sampled token must equal the target model's
           teacher-forced logprob (spec decoding must return the target's logprobs, drafts or not).
           Writes tokens, logprobs, the re-scored logprobs, timings and the spec-decode counters to --out.
  compare  two run outputs (e.g. --spec none vs --spec ngram): identical greedy tokens per prompt, first
           divergence, max |dlogprob| on the common prefix.

    python spec_decode_check.py run --model <export> --out a.json --spec none
    python spec_decode_check.py run --model <export> --out b.json --spec ngram --k 3
    python spec_decode_check.py compare a.json b.json

Prints SPEC_CHECK <name> PASS|FAIL lines. Engine knobs: --dp (data parallel + EP), --eager (no CUDA graphs),
--gpu-mem, --max-model-len; the model's OELLM_* switches come from the environment (vllm_server.sh's defaults).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time


def make_prompts(n: int, vocab: int, seed: int, long_every: int) -> list[list[int]]:
    """Prompts of repeated random segments (copy-heavy, like code / tool output); every long_every-th prompt is
    long (chunked prefill)."""
    rng = random.Random(seed)
    lo, hi = 100, min(vocab, 1000) - 1
    out = []
    for i in range(n):
        seg = [rng.randint(lo, hi) for _ in range(rng.randint(6, 24))]
        reps = 30 if (long_every and i % long_every == long_every - 1) else rng.randint(2, 6)
        p = []
        for _ in range(reps):
            p += seg + [rng.randint(lo, hi) for _ in range(rng.randint(0, 3))]
        out.append([1] + p)
    return out


def counters(llm) -> dict:
    try:
        res = {}
        for m in llm.get_metrics():
            if "spec_decode" in m.name:
                v = getattr(m, "value", None)
                if v is None and hasattr(m, "values"):
                    v = list(m.values)
                res[m.name] = v
        return res
    except Exception as e:  # metrics API differs between versions
        return {"error": repr(e)}


def run(a) -> int:
    if a.dtype == "float32":
        # true fp32: no TF32 in cuDNN convs (Engram's dilated conv) or cuBLAS; the engine in this process so the
        # flags reach it
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
        import torch

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    from vllm import LLM, SamplingParams

    spec = None
    if a.spec == "oracle":
        # test proposer: drafts the reference run's greedy continuation (some drafts corrupted at a random
        # position, so every accepted length 1..k+1 occurs); needs ORACLE_REF=<reference run json>
        os.environ.setdefault("ORACLE_REF", a.oracle_ref)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + ":" + os.environ.get("PYTHONPATH", "")
        spec = {"method": "custom_class", "model": "oracle_proposer.OracleProposer", "num_speculative_tokens": a.k}
    elif a.spec == "repeat":
        # test proposer: always k drafts (the last token repeated) -> constant rejections / recovered tokens
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        os.environ["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__)) + ":" + os.environ.get("PYTHONPATH", "")
        spec = {"method": "custom_class", "model": "oracle_proposer.RepeatProposer", "num_speculative_tokens": a.k}
    elif a.spec != "none":
        spec = {"method": a.spec, "num_speculative_tokens": a.k}
        if a.draft_model:  # a separate drafter checkpoint (dflash, eagle3, draft_model)
            spec["model"] = a.draft_model
        if a.spec in ("ngram", "ngram_gpu"):
            spec.update(prompt_lookup_min=a.lookup_min, prompt_lookup_max=a.lookup_max)
        if a.spec_json:  # more speculative-config keys, e.g. {"draft_sample_method": "probabilistic"}
            spec.update(json.loads(a.spec_json))
    kw = dict(
        model=a.model, trust_remote_code=True, skip_tokenizer_init=True, max_model_len=a.max_model_len,
        gpu_memory_utilization=a.gpu_mem, max_num_seqs=a.max_num_seqs, max_num_batched_tokens=a.max_batched,
        enable_prefix_caching=False, disable_log_stats=False, seed=0, speculative_config=spec,
        data_parallel_size=a.dp, tensor_parallel_size=a.tp, enable_expert_parallel=a.dp * a.tp > 1, dtype=a.dtype,
    )
    if a.eager:
        kw["enforce_eager"] = True
    else:
        kw["compilation_config"] = {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}
    t0 = time.time()
    llm = LLM(**kw)
    t_up = time.time() - t0
    vocab = llm.llm_engine.model_config.hf_config.vocab_size
    if a.prompts_file:  # token-id prompts (e.g. real-text document starts), the first --num-prompts
        prompts = [list(map(int, p)) for p in json.load(open(a.prompts_file))][: a.num_prompts]
    else:
        prompts = make_prompts(a.num_prompts, vocab, a.seed, a.long_every)
    if a.only:
        prompts = [prompts[int(i)] for i in a.only.split(",")]
    res = {"args": vars(a), "engine_up_s": t_up, "prompts": prompts, "runs": {}}
    temps = [0.0] + ([1.0] if a.sampled else [])
    for temp in temps:
        c0 = counters(llm)
        sp = SamplingParams(temperature=temp, max_tokens=a.max_tokens, logprobs=0, detokenize=False,
                            ignore_eos=True, seed=1234 if temp > 0 else None)
        t0 = time.time()
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        dt = time.time() - t0
        gens, lps = [], []
        for o in outs:
            c = o.outputs[0]
            gens.append(list(c.token_ids))
            lps.append([float(d[t].logprob) for d, t in zip(c.logprobs, c.token_ids)])
        # teacher-forced re-scoring of the same tokens by prefill
        rs = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=0, detokenize=False)
        resc = llm.generate([{"prompt_token_ids": p + g} for p, g in zip(prompts, gens)], rs, use_tqdm=False)
        pre = []
        for p, g, o in zip(prompts, gens, resc):
            plp = o.prompt_logprobs
            pre.append([float(plp[len(p) + i][t].logprob) for i, t in enumerate(g)])
        ntok = sum(len(g) for g in gens)
        res["runs"][str(temp)] = {"gen": gens, "logprobs": lps, "rescored": pre, "gen_s": dt,
                                  "tok_per_s": ntok / dt, "counters": counters(llm)}
        d = [abs(x - y) for L1, L2 in zip(lps, pre) for x, y in zip(L1, L2)]
        mean_d = sum(d) / max(1, len(d))
        print(f"[{a.spec} T={temp}] {ntok} tokens in {dt:.1f} s ({ntok / dt:.0f} tok/s); decode vs prefill "
              f"logprobs: mean |d| {mean_d:.4f}, max {max(d):.4f}, >0.05: {sum(x > 0.05 for x in d)}/{len(d)}")
        res["runs"][str(temp)]["decode_vs_prefill"] = {"mean": mean_d, "max": max(d),
                                                       "n_gt_0.05": sum(x > 0.05 for x in d), "n": len(d)}
        if a.tol:
            bad = sum(x > a.tol for x in d)
            print(f"SPEC_CHECK logprobs_{a.spec}_T{temp} {'PASS' if bad == 0 else 'FAIL'}: {bad} of {len(d)} sampled "
                  f"tokens with |returned - re-scored| > {a.tol} (max {max(d):.2e})")
        print(f"[{a.spec} T={temp}] counters {res['runs'][str(temp)]['counters']}")
        c1 = res["runs"][str(temp)]["counters"]
        drafts = (c1.get("vllm:spec_decode_num_drafts") or 0) - (c0.get("vllm:spec_decode_num_drafts") or 0)
        if drafts:  # this temperature's drafts only (the counters are cumulative over the engine's life)
            acc = (c1.get("vllm:spec_decode_num_accepted_tokens") or 0) - (
                c0.get("vllm:spec_decode_num_accepted_tokens") or 0)
            pos = [x - y for x, y in zip(c1.get("vllm:spec_decode_num_accepted_tokens_per_pos") or [],
                                         c0.get("vllm:spec_decode_num_accepted_tokens_per_pos") or [0] * a.k)]
            res["runs"][str(temp)]["acceptance"] = {"drafts": drafts, "accepted": acc, "per_pos": pos,
                                                   "mean_accepted_len": 1 + acc / drafts}
            print(f"SPEC_ACCEPT {a.spec} k={a.k} T={temp}: mean accepted length {1 + acc / drafts:.3f} "
                  f"(drafts {drafts}, accepted {acc}, per position {[round(x / drafts, 3) for x in pos]})")
    with open(a.out, "w") as f:
        json.dump(res, f)
    print(f"wrote {a.out}")
    return 0


def compare(a) -> int:
    x, y = json.load(open(a.a)), json.load(open(a.b))
    ok = True
    gx, gy = x["runs"]["0.0"], y["runs"]["0.0"]
    same, firsts, maxd = 0, [], 0.0
    for t1, t2, l1, l2 in zip(gx["gen"], gy["gen"], gx["logprobs"], gy["logprobs"]):
        f = next((i for i, (u, v) in enumerate(zip(t1, t2)) if u != v), None)
        if f is None and len(t1) == len(t2):
            same += 1
        else:
            firsts.append(f)
        n = len(t1) if f is None else f + 1  # the first divergent token's logprob is still comparable
        maxd = max([maxd] + [abs(u - v) for u, v in zip(l1[:n], l2[:n])])
    n = len(gx["gen"])
    print(f"greedy: {same}/{n} sequences identical; first divergences {firsts}; max |dlogprob| on the common "
          f"prefix {maxd:.4f}")
    print(f"speed: {gx['tok_per_s']:.0f} vs {gy['tok_per_s']:.0f} tok/s (tiny model: not meaningful)")
    for name, r in (("a", x), ("b", y)):
        for temp, run_ in r["runs"].items():
            dv = run_["decode_vs_prefill"]
            good = dv["max"] < a.tol
            ok &= good
            print(f"SPEC_CHECK decode_vs_prefill {name} T={temp} {'PASS' if good else 'FAIL'} "
                  f"(max {dv['max']:.4f}, mean {dv['mean']:.4f})")
    good = same >= a.min_identical * n and maxd < a.tol
    ok &= good
    print(f"SPEC_CHECK greedy_identical {'PASS' if good else 'FAIL'} ({same}/{n}, max |dlp| {maxd:.4f})")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--spec", default="none", help="none | ngram | ngram_gpu | mtp | oracle | repeat | <any vLLM method>")
    r.add_argument("--oracle-ref", default="", help="--spec oracle: the reference run's json")
    r.add_argument("--k", type=int, default=3)
    r.add_argument("--spec-json", default="", help="extra speculative-config keys (json)")
    r.add_argument("--draft-model", default="", help="the drafter checkpoint (--spec dflash / eagle3 / draft_model)")
    r.add_argument("--lookup-min", type=int, default=2)
    r.add_argument("--lookup-max", type=int, default=4)
    r.add_argument("--num-prompts", type=int, default=12)
    r.add_argument("--prompts-file", default="", help="json list of token-id prompts instead of the generated ones")
    r.add_argument("--max-tokens", type=int, default=96)
    r.add_argument("--max-num-seqs", type=int, default=4)
    r.add_argument("--max-batched", type=int, default=256)
    r.add_argument("--max-model-len", type=int, default=2048)
    r.add_argument("--long-every", type=int, default=4)
    r.add_argument("--gpu-mem", type=float, default=0.45)
    r.add_argument("--dp", type=int, default=1, help="offline vLLM refuses DP > 1 in one process: use --tp")
    r.add_argument("--tp", type=int, default=1, help="tensor parallel (+ EP over the same ranks), e.g. 4 for the 84B")
    r.add_argument("--eager", action="store_true")
    r.add_argument("--dtype", default="auto", help="float32: no bf16 noise (tiny models; correctness checks)")
    r.add_argument("--sampled", action="store_true", help="also a temperature-1 run")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--tol", type=float, default=0.0, help="print a PASS/FAIL line: every |returned - re-scored| <= tol")
    r.add_argument("--only", default="", help="comma list: run only these prompt indices")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--tol", type=float, default=0.05)
    c.add_argument("--min-identical", type=float, default=1.0)
    a = ap.parse_args()
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    return run(a) if a.cmd == "run" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
