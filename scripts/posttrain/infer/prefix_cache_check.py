#!/usr/bin/env python3
"""Exactness of vLLM prefix caching (mamba_cache_mode align) for oellm_ambitious: the same requests cold, then
warm (served from the prefix cache), then a second warm round with new suffixes behind the cached prompts; every
warm logprob must equal the cold one to fp32 noise. Per layer-kind variant of a tiny random export (built with
oellm_autoexp.hf_export.vllm_parity.build_tiny, fp32, eager), or any --model.

    python prefix_cache_check.py --variants attn,ckda,engram,kvshare,mix --work <dir>
    python prefix_cache_check.py --model <export> [--dtype bfloat16]

Prints PREFIX_CACHE <variant> PASS|FAIL lines (tolerance --tol on |logprob_warm - logprob_cold|).
"""
import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

VARIANTS = {
    "attn": ["attention", "moe", "attention", "moe"],
    "ckda": ["attention", "ckda", "moe", "ckda", "moe"],
    "engram": ["attention", "engram", "moe", "attention", "moe"],
    "kvshare": ["attention", "moe", "kvshare", "moe"],
    "mix": ["attention", "moe", "engram", "ckda", "moe", "kvshare", "moe", "attention", "moe", "ckda", "moe",
            "kvshare", "moe"],
}


def child(a) -> int:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    llm = LLM(model=a.model, trust_remote_code=True, skip_tokenizer_init=True, dtype=a.dtype, enforce_eager=True,
              max_model_len=4096, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=a.cache == "on",
              max_num_batched_tokens=a.max_batched, seed=0)
    vocab = llm.llm_engine.model_config.hf_config.vocab_size
    rng = random.Random(0)
    hi = min(vocab, 1000) - 1
    shared = [1] + [rng.randint(100, hi) for _ in range(a.prompt_len)]
    prompts = [shared + [rng.randint(100, hi) for _ in range(rng.randint(1, 40))] for _ in range(4)]
    sp = SamplingParams(temperature=0.0, max_tokens=a.gen, logprobs=0, detokenize=False, ignore_eos=True)
    rounds = []
    for r in range(3):  # cold, warm (identical requests), warm with a new suffix after each prompt's own output
        if r == 2:
            prompts = [p + o[:16] for p, o in zip(prompts, rounds[0]["gen"])]
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, use_tqdm=False)
        rounds.append({"gen": [list(o.outputs[0].token_ids) for o in outs],
                       "lp": [[float(d[t].logprob) for d, t in zip(o.outputs[0].logprobs, o.outputs[0].token_ids)]
                              for o in outs],
                       "cached": [int(o.num_cached_tokens or 0) for o in outs]})
    json.dump(rounds, open(a.out, "w"))
    return 0


def compare(cold, warm, tol):
    ident, maxd, first = 0, 0.0, []
    for g1, g2, l1, l2 in zip(cold["gen"], warm["gen"], cold["lp"], warm["lp"]):
        f = next((i for i, (x, y) in enumerate(zip(g1, g2)) if x != y), None)
        ident += f is None
        n = len(g1) if f is None else f + 1
        maxd = max([maxd] + [abs(x - y) for x, y in zip(l1[:n], l2[:n])])
        first.append(f)
    return ident, maxd, first


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--work", default="/tmp/prefix_cache_check")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--prompt-len", type=int, default=700)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--max-batched", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.4)
    ap.add_argument("--tol", type=float, default=1e-3)
    ap.add_argument("--chunk-at", type=int, default=640, help="max_num_batched_tokens of the floor run")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--cache", default="on")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.child:
        return child(a)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    models = {}
    if a.model:
        models["model"] = a.model
    for v in [x for x in a.variants.split(",") if x]:
        d = work / f"tiny_{v}"
        if not (d / "config.json").exists():
            from oellm_autoexp.hf_export import vllm_parity as vp

            vp.build_tiny(d, residual="mhc", sign_hash=True, quantile=False, pab=True, blocks=VARIANTS[v],
                          router_std=2.0, engram_gates=vp._BRANCH_GATES if "engram" in VARIANTS[v] else None)
            cfg = json.loads((d / "config.json").read_text())
            cfg["num_experts_per_tok"] = cfg["num_experts"]  # dense routing: no top-k flips between paths
            (d / "config.json").write_text(json.dumps(cfg, indent=1))
        models[v] = str(d)
    ok = True
    for name, m in models.items():
        res = {}
        # "chunk": no cache, but the prompt prefill split where a cache hit would split it (the first chunk ends
        # at a multiple of the cache block): the numerical floor of a different chunking, for comparison
        for cache, mb in (("on", a.max_batched), ("off", a.max_batched), ("chunk", a.chunk_at)):
            out = work / f"{name}_{cache}.json"
            r = subprocess.run([sys.executable, __file__, "--child", "--model", m, "--cache",
                                "on" if cache == "on" else "off", "--out", str(out),
                                "--dtype", a.dtype, "--prompt-len", str(a.prompt_len), "--gen", str(a.gen),
                                "--max-batched", str(mb), "--gpu-mem", str(a.gpu_mem)],
                               capture_output=True, text=True)
            if r.returncode:
                print(f"PREFIX_CACHE {name} ERROR (cache {cache}):\n{r.stderr[-3000:]}")
                ok = False
                break
            res[cache] = json.load(open(out))
        if len(res) < 3:
            continue
        on, off, ch = res["on"], res["off"], res["chunk"]
        for label, x, y in (("warm vs cold", on[0], on[1]), ("new suffix: cache vs no cache", off[2], on[2]),
                            ("cold: cache vs no cache", off[0], on[0]),
                            ("floor: no cache, other chunking", off[0], ch[0])):
            ident, maxd, first = compare(x, y, a.tol)
            good = maxd <= a.tol
            ok &= good
            print(f"PREFIX_CACHE {name} {label}: {'PASS' if good else 'FAIL'} greedy {ident}/{len(first)} identical, "
                  f"max |dlogprob| {maxd:.2e}, first divergences {first}; cached tokens {y['cached']}")
    print("PREFIX_CACHE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
