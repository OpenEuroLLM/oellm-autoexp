#!/usr/bin/env python3
"""Prefix caching of oellm_ambitious (vLLM mamba_cache_mode align) on the RL request patterns: exactness against a
no-cache reference, and the prefill tokens a hit saves vs an ideal cache that reuses every shared prefix.

Scenarios (one engine per cache config, teacher-forced: every config gets the reference run's prompts):
  grpo       G prompts x n samples (separate requests, sent together like the RL client), then the same again
             (a resend of a cached prompt)
  multiturn  E episodes sharing a system prompt; turn t+1 = turn t's prompt + its output + a tool result, so a
             hit past the previous prompt needs a state cached during decode

    python prefix_ckpt_check.py check --model <export> --work <dir> [--configs default,dense] [--corrupt]
    python prefix_ckpt_check.py check --variant mix --work <dir>      (builds a tiny fp32 export, dense routing)

Cache configs: off (reference), default (vLLM's align defaults), dense (--prefix-cache-retention-interval None:
keep every block-aligned state, decode included), ret<N> (one per N tokens), pmu<N> (--prefix-match-unit N),
spec (default + ngram_gpu k=3); combine with '+', e.g. dense+spec.
--corrupt ckda,engram adds negative controls (must be detected): dense, and after every batch the cached CKDA
(recurrent + conv) or Engram (n-gram history + conv window) states are zeroed, so a hit restores a lost state. --long-memory: the tiny export's CKDA decays ~0 (dt_bias
-8; the random init forgets within a few tokens, so a stale state would barely show).
Prints PCACHE lines: per config and scenario max |dlogprob| vs the reference (until the first greedy divergence),
prompt tokens, cached tokens, ideal cached tokens, and the wall time of each scenario.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path


def build_requests(a, ref):
    """Turn lists of prompts; with a reference, multi-turn prompts are extended with its outputs."""
    rng = random.Random(1)
    hi = min(a.vocab, 1000) - 1
    toks = lambda n: [rng.randint(100, hi) for _ in range(n)]  # noqa: E731
    grpo = [[1] + toks(L + rng.randint(0, 99)) for L in a.grpo_lens]
    system = [1] + toks(a.system_len)
    tasks = [toks(rng.randint(100, 400)) for _ in range(a.episodes)]
    tools = [[toks(rng.randint(50, a.tool_max)) for _ in range(a.turns)] for _ in range(a.episodes)]
    return grpo, system, tasks, tools


def child(a) -> int:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams

    cfg = a.cache.split("+")
    kw = dict(model=a.model, trust_remote_code=True, skip_tokenizer_init=True, dtype=a.dtype,
              enforce_eager=a.eager, max_model_len=a.max_len, gpu_memory_utilization=a.gpu_mem,
              enable_prefix_caching="off" not in cfg, max_num_batched_tokens=a.max_batched, seed=0)
    for c in cfg:
        if c == "dense":
            kw["prefix_cache_retention_interval"] = None
        elif c.startswith("ret"):
            kw["prefix_cache_retention_interval"] = int(c[3:])
        elif c.startswith("pmu"):
            kw["prefix_match_unit"] = int(c[3:])
        elif c == "spec":
            kw["speculative_config"] = dict(method="ngram_gpu", num_speculative_tokens=3, prompt_lookup_min=2,
                                            prompt_lookup_max=5)
    llm = LLM(**kw)
    cc = llm.llm_engine.vllm_config.cache_config
    print("PCACHE_CONFIG", a.cache, {k: getattr(cc, k, None) for k in (
        "enable_prefix_caching", "mamba_cache_mode", "block_size", "mamba_block_size", "hash_block_size",
        "cache_hit_alignment_tokens", "prefix_cache_retention_interval", "num_gpu_blocks")}, flush=True)
    wipe = []
    if a.corrupt:  # control: the cached states of one layer kind are lost (zeroed) after every batch
        ctx = llm.llm_engine.vllm_config.compilation_config.static_forward_context
        kind = {"ckda": "OellmCKDA", "engram": "OellmEngram"}[a.corrupt]
        wipe = [t for layer in ctx.values() if type(layer).__name__ == kind for t in layer.kv_cache]
        assert wipe, f"no {kind} state tensors found"
    ref = json.load(open(a.ref)) if a.ref else None
    a.vocab = llm.llm_engine.model_config.hf_config.vocab_size
    grpo, system, tasks, tools = build_requests(a, ref)
    temp = 0.0 if a.exact else 1.0
    sp = lambda n: SamplingParams(temperature=temp, max_tokens=n, logprobs=0, detokenize=False,  # noqa: E731
                                  ignore_eos=True, seed=None if a.exact else 0)

    def run(prompts, gen):
        t0 = time.perf_counter()
        outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp(gen), use_tqdm=False)
        dt = time.perf_counter() - t0
        for t in wipe:
            t.zero_()
        return dt, [{"prompt": p, "gen": list(o.outputs[0].token_ids),
                     "lp": [float(d[t].logprob) for d, t in zip(o.outputs[0].logprobs, o.outputs[0].token_ids)],
                     "cached": int(o.num_cached_tokens or 0)} for p, o in zip(prompts, outs)]

    res = {}
    # grpo: n samples per prompt as separate requests in one batch, twice (the second round resends them)
    for rnd in ("grpo_cold", "grpo_resend"):
        prompts = [p for p in grpo for _ in range(a.n)]
        res[rnd] = run(prompts, a.gen)
    # multiturn: all episodes' turn t in one batch; the next prompt appends the (reference) output + a tool result
    hist = [system + t for t in tasks]
    for turn in range(a.turns):
        dt, out = run(hist, a.turn_gen)
        res[f"turn{turn}"] = (dt, out)
        src = ref[f"turn{turn}"][1] if ref else out
        hist = [h + o["gen"] + tools[e][turn] for e, (h, o) in enumerate(zip(hist, src))]
    if a.solo:
        res["solo"] = solo(run, a)
    json.dump(res, open(a.out, "w"))
    return 0


def solo(run, a):
    """Single requests, so batch composition cannot change the numerics. Per prompt (lengths off the block grid):
    resend: the same request again, served from the prompt checkpoint, must be bit-identical (same chunk split);
    cont: prompt + output[:j], 1 token: resumes from the newest checkpoint (a decode-time one under dense retention)
    and recomputes the rest by chunked prefill; its logprob must match the original decode's logprob of output[j] up
    to the chunk-vs-recurrent kernel difference over < block tokens (a dropped state shows as a large jump)."""
    rng = random.Random(2)
    hi = min(a.vocab, 1000) - 1
    out = []
    for L in a.solo_lens:
        p = [1] + [rng.randint(100, hi) for _ in range(L)]
        _, (cold,) = run([p], a.solo_gen)
        _, (warm,) = run([p], a.solo_gen)
        j = a.solo_gen - 1
        _, (cont,) = run([p + cold["gen"][:j]], 1)
        out.append({"len": len(p), "resend_maxd": max(abs(x - y) for x, y in zip(cold["lp"], warm["lp"])),
                    "resend_same": cold["gen"] == warm["gen"], "resend_cached": warm["cached"],
                    "cont_d": abs(cont["lp"][0] - cold["lp"][j]) if cont["gen"][0] == cold["gen"][j] else None,
                    "cont_cached": cont["cached"], "cont_len": len(p) + j})
    return out


def lcp(x, y):
    n = 0
    for u, v in zip(x, y):
        if u != v:
            break
        n += 1
    return n


def ideal_cached(res):
    """Per scenario: the cached tokens of a cache that reuses the longest prefix shared with any earlier request
    (prompt + output of a previous batch; for requests of the same batch, an identical earlier prompt)."""
    seen, ideal = [], {}
    for name, (_, out) in ((k, v) for k, v in res.items() if k != "solo"):
        tot = 0
        for i, o in enumerate(out):
            p = o["prompt"]
            best = max([lcp(p, s) for s in seen] + [lcp(p, q["prompt"]) for q in out[:i]] + [0])
            tot += min(best, len(p) - 1)
        ideal[name] = tot
        seen += [o["prompt"] + o["gen"] for o in out]
    return ideal


def compare(ref, res, tol):
    worst, ok = {}, True
    for name, (_, out) in ((k, v) for k, v in res.items() if k != "solo"):
        maxd, div = 0.0, 0
        for o, r in zip(out, ref[name][1]):
            f = next((i for i, (x, y) in enumerate(zip(o["gen"], r["gen"])) if x != y), None)
            div += f is not None
            n = len(o["gen"]) if f is None else f
            maxd = max([maxd] + [abs(x - y) for x, y in zip(o["lp"][:n], r["lp"][:n])])
        worst[name] = (maxd, div)
        ok &= maxd <= tol
    return ok, worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["check", "child"])
    ap.add_argument("--model", default="")
    ap.add_argument("--variant", default="", help="tiny export variant of prefix_cache_check.py (fp32, dense MoE)")
    ap.add_argument("--work", default="/tmp/prefix_ckpt_check")
    ap.add_argument("--configs", default="default,dense")
    ap.add_argument("--corrupt", default="", help="ckda,engram: negative controls (check), one of them (child)")
    ap.add_argument("--long-memory", action="store_true")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--eager", type=int, default=1)
    ap.add_argument("--exact", type=int, default=1, help="greedy (1) or temperature 1 with a seed (0, timing)")
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--max-batched", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.4)
    ap.add_argument("--grpo-lens", default="1000,1700,2500,3300")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--system-len", type=int, default=600)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--turns", type=int, default=6)
    ap.add_argument("--turn-gen", type=int, default=200)
    ap.add_argument("--tool-max", type=int, default=300)
    ap.add_argument("--tol", type=float, default=5e-3)
    ap.add_argument("--solo-strict", type=int, default=1, help="solo checks decide PASS (the batched ones only report)")
    ap.add_argument("--solo", type=int, default=1, help="add the single-request resend / continuation checks")
    ap.add_argument("--solo-lens", default="700,1333")
    ap.add_argument("--solo-gen", type=int, default=300)
    ap.add_argument("--solo-tol", type=float, default=0.05, help="cont: max |dlogprob| (decode vs prefill floor)")
    ap.add_argument("--cache", default="off")
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    a.grpo_lens = [int(x) for x in a.grpo_lens.split(",")]
    a.solo_lens = [int(x) for x in a.solo_lens.split(",")]
    if a.mode == "child":
        a.eager, a.exact = bool(a.eager), bool(a.exact)
        return child(a)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    model = a.model
    if a.variant:
        sys.path.insert(0, str(Path(__file__).parent))
        from prefix_cache_check import VARIANTS

        d = work / f"tiny_{a.variant}{'_long' if a.long_memory else ''}"
        if not (d / "config.json").exists():
            from oellm_autoexp.hf_export import vllm_parity as vp

            blocks = VARIANTS[a.variant]
            vp.build_tiny(d, residual="mhc", sign_hash=True, quantile=False, pab=True, blocks=blocks, router_std=2.0,
                          engram_gates=vp._BRANCH_GATES if "engram" in blocks else None)
            c = json.loads((d / "config.json").read_text())
            c["num_experts_per_tok"] = c["num_experts"]  # dense routing: no top-k flips between paths
            (d / "config.json").write_text(json.dumps(c, indent=1))
            if a.long_memory:
                import torch
                from safetensors.torch import load_file, save_file

                for f in d.glob("*.safetensors"):
                    sd = load_file(f)
                    for k in sd:
                        if k.endswith("dt_bias"):
                            sd[k] = torch.empty_like(sd[k]).uniform_(-9.0, -7.0)
                    save_file(sd, f, metadata={"format": "pt"})
        model = str(d)
    passthrough = []
    for k in ("dtype", "eager", "exact", "max_len", "max_batched", "gpu_mem", "n", "gen", "system_len", "episodes",
              "turns", "turn_gen", "tool_max", "solo", "solo_gen"):
        passthrough += [f"--{k.replace('_', '-')}", str(getattr(a, k))]
    passthrough += ["--grpo-lens", ",".join(map(str, a.grpo_lens)), "--solo-lens", ",".join(map(str, a.solo_lens))]

    def launch(cache, ref="", corrupt=""):
        out = work / f"{cache}{'_corrupt_' + corrupt if corrupt else ''}.json"
        cmd = [sys.executable, __file__, "child", "--model", model, "--cache", cache, "--out", str(out)] + passthrough
        cmd += ["--ref", ref] if ref else ["--solo", "0"]
        cmd += ["--corrupt", corrupt] if corrupt else []
        r = subprocess.run(cmd, capture_output=True, text=True)
        for line in r.stdout.splitlines():
            if line.startswith("PCACHE_CONFIG"):
                print(line, flush=True)
        if r.returncode:
            print(f"PCACHE {cache} ERROR:\n{r.stderr[-4000:]}", flush=True)
            return None
        return json.load(open(out))

    ref = launch("off")
    if ref is None:
        return 1
    ref_path = str(work / "off.json")
    ideal = ideal_cached(ref)
    runs = [(c, "") for c in a.configs.split(",") if c] + [("dense", c) for c in a.corrupt.split(",") if c]
    ok = True
    for cache, corrupt in runs:
        res = launch(cache, ref_path, corrupt)
        if res is None:
            ok = False
            continue
        good, worst = compare(ref, res, a.tol)
        label = cache + (f" (negative control: {corrupt} states zeroed between batches)" if corrupt else "")
        solo_ok = []
        for r in res.pop("solo", []):
            sgood = r["resend_maxd"] == 0.0 and r["resend_same"] and r["cont_d"] is not None and r["cont_d"] <= a.solo_tol
            print(f"PCACHE {label} solo len {r['len']}: resend max|dlp| {r['resend_maxd']:.1e} (cached {r['resend_cached']}),"
                  f" cont len {r['cont_len']} |dlp| {r['cont_d'] if r['cont_d'] is None else round(r['cont_d'], 6)}"
                  f" (cached {r['cont_cached']}) {'ok' if sgood else 'BAD'}", flush=True)
            solo_ok.append(sgood)
        if a.solo_strict and solo_ok:
            good = all(solo_ok)
        for name, (dt, out) in res.items():
            prompt = sum(len(o["prompt"]) for o in out)
            cached = sum(o["cached"] for o in out)
            print(f"PCACHE {label} {name}: max|dlp| {worst[name][0]:.2e} diverged {worst[name][1]}/{len(out)} "
                  f"prompt {prompt} cached {cached} ideal {ideal[name]} recompute {prompt - cached} "
                  f"(ideal {prompt - ideal[name]}) time {dt:.2f}s ref {ref[name][0]:.2f}s", flush=True)
        verdict = ("PASS" if not good else "FAIL (control not detected)") if corrupt else ("PASS" if good else "FAIL")
        ok &= (not good) if corrupt else good
        print(f"PCACHE {label}: {verdict}", flush=True)
    print("PCACHE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
