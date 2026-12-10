#!/usr/bin/env python
"""Power sampling vs standard sampling on MATH-style problems (resumable JSONL, one row per sample).

    python scripts/posttrain/sampling/power_sample_math.py --data MATH500.json --n 100 \
        --backend openai --base-url http://127.0.0.1:8000/v1 --model <served name> --tokenizer <path> \
        --methods greedy,temp1:16,lowtemp:16,power:4 --out results.jsonl --time-limit 1700

Methods: greedy (T=0), temp1 (T=1), lowtemp (T=1/alpha), power (block MH, oellm_autoexp.sampling);
"name:k" draws k samples per problem. Rows already in --out are skipped, so the script can be run in
time-limited chunks (--time-limit stops starting new work; power chains still running --chain-grace
seconds later are checkpointed to <out>.chains.json and resumed by the next run). Data: JSON list or
JSONL with prompt/problem/question and answer fields. Summarise with summarize_power_math.py.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))

from oellm_autoexp.rl.rewards.math_verifier import answers_equivalent, extract_answer  # noqa: E402
from oellm_autoexp.sampling.power import PowerConfig, power_sample  # noqa: E402

# reference repo (constants.py) prompt for base models (it never .format()s the string, so its prompt
# literally ends in "\\boxed{{}}."; ours ends in "\\boxed{}.")
PROMPTS = {
    "rws": "Can you solve the following math problem? {q} Please reason step by step, and put your final "
           "answer within \\boxed{{}}.",
}


def load_data(path: str) -> list[dict]:
    with open(path) as f:
        rows = json.load(f) if path.endswith(".json") else [json.loads(x) for x in f if x.strip()]
    out = []
    for r in rows:
        q = r.get("prompt") or r.get("problem") or r.get("question")
        out.append({"q": q, "answer": str(r["answer"]), "id": r.get("id", r.get("unique_id"))})
    return out


def parse_methods(spec: str) -> list[tuple[str, int]]:
    out = []
    for item in spec.split(","):
        name, _, k = item.partition(":")
        out.append((name, int(k or 1)))
    return out


def build_backend(args, tok):
    eos = [tok.eos_token_id] + [int(x) for x in args.extra_eos.split(",") if x]
    try:  # vLLM also stops on generation_config.json's eos ids
        import transformers

        g = transformers.GenerationConfig.from_pretrained(args.tokenizer or args.model).eos_token_id
        eos += [g] if isinstance(g, int) else list(g or [])
    except (OSError, ValueError):
        pass
    eos = sorted(set(e for e in eos if e is not None))
    if args.backend == "openai":
        from oellm_autoexp.sampling.openai_backend import OpenAIBackend

        return OpenAIBackend(args.base_url, args.model, eos, top_logprobs=args.top_logprobs,
                             max_concurrency=args.concurrency)
    import torch
    import transformers

    from oellm_autoexp.sampling.hf_backend import HFBackend

    model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    return HFBackend(model, eos, pad_id=tok.pad_token_id or 0, max_batch=args.hf_max_batch,
                     generator=torch.Generator(device="cuda").manual_seed(args.seed))


async def main_async(args) -> None:
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    data = load_data(args.data)[args.start : args.start + args.n]
    backend = build_backend(args, tok)
    cfg = PowerConfig(alpha=args.alpha, max_new_tokens=args.max_new_tokens, block_size=args.block_size,
                      n_mcmc=args.n_mcmc, reference_compat=args.reference_compat)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["idx"], r["method"], r["sample"]))
    units = []
    for i, row in enumerate(data):
        idx = args.start + i
        for method, k in parse_methods(args.methods):
            units += [(idx, row, method, s) for s in range(k) if (idx, method, s) not in done]
    print(f"{len(units)} units to run ({len(done)} done)", flush=True)
    t_end = time.time() + args.time_limit
    # power chains still running at the deadline are checkpointed and resumed by the next run
    ckpt_path = args.out + ".chains.json"
    chains = json.load(open(ckpt_path)) if os.path.exists(ckpt_path) else {}
    stop_at = t_end + args.chain_grace

    def save_chains():
        tmp = ckpt_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(chains, f)
        os.replace(tmp, ckpt_path)

    resumed = sum(1 for u in units if u[2] == "power" and f"{u[0]}:{u[3]}" in chains)
    print(f"{resumed} power chains resume from {ckpt_path}", flush=True)
    # resumed chains first, so they finish
    units.sort(key=lambda u: not (u[2] == "power" and f"{u[0]}:{u[3]}" in chains))
    queue: asyncio.Queue = asyncio.Queue()
    for u in units:
        queue.put_nowait(u)
    out = open(args.out, "a")
    n_written = 0

    async def run_unit(idx, row, method, s):
        prompt = tok.encode(PROMPTS[args.prompt].format(q=row["q"]))
        if args.clip_vocab:  # tiny random exports have a small embedding (plumbing tests only)
            prompt = [t % args.clip_vocab for t in prompt]
        t0 = time.time()
        if method == "power":
            key = f"{idx}:{s}"
            prev = chains.get(key)
            rng = random.Random(hash((args.seed, idx, s, prev["attempts"] if prev else 0)))
            res = await power_sample(backend, prompt, cfg, rng, resume=prev, stop_at=stop_at)
            if res.partial:
                chains[key] = res.to_dict()
                save_chains()
                return None
            if chains.pop(key, None) is not None:
                save_chains()
            toks, total, extra = res.tokens, res.total_tokens, {
                "acceptance": res.acceptance, "blocks": res.blocks, "proposal_tokens": res.proposal_tokens,
                "sum_logp": sum(res.logp)}
        else:
            temp = {"greedy": 0.0, "temp1": 1.0, "lowtemp": 1.0 / args.alpha}[method]
            seg = await backend.sample(prompt, args.max_new_tokens, temp)
            toks, total, extra = seg.tokens, len(seg.tokens), {"sum_logp": sum(seg.logp)}
        text = tok.decode(toks, skip_special_tokens=True)
        pred = extract_answer(text)
        return {"idx": idx, "id": row["id"], "method": method, "sample": s, "gen_tokens": len(toks),
                "total_tokens": total, "eos": bool(toks) and toks[-1] in backend.eos_ids,
                "wall": time.time() - t0, "pred": pred, "answer": row["answer"],
                "correct": bool(pred is not None and answers_equivalent(pred, row["answer"])),
                "text": text if args.save_text else None, **extra}

    async def worker():
        nonlocal n_written
        while not queue.empty() and time.time() < t_end:
            u = queue.get_nowait()
            r = await run_unit(*u)
            if r is None:  # checkpointed power chain
                continue
            out.write(json.dumps(r) + "\n")
            out.flush()
            n_written += 1
            if n_written % 25 == 0:
                print(f"{n_written} rows, {time.time() - t_end + args.time_limit:.0f}s", flush=True)

    t0 = time.time()
    await asyncio.gather(*(worker() for _ in range(args.concurrency)))
    out.close()
    stats = {k: getattr(backend, k, None) for k in ("calls", "tokens", "prefill_tokens", "max_logz_gap")}
    print(json.dumps({"rows": n_written, "wall": time.time() - t0, "left": queue.qsize(), **stats}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--backend", choices=["openai", "hf"], default="openai")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="served model name (openai) or HF path (hf)")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--extra-eos", default="", help="comma-separated extra EOS token ids")
    ap.add_argument("--methods", default="greedy,temp1:8,lowtemp:8,power:2")
    ap.add_argument("--alpha", type=float, default=4.0)
    ap.add_argument("--block-size", type=int, default=192)
    ap.add_argument("--n-mcmc", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=3072)
    ap.add_argument("--reference-compat", action="store_true")
    ap.add_argument("--prompt", default="rws", choices=sorted(PROMPTS))
    ap.add_argument("--top-logprobs", type=int, default=20)
    ap.add_argument("--concurrency", type=int, default=128)
    ap.add_argument("--hf-max-batch", type=int, default=32)
    ap.add_argument("--time-limit", type=float, default=1e9, help="seconds: no new units afterwards")
    ap.add_argument("--chain-grace", type=float, default=120.0,
                    help="seconds after --time-limit at which running power chains checkpoint and stop")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-text", action="store_true")
    ap.add_argument("--clip-vocab", type=int, default=0, help="map prompt ids mod N (tiny test exports)")
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
