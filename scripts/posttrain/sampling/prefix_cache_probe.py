#!/usr/bin/env python
"""Does a vLLM server reuse the prefix of a power-sampling proposal, and is the reuse exact?

Sends the requests an MH step makes -- a long prompt+generation x, then proposals that resample from
positions t inside it -- and reads the server's prefix-cache counters (/metrics) around each request.
The greedy continuations and their logprobs are written to --out, so two runs (prefix caching on / off)
can be compared with --compare: equal tokens and |dlogp| at bf16 noise level mean the reused prefix
state (KV and, for hybrids, the recurrent state at the block boundary) is exact.

    prefix_cache_probe.py --base-url http://127.0.0.1:8000/v1 --model policy --tokenizer EXPORT --out a.json
    prefix_cache_probe.py --compare a.json b.json
"""

from __future__ import annotations

import argparse
import json
import re
import time

import httpx


def metrics(base: str) -> dict[str, float]:
    text = httpx.get(base.rsplit("/v1", 1)[0] + "/metrics", timeout=30).text
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = re.match(r"^(vllm:prefix_cache_(?:queries|hits)(?:_total)?)\{[^}]*\} ([0-9.eE+-]+)$", line)
        if m:
            key = m.group(1).replace("_total", "")
            out[key] = out.get(key, 0.0) + float(m.group(2))
    return out


def complete(base, model, prompt, max_tokens, temperature=0.0, logprobs=1):
    t0 = time.time()
    r = httpx.post(base + "/completions", timeout=600, json={
        "model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": temperature,
        "logprobs": logprobs, "return_tokens_as_token_ids": True, "skip_special_tokens": False,
        "ignore_eos": True})
    r.raise_for_status()
    c = r.json()["choices"][0]["logprobs"]
    return [int(t.split(":")[1]) for t in c["tokens"]], c["token_logprobs"], time.time() - t0


def run(args) -> None:
    import transformers

    tok = transformers.AutoTokenizer.from_pretrained(args.tokenizer)
    text = ("Power sampling resamples the suffix of a reasoning trace from a random position and accepts "
            "the proposal with the Metropolis-Hastings rule. ") * 200
    base_ids = tok.encode(text)[: args.prefix_len]
    if args.clip_vocab:  # tiny random exports have a small embedding
        base_ids = [t % args.clip_vocab for t in base_ids]
    rows = []
    # x = prompt + greedy generation (as a chain state would be)
    m0 = metrics(args.base_url)
    gen, lp, dt = complete(args.base_url, args.model, base_ids, args.gen_len)
    m1 = metrics(args.base_url)
    rows.append({"what": "initial", "t": None, "tokens": gen, "logp": lp, "sec": dt,
                 "queried": m1.get("vllm:prefix_cache_queries", 0) - m0.get("vllm:prefix_cache_queries", 0),
                 "hit": m1.get("vllm:prefix_cache_hits", 0) - m0.get("vllm:prefix_cache_hits", 0)})
    x = base_ids + gen
    for frac in (0.25, 0.5, 0.75, 0.95):
        t = int(len(x) * frac)
        m0 = metrics(args.base_url)
        g, l, dt = complete(args.base_url, args.model, x[:t], args.gen_len)
        m1 = metrics(args.base_url)
        ref = x[t:t + len(g)]  # greedy from x[:t] must re-create x's own continuation where x has one
        rows.append({"what": "proposal", "t": t, "tokens": g, "logp": l, "sec": dt,
                     "matches_x": g[: len(ref)] == ref, "ref_logp_diff": max(
                         (abs(a - b) for a, b in zip(l, lp[t - len(base_ids):])), default=0.0)
                     if t >= len(base_ids) else None,
                     "queried": m1.get("vllm:prefix_cache_queries", 0) - m0.get("vllm:prefix_cache_queries", 0),
                     "hit": m1.get("vllm:prefix_cache_hits", 0) - m0.get("vllm:prefix_cache_hits", 0)})
    # the same request twice on this server: cold, then served from the prefix cache (if enabled).
    # A fresh prompt (no earlier hits); only the reuse differs between the two answers.
    text2 = "An unrelated paragraph about block-wise Metropolis-Hastings chains and cached states. " * 200
    p2 = tok.encode(text2)[: args.prefix_len - 300]
    if args.clip_vocab:
        p2 = [(t + 7) % args.clip_vocab for t in p2]
    g2, _, _ = complete(args.base_url, args.model, p2, 300)
    x2 = p2 + g2
    t2 = len(p2) + 200  # inside the generated part
    for rep in ("cold", "warm"):
        m0 = metrics(args.base_url)
        g, l, dt = complete(args.base_url, args.model, x2[:t2], 64)
        m1 = metrics(args.base_url)
        rows.append({"what": f"repeat_{rep}", "t": t2, "tokens": g, "logp": l, "sec": dt,
                     "matches_x": g[:100] == x2[t2:t2 + len(g)][:100], "ref_logp_diff": None,
                     "queried": m1.get("vllm:prefix_cache_queries", 0) - m0.get("vllm:prefix_cache_queries", 0),
                     "hit": m1.get("vllm:prefix_cache_hits", 0) - m0.get("vllm:prefix_cache_hits", 0)})
    cold, warm = rows[-2], rows[-1]
    k = next((i for i, (a, b) in enumerate(zip(cold["tokens"], warm["tokens"])) if a != b), len(cold["tokens"]))
    d = max((abs(a - b) for a, b in zip(cold["logp"][: k + 1], warm["logp"][: k + 1])), default=0.0)
    print(f"REPEAT cold-vs-warm: hit {warm['hit']:.0f}/{warm['queried']:.0f}, identical tokens up to {k}/"
          f"{len(cold['tokens'])}, max|dlogp| {d:.4f}")
    for r in rows:
        print(f"{r['what']:9s} t={r['t']} prompt_hit={r['hit']:.0f}/{r['queried']:.0f} tokens  {r['sec']:.3f}s"
              f"  greedy_matches_x={r.get('matches_x')} max|dlogp| vs x={r.get('ref_logp_diff')}")
    with open(args.out, "w") as f:
        json.dump({"prefix_len": len(base_ids), "rows": rows}, f)


def compare(a_path: str, b_path: str) -> None:
    a, b = json.load(open(a_path))["rows"], json.load(open(b_path))["rows"]
    worst = 0.0
    for ra, rb in zip(a, b):
        same = ra["tokens"] == rb["tokens"]
        n = len(ra["tokens"])
        if same:
            d = max(abs(x - y) for x, y in zip(ra["logp"], rb["logp"])) if n else 0.0
        else:
            k = next(i for i, (x, y) in enumerate(zip(ra["tokens"], rb["tokens"])) if x != y)
            d = max((abs(x - y) for x, y in zip(ra["logp"][:k + 1], rb["logp"][:k + 1])), default=0.0)
        worst = max(worst, d)
        print(f"{ra['what']:9s} t={ra['t']} same_tokens={same} max|dlogp|={d:.4f}  "
              f"hit a={ra['hit']:.0f} b={rb['hit']:.0f}")
    print(f"PREFIX_PROBE_COMPARE worst |dlogp| {worst:.4f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="policy")
    ap.add_argument("--tokenizer")
    ap.add_argument("--prefix-len", type=int, default=1500)
    ap.add_argument("--gen-len", type=int, default=256)
    ap.add_argument("--out")
    ap.add_argument("--clip-vocab", type=int, default=0)
    ap.add_argument("--compare", nargs=2)
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
    else:
        run(args)


if __name__ == "__main__":
    main()
