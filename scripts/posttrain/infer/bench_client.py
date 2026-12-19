#!/usr/bin/env python3
"""Rollout-style decode benchmark against a running vLLM server (scripts/posttrain/rl/vllm_server.sh).

For each concurrency level C it sends C streaming /v1/completions requests at once (token-id prompts: chat
prompts rendered with the export's own chat template, math / code / tool-output copying mixes), max_tokens
fixed, ignore_eos, and reports per-request decode tok/s (tokens after the first / time after the first token),
the aggregate tok/s, time to first token, and the server's speculative-decoding counters (/metrics) over the
level. With --check it also compares greedy outputs between two servers (--ref-url): identical tokens and
logprobs (spec decoding must not change greedy output beyond bf16 batch noise).

    python bench_client.py --url http://127.0.0.1:8300 --tokenizer <export> --levels 4,16,64,128 \
        --max-tokens 512 --temperature 1.0 --out bench.json

C requests over a DP4 server are C/4 per GPU (the server balances them over its DP ranks).

``--replay TRACE --arms g2:lb,g2:aff,...`` replays recorded generation sessions instead (replay_bench.py: the fleet's
real prompt / turn / tool-loop mix, prefix-cache routing arms, server-counter throughput); no tokenizer is loaded.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor

PROMPTS = [
    "Solve step by step: a train travels 240 km in 3 hours, then 180 km in 2 hours. What is its average speed?",
    "Prove that the sum of the first n odd numbers is n^2. Be rigorous.",
    "Find all real x with x^4 - 5x^2 + 4 = 0. Show your work.",
    "A box has 3 red, 4 blue and 5 green balls. Two are drawn without replacement. P(both the same colour)?",
    "Write a Python function that returns the longest palindromic substring of a string, with tests.",
    "Refactor this code to use a dataclass and add type hints:\n\nclass Point:\n    def __init__(self, x, y):\n"
    "        self.x = x\n        self.y = y\n    def dist(self, other):\n        return ((self.x - other.x) ** 2 + "
    "(self.y - other.y) ** 2) ** 0.5\n\nclass Segment:\n    def __init__(self, a, b):\n        self.a = a\n"
    "        self.b = b\n    def length(self):\n        return self.a.dist(self.b)\n",
    "Here is a log file:\n" + "\n".join(f"2026-12-10 08:{i:02d}:13 INFO worker-{i % 4} processed batch {i} in "
                                     f"{0.5 + i % 7 / 10:.1f}s" for i in range(40))
    + "\nList every batch that took longer than 1.0 s, one per line, in the same format.",
    "Translate to German, keeping the markdown structure:\n# Setup\n1. Install the package.\n2. Run `make test`.\n"
    "## Notes\n- The cache lives in `~/.cache`.\n- Delete it to force a rebuild.",
    "What is the derivative of x^x? Explain each step.",
    "Implement binary search in C and explain its invariants.",
    "Summarise the causes of the French revolution in five bullet points.",
    "Given the JSON {\"users\": [{\"name\": \"a\", \"age\": 31}, {\"name\": \"b\", \"age\": 17}, "
    "{\"name\": \"c\", \"age\": 45}]}, write the jq command that lists adult names, then show its output.",
]


def render(tokenizer, text: str, thinking: bool) -> list[int]:
    msgs = [{"role": "user", "content": text}]
    try:
        out = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking)
    except Exception:
        out = tokenizer(text)["input_ids"]
    # transformers 5 returns a BatchEncoding (return_dict default) where 4 returned a plain list
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return [int(x) for x in out]


def stream_one(url: str, prompt, a, seed: int) -> dict:
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=3600)
    if a.api == "chat":
        # our fork serves /v1/chat/completions (token-in-token-out); /v1/completions answers 404 there
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": a.max_tokens, "temperature": a.temperature, "ignore_eos": True, "stream": True,
                "return_token_ids": True}
    else:
        body = {"model": a.model, "prompt": prompt, "max_tokens": a.max_tokens, "temperature": a.temperature,
                "ignore_eos": True, "stream": True, "logprobs": 0, "return_token_ids": True}
    if not a.unseeded:  # a per-request seed (reproducible samples) puts a torch.Generator per request in the sampler
        body["seed"] = seed
    t0 = time.time()
    path = "/v1/chat/completions" if a.api == "chat" else "/v1/completions"
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    resp = conn.getresponse()
    first, toks, lps = None, [], []
    for raw in resp:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            continue
        ch = json.loads(line[5:])["choices"][0]
        ids = ch.get("token_ids") or []
        lp = (ch.get("logprobs") or {}).get("token_logprobs") or []
        if (ids or lp) and first is None:
            first = time.time()
        toks += ids
        lps += [float(x) for x in lp]
    t1 = time.time()
    conn.close()
    n = max(len(toks), len(lps))
    dec = (n - 1) / (t1 - first) if first and n > 1 and t1 > first else 0.0
    return {"ttft": (first or t1) - t0, "total": t1 - t0, "n": n, "decode_tps": dec, "tokens": toks, "lps": lps}


def spec_counters(url: str) -> dict:
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    conn.request("GET", "/metrics")
    text = conn.getresponse().read().decode()
    conn.close()
    out = {}
    for line in text.splitlines():
        m = re.match(r"^(vllm:spec_decode_num_(?:drafts|draft_tokens|accepted_tokens))(?:_total)?(\{[^}]*\})? (\S+)$",
                     line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    return out


def _served_model(url: str) -> str:
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    conn.request("GET", "/v1/models")
    name = json.loads(conn.getresponse().read().decode())["data"][0]["id"]
    conn.close()
    return name


def _replay(a) -> int:
    import os

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import replay_bench

    model = a.model or _served_model(a.url)
    res = replay_bench.replay(a.url, model, a.replay, a.arms, out=a.out, fmt=a.format, dp=a.dp_ranks,
                              slack=a.affinity_slack, concurrency=a.concurrency, warmup_s=a.warmup_s,
                              duration_s=a.duration_s, weights_text=a.weights)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--ref-url", default="", help="--check: a second server (e.g. no speculative decoding)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--api", choices=("chat", "completions"), default="chat",
                    help="chat = /v1/chat/completions (our fork), completions = /v1/completions (upstream vLLM)")
    ap.add_argument("--model", default="", help="served model name (default: read from /v1/models)")
    ap.add_argument("--levels", default="4,16,64")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--unseeded", action="store_true", help="no per-request seed (as RL rollouts sample)")
    ap.add_argument("--out", default="")
    # workload replay (replay_bench.py)
    ap.add_argument("--replay", default="", help="replay trace (workload_trace.py export); --levels is ignored")
    ap.add_argument("--arms", default="g2:lb,g2:aff,g2:off,g1:lb,g1:aff", help="GROUP:MODE[@C],... (replay_bench.py)")
    ap.add_argument("--format", default="ds", choices=("ds", "inkling"), help="request kwargs of the teacher")
    ap.add_argument("--concurrency", type=int, default=384, help="replay: slots per arm (the fleet's per server)")
    ap.add_argument("--dp-ranks", type=int, default=8, help="replay aff arms: the server's DP size")
    ap.add_argument("--affinity-slack", type=int, default=16)
    ap.add_argument("--warmup-s", type=float, default=90)
    ap.add_argument("--duration-s", type=float, default=330)
    ap.add_argument("--weights", default="", help="replay: task=w,... over the trace's fleet weights")
    a = ap.parse_args()
    if a.replay:
        return _replay(a)
    from transformers import AutoTokenizer

    if not a.model:  # the server 404s a request whose model name it does not serve
        try:
            u = urllib.parse.urlparse(a.url)
            conn = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
            conn.request("GET", "/v1/models")
            a.model = json.loads(conn.getresponse().read().decode())["data"][0]["id"]
            conn.close()
            print("served model:", a.model, flush=True)
        except Exception as exc:  # noqa: BLE001
            a.model = "policy"
            print("cannot read /v1/models:", exc, file=sys.stderr)
    if a.api == "chat":
        # chat carries the text; completions carries token ids. The tokenizer is not needed (a Mistral-format
        # checkpoint has only tekken.json, which AutoTokenizer cannot load).
        prompts = list(PROMPTS)
    else:
        tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
        prompts = [render(tok, p, a.thinking) for p in PROMPTS]
    res = {"args": vars(a), "levels": {}}
    for c in [int(x) for x in a.levels.split(",")]:
        before = spec_counters(a.url)
        t0 = time.time()
        with ThreadPoolExecutor(c) as ex:
            outs = list(ex.map(lambda i: stream_one(a.url, prompts[i % len(prompts)], a, i), range(c)))
        wall = time.time() - t0
        after = spec_counters(a.url)
        d = {k: after.get(k, 0) - before.get(k, 0) for k in after}
        acc_len = (1 + d.get("vllm:spec_decode_num_accepted_tokens", 0) / d["vllm:spec_decode_num_drafts"]
                   if d.get("vllm:spec_decode_num_drafts") else None)
        dec = sorted(o["decode_tps"] for o in outs)
        row = {"concurrency": c, "wall_s": wall, "agg_tps": sum(o["n"] for o in outs) / wall,
               "decode_tps_mean": sum(dec) / len(dec), "decode_tps_p10": dec[len(dec) // 10],
               "ttft_mean": sum(o["ttft"] for o in outs) / len(outs), "spec": d, "mean_accepted_len": acc_len}
        if a.temperature == 0.0:  # greedy: keep the outputs for an offline identical-output check
            row["outputs"] = [o["tokens"] for o in outs]
        res["levels"][c] = row
        print(f"C={c:4d}: per-request decode {row['decode_tps_mean']:6.1f} tok/s (p10 {row['decode_tps_p10']:.1f}), "
              f"aggregate {row['agg_tps']:7.0f} tok/s, ttft {row['ttft_mean']:.2f} s, accepted len {acc_len}",
              flush=True)
    if a.check and a.ref_url:
        a.temperature = 0.0
        ok = 0
        for i, p in enumerate(prompts):
            x, y = stream_one(a.url, p, a, i), stream_one(a.ref_url, p, a, i)
            f = next((j for j, (u, v) in enumerate(zip(x["tokens"], y["tokens"])) if u != v), None)
            ok += f is None
            print(f"greedy prompt {i}: {'identical' if f is None else f'first divergence at {f}'}")
        res["greedy_identical"] = f"{ok}/{len(prompts)}"
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
