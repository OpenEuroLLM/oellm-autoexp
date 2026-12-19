"""Smoke + throughput check of a LUMI teacher server (OpenAI API)."""
import argparse, asyncio, json, time

from openai import AsyncOpenAI

PROMPTS = [
    "What is the capital of Australia? Answer in one word.",
    "Compute 37 * 43. Give only the number.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "Translate to German: 'The weather is nice today, let us go for a walk.'",
    "A train leaves at 9:40 and arrives at 13:15. How long is the trip? Explain briefly.",
]


def extra(which: str, think: bool) -> dict:
    if which == "ds41":
        return {"chat_template_kwargs": {"thinking_mode": "thinking" if think else "chat",
                                         "reasoning_effort": 30}}
    return {"reasoning_effort": "low"} if think else {}


async def one(c, which, prompt, max_tokens, think):
    t = time.time()
    r = await c.chat.completions.create(
        model="teacher", messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens, temperature=1.0 if think else 0.0, extra_body=extra(which, think))
    m = r.choices[0].message
    return dict(content=m.content, reasoning=getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None),
                ctoks=r.usage.completion_tokens, ptoks=r.usage.prompt_tokens, s=time.time() - t,
                finish=r.choices[0].finish_reason)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8400")
    ap.add_argument("--which", default="ds41")
    ap.add_argument("--conc", default="1,8,32,64")
    ap.add_argument("--bench-tokens", type=int, default=512)
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--skip-correctness", action="store_true")
    a = ap.parse_args()
    import functools
    global print
    print = functools.partial(print, flush=True)
    c = AsyncOpenAI(base_url=a.url + "/v1", api_key="x", timeout=3600)
    if a.profile:
        import requests
        # warm up, then profile a short decode window at concurrency 16
        await asyncio.gather(*[c.chat.completions.create(model="teacher", messages=[{"role": "user", "content": "Count to 20."}],
            max_tokens=32, extra_body=extra(a.which, False)) for _ in range(16)])
        requests.post(a.url + "/start_profile")
        t = time.time()
        await asyncio.gather(*[c.chat.completions.create(model="teacher", messages=[{"role": "user", "content": f"Story {i}"}],
            max_tokens=24, extra_body={**extra(a.which, False), "ignore_eos": True}) for i in range(16)])
        requests.post(a.url + "/stop_profile")
        print("profiled window", round(time.time() - t, 1), "s")
    if a.skip_correctness:
        PROMPTS[:] = PROMPTS[:1]
    print("== correctness (greedy, no/low think)")
    for p in PROMPTS:
        r = await one(c, a.which, p, 400, think=False)
        print(json.dumps({"prompt": p, **{k: (v[:300] if isinstance(v, str) else v) for k, v in r.items()}}, ensure_ascii=False))
    print("== thinking")
    r = await one(c, a.which, PROMPTS[-1], 2048, think=True)
    print(json.dumps({k: (v[:600] if isinstance(v, str) else v) for k, v in r.items()}, ensure_ascii=False))
    print("== throughput (decode-heavy: %d output tokens/request)" % a.bench_tokens)
    for conc in [int(x) for x in a.conc.replace(":", ",").split(",")]:
        t = time.time()
        rs = await asyncio.gather(*[
            c.chat.completions.create(
                model="teacher", messages=[{"role": "user", "content": f"Write a long story about a robot named R{i}."}],
                max_tokens=a.bench_tokens, temperature=1.0, extra_body={**extra(a.which, False), "ignore_eos": True})
            for i in range(conc)])
        dt = time.time() - t
        toks = sum(r.usage.completion_tokens for r in rs)
        print(json.dumps({"conc": conc, "out_tokens": toks, "seconds": round(dt, 1),
                          "tok_s": round(toks / dt, 1), "tok_s_per_req": round(toks / dt / conc, 2)}))


asyncio.run(main())
