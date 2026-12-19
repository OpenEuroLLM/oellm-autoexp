"""Data-generation-like soak: N concurrent thinking requests on varied prompts for T seconds.
Reports completed requests, output tokens/s (from usage), reasoning/answer lengths, finish reasons."""
import argparse, asyncio, json, random, statistics, time

from openai import AsyncOpenAI

TOPICS = ["Prove that the square root of 2 is irrational.",
          "Write a Python function to merge overlapping intervals and explain its complexity.",
          "A tank fills in 6 hours with pipe A and 9 hours with pipe B. Pipe C empties it in 12 hours. How long with all three?",
          "Explain the difference between TCP and UDP with examples of when to use each.",
          "Write a SQL query that returns the second highest salary per department, and explain it.",
          "Solve for x: 3^(2x) - 10*3^x + 9 = 0.",
          "Implement an LRU cache in Python without using OrderedDict.",
          "What are the main causes of inflation? Give a balanced short essay.",
          "Find all integer solutions of x^2 - y^2 = 45.",
          "Refactor this into idiomatic Rust: a function that counts word frequencies in a string.",
          "Summarize the plot of Hamlet in 150 words and name its central themes.",
          "How many ways can you tile a 2x10 board with 1x2 dominoes? Explain."]


def body(which, effort):
    if which == "ds41":
        return {"chat_template_kwargs": {"thinking_mode": "thinking", "reasoning_effort": effort}}
    return {"reasoning_effort": "high" if effort >= 50 else "low"}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8400")
    ap.add_argument("--which", default="ds41")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--secs", type=float, default=600)
    ap.add_argument("--effort", type=int, default=60)
    ap.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args()
    c = AsyncOpenAI(base_url=a.url + "/v1", api_key="x", timeout=7200, max_retries=0)
    stop = time.time() + a.secs
    done, toks, rlen, clen, fin, errs = 0, 0, [], [], {}, 0

    async def worker(i):
        nonlocal done, toks, errs
        rnd = random.Random(i)
        while time.time() < stop:
            p = rnd.choice(TOPICS)
            try:
                r = await c.chat.completions.create(model="teacher", messages=[{"role": "user", "content": p}],
                                                    max_tokens=a.max_tokens, temperature=1.0, top_p=1.0,
                                                    extra_body=body(a.which, a.effort))
            except Exception as e:  # noqa: BLE001
                errs += 1; print("err", repr(e)[:200], flush=True); continue
            m = r.choices[0].message
            rs = getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None) or ""
            done += 1; toks += r.usage.completion_tokens
            rlen.append(len(rs)); clen.append(len(m.content or ""))
            fin[r.choices[0].finish_reason] = fin.get(r.choices[0].finish_reason, 0) + 1

    t0 = time.time()
    await asyncio.gather(*[worker(i) for i in range(a.n)])
    dt = time.time() - t0
    print(json.dumps({"n": a.n, "secs": round(dt), "completed": done, "errors": errs,
                      "out_tok_s_completed": round(toks / dt, 1),
                      "median_reasoning_chars": statistics.median(rlen) if rlen else 0,
                      "median_answer_chars": statistics.median(clen) if clen else 0, "finish": fin}), flush=True)


asyncio.run(main())
