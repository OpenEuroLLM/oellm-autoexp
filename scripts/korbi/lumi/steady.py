"""Steady-state decode throughput: keep N requests in flight for T seconds, count finished+streamed tokens."""
import argparse, asyncio, json, time

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8400")
ap.add_argument("--n", default="32,64,128")
ap.add_argument("--secs", type=float, default=120)
ap.add_argument("--max-tokens", type=int, default=600)
ap.add_argument("--extra", default="{}")
a = ap.parse_args()
extra = json.loads(a.extra)


async def worker(s, i, stop, counts):
    while time.time() < stop:
        body = {"model": "teacher", "messages": [{"role": "user", "content": f"Write a long story about robot R{i}."}],
                "max_tokens": a.max_tokens, "ignore_eos": True, "temperature": 1.0, "stream": True, **extra}
        async with s.post(a.url + "/v1/chat/completions", json=body) as r:
            async for line in r.content:
                if time.time() >= stop:
                    return
                if line.startswith(b"data: {"):
                    counts[0] += 1  # ~one token per chunk


async def main():
    for n in [int(x) for x in a.n.split(",")]:
        counts = [0]
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                         timeout=aiohttp.ClientTimeout(total=None)) as s:
            warm = time.time() + 30
            ws = [asyncio.create_task(worker(s, i, warm + a.secs, counts)) for i in range(n)]
            await asyncio.sleep(30)
            c0, t0 = counts[0], time.time()
            await asyncio.gather(*ws, return_exceptions=True)
            dt = time.time() - t0
        print(json.dumps({"n": n, "tok_s": round((counts[0] - c0) / dt, 1),
                          "tok_s_per_req": round((counts[0] - c0) / dt / n, 2)}), flush=True)


asyncio.run(main())
