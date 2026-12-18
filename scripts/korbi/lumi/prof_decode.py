"""Profile a pure-decode window: N requests in flight, profile ~T s after they started decoding."""
import argparse, asyncio, time

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8400")
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--warm", type=float, default=40)
ap.add_argument("--window", type=float, default=8)
a = ap.parse_args()


async def req(s, i):
    body = {"model": "teacher", "messages": [{"role": "user", "content": f"Write a long story about robot R{i}."}],
            "max_tokens": 4000, "ignore_eos": True, "temperature": 1.0}
    async with s.post(a.url + "/v1/chat/completions", json=body) as r:
        await r.read()


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200), connector=aiohttp.TCPConnector(limit=0)) as s:
        tasks = [asyncio.create_task(req(s, i)) for i in range(a.n)]
        await asyncio.sleep(a.warm)
        t = time.time()
        async with s.post(a.url + "/start_profile") as r:
            print("start", r.status, flush=True)
        await asyncio.sleep(a.window)
        async with s.post(a.url + "/stop_profile", timeout=aiohttp.ClientTimeout(total=900)) as r:
            print("stop", r.status, round(time.time() - t, 1), flush=True)
        for x in tasks:
            x.cancel()


asyncio.run(main())
