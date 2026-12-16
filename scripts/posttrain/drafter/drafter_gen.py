#!/usr/bin/env python3
"""Drafter data and acceptance client against a running vLLM server of the target (scripts/posttrain/rl/vllm_server.sh).

Two modes, one typed config (``config/posttrain/drafter/*.yaml``, section ``gen``):

  gen      the target's own generations of a prompt mix (chat / IF / multilingual / math / code / tool use), rendered
           with the export's chat template; per prompt one temperature drawn from ``gen.temperatures``. Appends one
           record per prompt to ``--out`` (jsonl: id, source, temperature, prompt_ids, gen_ids, finish_reason); a
           re-run skips the ids already there. Sharded over pool nodes with ``--shard i/n``.
  measure  the acceptance of the server's drafter on held-out prompts: per temperature, the server's
           speculative-decoding counters (/metrics) before and after the phase -> mean accepted length (bonus token
           included) and the per-position acceptance rates. One JSON line (``DRAFTER_ACCEPT``) per temperature.

    python drafter_gen.py --config gen_v1.yaml --url http://127.0.0.1:8300 --tokenizer <export> --out gen.jsonl
    python drafter_gen.py --config gen_v1.yaml --url ... --tokenizer <export> --measure --out accept.json
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import http.client
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

STOP = threading.Event()


@dataclass
class Source:
    name: str
    path: str                     # jsonl / jsonl.gz with a "prompt" (string) or "messages" (chat list) field
    n: int = 1000                 # prompts taken (deterministic sample by id hash)
    field: str = "prompt"


@dataclass
class Temp:
    temperature: float
    top_p: float = 1.0
    weight: float = 1.0


@dataclass
class GenCfg:
    sources: list[Source] = field(default_factory=list)
    temperatures: list[Temp] = field(default_factory=lambda: [Temp(0.6, 0.95, 1.0), Temp(1.0, 1.0, 1.0)])
    max_tokens: int = 2048
    max_prompt_tokens: int = 6144
    concurrency: int = 256
    seed: int = 0
    thinking: bool = False
    heldout_frac: float = 0.01    # prompts whose id-hash falls below this are never generated (the measure set)
    measure_n: int = 256          # held-out prompts per temperature in --measure
    measure_temperatures: list[Temp] = field(default_factory=lambda: [Temp(0.6, 0.95), Temp(1.0, 1.0)])
    measure_concurrency: int = 64
    measure_max_tokens: int = 1024


def _coerce_gen(d: dict) -> GenCfg:
    names = {f.name for f in dataclasses.fields(GenCfg)}
    bad = set(d) - names
    if bad:
        raise SystemExit(f"gen: unknown keys {sorted(bad)}")
    d = dict(d)
    if "sources" in d:
        d["sources"] = [Source(**s) for s in d["sources"]]
    for k in ("temperatures", "measure_temperatures"):
        if k in d:
            d[k] = [Temp(**t) for t in d[k]]
    return GenCfg(**d)


def load_gen_config(path: str) -> GenCfg:
    import yaml

    d = yaml.safe_load(open(path)) or {}
    return _coerce_gen(d.get("gen", {}))


def hfrac(key: str) -> float:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 2 ** 32


def read_prompts(src: Source, heldout: float, want_heldout: bool, n: int) -> list[dict]:
    op = gzip.open if src.path.endswith(".gz") else open
    rows = []
    with op(src.path, "rt") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            rid = f"{src.name}:{r.get('id', i)}"
            is_held = hfrac(rid) < heldout
            if is_held != want_heldout:
                continue
            msgs = r.get("messages")
            if not msgs:
                p = r.get(src.field)
                if not isinstance(p, str) or not p.strip():
                    continue
                msgs = [{"role": "user", "content": p}]
            rows.append({"id": rid, "source": src.name, "messages": msgs, "key": hfrac(rid + ":order")})
    rows.sort(key=lambda r: r["key"])
    return rows[:n]


def render(tok, msgs: list[dict], thinking: bool) -> list[int]:
    try:
        out = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=thinking)
    except Exception:  # noqa: BLE001 -- no template: plain text
        out = tok("\n".join(m["content"] for m in msgs))["input_ids"]
    if hasattr(out, "keys"):
        out = out["input_ids"]
    if out and isinstance(out[0], (list, tuple)):
        out = out[0]
    return [int(x) for x in out]


def post(url: str, path: str, body: dict, timeout: float = 3600) -> dict:
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    data = r.read()
    conn.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {data[:300]!r}")
    return json.loads(data)


def served_model(url: str) -> str:
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    conn.request("GET", "/v1/models")
    d = json.loads(conn.getresponse().read())
    conn.close()
    return d["data"][0]["id"]


SPEC_RE = re.compile(r"^(vllm:spec_decode_num_(?:drafts|draft_tokens|accepted_tokens|accepted_tokens_per_pos))"
                     r"(?:_total)?(\{[^}]*\})? (\S+)$")


def spec_counters(url: str) -> dict:
    u = urllib.parse.urlparse(url)
    conn = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    conn.request("GET", "/metrics")
    text = conn.getresponse().read().decode()
    conn.close()
    out: dict = {}
    for line in text.splitlines():
        m = SPEC_RE.match(line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        if name.endswith("_per_pos"):
            pm = re.search(r'position="(\d+)"', labels)
            if pm:
                name = f"{name}[{pm.group(1)}]"
        out[name] = out.get(name, 0.0) + val
    return out


def accept_stats(before: dict, after: dict) -> dict:
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in after}
    drafts = d.get("vllm:spec_decode_num_drafts", 0.0)
    acc = d.get("vllm:spec_decode_num_accepted_tokens", 0.0)
    keys = sorted((k for k in d if "per_pos[" in k), key=lambda k: int(k.split("[")[1][:-1]))
    per = [d[k] / drafts for k in keys] if drafts else []
    return {"drafts": drafts, "draft_tokens": d.get("vllm:spec_decode_num_draft_tokens", 0.0), "accepted": acc,
            "mean_accepted_length": (1 + acc / drafts) if drafts else None, "per_position": [round(x, 4) for x in per]}


def pick_temp(rid: str, temps: list[Temp]) -> Temp:
    tot = sum(t.weight for t in temps)
    x = hfrac(rid + ":temp") * tot
    for t in temps:
        x -= t.weight
        if x < 0:
            return t
    return temps[-1]


def complete(url: str, model: str, ids: list[int], t: Temp, max_tokens: int, seed: int | None) -> dict:
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": t.temperature,
            "top_p": t.top_p, "return_token_ids": True}
    if seed is not None:
        body["seed"] = seed
    r = post(url, "/v1/completions", body)
    ch = r["choices"][0]
    return {"gen_ids": [int(x) for x in (ch.get("token_ids") or [])], "finish_reason": ch.get("finish_reason")}


def run_gen(cfg: GenCfg, a) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    shard, nshards = (int(x) for x in a.shard.split("/"))
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = []
    for src in cfg.sources:
        rows = read_prompts(src, cfg.heldout_frac, False, src.n)
        todo += [r for i, r in enumerate(rows) if i % nshards == shard and r["id"] not in done]
    random.Random(cfg.seed + shard).shuffle(todo)
    model = served_model(a.url)
    print(f"[drafter_gen] shard {shard}/{nshards}: {len(todo)} prompts to go ({len(done)} done)", flush=True)
    lock = threading.Lock()
    stats = {"ok": 0, "err": 0, "tokens": 0}
    t0 = time.time()
    deadline = t0 + a.seconds if a.seconds > 0 else float("inf")

    def one(r: dict) -> None:
        if STOP.is_set() or time.time() > deadline:
            return
        ids = render(tok, r["messages"], cfg.thinking)
        if len(ids) > cfg.max_prompt_tokens:
            return
        t = pick_temp(r["id"], cfg.temperatures)
        try:
            out = complete(a.url, model, ids, t, cfg.max_tokens, None)
        except Exception as e:  # noqa: BLE001
            with lock:
                stats["err"] += 1
            print(f"[drafter_gen] {r['id']}: {e}", flush=True)
            return
        rec = {"id": r["id"], "source": r["source"], "temperature": t.temperature, "top_p": t.top_p,
               "prompt_ids": ids, **out}
        with lock:
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            stats["ok"] += 1
            stats["tokens"] += len(out["gen_ids"])
            if stats["ok"] % 200 == 0:
                dt = time.time() - t0
                print(f"[drafter_gen] {stats} {stats['tokens'] / dt:.0f} tok/s", flush=True)

    with ThreadPoolExecutor(cfg.concurrency) as ex:
        list(ex.map(one, todo))
    dt = time.time() - t0
    print(f"DRAFTER_GEN {json.dumps({**stats, 'seconds': round(dt), 'tok_s': round(stats['tokens'] / max(dt, 1))})}",
          flush=True)
    return 0


def run_measure(cfg: GenCfg, a) -> int:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    rows = []
    per_src = max(1, cfg.measure_n // max(1, len(cfg.sources)))
    for src in cfg.sources:
        rows += read_prompts(src, cfg.heldout_frac, True, per_src)
    model = served_model(a.url)
    res = {"prompts": len(rows), "sources": sorted({r["source"] for r in rows}), "temperatures": []}
    for t in cfg.measure_temperatures:
        before = spec_counters(a.url)
        t0 = time.time()
        toks = [0]

        def one(r, t=t):
            out = complete(a.url, model, render(tok, r["messages"], cfg.thinking)[-cfg.max_prompt_tokens:], t,
                           cfg.measure_max_tokens, None)
            toks[0] += len(out["gen_ids"])

        with ThreadPoolExecutor(cfg.measure_concurrency) as ex:
            list(ex.map(one, rows))
        st = accept_stats(before, spec_counters(a.url))
        st.update({"temperature": t.temperature, "top_p": t.top_p, "tokens": toks[0],
                   "seconds": round(time.time() - t0, 1)})
        print("DRAFTER_ACCEPT " + json.dumps(st), flush=True)
        res["temperatures"].append(st)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--seconds", type=float, default=0, help="stop starting requests after this (0 = none)")
    ap.add_argument("--measure", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_gen_config(a.config)
    return run_measure(cfg, a) if a.measure else run_gen(cfg, a)


if __name__ == "__main__":
    sys.exit(main())
