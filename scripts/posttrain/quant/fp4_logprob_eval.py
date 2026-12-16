#!/usr/bin/env python3
"""Prompt logprobs of fixed token rows from a running vLLM server, and their comparison between serving arms.

docs/nucleus_hybrid_posttraining/fp4_serving.md (fp4_pool.py serve). The rows are q4_eval_84b.py's held-out
validation tokens (tokens.pt: 5 domains x 6 rows x 2048 tokens), sent as token ids with ``prompt_logprobs=1``
(the logprob of every actual next token and the server's top-1), temperature 0, one generated token.

    python fp4_logprob_eval.py score   --url http://127.0.0.1:8391 --tokens tokens.pt --out <arm>/prompt_logprobs.pt
    python fp4_logprob_eval.py compare --dir <serve work dir> --ref fp8     -> compare.json
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import urllib.request
from pathlib import Path

import torch


def _post(url: str, body: dict, timeout: float = 1800) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def score(a) -> None:
    data = torch.load(a.tokens)
    toks = data["tokens"].tolist()
    with urllib.request.urlopen(f"{a.url}/v1/models", timeout=30) as r:
        model = json.loads(r.read())["data"][0]["id"]

    def one(row):
        out = _post(f"{a.url}/v1/completions", {"model": model, "prompt": row, "max_tokens": 1, "temperature": 0.0,
                                                "prompt_logprobs": 1})
        plp = out["choices"][0]["prompt_logprobs"]
        lp, top = [], []
        for pos in range(1, len(row)):
            d = plp[pos] or {}
            tok = str(row[pos])
            lp.append(d[tok]["logprob"] if tok in d else float("nan"))
            best = min(d.items(), key=lambda kv: kv[1].get("rank", 1 << 30)) if d else (None, None)
            top.append(int(best[0]) if best[0] is not None else -1)
        return lp, top

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        res = list(ex.map(one, toks))
    torch.save({"logprob": torch.tensor([r[0] for r in res]), "top1": torch.tensor([r[1] for r in res]),
                "domains": data.get("domains")}, a.out)
    lp = torch.tensor([r[0] for r in res])
    print(f"scored {lp.numel()} tokens: NLL {float(-lp.nanmean()):.5f}", flush=True)


def compare(a) -> None:
    d = Path(a.dir)
    arms = {p.parent.name: torch.load(p) for p in sorted(d.glob("*/prompt_logprobs.pt"))}
    if a.ref not in arms:
        print(f"no reference arm {a.ref} in {sorted(arms)}")
        return
    ref = arms[a.ref]
    out = {}
    for name, r in arms.items():
        lp, rl = r["logprob"], ref["logprob"]
        ok = ~(lp.isnan() | rl.isnan())
        dseq = ((-lp).nan_to_num() * ok).sum(1) / ok.sum(1) - ((-rl).nan_to_num() * ok).sum(1) / ok.sum(1)
        n = dseq.numel()
        out[name] = {"nll": float(-lp[ok].mean()), "dnll_vs_ref": float(dseq.mean()),
                     "dnll_se": float(dseq.std() / math.sqrt(max(n - 1, 1))),
                     "mean_abs_dlogp": float((lp - rl)[ok].abs().mean()),
                     "top1_agree": float((r["top1"] == ref["top1"]).float().mean()), "tokens": int(ok.sum())}
        print(f"{name:20s} NLL {out[name]['nll']:.5f}  dNLL {out[name]['dnll_vs_ref']:+.5f} ± "
              f"{out[name]['dnll_se']:.5f}  |dlogp| {out[name]['mean_abs_dlogp']:.5f}  top1 "
              f"{out[name]['top1_agree']:.4f}", flush=True)
    (d / "compare.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score", "compare"])
    ap.add_argument("--url")
    ap.add_argument("--tokens")
    ap.add_argument("--out")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--dir")
    ap.add_argument("--ref", default="fp8")
    a = ap.parse_args()
    (score if a.cmd == "score" else compare)(a)


if __name__ == "__main__":
    main()
