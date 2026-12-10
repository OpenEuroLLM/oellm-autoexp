"""Test evaluation of a trained latent-reasoning run: GSM8K test + GSM-Hard accuracy (greedy), RiM per-block
accuracy (answer after k = 1..K blocks, and 'any block' oracle), batch-1 latency.

  python -m oellm_autoexp.latent.evaluate --run <out dir of train.py> [--ckpt final.pt] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .data import PieceTokenizer, load_problems
from .decode import evaluate, latency


def run_eval(model, tok, sp, method, data_dir, device, args, limit=None, per_block=True, lat_n=100) -> dict:
    from .train import data_paths, eval_kw

    paths = data_paths(data_dir)
    model.eval()
    kw = eval_kw(args, method)
    res: dict = {"method": method}
    pt = PieceTokenizer(tok)
    t0 = time.time()
    for split in ("test", "hard"):
        probs = load_problems(paths[split], limit)
        pcs = pt(probs)
        golds = [p.answer for p in probs]
        r = evaluate(model, tok, method, pcs, golds, sp, batch_size=128, device=device, **kw)
        res[f"{split}_acc"] = r["acc"]
        res[f"{split}_n"] = r["n"]
        res[f"{split}_gen_tokens"] = r["gen_tokens_mean"]
        res[f"{split}_samples"] = [{"q": p.question, "gold": p.answer, "out": t, "ok": ok} for p, t, ok in list(zip(probs, r["texts"], r["correct"]))[:30]]
        if method == "rim" and per_block:
            per, anyk = [], [False] * len(probs)
            for k in range(1, args.num_blocks + 1):
                rk = evaluate(model, tok, method, pcs, golds, sp, batch_size=128, device=device, num_blocks=k, m=args.m)
                per.append(rk["acc"])
                anyk = [a or b for a, b in zip(anyk, rk["correct"])]
            res[f"{split}_acc_per_block"] = per
            res[f"{split}_acc_any_block"] = sum(anyk) / len(anyk)
        if method == "coconut" and per_block:
            res[f"{split}_acc_per_nlatent"] = {}
            for n in sorted({0, 2, 4, kw["n_latent"], 2 * kw["n_latent"]}):
                rk = evaluate(model, tok, method, pcs, golds, sp, batch_size=128, device=device, n_latent=n)
                res[f"{split}_acc_per_nlatent"][n] = rk["acc"]
    if device.type == "cuda" and lat_n:
        probs = load_problems(paths["test"], lat_n + 5)
        res["latency"] = latency(model, tok, method, pt(probs), sp, n=lat_n, device=device, **kw)
    res["eval_s"] = time.time() - t0
    return res


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--ckpt", default="final.pt")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="eval.json")
    p.add_argument("--num-blocks", type=int, default=0, help="override K for RiM")
    p.add_argument("--no-per-block", action="store_true")
    p.add_argument("--latency-only", action="store_true", help="only the batch-1 latency, merged into --out")
    a = p.parse_args(argv)
    from .train import load_model

    run = Path(a.run)
    args = argparse.Namespace(**json.loads((run / "args.json").read_text()))
    if a.num_blocks:
        args.num_blocks = a.num_blocks
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    model, tok, sp = load_model(args.model, device, args)
    model.load_trainable_state(torch.load(run / a.ckpt, map_location="cpu", weights_only=False))
    if a.latency_only:
        from .data import PieceTokenizer, load_problems
        from .train import data_paths, eval_kw

        model.eval()
        probs = load_problems(data_paths(args.data)["test"], 105)
        lat = latency(model, tok, args.method, PieceTokenizer(tok)(probs), sp, n=100, device=device, **eval_kw(args, args.method))
        old = json.loads((run / a.out).read_text()) if (run / a.out).exists() else {}
        res = {**old, "latency": {**lat, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu"}}
    else:
        res = run_eval(model, tok, sp, args.method, args.data, device, args, limit=a.limit or None, per_block=not a.no_per_block)
    (run / a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if not k.endswith("_samples")}, indent=1))


if __name__ == "__main__":
    main()
