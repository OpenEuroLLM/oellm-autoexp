"""Results table (markdown) from latent-reasoning run dirs: accuracy, generated tokens, latency, train time.

  python scripts/posttrain/latent/collect.py <runs dir> [run names...]
"""

import json
import sys
from pathlib import Path


def gpu_hours(run: Path) -> str:
    """Training GPU-h from metrics (last elapsed_min per segment x GPUs of the run)."""
    try:
        args = json.loads((run / "args.json").read_text())
    except FileNotFoundError:
        return "?"
    recs = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines() if x.strip()]
    mins, prev = 0.0, 0.0
    for r in recs:
        e = r.get("elapsed_min")
        if e is None:
            continue
        if e < prev:  # new segment / job
            mins += prev
        prev = e
    mins += prev
    gpus = args.get("_gpus", 1)
    return f"{mins / 60 * gpus:.1f}"


def main():
    root = Path(sys.argv[1])
    names = sys.argv[2:] or sorted(p.name for p in root.iterdir() if (p / "eval.json").exists())
    print("| run | GSM8K | GSM-Hard | gen tokens | TTFT ms | t-answer ms | latency ms | extra | train GPU-h |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in names:
        p = root / n / "eval.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        lat = r.get("latency", {})
        extra = ""
        if "test_acc_any_block" in r:
            extra = f"any-block {100 * r['test_acc_any_block']:.1f}; per-k {' '.join(f'{100 * x:.0f}' for x in r['test_acc_per_block'])}"
        if "test_acc_per_nlatent" in r:
            extra = "n_latent " + " ".join(f"{k}:{100 * v:.1f}" for k, v in r["test_acc_per_nlatent"].items())
        if "test_latent_steps" in r:
            extra = f"latent steps {r['test_latent_steps']:.2f}"
        gen = r.get("test_gen_tokens", lat.get("latent_steps", float("nan")))
        print(f"| {n} | {100 * r['test_acc']:.1f} | {100 * r['hard_acc']:.1f} | {gen:.1f} | {lat.get('ttft_ms', float('nan')):.1f} | "
              f"{lat.get('t_answer_ms', float('nan')):.1f} | {lat.get('latency_ms', float('nan')):.1f} | {extra} | {gpu_hours(root / n)} |")


if __name__ == "__main__":
    main()
