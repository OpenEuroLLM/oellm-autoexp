#!/usr/bin/env python3
"""Checkpoint-merge weights that emulate an lr decay (docs/nucleus_hybrid_posttraining/cooldown_schedule.md §3).

    merge_weights.py --n 5 --shape 1-sqrt                    # 0.354 / 0.259 / 0.178 / 0.145 / 0.065
    merge_weights.py --n 6 --shape 1-sqrt --floor 0.2        # moderate decay to 0.2 x peak
    merge_weights.py --steps 112200,112250,112300,112350,112400,112450,112495 --shape 1-sqrt --rule mean
    merge_weights.py --n 5 --shape uniform | linear | ema --beta 0.8

The identity (WSM, arXiv:2507.17634; merge_hf.py's MERGE_INFO `update_scale`): at constant lr, merging
theta_1..theta_n (OLDEST FIRST) with weights c_i (sum 1) equals theta_1 plus every update between theta_{i-1} and
theta_i scaled by S_i = sum_{k>=i} c_k. So a merge IS a decay over its window, applied after the fact, and the
weights of a target decay S(x) (x = position in the window, 0 at theta_1, 1 at theta_n) are

    c_i = S_i - S_{i+1},  S_1 = 1, S_{n+1} = 0,  S_i = f + (1 - f) S0(x_i)   for the interval (theta_{i-1}, theta_i]

with x_i the interval's midpoint (--rule midpoint, the doc's table) or S0 averaged over the interval (--rule mean:
the area under the emulated schedule equals the target's exactly). Shapes:

    1-sqrt        S0 = 1 - sqrt(x)               (Megatron WSD minus_sqrt; the anneal's decay)
    linear-decay  S0 = 1 - x
    cosine        S0 = (1 + cos(pi x)) / 2
    uniform       c_i = 1 / n                    (S_i = (n - i + 1) / n: about a linear decay to 0)
    linear        c_i ~ i                        (WMA, merge_hf.py "linear": a gentle decay, most of it late)
    ema           c_1 = beta^(n-1), c_i = (1 - beta) beta^(n-i)   (an EMA over the n snapshots)

--floor f (the emulating shapes only) = a moderate decay to f x peak: the newest checkpoint then weighs >= f.
Uneven checkpoint spacing: --steps gives the positions (iterations or tokens); the default is evenly spaced.

Output: the `--weights a,b,...` argument of merge_hf.py / merge_megatron.py (normalized, sum 1; --digits 17 for
an exact float round trip), the emulated scale per interval next to the target, and --json for scripts.
The same formulas are in Megatron's online averaging (megatron/training/weight_averaging.py, merge_weights);
tests/unit/test_merge_weights.py checks that both agree.
"""

from __future__ import annotations

import argparse
import json
import math
import sys

EMULATING = ("1-sqrt", "linear-decay", "cosine")
SHAPES = EMULATING + ("uniform", "linear", "ema")


def target_scale(shape: str, x: float, floor: float = 0.0) -> float:
    """S(x) of an emulating shape with a floor."""
    if shape == "1-sqrt":
        s0 = 1.0 - math.sqrt(x)
    elif shape == "linear-decay":
        s0 = 1.0 - x
    elif shape == "cosine":
        s0 = 0.5 * (1.0 + math.cos(math.pi * x))
    else:
        raise ValueError(f"{shape} is not an emulating shape ({EMULATING})")
    return floor + (1.0 - floor) * s0


def mean_scale(shape: str, a: float, b: float, floor: float = 0.0) -> float:
    """S averaged over [a, b] (closed form)."""
    if b <= a:
        return target_scale(shape, a, floor)
    if shape == "1-sqrt":
        s0 = 1.0 - (2.0 / 3.0) * (b**1.5 - a**1.5) / (b - a)
    elif shape == "linear-decay":
        s0 = 1.0 - 0.5 * (a + b)
    elif shape == "cosine":
        s0 = 0.5 + 0.5 * (math.sin(math.pi * b) - math.sin(math.pi * a)) / (math.pi * (b - a))
    else:
        raise ValueError(f"{shape} is not an emulating shape ({EMULATING})")
    return floor + (1.0 - floor) * s0


def _positions(n: int, positions=None) -> list[float]:
    pos = [float(p) for p in (positions if positions is not None else range(n))]
    if len(pos) != n:
        raise ValueError(f"{len(pos)} positions for {n} checkpoints")
    if any(b <= a for a, b in zip(pos, pos[1:])):
        raise ValueError(f"positions must increase (oldest first): {pos}")
    return pos


def interval_scales(n: int, shape: str, floor: float = 0.0, positions=None, rule: str = "midpoint") -> list[float]:
    """S_2..S_n: the target factor on the updates between checkpoints i-1 and i (i = 2..n)."""
    pos = _positions(n, positions)
    span = pos[-1] - pos[0]
    out = []
    for i in range(1, n):
        a, b = (pos[i - 1] - pos[0]) / span, (pos[i] - pos[0]) / span
        if rule == "midpoint":
            out.append(target_scale(shape, 0.5 * (a + b), floor))
        elif rule == "mean":
            out.append(mean_scale(shape, a, b, floor))
        else:
            raise ValueError(f"rule must be midpoint or mean, not {rule}")
    return out


def merge_weights(n: int, shape: str, floor: float = 0.0, beta: float = 0.9, positions=None,
                  rule: str = "midpoint") -> list[float]:
    """Merge weights c_1..c_n (oldest first; the emulating shapes and ema sum to 1, uniform / linear are
    unnormalized 1..1 / 1..n as merge_hf.py writes them)."""
    if n < 1:
        raise ValueError("n >= 1")
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape} ({SHAPES})")
    if not 0.0 <= floor < 1.0:
        raise ValueError("floor in [0, 1)")
    if floor and shape not in EMULATING:
        raise ValueError(f"--floor applies to the emulating shapes {EMULATING} only")
    if n == 1:
        return [1.0]
    if shape == "uniform":
        return [1.0] * n
    if shape == "linear":
        return [float(i + 1) for i in range(n)]
    if shape == "ema":
        if not 0.0 <= beta < 1.0:
            raise ValueError("beta in [0, 1)")
        return [beta ** (n - 1)] + [(1.0 - beta) * beta ** (n - 1 - i) for i in range(1, n)]
    s = [1.0] + interval_scales(n, shape, floor, positions, rule) + [0.0]
    return [s[i] - s[i + 1] for i in range(n)]


def update_scale(weights) -> list[float]:
    """S_2..S_n of a merge: the factor on the updates between inputs i-1 and i (merge_hf.py MERGE_INFO)."""
    total = float(sum(weights))
    return [sum(weights[i:]) / total for i in range(1, len(weights))]


def emulated_lr_factor(steps, weights, positions) -> list[float]:
    """Per optimizer step: the factor the merge applies to that step's update (1 up to the oldest input, S_i for a
    step in (positions[i-1], positions[i]], 0 after the newest). A step s is the update that produced iteration s."""
    scales = update_scale(weights)
    pos = list(positions)
    out = []
    for s in steps:
        if s <= pos[0]:
            out.append(1.0)
        elif s > pos[-1]:
            out.append(0.0)
        else:
            i = next(k for k in range(1, len(pos)) if s <= pos[k])
            out.append(scales[i - 1])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--n", type=int, help="number of evenly spaced checkpoints")
    g.add_argument("--steps", help="comma list of checkpoint positions (iterations / tokens), oldest first")
    ap.add_argument("--shape", required=True, choices=SHAPES)
    ap.add_argument("--floor", type=float, default=0.0, help="moderate decay to floor x peak (emulating shapes)")
    ap.add_argument("--beta", type=float, default=0.9, help="ema: decay per snapshot")
    ap.add_argument("--rule", choices=["midpoint", "mean"], default="midpoint")
    ap.add_argument("--digits", type=int, default=6, help="significant digits of the printed weights (17: exact)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    positions = [float(x) for x in a.steps.split(",")] if a.steps else None
    n = len(positions) if positions else a.n
    w = merge_weights(n, a.shape, a.floor, a.beta, positions, a.rule)
    total = sum(w)
    wn = [x / total for x in w]
    scales = update_scale(w)
    target = (interval_scales(n, a.shape, a.floor, positions, a.rule) if a.shape in EMULATING and n > 1 else None)
    arg = ",".join(f"{x:.{a.digits}g}" for x in wn)
    if a.json:
        print(json.dumps({"n": n, "shape": a.shape, "floor": a.floor, "beta": a.beta, "rule": a.rule,
                          "positions": positions, "weights": wn, "update_scale": scales, "target_scale": target,
                          "merge_arg": f"--weights {arg}"}, indent=1))
        return 0
    print(f"--weights {arg}")
    pos = positions or list(range(n))
    print(f"# {n} checkpoints, shape {a.shape}" + (f", floor {a.floor}" if a.floor else "")
          + (f", beta {a.beta}" if a.shape == "ema" else "") + f", rule {a.rule}", file=sys.stderr)
    print("# interval            x_mid   S(merge)  S(target)", file=sys.stderr)
    for i in range(1, n):
        xm = 0.5 * (pos[i - 1] + pos[i] - 2 * pos[0]) / (pos[-1] - pos[0])
        t = f"{target[i - 1]:.4f}" if target else "   -"
        print(f"# {pos[i - 1]:>8g} -> {pos[i]:<8g} {xm:6.3f}   {scales[i - 1]:.4f}    {t}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
