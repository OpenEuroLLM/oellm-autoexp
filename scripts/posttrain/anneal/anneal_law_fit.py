#!/usr/bin/env python3
"""Annealing scaling law (Tissue et al. 2024, arXiv:2408.11029) for picking the anneal length.

    L(s) = L0 + A * S1(s)^(-alpha) - C * S2(s)

fitted per validation set to the constant-lr history of the main run plus zero or more decay probes,
then used to predict the final loss of a WSD 1-sqrt ("minus_sqrt") anneal to min_lr 0 from a branch
checkpoint for candidate anneal lengths (docs/nucleus_hybrid_posttraining/README.md §3.2).

Units and conventions (all explicit, all CLI options)
-----------------------------------------------------
* lr normalisation: eta_i = lr_i / lr_ref, lr_ref = --lr-ref (default = --lr-max = 8.5e-4, the main
  run's constant lr). So eta = 1 in the stable phase and S1 counts "full-lr reference steps". The paper
  uses raw lr; that only rescales A (by lr_ref^-alpha) and C (by 1/lr_ref^2-ish), the fitted curve and
  every prediction are identical.
* token weighting: every optimizer step i carries w_i = tokens_i / tokens_ref, tokens_ref = 2^26
  (gbs 1024 x 65536 = one main-run step; phase 1, gbs 8192 x 8192, is also 2^26 per step). Then
      S1(s) = sum_{i<=s} eta_i * w_i                          (forward area, in reference steps)
      m_i   = lambda^{w_i} * m_{i-1} + (eta_{i-1} - eta_i)    (momentum of the lr decrease)
      S2(s) = sum_{i<=s} m_i * w_i                            (annealing area)
  For w_i = 1 this is exactly the paper's discrete form. For a gbs-256 micro-anneal (w = 1/4) it is the
  consistent discretisation of the same continuous law: the summed lr decrease does not depend on the
  step size, the areas are integrals over tokens, and the momentum decays by lambda per reference step
  (so lambda = 0.999 has a time constant of 1000 x 2^26 = 67B tokens). lambda is fixed at 0.999 (the
  paper's value) by default; --fit-lambda fits it (weakly identified with short probes).
* lr increases (warm-up, re-warm) do not enter S2 (negative eta_{i-1} - eta_i are clipped to 0), as the
  annealing area is defined by the decay; they do enter S1.
* steps: step s means "after s optimizer steps"; a validation value logged at Megatron iteration s is
  L(s). The lr applied in step i (1-based) is Megatron's scheduler value at num_steps = i - 1 (Megatron
  steps the scheduler after the optimizer step). In a WSD decay of D steps starting after step b the
  applied lr in step b + k is lr_max * (1 - sqrt((k - 1) / D)), k = 1..D: the first decay step still
  runs at lr_max and the last at lr_max * (1 - sqrt((D-1)/D)) > 0. `megatron_lr` is a line-by-line port
  of OptimizerParamScheduler._get_scheduled_lr (tests compare against the class itself).

Inputs
------
History (--history, default docs/loss_extrapolation/v4b_backtest/val_stitched.csv): columns `step`
(--iter-col) and one column per validation set (all, code, long_64k, math, multilingual, reasoning,
web_en), loss in nats, every 1000 steps 1k..79k, constant lr 8.5e-4 throughout (stitched across the four
run segments; the fixed-valid documents are the same in every segment).

Probe CSV schema (one file per probe, --probe NAME=PATH[:START_ITER[:DECAY_STEPS[:GBS]]]):
    iter              Megatron iteration (global counter, continues from the branch checkpoint: the k-th
                      probe step is iter START_ITER + k). `step` is accepted as an alias.
    <target columns>  validation losses (nats), same names as in the history; blank = not evaluated.
    lr                optional; needed only when DECAY_STEPS is not given. Per-iteration lr as LOGGED
                      by Megatron (the value after the scheduler step at `iter`, i.e. the lr applied in
                      step iter + 1; --lr-col-convention applied if the column already holds the applied
                      lr). Missing iterations are linearly interpolated.
    tokens_per_step   optional; else GBS (spec, default --probe-gbs 1024) x --seq-len.
With DECAY_STEPS the probe's lr is rebuilt exactly (Megatron WSD minus_sqrt to --min-lr, min_lr after
the decay). START_ITER defaults to min(iter) - 1. Before START_ITER the probe shares the main history
(constant lr_max, reference tokens per step); probe rows at iter <= START_ITER are ignored.

Fit
---
Variable projection: for fixed (alpha, lambda) the model is linear in (L0, A >= 0, C >= 0), solved by
bounded linear least squares; a grid over alpha (and lambda) gives the multi-start, the best point is
refined with scipy.optimize.least_squares over all parameters (optionally Huber loss, --loss huber).
Without decay data S2 = 0 at every observation and C is not identifiable: only L0, A, alpha are fitted
and anneal predictions are printed only with an explicitly flagged prior (--prior-c, or --prior-gain
TOKENS:MNAT = "a 1-sqrt anneal of TOKENS at the branch gains MNAT over constant lr for the same tokens").

Prediction: branch at --branch-iter (constant history up to it), anneal of N tokens at --anneal-gbs
(D = round(N / (gbs * seq_len)) steps). Per candidate: final loss, constant-lr loss after the same tokens
(gain_vs_const), gain vs the branch-point loss, and the difference to the longest candidate. Decision
(README §3.2): the shortest length whose final loss is within --tol-mnat of the longest candidate's.

Examples:
    anneal_law_fit.py --targets all,web_en --alpha 0.3
    anneal_law_fit.py --targets all --probe a02=probe10b.csv:111899:149 \\
        --probe a03=probe60b.csv:111899:894 --probe d1m0=m0.csv:111899:600:256 \\
        --branch-iter 111899 --anneal-tokens 10e9,60e9,250e9,500e9,1e12 --out-json fit.json
    # a merge as a schedule (cooldown_schedule.md §4.2): A0.1's merge of the main run's 95k..110k saves, 1-sqrt
    anneal_law_fit.py --targets all --probe ... --merge a01=95000,100000,105000,110000@1-sqrt \\
        --merge-observed a01:all=<measured loss of the merge>

Merges (--merge): merging checkpoints of a constant-lr run is a decay applied after the fact (WSM identity): the
update of a step between inputs i-1 and i counts S_i = sum_{k>=i} w_k / sum w. merge_schedule() builds that
emulated schedule, so the fitted law predicts the merged model; observed - predicted is what the merge misses.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.signal import lfilter

TOKENS_REF = 2**26
SEQ_LEN = 65536
LR_MAX = 8.5e-4
DEFAULT_HISTORY = (
    Path(__file__).resolve().parents[3] / "docs" / "loss_extrapolation" / "v4b_backtest" / "val_stitched.csv"
)

# --------------------------------------------------------------------------------------------------
# lr schedule (Megatron-identical)
# --------------------------------------------------------------------------------------------------


def megatron_lr(
    num_steps: float,
    *,
    max_lr: float,
    min_lr: float,
    lr_warmup_steps: int,
    lr_decay_steps: int,
    lr_decay_style: str = "WSD",
    wsd_decay_steps: int | None = None,
    lr_wsd_decay_style: str = "minus_sqrt",
    init_lr: float = 0.0,
) -> float:
    """Port of megatron.core.optimizer_param_scheduler.OptimizerParamScheduler._get_scheduled_lr.

    `num_steps` is the scheduler's counter (iterations, or samples when the scheduler is stepped by gbs
    and the step counts are in samples). Only the styles needed here plus linear/cosine/constant."""
    if lr_warmup_steps > 0 and num_steps <= lr_warmup_steps:
        return init_lr + (max_lr - init_lr) * float(num_steps) / float(lr_warmup_steps)
    if lr_decay_style == "constant":
        return max_lr
    if num_steps > lr_decay_steps:
        return min_lr
    num_steps_ = num_steps - lr_warmup_steps
    decay_steps_ = lr_decay_steps - lr_warmup_steps
    decay_ratio = float(num_steps_) / float(decay_steps_)
    assert 0.0 <= decay_ratio <= 1.0
    delta_lr = max_lr - min_lr
    if lr_decay_style == "linear":
        coeff = 1.0 - decay_ratio
    elif lr_decay_style == "cosine":
        coeff = 0.5 * (math.cos(math.pi * decay_ratio) + 1.0)
    elif lr_decay_style == "WSD":
        assert wsd_decay_steps is not None
        anneal_start = lr_decay_steps - wsd_decay_steps
        if num_steps <= anneal_start:
            coeff = 1.0
        else:
            r = float(num_steps - anneal_start) / float(wsd_decay_steps)
            if lr_wsd_decay_style == "linear":
                coeff = 1.0 - r
            elif lr_wsd_decay_style == "cosine":
                coeff = 0.5 * (math.cos(math.pi * r) + 1.0)
            elif lr_wsd_decay_style == "exponential":
                coeff = 2.0 * math.pow(0.5, r) - 1.0
            elif lr_wsd_decay_style == "minus_sqrt":
                coeff = 1.0 - math.sqrt(r)
            else:
                raise ValueError(f"unsupported lr_wsd_decay_style {lr_wsd_decay_style}")
    else:
        raise ValueError(f"unsupported lr_decay_style {lr_decay_style}")
    return min_lr + coeff * delta_lr


def anneal_lr_sequence(decay_steps: int, lr_max: float = LR_MAX, min_lr: float = 0.0) -> np.ndarray:
    """Applied lr of the D = decay_steps optimizer steps of a WSD minus_sqrt decay after a stable phase.

    Equals [megatron_lr(b + k - 1) for k in 1..D] with lr_decay_steps = b + D, wsd_decay_steps = D for any
    stable length b: lr_max * (1 - sqrt((k-1)/D)) (+ min_lr * sqrt((k-1)/D))."""
    k = np.arange(decay_steps, dtype=np.float64)
    return min_lr + (1.0 - np.sqrt(k / decay_steps)) * (lr_max - min_lr)


def history_lr(n_steps: int, lr_max: float = LR_MAX, warmup_steps: int = 0) -> np.ndarray:
    """Applied lr of steps 1..n of the constant-lr main run (optional Megatron linear warm-up from 0)."""
    lr = np.full(n_steps, lr_max, dtype=np.float64)
    if warmup_steps > 0:
        i = np.arange(n_steps, dtype=np.float64)  # num_steps = i - 1 for step i
        lr = np.where(i <= warmup_steps, lr_max * i / warmup_steps, lr)
    return lr


@dataclass
class Schedule:
    """Per-step applied lr (raw) and tokens of a run, steps 1..n."""

    lr: np.ndarray
    tokens: np.ndarray

    def __post_init__(self):
        self.lr = np.asarray(self.lr, dtype=np.float64)
        self.tokens = np.broadcast_to(np.asarray(self.tokens, dtype=np.float64), self.lr.shape).copy()

    def __len__(self):
        return len(self.lr)


def branch_schedule(
    branch_iter: int,
    decay_steps: int,
    *,
    lr_max: float = LR_MAX,
    min_lr: float = 0.0,
    hist_tokens: float = TOKENS_REF,
    anneal_tokens: float = TOKENS_REF,
    warmup_steps: int = 0,
    tail_steps: int = 0,
) -> Schedule:
    """Constant history to `branch_iter`, then the minus_sqrt decay (and `tail_steps` at min_lr)."""
    lr = np.concatenate(
        [
            history_lr(branch_iter, lr_max, warmup_steps),
            anneal_lr_sequence(decay_steps, lr_max, min_lr),
            np.full(tail_steps, min_lr),
        ]
    )
    tok = np.concatenate([np.full(branch_iter, hist_tokens), np.full(decay_steps + tail_steps, anneal_tokens)])
    return Schedule(lr, tok)


# --------------------------------------------------------------------------------------------------
# areas and model
# --------------------------------------------------------------------------------------------------


def areas(
    sched: Schedule,
    *,
    lr_ref: float = LR_MAX,
    tokens_ref: float = TOKENS_REF,
    lam: float = 0.999,
    clip_negative: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative S1, S2 after each step (arrays of len(sched)); see the module docstring."""
    eta = sched.lr / lr_ref
    w = sched.tokens / tokens_ref
    s1 = np.cumsum(eta * w)
    delta = np.empty_like(eta)
    delta[0] = 0.0
    delta[1:] = eta[:-1] - eta[1:]
    if clip_negative:
        delta = np.maximum(delta, 0.0)
    m = np.zeros_like(eta)
    nz = np.flatnonzero(delta)
    if len(nz):
        i0 = nz[0]
        # runs of constant w: first-order IIR filter m_i = r m_{i-1} + delta_i with r = lam ** w
        ww = w[i0:]
        cuts = np.flatnonzero(np.diff(ww)) + 1
        m_prev = 0.0
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(ww)]):
            r = lam ** ww[lo]
            seg, _ = lfilter([1.0], [1.0, -r], delta[i0 + lo : i0 + hi], zi=[r * m_prev])
            m[i0 + lo : i0 + hi] = seg
            m_prev = seg[-1]
    s2 = np.cumsum(m * w)
    return s1, s2


def law(s1, s2, L0, A, alpha, C):
    """L = L0 + A * S1^-alpha - C * S2."""
    return L0 + A * np.power(s1, -alpha) - C * s2


@dataclass
class Series:
    """One run (main history or a probe): its schedule, observed steps (1-based) and losses."""

    name: str
    sched: Schedule
    steps: np.ndarray
    y: np.ndarray
    weight: float = 1.0

    def __post_init__(self):
        self.steps = np.asarray(self.steps, dtype=np.int64)
        self.y = np.asarray(self.y, dtype=np.float64)
        ok = np.isfinite(self.y)
        self.steps, self.y = self.steps[ok], self.y[ok]
        assert self.steps.min() >= 1 and self.steps.max() <= len(self.sched), (self.name, len(self.sched))


@dataclass
class FitResult:
    L0: float
    A: float
    alpha: float
    C: float
    lam: float
    c_identified: bool
    c_prior: bool = False
    rms: float = float("nan")
    n: int = 0
    rms_by_series: dict = field(default_factory=dict)
    lr_ref: float = LR_MAX
    tokens_ref: float = TOKENS_REF

    def params(self):
        return self.L0, self.A, self.alpha, (self.C if np.isfinite(self.C) else 0.0)


def _features(series, lam, lr_ref, tokens_ref):
    out = []
    for s in series:
        s1, s2 = areas(s.sched, lr_ref=lr_ref, tokens_ref=tokens_ref, lam=lam)
        out.append((s1[s.steps - 1], s2[s.steps - 1]))
    return out


def fit_anneal_law(
    series: list[Series],
    *,
    lam: float = 0.999,
    fit_lambda: bool = False,
    alpha: float | None = None,
    loss: str = "linear",
    f_scale: float = 1e-3,
    lr_ref: float = LR_MAX,
    tokens_ref: float = TOKENS_REF,
    alpha_grid: np.ndarray | None = None,
    lam_grid: tuple = (0.99, 0.995, 0.998, 0.999, 0.9995, 0.9999),
    s2_tol: float = 1e-9,
) -> FitResult:
    """Fit (L0, A, alpha[, C][, lambda]) jointly to all series. alpha given = fixed."""
    y = np.concatenate([s.y for s in series])
    sw = np.concatenate([np.full(len(s.y), math.sqrt(s.weight)) for s in series])
    feats = _features(series, lam, lr_ref, tokens_ref)
    s2_all = np.concatenate([f[1] for f in feats])
    use_c = bool(np.max(np.abs(s2_all)) > s2_tol)
    fit_lambda = fit_lambda and use_c
    if alpha_grid is None:
        alpha_grid = np.geomspace(0.02, 3.0, 48)
    alphas = [alpha] if alpha is not None else list(alpha_grid)
    lams = list(lam_grid) if fit_lambda else [lam]

    def vp(a, la, fts):
        s1 = np.concatenate([f[0] for f in fts])
        s2 = np.concatenate([f[1] for f in fts])
        cols = [np.ones_like(s1), np.power(s1, -a)] + ([-s2] if use_c else [])
        X = np.stack(cols, 1) * sw[:, None]
        lb = [-np.inf, 0.0] + ([0.0] if use_c else [])
        r = lsq_linear(X, y * sw, bounds=(lb, [np.inf] * len(lb)), method="bvls")
        return r.x, float(np.sum((X @ r.x - y * sw) ** 2))

    best = None
    for la in lams:
        fts = feats if la == lam else _features(series, la, lr_ref, tokens_ref)
        for a in alphas:
            x, cost = vp(a, la, fts)
            if best is None or cost < best[0]:
                best = (cost, a, la, x)
    _, a0, la0, x0 = best
    L0, A, C = x0[0], x0[1], (x0[2] if use_c else 0.0)

    # nonlinear refinement over all free parameters (and the robust loss, if any)
    names = ["L0", "A"] + (["alpha"] if alpha is None else []) + (["C"] if use_c else [])
    names += ["lam"] if fit_lambda else []
    start = {"L0": L0, "A": max(A, 1e-12), "alpha": a0, "C": max(C, 0.0), "lam": la0}
    lo = {"L0": -np.inf, "A": 0.0, "alpha": 1e-4, "C": 0.0, "lam": 0.9}
    hi = {"L0": np.inf, "A": np.inf, "alpha": 10.0, "C": np.inf, "lam": 0.99999}
    cache = {}

    def unpack(p):
        d = dict(zip(names, p))
        return (
            d["L0"],
            d["A"],
            d.get("alpha", alpha if alpha is not None else a0),
            d.get("C", 0.0),
            d.get("lam", la0),
        )

    def resid(p):
        L0_, A_, a_, C_, la_ = unpack(p)
        if la_ not in cache:
            cache.clear()
            cache[la_] = feats if la_ == lam else _features(series, la_, lr_ref, tokens_ref)
        fts = cache[la_]
        pred = np.concatenate([law(f[0], f[1], L0_, A_, a_, C_) for f in fts])
        return (pred - y) * sw

    p0 = np.array([min(max(start[n], lo[n]), hi[n]) for n in names])
    try:
        r = least_squares(
            resid,
            p0,
            bounds=([lo[n] for n in names], [hi[n] for n in names]),
            loss=loss,
            f_scale=f_scale,
            x_scale="jac",
            max_nfev=2000,
        )
        p = r.x if (loss != "linear" or 0.5 * np.sum(r.fun**2) <= 0.5 * best[0] * (1 + 1e-9)) else p0
    except Exception:  # pragma: no cover - fall back to the VP optimum
        p = p0
    L0, A, a, C, la = unpack(p)
    res = FitResult(
        L0=float(L0),
        A=float(A),
        alpha=float(a),
        C=float(C) if use_c else float("nan"),
        lam=float(la),
        c_identified=use_c,
        lr_ref=lr_ref,
        tokens_ref=tokens_ref,
    )
    fts = _features(series, la, lr_ref, tokens_ref)
    allr = []
    for s, f in zip(series, fts):
        rr = law(f[0], f[1], *res.params()) - s.y
        res.rms_by_series[s.name] = float(np.sqrt(np.mean(rr**2)))
        allr.append(rr)
    allr = np.concatenate(allr)
    res.rms, res.n = float(np.sqrt(np.mean(allr**2))), int(len(allr))
    return res


# --------------------------------------------------------------------------------------------------
# prediction
# --------------------------------------------------------------------------------------------------


def predict_final(fit: FitResult, sched: Schedule) -> float:
    """Loss after the last step of `sched`."""
    s1, s2 = areas(sched, lr_ref=fit.lr_ref, tokens_ref=fit.tokens_ref, lam=fit.lam)
    return float(law(s1[-1], s2[-1], *fit.params()))


# --------------------------------------------------------------------------------------------------
# merges as schedules (docs/nucleus_hybrid_posttraining/cooldown_schedule.md §3 / §4.2)
# --------------------------------------------------------------------------------------------------


def merge_schedule(base: Schedule, positions, weights) -> Schedule:
    """The schedule a checkpoint merge emulates on the run `base`.

    Merging the checkpoints saved after steps p_1 < ... < p_n (oldest first) with weights w_i equals the run up to
    p_1 plus every later update scaled by S_i = sum_{k>=i} w_k / sum w (WSM; merge_hf.py `update_scale`): the
    update of step s in (p_{i-1}, p_i] runs at lr_s x S_i. Steps after p_n are dropped. Fed to the annealing law,
    this predicts the merged model's loss as if the merge were a real decay; the residual against a measured merge
    is the low-lr effect a merge cannot emulate (gradients taken at the high-lr points)."""
    pos = [int(p) for p in positions]
    w = [float(x) for x in weights]
    if len(pos) != len(w) or not pos:
        raise ValueError(f"{len(pos)} positions for {len(w)} weights")
    if any(b <= a for a, b in zip(pos, pos[1:])) or pos[0] < 1 or pos[-1] > len(base):
        raise ValueError(f"positions must increase within 1..{len(base)}: {pos}")
    if min(w) < 0 or sum(w) <= 0:
        raise ValueError(f"weights must be non-negative with a positive sum: {w}")
    total = sum(w)
    lr = base.lr[: pos[-1]].copy()
    for i in range(1, len(pos)):
        lr[pos[i - 1] : pos[i]] *= sum(w[i:]) / total  # steps p_{i-1}+1 .. p_i (index = step - 1)
    return Schedule(lr, base.tokens[: pos[-1]].copy())


def parse_merge_weights(spec: str, n: int, positions=None) -> list[float]:
    """uniform | linear | a,b,c,... | shape[:floor] (1-sqrt, linear-decay, cosine, ema[:beta]: merge_weights.py)."""
    if spec in ("uniform", "linear") or "," in spec or spec.replace(".", "", 1).isdigit():
        if spec == "uniform":
            return [1.0] * n
        if spec == "linear":
            return [float(i + 1) for i in range(n)]
        w = [float(x) for x in spec.split(",")]
        if len(w) != n:
            raise ValueError(f"{len(w)} weights for {n} checkpoints")
        return w
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "merge" / "merge_weights.py"
    sp = importlib.util.spec_from_file_location("merge_weights", path)
    mw = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mw)
    shape, _, arg = spec.partition(":")
    if shape == "ema":
        return mw.merge_weights(n, "ema", beta=float(arg or 0.9))
    return mw.merge_weights(n, shape, floor=float(arg or 0.0), positions=positions)


def parse_merge_spec(spec: str):
    """NAME=IT1,IT2,...@WEIGHTS[@GBS]: checkpoints at those iterations of a constant-lr run (the main run's history
    up to --branch-iter, then GBS x --seq-len tokens per step after it; GBS default --anneal-gbs)."""
    name, _, rest = spec.partition("=")
    parts = rest.split("@")
    if not name or len(parts) < 2:
        raise ValueError(f"--merge {spec!r}: NAME=ITERS@WEIGHTS[@GBS]")
    its = [int(x) for x in parts[0].split(",")]
    return name, its, parts[1], (int(parts[2]) if len(parts) > 2 and parts[2] else None)


def constant_run(n_steps: int, branch_iter: int, *, lr_max: float, hist_tokens: float, after_tokens: float,
                 warmup_steps: int = 0) -> Schedule:
    """A constant-lr run of n_steps steps: main-run tokens per step up to branch_iter, after_tokens after it."""
    tok = np.where(np.arange(1, n_steps + 1) <= branch_iter, hist_tokens, after_tokens)
    return Schedule(history_lr(n_steps, lr_max, warmup_steps), tok)


def prior_c_from_gain(
    fit: FitResult,
    branch_iter: int,
    anneal_tokens: float,
    gain_nats: float,
    *,
    lr_max: float = LR_MAX,
    anneal_tokens_per_step: float = TOKENS_REF,
    warmup_steps: int = 0,
) -> float:
    """C such that a minus_sqrt anneal of `anneal_tokens` at the branch beats constant lr (same tokens)
    by `gain_nats`: gain = A (S1c^-a - S1a^-a) + C S2a, solved for C. A PRIOR, not a fit."""
    d = max(1, int(round(anneal_tokens / anneal_tokens_per_step)))
    sa = branch_schedule(
        branch_iter, d, lr_max=lr_max, anneal_tokens=anneal_tokens_per_step, warmup_steps=warmup_steps
    )
    s1a, s2a = areas(sa, lr_ref=fit.lr_ref, tokens_ref=fit.tokens_ref, lam=fit.lam)
    sc = Schedule(history_lr(len(sa), lr_max, warmup_steps), sa.tokens)
    s1c, _ = areas(sc, lr_ref=fit.lr_ref, tokens_ref=fit.tokens_ref, lam=fit.lam)
    return float((gain_nats - fit.A * (s1c[-1] ** -fit.alpha - s1a[-1] ** -fit.alpha)) / s2a[-1])


def predict_table(
    fit: FitResult,
    branch_iter: int,
    anneal_tokens: list[float],
    *,
    lr_max: float = LR_MAX,
    min_lr: float = 0.0,
    anneal_tokens_per_step: float = TOKENS_REF,
    hist_tokens: float = TOKENS_REF,
    warmup_steps: int = 0,
    tol_mnat: float = 2.0,
) -> dict:
    """Predicted final loss per candidate anneal length + the README §3.2 decision."""
    hist = Schedule(history_lr(branch_iter, lr_max, warmup_steps), np.full(branch_iter, hist_tokens))
    l_branch = predict_final(fit, hist)
    rows = []
    for n_tok in sorted(anneal_tokens):
        d = max(1, int(round(n_tok / anneal_tokens_per_step)))
        sa = branch_schedule(
            branch_iter,
            d,
            lr_max=lr_max,
            min_lr=min_lr,
            hist_tokens=hist_tokens,
            anneal_tokens=anneal_tokens_per_step,
            warmup_steps=warmup_steps,
        )
        sc = Schedule(history_lr(len(sa), lr_max, warmup_steps), sa.tokens)
        la, lc = predict_final(fit, sa), predict_final(fit, sc)
        rows.append(
            {
                "anneal_tokens": float(n_tok),
                "decay_steps": d,
                "loss_anneal": la,
                "loss_const": lc,
                "gain_vs_const_mnat": 1e3 * (lc - la),
                "gain_vs_branch_mnat": 1e3 * (l_branch - la),
            }
        )
    l_long = rows[-1]["loss_anneal"]
    choice = None
    for r in rows:
        r["vs_longest_mnat"] = 1e3 * (r["loss_anneal"] - l_long)
        if choice is None and r["vs_longest_mnat"] <= tol_mnat:
            choice = r["anneal_tokens"]
    return {"branch_iter": branch_iter, "loss_branch": l_branch, "rows": rows, "choice_tokens": choice, "tol_mnat": tol_mnat}


# --------------------------------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------------------------------


def read_csv(path) -> dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            v = (r.get(k) or "").strip()
            try:
                vals.append(float(v) if v else np.nan)
            except ValueError:
                vals.append(np.nan)
        cols[k.strip()] = np.array(vals)
    return cols


def parse_probe_spec(spec: str):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    path = parts[0]
    nums = [int(float(x)) if x else None for x in parts[1:]]
    nums += [None] * (3 - len(nums))
    return name, path, nums[0], nums[1], nums[2]


def build_probe_series(
    name: str,
    cols: dict[str, np.ndarray],
    target: str,
    *,
    start_iter: int | None,
    decay_steps: int | None,
    gbs: int | None,
    lr_max: float,
    min_lr: float,
    seq_len: int,
    hist_tokens: float,
    warmup_steps: int,
    lr_convention: str = "logged",
    weight: float = 1.0,
    probe_gbs: int = 1024,
) -> Series | None:
    it_col = "iter" if "iter" in cols else "step"
    it = cols[it_col].astype(np.int64)
    if target not in cols:
        return None
    if start_iter is None:
        start_iter = int(it.min()) - 1
    keep = (it > start_iter) & np.isfinite(cols[target])
    if not keep.any():
        return None
    last = int(it[keep].max())
    n_probe = last - start_iter
    gbs = gbs or probe_gbs
    if "tokens_per_step" in cols and np.isfinite(cols["tokens_per_step"]).any():
        ok = np.isfinite(cols["tokens_per_step"])
        tok_probe = np.interp(np.arange(start_iter + 1, last + 1), it[ok], cols["tokens_per_step"][ok])
    else:
        tok_probe = np.full(n_probe, float(gbs * seq_len))
    if decay_steps is not None:
        lr_probe = anneal_lr_sequence(decay_steps, lr_max, min_lr)
        if n_probe > decay_steps:
            lr_probe = np.concatenate([lr_probe, np.full(n_probe - decay_steps, min_lr)])
        lr_probe = lr_probe[:n_probe]
    else:
        if "lr" not in cols:
            raise ValueError(f"probe {name}: needs DECAY_STEPS in the spec or an lr column")
        ok = np.isfinite(cols["lr"])
        steps = np.arange(start_iter + 1, last + 1)
        if lr_convention == "logged":  # logged at iter i = applied in step i + 1
            xs, ys = np.r_[start_iter, it[ok]], np.r_[lr_max, cols["lr"][ok]]
            o = np.argsort(xs, kind="stable")
            lr_probe = np.interp(steps - 1, xs[o], ys[o])
        else:
            lr_probe = np.interp(steps, it[ok], cols["lr"][ok])
    lr = np.concatenate([history_lr(start_iter, lr_max, warmup_steps), lr_probe])
    tok = np.concatenate([np.full(start_iter, hist_tokens), tok_probe])
    return Series(name, Schedule(lr, tok), it[keep], cols[target][keep], weight)


def _fmt_tok(x):
    return f"{x / 1e12:g}T" if x >= 1e12 else f"{x / 1e9:g}B"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--history", default=str(DEFAULT_HISTORY))
    ap.add_argument("--iter-col", default="step")
    ap.add_argument("--targets", default="all", help="comma list of validation columns")
    ap.add_argument("--probe", action="append", default=[], help="NAME=PATH[:START_ITER[:DECAY_STEPS[:GBS]]]")
    ap.add_argument("--probe-gbs", type=int, default=1024)
    ap.add_argument("--probe-weight", type=float, default=1.0, help="residual weight of probe points")
    ap.add_argument("--lr-col-convention", choices=["logged", "applied"], default="logged")
    ap.add_argument("--min-iter", type=int, default=5000, help="first history step used (skip early transient)")
    ap.add_argument("--max-iter", type=int, default=None)
    ap.add_argument("--lr-max", type=float, default=LR_MAX)
    ap.add_argument("--lr-ref", type=float, default=None, help="eta = lr / lr_ref (default lr_max)")
    ap.add_argument("--min-lr", type=float, default=0.0)
    ap.add_argument("--seq-len", type=int, default=SEQ_LEN)
    ap.add_argument("--tokens-ref", type=float, default=TOKENS_REF)
    ap.add_argument("--history-tokens-per-step", type=float, default=TOKENS_REF)
    ap.add_argument("--warmup-steps", type=int, default=0, help="main-run linear warm-up (S1 only)")
    ap.add_argument("--lam", type=float, default=0.999, help="momentum decay per reference step")
    ap.add_argument("--fit-lambda", action="store_true")
    ap.add_argument("--alpha", type=float, default=None, help="fix alpha (e.g. 0.3, the backtest choice)")
    ap.add_argument("--loss", choices=["linear", "huber", "soft_l1"], default="linear")
    ap.add_argument("--f-scale", type=float, default=1e-3, help="robust-loss scale in nats")
    ap.add_argument("--branch-iter", type=int, default=111899)
    ap.add_argument("--anneal-tokens", default="10e9,60e9,250e9,500e9,1e12")
    ap.add_argument("--anneal-gbs", type=int, default=1024)
    ap.add_argument("--tol-mnat", type=float, default=2.0)
    ap.add_argument("--decision-col", default=None, help="target for the decision (default: first)")
    ap.add_argument("--prior-c", type=float, default=None, help="PRIOR C when no probes (flagged)")
    ap.add_argument("--prior-gain", default=None, help="PRIOR as TOKENS:MNAT gain over constant lr")
    ap.add_argument("--merge", action="append", default=[],
                    help="NAME=IT1,IT2,...@WEIGHTS[@GBS]: predict the merge of a constant-lr run's checkpoints at those "
                    "iterations (oldest first) via the schedule it emulates (merge_schedule); WEIGHTS uniform | linear "
                    "| a,b,... | 1-sqrt[:floor] | ema[:beta]")
    ap.add_argument("--merge-observed", action="append", default=[],
                    help="NAME:TARGET=LOSS: a measured loss of merge NAME, printed next to its prediction")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--out-csv", default=None)
    a = ap.parse_args(argv)

    lr_ref = a.lr_ref or a.lr_max
    hist = read_csv(a.history)
    steps = hist[a.iter_col].astype(np.int64)
    targets = [t.strip() for t in a.targets.split(",") if t.strip()]
    probes = [parse_probe_spec(p) for p in a.probe]
    probe_cols = {p[0]: read_csv(p[1]) for p in probes}
    anneal_tok = [float(x) for x in a.anneal_tokens.split(",")]
    anneal_tps = float(a.anneal_gbs * a.seq_len)
    out = {"config": vars(a), "targets": {}}
    csv_rows = []
    for tgt in targets:
        sel = (steps >= a.min_iter) & (steps <= (a.max_iter or steps.max())) & np.isfinite(hist[tgt])
        n_main = int(steps[sel].max())
        series = [
            Series(
                "main",
                Schedule(history_lr(n_main, a.lr_max, a.warmup_steps), np.full(n_main, a.history_tokens_per_step)),
                steps[sel],
                hist[tgt][sel],
            )
        ]
        for name, _path, st, dec, gbs in probes:
            s = build_probe_series(
                name,
                probe_cols[name],
                tgt,
                start_iter=st,
                decay_steps=dec,
                gbs=gbs,
                lr_max=a.lr_max,
                min_lr=a.min_lr,
                seq_len=a.seq_len,
                hist_tokens=a.history_tokens_per_step,
                warmup_steps=a.warmup_steps,
                lr_convention=a.lr_col_convention,
                weight=a.probe_weight,
                probe_gbs=a.probe_gbs,
            )
            if s is not None:
                series.append(s)
        fit = fit_anneal_law(
            series,
            lam=a.lam,
            fit_lambda=a.fit_lambda,
            alpha=a.alpha,
            loss=a.loss,
            f_scale=a.f_scale,
            lr_ref=lr_ref,
            tokens_ref=a.tokens_ref,
        )
        note = None
        if not fit.c_identified:
            note = "no decay data: C (annealing term) is not identifiable -- it needs decay probes"
            if a.prior_c is not None:
                fit.C, fit.c_prior = a.prior_c, True
            elif a.prior_gain:
                tok_s, mnat_s = a.prior_gain.split(":")
                fit.C = prior_c_from_gain(
                    fit,
                    a.branch_iter,
                    float(tok_s),
                    float(mnat_s) * 1e-3,
                    lr_max=a.lr_max,
                    anneal_tokens_per_step=anneal_tps,
                    warmup_steps=a.warmup_steps,
                )
                fit.c_prior = True
        tab = predict_table(
            fit,
            a.branch_iter,
            anneal_tok,
            lr_max=a.lr_max,
            min_lr=a.min_lr,
            anneal_tokens_per_step=anneal_tps,
            hist_tokens=a.history_tokens_per_step,
            warmup_steps=a.warmup_steps,
            tol_mnat=a.tol_mnat,
        )
        anneal_valid = fit.c_identified or fit.c_prior
        print(f"=== target {tgt}: {len(series)} series ({', '.join(s.name for s in series)}), n={fit.n}")
        cstr = f"{fit.C:.4g}" + (" (PRIOR, not fitted)" if fit.c_prior else "") if np.isfinite(fit.C) else "n/a"
        print(
            f"  L0={fit.L0:.5f}  A={fit.A:.5g}  alpha={fit.alpha:.4f}{' (fixed)' if a.alpha is not None else ''}"
            f"  C={cstr}  lambda={fit.lam:g}{' (fitted)' if a.fit_lambda and fit.c_identified else ' (fixed)'}"
        )
        print(
            f"  residual RMS {1e3 * fit.rms:.2f} mnat; "
            + ", ".join(f"{k} {1e3 * v:.2f}" for k, v in fit.rms_by_series.items())
        )
        if note:
            print(f"  NOTE: {note}" + ("; anneal rows use the flagged PRIOR C" if fit.c_prior else ""))
        print(f"  branch {a.branch_iter}: predicted constant-lr loss {tab['loss_branch']:.5f}")
        print(f"  {'tokens':>7} {'steps':>6} {'L_anneal':>9} {'L_const':>9} {'gain_c':>7} {'gain_b':>7} {'vs_long':>8}  (mnat)")
        for r in tab["rows"]:
            if anneal_valid:
                print(
                    f"  {_fmt_tok(r['anneal_tokens']):>7} {r['decay_steps']:>6} {r['loss_anneal']:9.5f} {r['loss_const']:9.5f}"
                    f" {r['gain_vs_const_mnat']:7.2f} {r['gain_vs_branch_mnat']:7.2f} {r['vs_longest_mnat']:8.2f}"
                )
            else:
                print(f"  {_fmt_tok(r['anneal_tokens']):>7} {r['decay_steps']:>6} {'--':>9} {r['loss_const']:9.5f}")
            csv_rows.append({"target": tgt, **r, "c_prior": fit.c_prior, "anneal_valid": anneal_valid})
        if anneal_valid:
            print(
                f"  decision (shortest within {a.tol_mnat:g} mnat of the longest): "
                f"{_fmt_tok(tab['choice_tokens'])}" + ("  [PRIOR-based]" if fit.c_prior else "")
            )
        merges = []
        for spec in a.merge:
            mname, its, wspec, mgbs = parse_merge_spec(spec)
            w = parse_merge_weights(wspec, len(its), positions=its)
            run = constant_run(its[-1], a.branch_iter, lr_max=a.lr_max, hist_tokens=a.history_tokens_per_step,
                               after_tokens=float((mgbs or a.anneal_gbs) * a.seq_len), warmup_steps=a.warmup_steps)
            l_last, l_merge = predict_final(fit, run), predict_final(fit, merge_schedule(run, its, w))
            obs = None
            for o in a.merge_observed:
                key, _, val = o.partition("=")
                if key == f"{mname}:{tgt}":
                    obs = float(val)
            merges.append({"name": mname, "iters": its, "weights": w, "loss_last": l_last, "loss_merge": l_merge,
                           "gain_mnat": 1e3 * (l_last - l_merge), "observed": obs,
                           "residual_mnat": None if obs is None else 1e3 * (obs - l_merge)})
        if merges:
            print(f"  merges (emulated schedule; anneal term {'valid' if anneal_valid else 'NOT identified: C = 0'}):")
            for m in merges:
                print(f"    {m['name']}: {len(m['iters'])} ckpts {m['iters'][0]}..{m['iters'][-1]}  L_last {m['loss_last']:.5f}"
                      f"  L_merge {m['loss_merge']:.5f}  gain {m['gain_mnat']:.2f} mnat"
                      + ("" if m["observed"] is None else f"  observed {m['observed']:.5f} (residual {m['residual_mnat']:+.2f} mnat)"))
        out["targets"][tgt] = {"fit": asdict(fit), "note": note, "anneal_valid": anneal_valid, "table": tab,
                               "merges": merges}
    dec = a.decision_col or targets[0]
    if dec in out["targets"] and out["targets"][dec]["anneal_valid"]:
        out["decision"] = {"target": dec, "anneal_tokens": out["targets"][dec]["table"]["choice_tokens"]}
        print(f"DECISION on {dec}: anneal {_fmt_tok(out['decision']['anneal_tokens'])}")
    if a.out_json:
        Path(a.out_json).write_text(json.dumps(out, indent=1, default=float))
    if a.out_csv and csv_rows:
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            w.writeheader()
            w.writerows(csv_rows)
    return out


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
