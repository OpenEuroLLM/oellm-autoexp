#!/usr/bin/env python3
"""Data-mixing laws for the anneal mix (docs/nucleus_hybrid_posttraining/README.md §4.2).

Per target c (a validation loss or a panel metric) and group shares w (w_j >= 0, sum_j w_j = 1):

    exponential law (Ye et al. 2024, arXiv:2403.16952):  L_c(w) = a_c + b_c * exp(sum_j t_cj * w_j)
    linear / ridge baseline (RegMix-style cross-check):  L_c(w) = beta0_c + sum_j beta_cj * w_j

Fitting
-------
* Ye et al. fit on the shares themselves (not log shares); so do we.
* With ~7-14 arms and 7 groups the exponential law is underdetermined, and on the simplex it has an exact
  flat direction: t -> t + k*1, b -> b * exp(-k) gives the same function. An L2 penalty on t
  (--t-ridge, default 1e-2, on the target standardised to unit variance across arms) picks the minimum-
  norm solution and damps the extrapolation. For fixed t the model is linear in (a, b), so (a, b) are
  solved in closed form (variable projection) and only t is optimised (scipy least_squares), from several
  starts (t = 0, the linearised ridge fit at several curvature scales, random). Parameters are weakly
  identified; trust predictions inside the sampled region, not t.
* Ridge: centred closed form beta = (Xc'Xc + r I)^-1 Xc'yc (min-norm for r = 0), intercept unpenalised.
  Exact on linear data for r = 0 (the predictions on the simplex; the coefficients only up to the
  sum-to-one direction).
* Leave-one-out CV RMSE per target for both models, next to the arms' standard deviation (the error of
  predicting the mean).

Optimisation
------------
    minimise  sum_c lambda_c * s_c * (L_c(w) - L_c(control)) / scale_c
    s.t.      w on the simplex, lo_j <= w_j <= hi_j                  (--bounds "G1=0.1:0.5,G5=0:0.05")
              s_c * (L_c(w) - L_c(control)) <= g_c for guarded c    (--guard "val_code=0.003",
                                                                     --guard-default 0.003 for every target
                                                                     matching --guard-pattern, default val_*)
              ||w - w_control||_1 <= --trust                         (optional, via slack variables)
              w_control_j / R <= w_j <= R * w_control_j              (optional --trust-ratio R)
  s_c = +1 (lower is better) or -1 (--maximize col1,col2). lambda_c from --objective "val_all=1,val_code=0.5".
  scale_c: --scales "val_all=0.002"; default the target's standard deviation across arms. L_c(control) is the
  model's prediction at the control weights (--control-ref observed uses the measured value), so the
  guards compare like with like. The model is --model exp (default) or ridge. SLSQP with multistart
  (control + projected Dirichlet draws); reports the optimum, predicted metrics, guard slacks and the
  binding constraints.

Dirichlet round-2 proposals (--propose-dirichlet N --concentration k --seed s): w ~ Dir(k * centre), centre
= --centre "G1=0.3,..." or the control (--propose-centre optimum: the fitted optimum); rejection-sampled into
the bounds (projection onto the bounded simplex after 1000 rejections). Written to stdout / --proposals-csv.

Input CSV: a column `arm` (--arm-col), group share columns (prefix --weight-prefix, default "w_"; or an
explicit --weight-cols list; group name = column minus prefix), metric columns (default: all other numeric
columns; or --targets). One row is the control arm (--control M0).

Examples:
    mix_law_fit.py --csv d1d2.csv --control M0 --objective "val_all=1,val_code=0.5" \\
        --guard-default 0.003 --bounds "G5=0:0.05,G7=0.08:0.08" --trust 0.3
    mix_law_fit.py --csv d1.csv --control M0 --propose-dirichlet 8 --concentration 50 --seed 1 \\
        --bounds "G5=0:0.05" --proposals-csv d2_arms.csv
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import sys
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize

# --------------------------------------------------------------------------------------------------
# models
# --------------------------------------------------------------------------------------------------


@dataclass
class ExpLaw:
    a: float
    b: float
    t: np.ndarray
    y_mean: float = 0.0
    y_std: float = 1.0

    def predict(self, W):
        W = np.atleast_2d(W)
        z = self.a + self.b * np.exp(W @ self.t)
        return z * self.y_std + self.y_mean


@dataclass
class RidgeLaw:
    beta0: float
    beta: np.ndarray

    def predict(self, W):
        return self.beta0 + np.atleast_2d(W) @ self.beta


def fit_ridge(W, y, ridge: float = 1e-3) -> RidgeLaw:
    W, y = np.asarray(W, float), np.asarray(y, float)
    xm, ym = W.mean(0), y.mean()
    Xc, yc = W - xm, y - ym
    k = W.shape[1]
    Xa = np.vstack([Xc, np.sqrt(ridge) * np.eye(k)]) if ridge > 0 else Xc
    ya = np.concatenate([yc, np.zeros(k)]) if ridge > 0 else yc
    beta = np.linalg.lstsq(Xa, ya, rcond=None)[0]
    return RidgeLaw(float(ym - xm @ beta), beta)


def _ab_for_t(W, z, t):
    """Closed-form (a, b) for fixed t (least squares on [1, exp(W t)])."""
    e = np.exp(W @ t)
    X = np.stack([np.ones_like(e), e], 1)
    ab = np.linalg.lstsq(X, z, rcond=None)[0]
    return ab, X @ ab - z


def fit_exp_law(W, y, t_ridge: float = 1e-2, n_random: int = 6, seed: int = 0, t_bound: float = 50.0) -> ExpLaw:
    """Fit L = a + b exp(W t) with an L2 penalty on t (target standardised); see module docstring."""
    W, y = np.asarray(W, float), np.asarray(y, float)
    n, k = W.shape
    ym, ys = float(y.mean()), float(y.std())
    ys = ys if ys > 0 else 1.0
    z = (y - ym) / ys
    sq = np.sqrt(t_ridge)

    def resid(t):
        _, r = _ab_for_t(W, z, t)
        return np.concatenate([r, sq * t])

    lin = fit_ridge(W, z, ridge=1e-3)
    beta = lin.beta - lin.beta.mean()  # simplex-invariant part
    starts = [np.zeros(k)]
    for s in (0.5, 1.0, 2.0, 5.0):  # exp(W t) ~ 1 + W t: t = beta / b with b = s, sign either way
        starts += [beta / s, -beta / s]
    rng = np.random.default_rng(seed)
    starts += [rng.normal(0, 2.0, k) for _ in range(n_random)]
    best = None
    for t0 in starts:
        t0 = np.clip(t0, -t_bound + 1e-6, t_bound - 1e-6)
        try:
            r = least_squares(resid, t0, bounds=(-t_bound, t_bound), max_nfev=400 * k)
        except Exception:  # pragma: no cover
            continue
        cost = float(np.sum(r.fun**2))
        if best is None or cost < best[0]:
            best = (cost, r.x)
    t = best[1]
    (a, b), _ = _ab_for_t(W, z, t)
    return ExpLaw(float(a), float(b), t, ym, ys)


def fit_model(kind, W, y, *, t_ridge=1e-2, ridge=1e-3, seed=0):
    return fit_exp_law(W, y, t_ridge=t_ridge, seed=seed) if kind == "exp" else fit_ridge(W, y, ridge)


def loo_rmse(kind, W, y, **kw) -> float:
    W, y = np.asarray(W, float), np.asarray(y, float)
    err = []
    for i in range(len(y)):
        m = np.ones(len(y), bool)
        m[i] = False
        err.append(fit_model(kind, W[m], y[m], **kw).predict(W[i])[0] - y[i])
    return float(np.sqrt(np.mean(np.square(err))))


# --------------------------------------------------------------------------------------------------
# simplex helpers
# --------------------------------------------------------------------------------------------------


def project_bounded_simplex(v, lo, hi, iters: int = 200):
    """Euclidean projection onto {sum w = 1, lo <= w <= hi} (bisection on the shift)."""
    v, lo, hi = (np.asarray(x, float) for x in (v, lo, hi))
    if lo.sum() > 1 + 1e-12 or hi.sum() < 1 - 1e-12:
        raise ValueError("bounds infeasible: sum(lo) > 1 or sum(hi) < 1")
    a, b = np.min(v - hi) - 1, np.max(v - lo) + 1
    for _ in range(iters):
        tau = 0.5 * (a + b)
        if np.clip(v - tau, lo, hi).sum() > 1:
            a = tau
        else:
            b = tau
    return np.clip(v - 0.5 * (a + b), lo, hi)


def propose_dirichlet(centre, n, concentration, lo, hi, seed=0, max_reject=1000, floor=1e-3):
    """n draws of Dir(concentration * centre) inside [lo, hi] (rejection, then projection)."""
    centre = np.asarray(centre, float)
    centre = centre / centre.sum()
    alpha = concentration * np.maximum(centre, floor)
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        for _ in range(max_reject):
            w = rng.dirichlet(alpha)
            if np.all(w >= lo - 1e-12) and np.all(w <= hi + 1e-12):
                break
        else:
            w = project_bounded_simplex(w, lo, hi)
        out.append(w)
    return np.array(out)


# --------------------------------------------------------------------------------------------------
# optimisation
# --------------------------------------------------------------------------------------------------


@dataclass
class OptResult:
    w: np.ndarray
    objective: float
    pred: dict
    control_ref: dict
    guard_slack: dict
    binding: list
    success: bool
    feasible: bool


def optimise_mix(
    models: dict,
    w_control,
    *,
    objective: dict,
    scales: dict | None = None,
    maximize: set | None = None,
    lo=None,
    hi=None,
    guards: dict | None = None,
    trust_l1: float | None = None,
    trust_ratio: float | None = None,
    control_ref: dict | None = None,
    n_starts: int = 24,
    seed: int = 0,
    tol_bind: float = 1e-6,
) -> OptResult:
    """SLSQP multistart; models: target -> fitted law (with .predict)."""
    w0 = np.asarray(w_control, float)
    k = len(w0)
    lo = np.zeros(k) if lo is None else np.asarray(lo, float).copy()
    hi = np.ones(k) if hi is None else np.asarray(hi, float).copy()
    if trust_ratio:
        lo = np.maximum(lo, w0 / trust_ratio)
        hi = np.minimum(hi, w0 * trust_ratio)
    scales = scales or {}
    maximize = maximize or set()
    guards = guards or {}
    sign = {c: (-1.0 if c in maximize else 1.0) for c in models}
    ref = {c: float(models[c].predict(w0)[0]) for c in models}
    if control_ref:
        ref.update(control_ref)

    def f_delta(c, w):
        return sign[c] * (float(models[c].predict(w)[0]) - ref[c])

    use_u = trust_l1 is not None

    def obj(x):
        w = x[:k]
        return sum(lam * f_delta(c, w) / scales.get(c, 1.0) for c, lam in objective.items())

    cons = [{"type": "eq", "fun": lambda x: np.sum(x[:k]) - 1.0}]
    for c, g in guards.items():
        cons.append({"type": "ineq", "fun": (lambda x, c=c, g=g: g - f_delta(c, x[:k]))})
    if use_u:
        cons.append({"type": "ineq", "fun": lambda x: x[k:] - (x[:k] - w0)})
        cons.append({"type": "ineq", "fun": lambda x: x[k:] + (x[:k] - w0)})
        cons.append({"type": "ineq", "fun": lambda x: trust_l1 - np.sum(x[k:])})
    bnds = list(zip(lo, hi)) + ([(0.0, 2.0)] * k if use_u else [])

    rng = np.random.default_rng(seed)
    starts = [project_bounded_simplex(w0, lo, hi)]
    for _ in range(n_starts - 1):
        starts.append(project_bounded_simplex(rng.dirichlet(20 * np.maximum(w0, 1e-2)), lo, hi))

    def feasible(w):
        ok = abs(w.sum() - 1) < 1e-6 and np.all(w >= lo - 1e-7) and np.all(w <= hi + 1e-7)
        ok &= all(f_delta(c, w) <= g + 1e-7 for c, g in guards.items())
        if use_u:
            ok &= np.abs(w - w0).sum() <= trust_l1 + 1e-6
        return bool(ok)

    best = None
    for s in starts:
        if use_u:
            d = s - w0
            nrm = np.abs(d).sum()
            if nrm > trust_l1:  # pull the start into the trust region
                s = w0 + d * (trust_l1 / nrm)
            x0 = np.concatenate([s, np.abs(s - w0)])
        else:
            x0 = s
        r = minimize(obj, x0, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 500, "ftol": 1e-12})
        w = r.x[:k]
        fz = feasible(w)
        key = (not fz, float(r.fun))
        if best is None or key < best[0]:
            best = (key, w, r)
    _, w, r = best
    pred = {c: float(models[c].predict(w)[0]) for c in models}
    slack = {c: float(g - f_delta(c, w)) for c, g in guards.items()}
    binding = [f"guard:{c}" for c, s in slack.items() if s < 1e-5 * max(1.0, abs(guards[c])) + tol_bind]
    binding += [f"min:{j}" for j in range(k) if w[j] - lo[j] < 1e-6 and lo[j] > 0]
    binding += [f"max:{j}" for j in range(k) if hi[j] - w[j] < 1e-6 and hi[j] < 1]
    if use_u and trust_l1 - np.abs(w - w0).sum() < 1e-6:
        binding.append("trust_l1")
    return OptResult(w, float(obj(np.concatenate([w, np.abs(w - w0)]) if use_u else w)), pred, ref, slack, binding,
                     bool(r.success), feasible(w))


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------


def parse_kv(s, cast=float):
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = cast(v.strip())
    return out


def parse_bounds(s, groups):
    lo, hi = np.zeros(len(groups)), np.ones(len(groups))
    for g, v in parse_kv(s, str).items():
        a, b = v.split(":")
        j = groups.index(g)
        lo[j], hi[j] = float(a or 0), float(b or 1)
    return lo, hi


def read_table(path, arm_col):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    arms = [r[arm_col] for r in rows]
    cols = {}
    for k in rows[0]:
        if k == arm_col:
            continue
        try:
            cols[k] = np.array([float(r[k]) if r[k].strip() else np.nan for r in rows])
        except ValueError:
            pass
    return arms, cols


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv")
    ap.add_argument("--arm-col", default="arm")
    ap.add_argument("--weight-prefix", default="w_")
    ap.add_argument("--weight-cols", default=None)
    ap.add_argument("--targets", default=None, help="metric columns (default: all non-weight numeric)")
    ap.add_argument("--control", default="M0")
    ap.add_argument("--model", choices=["exp", "ridge"], default="exp", help="law used by the optimiser")
    ap.add_argument("--t-ridge", type=float, default=1e-2)
    ap.add_argument("--ridge", type=float, default=1e-3)
    ap.add_argument("--no-loo", action="store_true")
    ap.add_argument("--objective", default=None, help='"val_all=1,val_code=0.5"')
    ap.add_argument("--maximize", default="", help="higher-is-better columns")
    ap.add_argument("--scales", default=None)
    ap.add_argument("--bounds", default=None, help='"G1=0.1:0.5,G5=0:0.05" (group names without prefix)')
    ap.add_argument("--guard", default=None, help='"val_code=0.003" (metric units, regression allowed)')
    ap.add_argument("--guard-default", type=float, default=None)
    ap.add_argument("--guard-pattern", default="val_*")
    ap.add_argument("--trust", type=float, default=None, help="max L1 distance from the control weights")
    ap.add_argument("--trust-ratio", type=float, default=None)
    ap.add_argument("--control-ref", choices=["predicted", "observed"], default="predicted")
    ap.add_argument("--n-starts", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--propose-dirichlet", type=int, default=0)
    ap.add_argument("--concentration", type=float, default=50.0)
    ap.add_argument("--centre", default=None, help='"G1=0.3,G2=0.1,..." (else control / optimum)')
    ap.add_argument("--propose-centre", choices=["control", "optimum"], default="control")
    ap.add_argument("--groups", default=None, help="group names when proposing without --csv")
    ap.add_argument("--proposals-csv", default=None)
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args(argv)
    out = {}
    opt = None

    if a.csv:
        arms, cols = read_table(a.csv, a.arm_col)
        if a.weight_cols:
            wcols = [c.strip() for c in a.weight_cols.split(",")]
        else:
            wcols = [c for c in cols if c.startswith(a.weight_prefix)]
        groups = [c[len(a.weight_prefix):] if c.startswith(a.weight_prefix) else c for c in wcols]
        W = np.stack([cols[c] for c in wcols], 1)
        s = W.sum(1, keepdims=True)
        if np.max(np.abs(s - 1)) > 1e-6:
            print(f"note: weight rows renormalised (sums {s.ravel().min():.4f}..{s.ravel().max():.4f})")
        W = W / s
        targets = [t.strip() for t in a.targets.split(",")] if a.targets else [c for c in cols if c not in wcols]
        ic = arms.index(a.control)
        w0 = W[ic]
        lo, hi = parse_bounds(a.bounds, groups)
        print(f"{len(arms)} arms, groups {groups}, control {a.control} = {np.round(w0, 4).tolist()}")
        models, fits = {}, {}
        print(f"{'target':<18} {'sd_arms':>9} {'loo_exp':>9} {'loo_ridge':>9} {'resid_exp':>9}")
        for c in targets:
            y = cols[c]
            ok = np.isfinite(y)
            kw = {"t_ridge": a.t_ridge, "ridge": a.ridge, "seed": a.seed}
            m_exp = fit_model("exp", W[ok], y[ok], **kw)
            m_rid = fit_model("ridge", W[ok], y[ok], **kw)
            models[c] = m_exp if a.model == "exp" else m_rid
            res = float(np.sqrt(np.mean((m_exp.predict(W[ok]) - y[ok]) ** 2)))
            le = lr = float("nan")
            if not a.no_loo and ok.sum() >= 3:
                le, lr = loo_rmse("exp", W[ok], y[ok], **kw), loo_rmse("ridge", W[ok], y[ok], **kw)
            fits[c] = {"sd": float(np.std(y[ok])), "loo_exp": le, "loo_ridge": lr, "resid_exp": res,
                       "exp": {"a": m_exp.a * m_exp.y_std + m_exp.y_mean, "b": m_exp.b * m_exp.y_std,
                               "t": dict(zip(groups, m_exp.t.tolist()))},
                       "ridge": {"beta0": m_rid.beta0, "beta": dict(zip(groups, m_rid.beta.tolist()))}}
            print(f"{c:<18} {fits[c]['sd']:9.5f} {le:9.5f} {lr:9.5f} {res:9.5f}")
        out["fits"] = fits
        if a.objective:
            objective = parse_kv(a.objective)
            maximize = {x.strip() for x in a.maximize.split(",") if x.strip()}
            scales = {c: (fits[c]["sd"] or 1.0) for c in targets}
            scales.update(parse_kv(a.scales))
            guards = {}
            if a.guard_default is not None:
                guards = {c: a.guard_default for c in targets if fnmatch.fnmatch(c, a.guard_pattern)}
            guards.update(parse_kv(a.guard))
            cref = {c: float(cols[c][ic]) for c in targets} if a.control_ref == "observed" else None
            opt = optimise_mix(models, w0, objective=objective, scales=scales, maximize=maximize, lo=lo, hi=hi,
                               guards=guards, trust_l1=a.trust, trust_ratio=a.trust_ratio, control_ref=cref,
                               n_starts=a.n_starts, seed=a.seed)
            names = {f"min:{j}": f"min:{g}" for j, g in enumerate(groups)}
            names.update({f"max:{j}": f"max:{g}" for j, g in enumerate(groups)})
            binding = [names.get(b, b) for b in opt.binding]
            print(f"\noptimum ({a.model} law; feasible={opt.feasible}, objective {opt.objective:+.4f}):")
            for g, w, c0 in zip(groups, opt.w, w0):
                print(f"  {g:<10} {w:7.4f}  (control {c0:.4f}, {w - c0:+.4f})")
            print(f"  {'target':<18} {'control':>9} {'optimum':>9} {'delta':>9} {'guard_slack':>11}")
            for c in targets:
                print(f"  {c:<18} {opt.control_ref[c]:9.5f} {opt.pred[c]:9.5f} {opt.pred[c] - opt.control_ref[c]:+9.5f}"
                      f" {opt.guard_slack.get(c, float('nan')):11.5f}")
            print(f"  binding: {', '.join(binding) or 'none'}")
            out["optimum"] = {"w": dict(zip(groups, opt.w.tolist())), "objective": opt.objective,
                              "pred": opt.pred, "control_ref": opt.control_ref, "guard_slack": opt.guard_slack,
                              "binding": binding, "feasible": opt.feasible}
    else:
        if not a.propose_dirichlet:
            ap.error("--csv is required unless proposing with --centre/--groups")
        groups = [g.strip() for g in (a.groups or "").split(",") if g.strip()] or list(parse_kv(a.centre))
        lo, hi = parse_bounds(a.bounds, groups)
        w0 = None

    if a.propose_dirichlet:
        if a.centre:
            cd = parse_kv(a.centre)
            centre = np.array([cd.get(g, 0.0) for g in groups])
        elif a.propose_centre == "optimum" and opt is not None:
            centre = opt.w
        else:
            centre = w0
        P = propose_dirichlet(centre, a.propose_dirichlet, a.concentration, lo, hi, seed=a.seed)
        hdr = ["arm"] + [a.weight_prefix + g for g in groups]
        rows = [[f"D2_{i + 1:02d}"] + [f"{x:.6f}" for x in p] for i, p in enumerate(P)]
        print("\n" + ",".join(hdr))
        for r in rows:
            print(",".join(r))
        if a.proposals_csv:
            with open(a.proposals_csv, "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(hdr)
                wr.writerows(rows)
        out["proposals"] = P.tolist()
    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump(out, f, indent=1, default=float)
    return out


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
