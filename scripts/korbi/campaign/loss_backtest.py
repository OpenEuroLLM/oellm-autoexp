#!/usr/bin/env python3
"""Out-of-sample backtest of parametric loss-curve fits on the ambitious main-run lineage.

Each fit uses the validation loss up to a cut step (default 20k / 40k / 60k) and is scored on everything after
it. The validation sets are fixed (same documents and lengths across the 8k->64k phase switch, the V-layer
surgery and the packing changes), so the validation curve is continuous where the train loss is not: the
cross-document packing at 51k and the packing pools at 61k shift the train loss by ~8 mnat each without any
learning.

Forms (x = tokens in T): E + A*x^-a (free), E + A*x^-0.3, a - b*ln x (log-linear). Every form is fitted from
two starts: --start (default 5k, past the warm-up transient) and --phase2-start (23.7k is the 8k->64k switch;
default 24k).

Input: the Slurm logs of the lineage in step order (later runs win on replayed steps), or the CSVs a previous
call wrote (--from-csv).

    python scripts/korbi/campaign/loss_backtest.py --log-dirs <dir> [<dir> ...] --out <dir>
    python scripts/korbi/campaign/loss_backtest.py --from-csv <dir> --out <dir>

Writes val_stitched.csv, train_stitched.csv, backtest.json and backtest_<theme>.png / slope_<theme>.png.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

TOKENS_PER_STEP = 8192 * 8192   # v4 phase 1 (gbs 8192 x 8k) and phase 2 (gbs 1024 x 64k)
PHASE2_STEP = 23691

FORMS = {
    "E+PL": (lambda x, p: p[0] + abs(p[1]) * x ** -abs(p[2]), 3),
    "E+PL a=0.3": (lambda x, p: p[0] + abs(p[1]) * x ** -0.3, 2),
    "log-linear": (lambda x, p: p[0] - abs(p[1]) * np.log(x), 2),
}

# lineage events drawn as ticks (step, label)
EVENTS = [(23691, "8k->64k"), (35900, "V layers"), (51000, "cross-doc"), (52000, "sparse"),
          (61000, "packing pools"), (62900, "Engram fork")]

THEMES = {   # dataviz reference palette, categorical slots 1-3 (validated all-pairs)
    "light": {"surface": "#fcfcfb", "ink": "#0b0b0b", "muted": "#52514e", "grid": "#e4e3dc",
              "forms": ["#2a78d6", "#eb6834", "#1baf7a"]},
    "dark": {"surface": "#1a1a19", "ink": "#ffffff", "muted": "#c3c2b7", "grid": "#33322f",
             "forms": ["#3987e5", "#d95926", "#199e70"]},
}

TRAIN_RE = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+)\] iteration +(\d+)/.*?lm loss: ([0-9.E+-]+)")
VAL_RE = re.compile(r"validation-?([a-z_0-9]*) loss at iteration +(\d+) \| lm loss value: ([0-9.E+-]+)")


def parse_logs(dirs):
    """Train loss per step (the latest-logged value wins on replayed steps) and validation per set and step."""
    train, val = [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "slurm-*.log"))):
            with open(f, errors="replace") as fh:
                for line in fh:
                    if "lm loss" not in line:
                        continue
                    m = TRAIN_RE.search(line)
                    if m:
                        train.append((int(m[2]), m[1], float(m[3])))
                        continue
                    m = VAL_RE.search(line)
                    if m:
                        val.append((m[1] or "all", int(m[2]), float(m[3])))
    t = pd.DataFrame(train, columns=["step", "ts", "loss"])
    t["ts"] = pd.to_datetime(t["ts"])
    t = t.sort_values("ts").drop_duplicates("step", keep="last").sort_values("step")[["step", "loss"]]
    v = pd.DataFrame(val, columns=["set", "step", "loss"]).groupby(["set", "step"]).loss.mean().unstack(0)
    return t, v


def fit(form, x, y):
    f, k = FORMS[form]
    rng = np.random.default_rng(0)
    best = None
    for _ in range(80):
        p0 = np.r_[rng.uniform(0.5, 1.6), rng.uniform(0.01, 2, k - 1)]
        try:
            r = least_squares(lambda p: f(x, p) - y, p0, max_nfev=8000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    return best


def local_slope(steps, y, half=5000):
    """OLS slope of y against log2(step) in +-half windows, mnat per doubling of the tokens."""
    out = []
    for c in steps:
        m = (steps >= c - half) & (steps <= c + half)
        if m.sum() >= 7 and c - half >= steps[0] and c + half <= steps[-1]:
            out.append((c, np.polyfit(np.log2(steps[m]), y[m], 1)[0] * 1000))
    return np.array(out)


def backtest(v, a):
    steps = v.index.values.astype(float)
    y = v[a.set].values
    x = steps * TOKENS_PER_STEP / 1e12
    res = {"set": a.set, "last_step": int(steps[-1]), "cuts": {}}
    for cut in a.cuts:
        res["cuts"][str(cut)] = {}
        for start in (a.start, a.phase2_start):
            if start >= cut - 5000:
                continue
            m, fut = (steps >= start) & (steps <= cut), steps > cut
            entry = {}
            for form, (f, k) in FORMS.items():
                r = fit(form, x[m], y[m])
                err = (f(x, r.x) - y) * 1000
                entry[form] = {
                    "params": [float(p) for p in r.x],
                    "rmse_in_mnat": float(np.sqrt(np.mean(err[m] ** 2))),
                    "err_mnat": {str(int(s)): float(e) for s, e in zip(steps[fut], err[fut])
                                 if int(s) % 5000 == 0 or s == steps[-1]},
                    "mean_err_mnat": float(err[fut].mean()),
                }
            res["cuts"][str(cut)][str(start)] = entry
    # forecast from all data
    end_x = a.end_step * TOKENS_PER_STEP / 1e12
    res["forecast"] = {}
    for start in (a.start, a.phase2_start):
        m = steps >= start
        res["forecast"][str(start)] = {
            form: float(FORMS[form][0](np.array([end_x]), fit(form, x[m], y[m]).x)[0]) for form in FORMS}
    res["slope_mnat_per_doubling"] = [[int(c), float(s)] for c, s in local_slope(steps, y)]
    return res


def plot(v, res, a, theme):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    c = THEMES[theme]
    plt.rcParams.update({"font.size": 9, "text.color": c["ink"], "axes.labelcolor": c["muted"],
                         "xtick.color": c["muted"], "ytick.color": c["muted"], "axes.edgecolor": c["grid"]})
    steps = v.index.values.astype(float)
    y = v[a.set].values
    x = steps * TOKENS_PER_STEP / 1e12
    xs = np.geomspace(a.start, steps[-1], 300)
    ticks = [5000, 10000, 20000, 40000, 75000]

    def style(ax):
        ax.set_facecolor(c["surface"])
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda s, _: f"{s / 1000:g}k"))
        ax.grid(True, color=c["grid"], lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    cuts = [str(cut) for cut in a.cuts]
    fig, axes = plt.subplots(2, len(cuts), figsize=(4.2 * len(cuts), 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]}, facecolor=c["surface"])
    for j, cut in enumerate(cuts):
        ax, axr = axes[0, j], axes[1, j]
        start = str(a.start)
        fits = res["cuts"][cut][start]
        cutf = float(cut)
        ax.axvspan(a.start, cutf, color=c["grid"], alpha=0.45, lw=0)
        ax.scatter(steps, y, s=9, color=c["ink"], zorder=3, lw=0, label="validation (all)")
        for (form, info), col in zip(fits.items(), c["forms"]):
            f = FORMS[form][0]
            ax.plot(xs, f(xs * TOKENS_PER_STEP / 1e12, info["params"]), color=col, lw=1.6, label=form)
            axr.plot(steps[steps > cutf], (f(x, info["params"]) - y)[steps > cutf] * 1000, color=col, lw=1.6)
        ax.axvline(cutf, color=c["muted"], lw=0.8, ls="--")
        ax.set_ylim(y[steps >= a.start].min() - 0.02, y[steps >= a.start].max() + 0.01)
        ax.set_title(f"fit {a.start // 1000}k - {int(cutf) // 1000}k, predict to {int(steps[-1]) // 1000}k",
                     color=c["ink"], fontsize=10, loc="left")
        axr.axhline(0, color=c["muted"], lw=0.8)
        axr.axvline(cutf, color=c["muted"], lw=0.8, ls="--")
        lim = max(5, np.nanmax([abs(e) for info in fits.values() for e in info["err_mnat"].values()]) * 1.1)
        axr.set_ylim(-lim, lim)
        for s, lab in EVENTS:
            if s > a.start:
                ax.annotate("", xy=(s, ax.get_ylim()[0]), xytext=(s, ax.get_ylim()[0] + 0.006),
                            arrowprops={"arrowstyle": "-", "color": c["muted"], "lw": 0.8})
        style(ax), style(axr)
        axr.set_xlabel("step (67.1M tokens / step)")
        if j == 0:
            ax.set_ylabel("validation loss (all)")
            axr.set_ylabel("predicted - actual (mnat)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.01, 0.005, "ticks on the x axis: 8k->64k 23.7k, V layers 35.9k, cross-doc 51k, sparse 52k, "
             "packing pools 61k, Engram fork 62.9k; shaded = fit window", color=c["muted"], fontsize=7.5)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(os.path.join(a.out, f"backtest_{theme}.png"), dpi=150, facecolor=c["surface"])
    plt.close(fig)

    # local slope per doubling vs the slope each 40k fit implies
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor=c["surface"])
    sl = np.array(res["slope_mnat_per_doubling"])
    ax.plot(sl[:, 0], sl[:, 1], "o", ms=3.5, color=c["ink"], label="data (+-5k window)")
    cut = "40000"
    for (form, info), col in zip(res["cuts"][cut][str(a.start)].items(), c["forms"]):
        f = FORMS[form][0]
        xx = xs * TOKENS_PER_STEP / 1e12
        d = np.gradient(f(xx, info["params"]), np.log2(xx)) * 1000
        ax.plot(xs, d, color=col, lw=1.6, label=f"{form} (fit to 40k)")
    ax.axvline(40000, color=c["muted"], lw=0.8, ls="--")
    style(ax)
    ax.set_ylabel("loss change per doubling (mnat)")
    ax.set_xlabel("step")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Is it flattening? Slope of validation loss per token doubling", color=c["ink"],
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"slope_{theme}.png"), dpi=150, facecolor=c["surface"])
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--log-dirs", nargs="*", default=[])
    p.add_argument("--from-csv")
    p.add_argument("--out", required=True)
    p.add_argument("--set", default="all")
    p.add_argument("--cuts", type=int, nargs="+", default=[20000, 40000, 60000])
    p.add_argument("--start", type=int, default=5000)
    p.add_argument("--phase2-start", type=int, default=24000)
    p.add_argument("--end-step", type=int, default=236733)
    p.add_argument("--theme", choices=["light", "dark", "both"], default="both")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.from_csv:
        v = pd.read_csv(os.path.join(a.from_csv, "val_stitched.csv"), index_col=0)
    else:
        t, v = parse_logs(a.log_dirs)
        t.to_csv(os.path.join(a.out, "train_stitched.csv"), index=False)
        v.to_csv(os.path.join(a.out, "val_stitched.csv"))
    v = v.dropna(subset=[a.set]).sort_index()
    res = backtest(v, a)
    with open(os.path.join(a.out, "backtest.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    for theme in (["light", "dark"] if a.theme == "both" else [a.theme]):
        plot(v, res, a, theme)
    for cut, starts in res["cuts"].items():
        for start, fits in starts.items():
            print(f"fit {start}-{cut}: " + "  ".join(
                f"{form} last {list(info['err_mnat'].values())[-1]:+.1f}" for form, info in fits.items()))
    print("forecast at", a.end_step, json.dumps(res["forecast"]))


if __name__ == "__main__":
    main()
