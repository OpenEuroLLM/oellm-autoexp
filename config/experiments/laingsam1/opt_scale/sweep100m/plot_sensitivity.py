"""Sensitivity curves of the 100M sweep as PDF: final validation loss against learning rate,
one line per beta / momentum, one panel per batch size and budget. The static counterpart of
the interactive page (make_sweep_page.py); uses the same validity-checked results.

Usage:
  uv run --no-project --with matplotlib python plot_sensitivity.py --logs $OPT_SCALE_BASE/logs --out <folder>
      [--source train|fixed] [--window 0.12]

Writes
  sensitivity_<optimizer>.pdf   3 x 3 panels (batch size x budget), lines = beta / momentum
  sensitivity_optimizers.pdf    3 x 3 panels, one line per optimizer at its best beta / momentum
                                (best = lowest loss in that panel), to compare the optimizers
Each panel shows the range from its best loss to best + --window (at least 0.2 in the optimizer
comparison); points above are drawn at the top edge with an arrow, so the shape near the optimum
stays readable. All panels of a figure share the learning-rate axis.
"""
import argparse
import collections
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_sweep_page as msp  # noqa: E402

OPTS = [("adam", "AdamW", r"$\beta_1=\beta_2$"), ("muon", "Muon", "momentum"), ("muown_classical", "Muown", "momentum")]
HPS = ["0.8", "0.9", "0.95", "0.975"]
# one hue, light to dark with the value (ordered quantity); marker shape repeats the encoding
HP_STYLE = {"0.8": ("#7fb2d9", "v"), "0.9": ("#3f86c2", "o"), "0.95": ("#1f5fa0", "s"), "0.975": ("#0b2f5e", "D")}
# Okabe-Ito colours (colour-blind safe); marker shape repeats the encoding
OPT_STYLE = {"adam": ("#0072B2", "o"), "muon": ("#D55E00", "s"), "muown_classical": ("#009E73", "D")}
BUDGETS = [("1", "1x  (20 tokens per parameter)"), ("2", "2x  (40)"), ("4", "4x  (80)")]
BATCHES = [128, 256, 512]   # replaced by the batch sizes found in the logs (main)
INK, MUTED, GRID = "#1a1a1a", "#5f6368", "#e3e5e8"


def lr_label(v):
    m, e = f"{v:.2e}".split("e")
    return f"{m.rstrip('0').rstrip('.')}e{int(e)}"


def style_axes(ax, lrs):
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(lrs))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([lr_label(v) for v in lrs], fontsize=6.5, color=MUTED)
    ax.tick_params(axis="y", labelsize=6.5, colors=MUTED, length=0)
    ax.tick_params(axis="x", length=2, color=GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def draw(ax, series, window, all_lrs):
    """series: list of (label, colour, marker, [(lr, loss), ...]). all_lrs: the learning rates of
    the whole figure, so that every panel has the same x axis. Returns False if empty."""
    pts = [l for _, _, _, d in series for _, l in d]
    if not pts:
        ax.text(0.5, 0.5, "no results yet", transform=ax.transAxes, ha="center", va="center", fontsize=7, color=MUTED)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        return False
    lo = min(pts)
    top = lo + window
    lrs = all_lrs
    for label, col, mk, d in series:
        if not d:
            continue
        d = sorted(d)
        xs = [x for x, _ in d]
        ys = [min(y, top) for _, y in d]
        ax.plot(xs, ys, color=col, linewidth=1.5, marker=mk, markersize=4.2, markeredgecolor="white", markeredgewidth=0.6,
                label=label, clip_on=False, zorder=3)
        for x, y in d:
            if y > top:   # off the panel: arrow at the top edge
                ax.annotate("", xy=(x, top), xytext=(x, top - window * 0.07), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.9), zorder=4)
        bx, by = min(d, key=lambda p: p[1])
        ax.plot([bx], [by], marker="o", markersize=8.5, markerfacecolor="none", markeredgecolor=col, markeredgewidth=0.9, zorder=2)
    ax.set_ylim(lo - window * 0.06, top + window * 0.02)
    ax.set_xlim(min(lrs) / 1.35, max(lrs) * 1.35)
    style_axes(ax, lrs)
    return True


def figure(title, note, panel_series, legend_title, window, path):
    fig, axes = plt.subplots(len(BATCHES), 3, figsize=(11.0, 2.93 * len(BATCHES) + 0.0), squeeze=False)
    handles = {}
    all_lrs = sorted({lr for bs in BATCHES for b, _ in BUDGETS for _, _, _, d in panel_series(bs, b) for lr, _ in d})
    for i, bs in enumerate(BATCHES):
        for j, (b, btitle) in enumerate(BUDGETS):
            ax = axes[i][j]
            if draw(ax, panel_series(bs, b), window, all_lrs):
                for h, l in zip(*ax.get_legend_handles_labels()):
                    handles.setdefault(l, h)
            if i == 0:
                ax.set_title(btitle, fontsize=8.5, color=INK, pad=8)
            if j == 0:
                ax.set_ylabel(f"batch {bs}\nvalidation loss", fontsize=7.5, color=INK)
            if i == len(BATCHES) - 1:
                ax.set_xlabel("learning rate", fontsize=7.5, color=INK)
    fig.suptitle(title, fontsize=11, color=INK, x=0.06, ha="left", y=1 - 0.13 / fig.get_figheight())
    fig.text(0.06, 1 - 0.44 / fig.get_figheight(), textwrap.fill(note, 140), fontsize=7.2, color=MUTED, ha="left", va="top", linespacing=1.35)
    if handles:
        fig.legend(handles.values(), handles.keys(), title=legend_title, loc="upper right", bbox_to_anchor=(0.985, 0.992),
                   ncol=len(handles), frameon=False, fontsize=7.5, title_fontsize=7.5, handlelength=1.8, columnspacing=1.2)
    top = 1 - 1.18 / fig.get_figheight()   # room for title and note: 1.18 inch whatever the number of rows
    fig.subplots_adjust(left=0.085, right=0.985, top=top, bottom=0.53 / fig.get_figheight(), hspace=0.34, wspace=0.2)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["train", "fixed"], default="train",
                    help="train = validation at the end of the cooldown (all runs); fixed = fixed validation set (phase 2 onwards)")
    ap.add_argument("--window", type=float, default=0.12, help="loss range shown above the best value of each panel")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    rows = [r for r in msp.collect(a.logs)["rows"] if r["kind"] == a.source and r["hp"] in HPS]
    global BATCHES
    BATCHES = sorted({r["bs"] for r in rows}) or BATCHES
    data = collections.defaultdict(list)   # (opt, bs, budget, hp) -> [(lr, loss)]
    for r in rows:
        data[(r["opt"], r["bs"], str(r["budget"]), r["hp"])].append((r["lr"], r["loss"]))
    what = "validation at the end of the cooldown" if a.source == "train" else "fixed validation set (25,600 sequences)"
    note = (f"{msp.PREFIX[3:].upper()} active parameters. Loss: {what}. Each panel spans its best loss to best + {a.window:g}; "
            "arrows mark points above that. Circled: the best learning rate of each line. One seed; differences below about 0.005 are not resolved.")
    suffix = "" if a.source == "train" else "_fixed"
    written = []

    for opt, name, hpname in OPTS:
        def series(bs, b, opt=opt):
            return [(h, HP_STYLE[h][0], HP_STYLE[h][1], data.get((opt, bs, b, h), [])) for h in HPS]
        p = os.path.join(a.out, f"sensitivity_{opt}{suffix}.pdf")
        figure(f"{name}: loss against learning rate, by {hpname.replace('$', '').replace(chr(92) + 'beta_1=' + chr(92) + 'beta_2', 'beta')}",
               note, series, hpname, a.window, p)
        written.append(os.path.basename(p))

    def best_series(bs, b):
        out = []
        for opt, name, _ in OPTS:
            # only beta / momentum values with at least 3 learning rates (a 2-point line shows no optimum);
            # at 100M every value has 4 or more, at 250M only 0.9 does
            cands = [(min(l for _, l in data[(opt, bs, b, h)]), h) for h in HPS if len(data.get((opt, bs, b, h), [])) >= 3]
            cands = cands or [(min(l for _, l in data[(opt, bs, b, h)]), h) for h in HPS if data.get((opt, bs, b, h))]
            if not cands:
                out.append((name, *OPT_STYLE[opt], []))
                continue
            h = min(cands)[1]
            out.append((name, *OPT_STYLE[opt], data[(opt, bs, b, h)]))
        return out
    p = os.path.join(a.out, f"sensitivity_optimizers{suffix}.pdf")
    figure("Optimizers compared: loss against learning rate at each optimizer's best beta / momentum",
           note.replace(f"best + {a.window:g}", f"best + {max(a.window, 0.2):g}")
           + " The beta / momentum is chosen per panel, among the values run at 3 or more learning rates.",
           best_series, "optimizer", max(a.window, 0.2), p)
    written.append(os.path.basename(p))
    print(f"{len(rows)} results -> {a.out}: " + ", ".join(written))


if __name__ == "__main__":
    main()
