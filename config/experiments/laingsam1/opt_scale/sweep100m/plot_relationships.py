"""How the hyperparameters of the 100M sweep relate to each other: optimal learning rate against
batch size and budget, the cost of batch size, the beta / momentum horizon, and the interaction of
learning rate and beta / momentum. Uses the same validity-checked results as make_sweep_page.py.

Usage:
  uv run --no-project --with matplotlib python plot_relationships.py --logs $OPT_SCALE_BASE/logs --out <folder>
      [--source train|fixed]

Writes (suffix _fixed with --source fixed)
  rel_lr_opt.pdf        optimal learning rate against batch size (lines = budget) and against
                        budget (lines = batch size), per optimizer, at each cell's best beta / momentum
  rel_batch_cost.pdf    best loss against batch size (lines = budget), and its gap to the best batch
  rel_beta_horizon.pdf  cost of a beta / momentum value against its averaging horizon in tokens,
                        1 / (1 - beta) x batch x 4096 (lines = batch size): if the curves of the
                        batch sizes line up, the right beta keeps a fixed horizon in tokens
  rel_lr_beta.pdf       optimal learning rate against beta / momentum (lines = batch size), per budget
  lr_opt_table.csv      every optimal-lr estimate (input for the Gaussian-process prior)

Optimal learning rate: a parabola in (log lr, loss) through the grid's best point and its two
neighbours; its vertex is the estimate. If the best point is at the edge of the grid, the edge
value is plotted as an open marker with an arrow (the optimum lies beyond it).
"""
import argparse
import collections
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_sweep_page as msp  # noqa: E402

OPTS = [("adam", "AdamW", "beta"), ("muon", "Muon", "momentum"), ("muown_classical", "Muown", "momentum")]
HPS = ["0.8", "0.9", "0.95", "0.975"]
BUDGETS = ["1", "2", "4"]
BLAB = {"1": "1x (20N)", "2": "2x (40N)", "4": "4x (80N)"}
BATCHES = [128, 256, 512]
SEQ = 4096
INK, MUTED, GRID = "#1a1a1a", "#5f6368", "#e3e5e8"
# ordered quantities: one hue light -> dark, marker repeats the encoding
RAMP3 = ["#8fbbe0", "#3f86c2", "#0b2f5e"]
MK3 = ["o", "s", "D"]
RAMP4 = ["#9ec5e6", "#5a9bd0", "#1f5fa0", "#0b2f5e"]
MK4 = ["v", "o", "s", "D"]


def lr_opt(points):
    """points: [(lr, loss)] -> (estimate, loss at it, interior?)"""
    p = sorted(points)
    if len(p) < 2:
        return None
    i = min(range(len(p)), key=lambda k: p[k][1])
    if 0 < i < len(p) - 1:
        (x0, y0), (x1, y1), (x2, y2) = [(math.log(a), b) for a, b in p[i - 1:i + 2]]
        den = (x0 - x1) * (x0 - x2) * (x1 - x2)
        a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / den
        b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / den
        if a > 0:
            xv = -b / (2 * a)
            xv = min(max(xv, x0), x2)
            c = y1 - a * x1 * x1 - b * x1
            return math.exp(xv), a * xv * xv + b * xv + c, True
        return p[i][0], p[i][1], True
    return p[i][0], p[i][1], False


def style(ax, xlog=True, ylog=False):
    if xlog:
        ax.set_xscale("log", base=2)
    if ylog:
        ax.set_yscale("log", base=2)
    ax.tick_params(labelsize=7, colors=MUTED, length=2)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)


def lr_ticks(ax, vals):
    vals = sorted(set(vals))
    ax.set_yticks(vals)
    ax.set_yticklabels([f"{v:.3g}" for v in vals])
    ax.minorticks_off()


def line(ax, xs, ys, interior, col, mk, label):
    ax.plot(xs, ys, color=col, linewidth=1.5, label=label, zorder=2)
    for x, y, ok in zip(xs, ys, interior):
        if ok:
            ax.plot([x], [y], marker=mk, color=col, markersize=5, markeredgecolor="white", markeredgewidth=0.6, zorder=3)
        else:
            ax.plot([x], [y], marker=mk, markerfacecolor="white", markeredgecolor=col, markersize=5.5, markeredgewidth=1.2, zorder=3)


def finish(fig, title, note, path):
    fig.suptitle(title, fontsize=11, color=INK, x=0.06, ha="left", y=0.985)
    fig.text(0.06, 0.945, note, fontsize=7.2, color=MUTED, ha="left", va="top", wrap=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", choices=["train", "fixed"], default="train")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sfx = "" if a.source == "train" else "_fixed"
    what = "validation at the end of the cooldown" if a.source == "train" else "fixed validation set"

    data = collections.defaultdict(list)       # (opt, bs, budget, hp) -> [(lr, loss)]
    for r in msp.collect(a.logs)["rows"]:
        if r["kind"] == a.source and r["hp"] in HPS:
            data[(r["opt"], r["bs"], str(r["budget"]), r["hp"])].append((r["lr"], r["loss"]))

    # optimum per (opt, bs, budget, hp) and the cell's best hp
    est = {k: lr_opt(v) for k, v in data.items() if len(v) >= 2}
    best_hp = {}
    for (o, bs, b, h), e in est.items():
        if e and (best_hp.get((o, bs, b)) is None or e[1] < est[(o, bs, b, best_hp[(o, bs, b)])][1]):
            best_hp[(o, bs, b)] = h
    with open(os.path.join(a.out, f"lr_opt_table{sfx}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["optimizer", "batch", "budget", "beta_or_momentum", "n_lrs", "lr_opt", "loss_at_opt", "interior", "best_hp_of_cell"])
        for (o, bs, b, h), e in sorted(est.items()):
            if e:
                w.writerow([o, bs, b, h, len(data[(o, bs, b, h)]), f"{e[0]:.4g}", f"{e[1]:.4f}", e[2], best_hp.get((o, bs, b)) == h])
    base_note = (f"100M active parameters, weight decay 0.1. Loss: {what}. One seed per setting; differences below about 0.005 "
                 "are not resolved. Filled marker: optimum inside the grid (parabola in log lr through the best point "
                 "and its neighbours). Open marker: best point at the grid edge, true optimum beyond it.")

    # ---- 1. optimal lr vs batch and vs budget
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    lrs_all = sorted({lr for v in data.values() for lr, _ in v})
    for j, (o, name, hpn) in enumerate(OPTS):
        ax = axes[0][j]
        for k, b in enumerate(BUDGETS):
            pts = [(bs, est[(o, bs, b, best_hp[(o, bs, b)])]) for bs in BATCHES if (o, bs, b) in best_hp]
            if pts:
                line(ax, [p[0] for p in pts], [p[1][0] for p in pts], [p[1][2] for p in pts], RAMP3[k], MK3[k], BLAB[b])
        style(ax, ylog=True); lr_ticks(ax, [v for v in lrs_all if v >= 2.5e-4])
        ax.set_xticks(BATCHES); ax.set_xticklabels([str(b) for b in BATCHES])
        ax.set_title(name, fontsize=9, color=INK)
        ax.set_xlabel("batch size (sequences)", fontsize=7.5)
        if j == 0:
            ax.set_ylabel("optimal learning rate", fontsize=7.5)
        ax.legend(fontsize=6.5, frameon=False, title="budget", title_fontsize=6.5)
        ax = axes[1][j]
        for k, bs in enumerate(BATCHES):
            pts = [(int(b), est[(o, bs, b, best_hp[(o, bs, b)])]) for b in BUDGETS if (o, bs, b) in best_hp]
            if pts:
                line(ax, [p[0] for p in pts], [p[1][0] for p in pts], [p[1][2] for p in pts], RAMP3[k], MK3[k], f"batch {bs}")
        style(ax, ylog=True); lr_ticks(ax, [v for v in lrs_all if v >= 2.5e-4])
        ax.set_xticks([1, 2, 4]); ax.set_xticklabels(["1x", "2x", "4x"])
        ax.set_xlabel("token budget", fontsize=7.5)
        if j == 0:
            ax.set_ylabel("optimal learning rate", fontsize=7.5)
        ax.legend(fontsize=6.5, frameon=False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.08, hspace=0.42, wspace=0.28)
    finish(fig, "Optimal learning rate against batch size and token budget",
           base_note + " Each point uses the beta / momentum that is best in that cell.", os.path.join(a.out, f"rel_lr_opt{sfx}.pdf"))

    # ---- 2. cost of batch size
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.2))
    for j, (o, name, _) in enumerate(OPTS):
        for k, b in enumerate(BUDGETS):
            pts = []
            for bs in BATCHES:
                ls = [l for h in HPS for _, l in data.get((o, bs, b, h), [])]
                if ls:
                    pts.append((bs, min(ls)))
            if not pts:
                continue
            lo = min(p[1] for p in pts)
            for i, ys in enumerate([[p[1] for p in pts], [p[1] - lo for p in pts]]):
                ax = axes[i][j]
                ax.plot([p[0] for p in pts], ys, color=RAMP3[k], marker=MK3[k], markersize=5, markeredgecolor="white",
                        markeredgewidth=0.6, linewidth=1.5, label=BLAB[b])
        for i in range(2):
            ax = axes[i][j]
            style(ax); ax.set_xticks(BATCHES); ax.set_xticklabels([str(b) for b in BATCHES])
            ax.set_xlabel("batch size (sequences)", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(["best loss (any lr, beta)", "gap to the best batch size"][i], fontsize=7.5)
            ax.legend(fontsize=6.5, frameon=False, title="budget", title_fontsize=6.5)
        axes[0][j].set_title(name, fontsize=9, color=INK)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.84, bottom=0.08, hspace=0.42, wspace=0.28)
    finish(fig, "What batch size costs at a fixed number of tokens",
           base_note.split(" Filled")[0] + " Each point is the best loss over all learning rates and beta / momentum values "
           "at that batch size and budget (same tokens at every batch size, so larger batch = fewer steps).",
           os.path.join(a.out, f"rel_batch_cost{sfx}.pdf"))

    # ---- 3. beta / momentum horizon in tokens
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.2))
    for j, (o, name, hpn) in enumerate(OPTS):
        for i, b in enumerate(BUDGETS):
            ax = axes[i][j]
            cell = {}
            for bs in BATCHES:
                vals = {h: min(l for _, l in data[(o, bs, b, h)]) for h in HPS if data.get((o, bs, b, h))}
                if len(vals) >= 2:
                    cell[bs] = vals
            for k, bs in enumerate(BATCHES):
                if bs not in cell:
                    continue
                lo = min(cell[bs].values())
                hs = sorted(cell[bs], key=float)
                xs = [bs * SEQ / (1 - float(h)) for h in hs]
                ax.plot(xs, [cell[bs][h] - lo for h in hs], color=RAMP3[k], marker=MK3[k], markersize=5, markeredgecolor="white",
                        markeredgewidth=0.6, linewidth=1.5, label=f"batch {bs}")
                for x, h in zip(xs, hs):
                    if i == 0:
                        ax.annotate(h, (x, cell[bs][h] - lo), textcoords="offset points", xytext=(0, 5), fontsize=5.5,
                                    color=MUTED, ha="center")
            style(ax)
            ax.set_ylim(bottom=-0.003)
            if i == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{BLAB[b]}\nloss above the best {hpn}", fontsize=7.5)
            if i == 2:
                ax.set_xlabel(f"averaging horizon in tokens, batch x 4096 / (1 - {hpn})", fontsize=7.5)
            ax.legend(fontsize=6.5, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.07, hspace=0.32, wspace=0.25)
    finish(fig, "Beta / momentum as an averaging horizon in tokens",
           base_note.split(" Filled")[0] + " For each value: its loss at its best learning rate minus the best value's loss, "
           "in the same batch size and budget. Labels: the beta / momentum value. If the curves of the batch sizes "
           "line up, the right value keeps a fixed horizon in tokens; if they line up in beta, a fixed horizon in steps.",
           os.path.join(a.out, f"rel_beta_horizon{sfx}.pdf"))

    # ---- 4. lr x beta interaction
    fig, axes = plt.subplots(3, 3, figsize=(11, 9.2))
    for j, (o, name, hpn) in enumerate(OPTS):
        for i, b in enumerate(BUDGETS):
            ax = axes[i][j]
            for k, bs in enumerate(BATCHES):
                pts = [(float(h), est[(o, bs, b, h)]) for h in HPS if est.get((o, bs, b, h)) and len(data[(o, bs, b, h)]) >= 3]
                if pts:
                    line(ax, [1 / (1 - p[0]) for p in pts], [p[1][0] for p in pts], [p[1][2] for p in pts], RAMP3[k], MK3[k], f"batch {bs}")
            style(ax, ylog=True); lr_ticks(ax, [v for v in lrs_all if v >= 2.5e-4])
            ax.set_xticks([5, 10, 20, 40]); ax.set_xticklabels(["0.8", "0.9", "0.95", "0.975"])
            if i == 0:
                ax.set_title(name, fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{BLAB[b]}\noptimal learning rate", fontsize=7.5)
            if i == 2:
                ax.set_xlabel(f"{hpn} (spaced by 1 / (1 - {hpn}))", fontsize=7.5)
            ax.legend(fontsize=6.5, frameon=False)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.07, hspace=0.32, wspace=0.28)
    finish(fig, "Does the optimal learning rate depend on beta / momentum?",
           base_note + " Only lines with at least three learning rates.", os.path.join(a.out, f"rel_lr_beta{sfx}.pdf"))
    print(f"{sum(len(v) for v in data.values())} results -> {a.out}: rel_lr_opt, rel_batch_cost, rel_beta_horizon, rel_lr_beta{sfx}.pdf, lr_opt_table{sfx}.csv")


if __name__ == "__main__":
    main()
