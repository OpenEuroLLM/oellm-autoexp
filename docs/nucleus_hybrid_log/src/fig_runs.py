"""Main-run loss curves (MN5 logs, harvested read-only) and the V-arm paired comparison."""
import csv
import numpy as np
from matplotlib.lines import Line2D
from fig_common import *

C = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data") + "/"


def load(name):
    rows = [r for r in csv.DictReader((l for l in open(C + name + ".tsv") if not l.startswith("#")), delimiter="\t")]
    st = np.array([int(r["step"]) for r in rows])
    tok = np.array([float(r["tokens"]) for r in rows])
    loss = np.array([float(r["lm_loss"]) for r in rows])
    n = np.array([int(r["n"]) for r in rows])
    return st, tok, loss, n


def smooth(x, y, w):
    if w <= 1:
        return x, y
    k = np.ones(w) / w
    return x[w - 1:], np.convolve(y, k, mode="valid")


# ---------------------------------------------------------------- figure 1: main runs
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1, 1.25]})

early = [  # name, label, color, smoothing window (rows)
    ("amb_v4_main_lineage", "v4_2ph (mHC-4, 84B) — kept", BLUE, 3),
    ("q35_main_gqa", "q35 conservative (GQA)", ORANGE, 3),
    ("amb1_e216_eng40", "v1 51B (mHC-4, MHA bug)", AQUA, 3),
    ("amb_v3", "v3 84B (LDM, 4k phase)", YELLOW, 10),
    ("amb_ldm_e216_eng40", "LDM 51B restart", MAGENTA, 10),
    ("amb_v4_ldm", "v4_ldm (LDM, 8k)", GREEN, 10),
]
for name, lab, col, w in early:
    st, tok, loss, n = load(name)
    m = tok <= 185e9
    x, yv = smooth(tok[m] / 1e9, loss[m], w)
    a1.plot(x, yv, color=col, lw=1.8, label=lab)
a1.set_xlim(0, 185)
a1.set_ylim(1.35, 2.2)
a1.set_xlabel("tokens (B)")
a1.set_ylabel("train lm loss (smoothed)")
a1.set_title("First 185B tokens: the runs that did not survive", loc="left", fontsize=10.5)
a1.annotate("LDM restart: grad spikes,\ncancelled at step 1,038", xy=(66, 1.80), xytext=(72, 1.95), fontsize=8,
            color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a1.annotate("v3: front-of-network\nblow-up at step ~1,750", xy=(116, 1.585), xytext=(124, 1.70), fontsize=8,
            color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
a1.legend(frameon=False, fontsize=7.8, loc="upper right")

# right: full ambitious lineage (v4_2ph -> hd256 -> v4b -> Engram fork) vs q35, train + fixed validation "all"
st, tok, loss, n = load("amb_v4_main_lineage")
st_b, tok_b, loss_b, n_b = load("v4b_learned")
tok = np.concatenate([tok[st <= 35900], tok_b])
loss = np.concatenate([loss[st <= 35900], loss_b])
x, yv = smooth(tok / 1e12, loss, 5)
a2.plot(x, yv, color=BLUE, lw=1.6, label="ambitious main line, train (opt81 mix, raw)")
vals = []
for name in ("amb_v4_main_lineage", "v4b_learned"):
    for r in csv.DictReader(open(C + name + "_val.tsv"), delimiter="\t"):
        s_ = int(r["step"])
        if name == "amb_v4_main_lineage" and s_ > 35900:
            continue
        if name == "v4b_learned" and s_ == 63000:
            continue  # the fork's 128-node layout shifted long_64k at 63k; the paired eval is a tie
        vals.append((float(r["tokens"]) / 1e12, float(r["val_all"])))
vals.sort()
a2.plot([v[0] for v in vals], [v[1] for v in vals], color="#104281", lw=1.6, ls="--", marker="o", ms=2.2,
        label="ambitious main line, validation 'all'")
st2, tok2, loss2, n2 = load("q35_main_gqa")
x2, y2 = smooth(tok2 / 1e12, loss2, 5)
a2.plot(x2, y2, color=ORANGE, lw=1.6, label="conservative q35 (flag-decon-v1, raw)")
rec = [(0.067, 1.639), (0.268, 1.416), (0.537, 1.344), (1.0, 1.290), (1.07, 1.284)]
a2.plot([r[0] for r in rec], [r[1] for r in rec], ls="none", marker="o", ms=6, color=BLUE, mfc=SURFACE, mew=1.8,
        label="v4 recalibrated to q35's data mix")
events = [(5909, "256 nodes"), (9815, "cap + z-loss,\nhead dim 256"), (23691, "8k → 64k"),
          (25000, "Engram cap,\nclip, lr ×1"), (35900, "V layers\n(v4b)"), (51000, "cross-doc\npacking"),
          (52000, "per-token\nsparse attn"), (62900, "Engram\nfork")]
for i, (s, lab) in enumerate(events):
    xx = s * 67108864 / 1e12
    a2.axvline(xx, color=GRID, lw=1, zorder=0)
    a2.text(xx + 0.03, 1.64 - (i % 3) * 0.075, lab, fontsize=7.2, color=INK2, va="top")
a2.text(5.36, 1.085, "79,618 (5.34T)", fontsize=7.4, color=INK2, va="bottom", ha="right")
a2.text(1.10, 1.462, "q35 ended\n1.10T", fontsize=7.4, color=INK2, va="bottom", ha="left")
a2.set_xlim(0, 5.5)
a2.set_ylim(1.0, 1.65)
a2.set_xlabel("tokens (T)")
a2.set_title("Full run: ambitious main line vs conservative baseline", loc="left", fontsize=10.5)
a2.legend(frameon=False, fontsize=7.6, loc="center right", bbox_to_anchor=(1.0, 0.6))
fig.suptitle("Main runs on MN5 (train and validation loss from the run logs)", x=0.01, ha="left", fontsize=11.5, y=1.02)
fig.text(0.01, -0.04, "Raw losses are not comparable across data mixes: v1 / LDM-restart / q35 train on flag-decon-v1 "
         "(tokenizer-256k), v3+ on v8ml / opt81 (agent tokenizer), which reads ~0.09–0.11 lower at equal tokens. "
         "The recalibrated points (docs/loss_extrapolation) put v4 on q35's mix: −0.168 at 1.07T.\nCross-document packing "
         "(51k, 61k) lowers the train loss by ~8 mnat each without learning; validation 'all' (dashed) is comparable throughout.",
         fontsize=7.8, color=MUTED, ha="left")
fig.tight_layout()
save(fig, "main_runs_loss.svg")

# ---------------------------------------------------------------- figure 2: V arms
fig, (b1, b2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
W = 50


def windows(name):
    st, tok, loss, n = load(name)
    out = {}
    for s, l, k in zip(st, loss, n):
        if s <= 35900:
            continue
        w = (s - 35901) // W
        a = out.setdefault(w, [0.0, 0])
        a[0] += l * k
        a[1] += k
    return {w: v[0] / v[1] for w, v in out.items() if v[1] >= W * 0.8}


ref = windows("v4_cont_main")
arms = [("v4a_v6_pin", "v4a  zero-init V layers", MAGENTA),
        ("v4b_learned", "v4b  copy-init + learnable gates", BLUE),
        ("v4c_ramp", "v4c  copy-init + 100-step ramp", AQUA)]
for name, lab, col in arms:
    w = windows(name)
    ks = sorted(k for k in w if k in ref)
    xs = [35901 + k * W + W / 2 for k in ks]
    ys = [(w[k] - ref[k]) * 1000 for k in ks]
    b1.plot(xs, ys, color=col, lw=1.8, marker="o", ms=3.5, label=lab)
b1.axhline(0, color=MUTED, lw=1)
b1.set_ylim(-3, 14)
b1.set_xlabel("step (all arms branch from 35,900 on identical batches)")
b1.set_ylabel("train loss − v4_cont  (mnat, 50-step windows)")
b1.set_title("Paired training loss vs the vanilla control", loc="left", fontsize=10.5)
b1.annotate("v4a 35,901–36,000: +68 mnat\n(off scale; cold random branch)", xy=(36026, 10.9), xytext=(36150, 11.5),
            fontsize=8, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
b1.legend(frameon=False, fontsize=8, loc="center right")
b1.text(35905, 6.4, "v4c ramp\nwindow", fontsize=7.6, color=INK2, ha="left")

sets = ["all", "web_en", "multilingual", "code", "math", "reasoning", "long_64k"]


def val(name):
    rows = list(csv.DictReader(open(C + name + "_val.tsv"), delimiter="\t"))
    return {int(r["step"]): {s: float(r["val_" + s]) for s in sets} for r in rows}


vref = val("v4_cont_main")
mk = {36000: "o", 37000: "D"}
for j, (name, lab, col) in enumerate(arms):
    v = val(name)
    for stp in (36000, 37000):
        if stp not in v:
            continue
        xs = [(v[stp][s] - vref[stp][s]) * 1000 for s in sets]
        ys = [len(sets) - 1 - i + (j - 1) * 0.22 for i in range(len(sets))]
        b2.plot(xs, ys, ls="none", marker=mk[stp], ms=7, color=col, mec=SURFACE, mew=1.5,
                alpha=1.0 if stp == 37000 else 0.55)
b2.axvline(0, color=MUTED, lw=1)
b2.set_yticks(range(len(sets)))
b2.set_yticklabels(sets[::-1])
b2.set_xlabel("validation loss − v4_cont  (mnat)")
b2.set_title("Fixed validation sets at 36k (faint) and 37k", loc="left", fontsize=10.5)
b2.grid(axis="y", visible=False)
b2.tick_params(axis="y", length=0)
b2.legend(handles=[Line2D([], [], marker="o", ls="none", color=MUTED, alpha=0.55, ms=7, label="step 36,000"),
                   Line2D([], [], marker="D", ls="none", color=MUTED, ms=7, label="step 37,000 (v4c: n/a)")],
          frameon=False, fontsize=8, loc="lower right")
fig.suptitle("V-layer insertion arms (11-17 → 11-18; v4b vs the control until its end at 39,218): parity, long_64k improves",
             x=0.01, ha="left", fontsize=11.5, y=1.02)
fig.tight_layout()
save(fig, "v_arms.svg")

# ---------------------------------------------------------------- figure 3: the v4b main line 35,900 -> now
fig, (c1, c2) = plt.subplots(2, 1, figsize=(13, 7.2), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
vv = list(csv.DictReader(open(C + "v4b_learned_val.tsv"), delimiter="\t"))
vv = [r for r in vv if int(r["step"]) != 63000]  # fork's 128-node layout at 63k (long_64k +0.015 artefact)
vs = [int(r["step"]) / 1000 for r in vv]
c1.plot(vs, [float(r["val_all"]) for r in vv], color=BLUE, lw=1.8, marker="o", ms=3, label="validation 'all'")
c1b = c1.twinx()
c1b.plot(vs, [float(r["val_long_64k"]) for r in vv], color=AQUA, lw=1.8, marker="s", ms=3, label="validation long_64k")
c1b.set_ylabel("long_64k", color=AQUA)
c1b.spines["right"].set_visible(True)
c1b.grid(False)
c1.set_ylabel("validation 'all'", color=BLUE)
c1.set_title("v4b main line from the 35,900 branch point: fixed validation sets (every 1k steps)", loc="left",
             fontsize=10.5)
c1.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=3, label="validation 'all' (left)"),
                   Line2D([], [], color=AQUA, marker="s", ms=3, label="validation long_64k (right)")],
          frameon=False, fontsize=8, loc="lower left")
st, tok, loss, n = load("v4b_learned")
rows = [r for r in csv.DictReader((l for l in open(C + "v4b_learned.tsv") if not l.startswith("#")), delimiter="\t")]
sp = np.array([float(r["s_per_step_med"]) for r in rows])
sp = np.where((st > 62900) & (st <= 63376), np.nan, sp)  # 128-node fork segment on c136
c2.plot(st / 1000, sp, color=INK2, lw=1.2, label="median s/step (25-step bins, 256 nodes)")
c2.set_ylim(14.5, 22.5)
c2.set_ylabel("s / step (64k, gbs 1024)")
c2.set_xlabel("step (thousands)")
phases = [(36.0, 44.6, 19.4, "dense, host008\n19.4 s"), (44.6, 51.0, 20.8, "host009\n20.8 s"),
          (52.99, 54.4, 17.8, "per-token\nsparse 17.8"), (56.0, 58.95, 18.9, "MoonEP fix\n18.9 s"),
          (58.95, 62.9, 15.8, "bf16 expert\ngrad RS 15.8"), (63.4, 79.6, 16.05, "Engram fork 16.0–16.2 s")]
for a, b, y, lab in phases:
    c2.text((a + b) / 2, 22.3, lab, fontsize=7.4, color=INK2, ha="center", va="top")
ev = [(51.0, "packing", 0), (52.0, "sparse", 1), (54.4, "dense\n(crash hunt)", 0), (61.383, "q3e128p2\nplans", 0),
      (62.9, "Engram fork", 1), (79.2, "NaN skip", 0)]
for x_, lab, lvl in ev:
    for ax_ in (c1, c2):
        ax_.axvline(x_, color=GRID, lw=1, zorder=0)
    ha = "right" if x_ > 78 else "left"
    c1.text(x_ + (0.15 if ha == "left" else -0.15), 1.2075 - lvl * 0.0035, lab, fontsize=7.2, color=INK2, va="top",
            ha=ha)
c2.set_xlim(35.5, 80.5)
fig.suptitle("The v4b main line, 11-17 → 11-30: validation keeps falling; speed +20 % since 11-25",
             x=0.01, ha="left", fontsize=11.5, y=1.0)
fig.tight_layout()
save(fig, "v4b_main_line.svg")
print("ok")
