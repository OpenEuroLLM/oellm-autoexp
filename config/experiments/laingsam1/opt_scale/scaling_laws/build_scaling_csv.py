"""Build the scaling-law tables: one CSV and one Markdown file per model size and optimizer.

  python3 build_scaling_csv.py --out DIR [--agg-steps 100]

--out is required and should point outside the repository: the tables are generated output, not source.

Reads only Slurm logs (nothing is submitted or changed):
  * the scoring jobs   logs/hyb<size>m_rescore_<...>_score<k>x[_rerun]-<jobid>.out   -> val_loss
  * the cooldown that each scoring job read (found through the score log's `load` argument)
                                                                                    -> train loss, iterations

One row = one finished and scored cooldown (a "decay" run at one token budget).

Columns (same order as the hand-made table this replaces):
  run_name          moe_<N>B_ne_<optimizer>_<betas|mom>_lr<lr>_gbsz<batch>[_wd<wd>][_seed<s>]_decay<D>BT
                    (D in billions of tokens, from the approximate N; _wd / _seed only when not the default)
  iteration         last training iteration of the cooldown
  val_loss          loss on the fixed validation set (the scoring job), val_loss_ppl = exp(val_loss)
  train_loss        lm loss of the last training step of the cooldown
  train_loss_agg    mean lm loss of the last `train_n_steps` training steps (default 100)
  train_source_run  Megatron run name of the cooldown;  train_cluster: jupiter;
  train_segment_id  Slurm job id of the cooldown attempt that finished
  lr, gbsz          learning rate, global batch size (sequences)
  N_ne_*            active non-embedding parameters (approx = nominal size, exact = value used in the configs)
  N_total_*         all parameters of the model as printed by Megatron (all experts and embeddings)
  N_Porian_*        left empty: fill N_PORIAN below once the counting convention is fixed
  N                 = N_ne_exact (the N the budgets are defined with)
  stage             decay
  D                 training tokens = iteration x gbsz x sequence length
  C_ne, C_total, C_Porian   6 x N x D for the three parameter counts
  loss              = val_loss
  expected_iters    --train-iters of the cooldown (equals iteration for a complete run)

A scoring job is skipped (and listed in README.md) if its cooldown log is missing, did not reach
its last iteration, or loaded a different checkpoint step than it asked for.
"""
import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict

LOGS = "/e/scratch/e-aif-2026sc04-211/users/slaing/logs"
HERE = os.path.dirname(os.path.abspath(__file__))

# size key -> (label in run names, approximate N, exact active non-embedding N as used in the configs)
N_NE = {100: ("0.1", 1.0e8, 101_061_472), 250: ("0.25", 2.5e8, 245_850_000), 500: ("0.5", 5.0e8, 485_795_000)}
N_PORIAN = {}          # e.g. {100: (1.2e8, 123_456_789)}; empty = columns stay blank
OPT = {"adam": "adamw", "muon": "muon", "muown_classical": "muown"}
DEFAULT_WD = {"adam": "0.1", "muon": "0.1", "muown_classical": "0.0"}
BASE_TOKENS_PER_PARAM = 20            # budget 1x

COLS = ["run_name", "iteration", "val_loss", "val_loss_ppl", "train_loss", "train_loss_agg", "train_n_steps",
        "train_source_run", "train_cluster", "train_segment_id", "lr", "gbsz", "N_ne_approx", "N_ne_exact",
        "N_total_approx", "N_total_exact", "N_Porian_approx", "N_Porian_exact", "N", "stage", "D", "C_ne",
        "C_total", "C_Porian", "loss", "expected_iters"]

SCORE = re.compile(r"hyb(\d+)m_rescore_(adam|muon|muown_classical)_lr([0-9.e-]+)_"
                   r"(?:(?:beta|mom)([0-9.]+)|b1-([0-9.]+)_b2-([0-9.]+))(?:_wd([0-9.]+))?_bs(\d+)"
                   r"(?:_seed(\d+))?_score(\d+)x(_rerun)?-(\d+)\.out$")
VAL = re.compile(r"on validation set \| lm loss value: ([0-9.E+-]+)")
# Two ranks sometimes print on one line ("... 4688[default0]:"): leave that prefix out of the value.
ARG = lambda name: re.compile(r"^\S*\s+" + name + r" \.+ (\S+?)(?:\[default\d+\]:)?[ \t]*$", re.M)
A_LOAD, A_STEP, A_ITERS, A_SEQ, A_GBS, A_WD, A_SEED = (ARG(n) for n in
    ("load", "ckpt_step", "train_iters", "seq_length", "global_batch_size", "weight_decay", "seed"))
NPARAMS = re.compile(r"number of parameters on .* model parallel rank \(0(?:, 0)*\): (\d+)")
LOADED = re.compile(r"successfully loaded checkpoint from \S+ .*?at iteration (\d+)")
ITER = re.compile(r"iteration\s+(\d+)/\s*(\d+) \|.*?lm loss: ([0-9.E+-]+)")


def read_ends(path, head=2_000_000, tail=6_000_000):
    """First and last part of a (possibly very large) log as text; the two may overlap."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        h = fh.read(head)
        fh.seek(max(0, size - tail))
        t = fh.read()
    return h.decode("utf-8", "replace"), t.decode("utf-8", "replace")


def fnum(x):
    """Plain decimal for learning rates (0.0005, not 5e-04)."""
    s = f"{float(x):.10f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def collect_scores():
    """Newest scoring log with a result per setting; a *_rerun score replaces the original."""
    best = {}
    for f in glob.glob(f"{LOGS}/hyb*m_rescore_*.out"):
        m = SCORE.search(os.path.basename(f))
        if not m: continue
        size, opt, lr, mom, b1, b2, wd, bs, seed, k, rerun, jid = m.groups()
        text = open(f, errors="replace").read()
        v = VAL.findall(text)
        if not v: continue
        key = (int(size), opt, float(lr), (b1, b2) if b1 else (mom, mom), wd, int(bs), seed, int(k))
        rank = (1 if rerun else 0, int(jid))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, float(v[-1]), text, f)
    return best


def cooldown_info(score_text, agg_steps):
    """(dict, None) for the cooldown this score read, or (None, reason)."""
    m = A_LOAD.search(score_text)
    if not m: return None, "no load path in the scoring log"
    run = os.path.basename(os.path.dirname(m.group(1).rstrip("/")))
    cands = sorted(glob.glob(os.path.join(LOGS, glob.escape(run) + "-*.out")),
                   key=lambda s: int(s.rsplit("-", 1)[1][:-4]), reverse=True)
    if not cands: return None, f"no log for cooldown {run}"
    reason = f"cooldown {run} did not reach its last iteration"
    for path in cands:                                  # newest attempt first
        head, tail = read_ends(path)
        it = A_ITERS.search(head)
        if not it: continue
        want = int(it.group(1))
        steps = [(int(a), float(c)) for a, b, c in ITER.findall(tail)]
        if not steps or steps[-1][0] != want: continue
        step, loaded = A_STEP.search(head), LOADED.search(head)
        if step and step.group(1).isdigit() and loaded and loaded.group(1) != step.group(1):
            reason = f"cooldown {run} loaded step {loaded.group(1)}, asked for {step.group(1)}"
            continue
        last = steps[-agg_steps:]
        npar = NPARAMS.search(head)
        return {"run": run, "jobid": path.rsplit("-", 1)[1][:-4], "iters": want, "train_loss": steps[-1][1],
                "agg": sum(l for _, l in last) / len(last), "n": len(last),
                "seq": int(A_SEQ.search(head).group(1)), "gbs": int(A_GBS.search(head).group(1)),
                "wd": A_WD.search(head).group(1), "seed": A_SEED.search(head).group(1),
                "n_total": int(npar.group(1)) if npar else None}, None
    return None, reason


def run_name(size, opt, lr, betas, wd, bs, seed, k):
    label, n_approx, _ = N_NE[size]
    hp = f"b1_{betas[0]}_b2_{betas[1]}" if opt == "adam" else f"mom{betas[0]}"
    extra = (f"_wd{wd}" if wd is not None and float(wd) != float(DEFAULT_WD[opt]) else "") + (f"_seed{seed}" if seed else "")
    d = BASE_TOKENS_PER_PARAM * k * n_approx / 1e9
    return f"moe_{label}B_ne_{OPT[opt]}_{hp}_lr{fnum(lr)}_gbsz{bs}{extra}_decay{d:g}BT"


def sig(x, n=2):
    return float(f"{x:.{n - 1}e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory (outside the repository)")
    ap.add_argument("--agg-steps", type=int, default=100)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    groups, skipped = defaultdict(list), []
    for key, (_, loss, text, path) in sorted(collect_scores().items(), key=lambda kv: str(kv[0])):
        size, opt, lr, betas, wd, bs, seed, k = key
        if size not in N_NE: continue
        cd, why = cooldown_info(text, a.agg_steps)
        if cd is None:
            skipped.append((os.path.basename(path), why)); continue
        if cd["gbs"] != bs:
            skipped.append((os.path.basename(path), f"cooldown batch size {cd['gbs']} differs from name")); continue
        _, n_approx, n_exact = N_NE[size]
        D = cd["iters"] * cd["gbs"] * cd["seq"]
        por = N_PORIAN.get(size)
        nt = cd["n_total"]
        row = {"run_name": run_name(size, opt, lr, betas, wd, bs, seed, k), "iteration": cd["iters"],
               "val_loss": f"{loss:.6f}", "val_loss_ppl": f"{math.exp(loss):.6f}", "train_loss": f"{cd['train_loss']:.6f}",
               "train_loss_agg": f"{cd['agg']:.6f}", "train_n_steps": cd["n"], "train_source_run": cd["run"],
               "train_cluster": "jupiter", "train_segment_id": cd["jobid"], "lr": fnum(lr), "gbsz": bs,
               "N_ne_approx": f"{n_approx:.1f}", "N_ne_exact": n_exact,
               "N_total_approx": f"{sig(nt):.1f}" if nt else "", "N_total_exact": nt or "",
               "N_Porian_approx": f"{por[0]:.1f}" if por else "", "N_Porian_exact": por[1] if por else "",
               "N": n_exact, "stage": "decay", "D": D, "C_ne": f"{6 * n_exact * D:.6e}",
               "C_total": f"{6 * nt * D:.6e}" if nt else "", "C_Porian": f"{6 * por[1] * D:.6e}" if por else "",
               "loss": f"{loss:.6f}", "expected_iters": cd["iters"]}
        sort = (bs, k, -float(betas[0]), -float(betas[1]), float(lr), float(wd or DEFAULT_WD[opt]), int(seed or 0))
        groups[(size, opt)].append((sort, row, dict(k=k, betas=betas, wd=wd, seed=seed, lr=lr, bs=bs, loss=loss)))

    summary, allrows = [], []
    for (size, opt), items in sorted(groups.items()):
        items.sort(key=lambda t: t[0])
        stem = f"moe_{N_NE[size][0]}B_{OPT[opt]}"
        with open(os.path.join(a.out, stem + ".csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader()
            for _, row, _ in items: w.writerow(row); allrows.append(row)
        write_md(os.path.join(a.out, stem + ".md"), size, opt, items)
        for k in sorted({m["k"] for _, _, m in items}):
            sub = [(r, m) for _, r, m in items if m["k"] == k]
            r, m = min([t for t in sub if t[1]["seed"] is None] or sub, key=lambda t: t[1]["loss"])   # best: default seed only
            summary.append((size, OPT[opt], k, len(sub), m["loss"], r["run_name"]))
        print(f"{stem}: {len(items)} rows")
    with open(os.path.join(a.out, "all_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS); w.writeheader(); w.writerows(allrows)
    write_readme(os.path.join(a.out, "README.md"), summary, skipped, len(allrows), a.agg_steps)
    print(f"total {len(allrows)} rows, {len(skipped)} scoring jobs skipped (see README.md)")


def write_md(path, size, opt, items):
    hp = "beta1 / beta2" if opt == "adam" else "momentum"
    out = [f"# {OPT[opt]}, {N_NE[size][0]}B active parameters", "",
           f"Validation loss on the fixed validation set. Rows: {hp}; columns: learning rate. "
           "Bold = best of the table. Default weight decay and seed only; all runs are in the CSV of the same name.", ""]
    main_ = [m for _, _, m in items if m["seed"] is None and (m["wd"] is None or float(m["wd"]) == float(DEFAULT_WD[opt]))]
    for bs in sorted({m["bs"] for m in main_}):
        for k in sorted({m["k"] for m in main_ if m["bs"] == bs}):
            sub = [m for m in main_ if m["bs"] == bs and m["k"] == k]
            lrs = sorted({m["lr"] for m in sub}); hps = sorted({m["betas"] for m in sub}, key=lambda b: (-float(b[0]), -float(b[1])))
            best = min(m["loss"] for m in sub)
            tokens = BASE_TOKENS_PER_PARAM * k * N_NE[size][1] / 1e9
            out += [f"## batch {bs}, budget {k}x ({tokens:g}B tokens)", "",
                    "| " + hp + " | " + " | ".join(fnum(l) for l in lrs) + " |", "|---" * (len(lrs) + 1) + "|"]
            for b in hps:
                cells = []
                for l in lrs:
                    v = [m["loss"] for m in sub if m["betas"] == b and m["lr"] == l]
                    cells.append("" if not v else (f"**{v[0]:.4f}**" if v[0] == best else f"{v[0]:.4f}"))
                name = b[0] if b[0] == b[1] else f"{b[0]} / {b[1]}"
                out.append(f"| {name} | " + " | ".join(cells) + " |")
            out.append("")
    extra = len(items) - len(main_)
    if extra: out.append(f"{extra} further rows (other weight decay or seed) are in the CSV only.")
    open(path, "w").write("\n".join(out) + "\n")


def write_readme(path, summary, skipped, n, agg):
    out = ["# Scaling-law tables", "",
           "Generated by `build_scaling_csv.py` from the Slurm logs; do not edit by hand, rerun the script.",
           f"{n} scored runs. `train_loss_agg` is the mean over the last {agg} training steps. Column definitions: "
           "docstring of the script.", "",
           "## Progress: runs and best run per model size, optimizer and budget", "",
           "`runs` counts every row (all batch sizes, weight decays and seeds); the best run is taken among default-seed runs.", "",
           "| N (active) | optimizer | budget | runs | best val_loss | best run |", "|---|---|---|---|---|---|"]
    for size, opt, k, cnt, loss, name in summary:
        out.append(f"| {N_NE[size][0]}B | {opt} | {k}x | {cnt} | {loss:.4f} | `{name}` |")
    out += ["", "## Files", "", "One `moe_<N>B_<optimizer>.csv` and `.md` per model size and optimizer, and `all_runs.csv` with every row.", ""]
    if skipped:
        out += [f"## Scoring jobs without a row ({len(skipped)})", "", "| scoring log | reason |", "|---|---|"]
        out += [f"| `{f}` | {why} |" for f, why in sorted(skipped)]
    open(path, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
