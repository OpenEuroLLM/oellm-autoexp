"""Generate ext16x_<opt>.yaml: the 16x budget (320 tokens per active parameter, 32.3B tokens) for two
settings per optimizer at 100M, by continuing their finished stable8x runs (written 2026-11-24).

Usage:  python3 gen_ext16x.py      (run in this folder; reads grid_<opt>.yaml through gen_ext8x.make)

Same construction as gen_ext8x.py, one level up. Per setting three jobs:
  stable16x    continues <setting>_stable8x from its final checkpoint (step 12336 at batch 256) at the
               same constant learning rate to step 24672. Own folder; its ckpt/ gets a symbolic link
               to the stable8x final checkpoint, so the stable8x folder is only read. About 15-16 h
               at batch 256, so it hits the 12 h limit once and is resubmitted by the time_limit rule
               (resumes from its rolling checkpoint).
  cooldown16x  linear cooldown from step 24672 to 30840 (the last 20 %). About 7.5 h at batch 256 and
               about 10.8 h at batch 128 (twice the 8x cooldowns: 3.6-3.9 h and 5.4 h). It has no
               rolling checkpoint (as every cooldown), so the batch 128 one has ~1 h of margin.
  score16x     the cooldown's final checkpoint on the fixed validation set.
Data reader 'single' (in order), weight decay as the grid, as 8x.

Settings: the best 8x setting per optimizer with a finished stable8x, plus one factor-2 lower learning
rate (the best lr has moved down with every budget so far). Fixed-set 8x losses on 2026-11-24:
  adam   (128, 1e-3, 0.975) 2.0011 best;  (256, 1e-3, 0.975) not scored yet, 2e-3 there is 2.0042
  muon   (256, 2e-3, 0.9)   1.9654 (best is momentum 0.95 at 1.9652, a tie);  (256, 1e-3, 0.9) 1.9747
  muown  (256, 2e-3, 0.9)   1.9688 best (tie with 4e-3);                      (256, 1e-3, 0.9) 1.9865
Cost: about 100 GPU-h per setting (stable ~62, cooldown ~30-43), about 600 GPU-h for the three files.
"""
import re

import gen_ext8x as g

SRC, BR, END = 12336, 24672, 30840   # steps at batch 256: end of stable8x, 16x branch, 16x end
SETTINGS = {
    "adam": [(128, "1.e-3", "0.975"), (256, "1.e-3", "0.975")],
    "muon": [(256, "2.e-3", "0.9"), (256, "1.e-3", "0.9")],
    "muown_classical": [(256, "2.e-3", "0.9"), (256, "1.e-3", "0.9")],
}


def rep(s, old, new, count=1):
    assert s.count(old) == count, (old[:80], s.count(old))
    return s.replace(old, new)


def make(opt):
    sets, out = SETTINGS[opt], f"ext16x_{opt}"
    hp = "beta" if opt == "adam" else "mom"
    g.BR, g.END, g.SRC_STABLE = BR, END, SRC
    g.make(opt, sets, out)                      # writes <out>.yaml with the 8x stage names
    t = open(f"{out}.yaml").read()
    body = t[t.index("defaults:"):]
    # source: the stable8x folder instead of the grid's stable folder
    assert len(re.findall(r'_stable/ckpt"\n', body)) == 1
    body = body.replace('_stable/ckpt"\n', '_stable8x/ckpt"\n')
    body = rep(body, "    # The grid's stable run this setting continues (read only).\n",
               "    # The stable8x run this setting continues (read only).\n")
    # stage names (after the source line, so its 'stable8x' is kept)
    i = body.index("sweep:\n")
    pre, sw = body[:i], body[i:]
    for s in ("stable", "cooldown", "score"):
        assert f"{s}8x" in sw
        sw = sw.replace(f"{s}8x", f"{s}16x")
    sw = rep(sw, "run, 8x cooldown, scoring", "run, 16x cooldown, scoring")
    assert "8x" not in sw.replace("16x", "")
    sw = rep(sw, 'slurm.sbatch.time: "08:00:00"', 'slurm.sbatch.time: "12:00:00"')
    sw = rep(sw, "# continues the grid's stable run", "# continues the stable8x run")
    pre = rep(pre, "seed_cmd: \"\"       # stable8x: link the original final checkpoint",
              "seed_cmd: \"\"       # stable16x: link the stable8x final checkpoint")
    pre = pre.replace('WANDB_TAGS: "jupiter,sweep,ext8x,', 'WANDB_TAGS: "jupiter,sweep,ext16x,')
    assert "ext16x," in pre
    n = len(sets)
    head = (
        "# @package _global_\n#\n"
        f"# sweep100m ext16x / {opt}: the 16x budget (320 tokens per active parameter, 32.3B tokens) for\n"
        f"# {n} settings, by continuing their finished stable8x runs. See gen_ext16x.py for the design and\n"
        "# the choice of settings.\n#\n"
        f"# Job index = setting_i x 3 + stage_i      ({n} settings x 3 = {3 * n} jobs)\n"
        "#   stage_i  : 0 stable16x (12336 -> 24672 at batch 256), 1 cooldown16x (24672 -> 30840), 2 score16x\n"
        "#   setting_i: " + ", ".join(f"{i} (batch {b}, lr {lr}, {hp} {v})" for i, (b, lr, v) in enumerate(sets)) + "\n"
        "# Cost: about 100 GPU-h per setting (stable ~62, 2 jobs because of the 12 h limit; cooldown ~30-43).\n"
        "# Reads (never writes) hyb100m_sweep/<setting>_stable8x/ckpt.\n#\n"
        "# Submit inside tmux (the monitor starts the cooldowns and scoring jobs):\n"
        f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep100m/{out} --dry-run\n"
        f"#   python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep100m/{out}\n"
        f"# Generated by gen_ext16x.py from grid_{opt}.yaml.\n\n"
    )
    open(f"{out}.yaml", "w").write(head + pre + sw)


if __name__ == "__main__":
    for o in SETTINGS:
        make(o)
