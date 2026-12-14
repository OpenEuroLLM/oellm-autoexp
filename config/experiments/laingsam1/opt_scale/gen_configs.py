"""Generate the sweep configs: one file per model size and optimizer.

  python gen_configs.py                 # writes configs/<size>/<optimizer>.yaml        (the ladders, 1x to 4x)
                                        #        configs/<size>/<optimizer>_8x.yaml     (the 8x continuations)
                                        #        configs/<size>/<optimizer>_seeds.yaml  (seed replicates)
                                        #        configs/<size>/<optimizer>_wd.yaml     (non-default weight decay)
                                        #        configs/<size>/adam_untied.yaml        (beta1 different from beta2)
  python gen_configs.py --list 500m     # prints the job indices of every setting, writes nothing

Inputs (edit these, never the generated files):
  settings/<size>.csv        one row per setting: optimizer, lr, beta, beta2, gbs, wd, seed,
                             max_budget (4x or 8x), out (scratch | project1: where the ladder's run
                             folders live), status (run | planned | do_not_run), note
  templates/hyb<size>.yaml   everything a model size shares: model, data, schedule, stages, Slurm.
                             One body, then the ladder sweep block, the 8x sweep block and the
                             extra backend.aux lines of the 8x files, separated by "#=== ... ===" lines.

Run names come from the setting, not from the file, so a generated config points at the same run
folders as the old sweep<size>/*.yaml files did. tools/check_configs.py proves it job by job.

Rows with status do_not_run are left out of the generated config.
"""
import argparse
import collections
import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASES = {
    "scratch": "/e/scratch/e-aif-2026sc04-211/users/slaing",
    "project1": "/e/project1/e-aif-2026sc04-211/users/slaing",
}
LADDER = ["stable", "cooldown1x", "cooldown2x", "cooldown4x", "score1x", "score2x", "score4x"]
X8 = ["stable8x", "cooldown8x", "score8x"]

# What differs between optimizers. BKEY: the swept beta-like setting, as it appears in run names.
MUON_BLOCK = """\
    optimizer: muon
    muon_momentum: ${backend.aux.mom}
    muon_nesterov: true
    muon_scale_mode: spectral
    muon_coefficient_type: polar_express
    muon_fp32_matmul_prec: medium
    muon_num_ns_steps: 5
    muon_tp_mode: blockwise
    muon_split_qkv: true
    muon_extra_scale_factor: 0.2
    muon_scalar_optimizer: adam"""
OPTIMIZERS = {
    "adam": dict(LABEL="AdamW", BKEY="beta", BLABEL="beta1 = beta2", OPT_ARGS="",
                 OPT_BLOCK="    optimizer: adam", WD="0.1",
                 B1="${backend.aux.beta}   # beta1 = beta2 (swept)", B2="${backend.aux.beta}"),
    "muon": dict(LABEL="Muon", BKEY="mom", BLABEL="momentum", OPT_ARGS="--muon-batched-step",
                 OPT_BLOCK=MUON_BLOCK, WD="0.1",
                 B1="0.95   # for the parameters Muon hands to AdamW", B2="0.95"),
    "muown_classical": dict(
        LABEL="Muown (muown_classical)", BKEY="mom", BLABEL="momentum",
        OPT_ARGS="--optimizer muown_classical --muon-qkv-headwise --angular-muown-momentum ${backend.aux.mom}",
        OPT_BLOCK="    muon_split_qkv: true   # the optimizer itself is selected in backend.aux.opt_args",
        WD="0.0", B1="0.95", B2="0.95"),
}
SIZES = ["100m", "250m", "500m"]


def read_settings(size):
    with open(f"{HERE}/settings/{size}.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] != "do_not_run"]
    for r in rows:
        r["kind"] = kind_of(r)
        if r["max_budget"] not in ("4x", "8x"):
            sys.exit(f"settings/{size}.csv: max_budget must be 4x or 8x ({r})")
        if r["kind"] != "ladder" and r["max_budget"] != "4x":
            sys.exit(f"settings/{size}.csv: an 8x continuation of a {r['kind']} setting is not supported yet ({r})")
        if r["out"] not in BASES:
            sys.exit(f"settings/{size}.csv: out must be one of {list(BASES)} ({r})")
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["optimizer"], []).append(r)
    return by


def kind_of(r):
    """Which file a setting goes to. The variants differ in how the run is named."""
    special = [k for k, col in (("untied", "beta2"), ("wd", "wd"), ("seeds", "seed")) if r[col]]
    if len(special) > 1:
        sys.exit(f"a setting can set only one of beta2, wd, seed: {r}")
    return special[0] if special else "ladder"


def read_template(size):
    """body, ladder sweep block, 8x sweep block, extra backend.aux lines of the 8x files."""
    with open(f"{HERE}/templates/hyb{size}.yaml") as fh:
        text = fh.read()
    body, rest = text.split("#=== sweep: ladder ===\n")
    ladder, rest = rest.split("#=== sweep: 8x ===\n")
    x8, aux8 = rest.split("#=== aux: 8x ===\n")
    return body, ladder, x8, aux8.rstrip("\n")


def fs_of(path_text):
    """File system a template path defaults to; paths built on backend.aux.base are on scratch."""
    m = re.search(r"/e/(scratch|project1)/", path_text)
    return m.group(1) if m else "scratch"


def describe(r, bkey):
    b = f"beta1 {r['beta']} beta2 {r['beta2']}" if r["beta2"] else f"{bkey} {r['beta']}"
    return (f"bs {r['gbs']:<5} lr {r['lr']:<7} {b}" + (f" wd {r['wd']}" if r["wd"] else "")
            + (f" seed {r['seed']}" if r["seed"] else ""))


def setting_line(r, bkey, default_out):
    items = [f"backend.aux.gbs: {r['gbs']}", f"backend.megatron.lr: {r['lr']}"]
    if r["beta2"]:
        items += [f"backend.megatron.adam_beta1: {r['beta']}", f"backend.megatron.adam_beta2: {r['beta2']}"]
    else:
        items.append(f"backend.aux.{bkey}: {r['beta']}")
    if r["wd"]:
        items.append(f"backend.megatron.weight_decay: {r['wd']}")
    if r["seed"]:
        items.append(f"backend.aux.run_seed: {r['seed']}")
    if default_out is not None and r["out"] != default_out:
        items.append(f"backend.aux.out_base: {BASES[r['out']]}")
    return "        - {" + ", ".join(items) + "}"


def fill(text, values):
    for k, v in values.items():
        text = text.replace(f"@@{k}@@", v)
    left = re.findall(r"@@[A-Z0-9_]+@@", text)
    if left:
        sys.exit(f"template: unfilled placeholders {sorted(set(left))}")
    return text


def swap(text, a, b):
    if text.count(a) != 1:
        sys.exit(f"template: expected exactly one {a!r}, found {text.count(a)}")
    return text.replace(a, b)


def with_seed(body, ladder):
    """The seed-replicate variant: the training seed is swept and appears in the run names."""
    body = swap(body, '_bs${backend.aux.gbs}_${stage}"', '_bs${backend.aux.gbs}_seed${backend.aux.run_seed}_${stage}"')
    body = swap(body, "    opt: @@OPT@@\n", "    opt: @@OPT@@\n    run_seed: 1234     # training seed (swept)\n")
    body = swap(body, "    weight_decay: @@WD@@\n", "    seed: ${backend.aux.run_seed}\n    weight_decay: @@WD@@\n")
    ladder = swap(ladder, '_bs\\\\${backend.aux.gbs}_\\\\${stage}"', '_bs\\\\${backend.aux.gbs}_seed\\\\${backend.aux.run_seed}_\\\\${stage}"')
    ladder = swap(ladder, "            backend.megatron.skip_train: true\n",
                  "            backend.megatron.skip_train: true\n            backend.megatron.seed: 1234   # scoring: always the same validation set\n")
    return body + ladder


def header(size, opt, kind, rows, stages):
    o = OPTIMIZERS[opt]
    fname = opt if kind == "ladder" else f"{opt}_{kind}"
    name = f"experiments/laingsam1/opt_scale/configs/{size}/{fname}"
    n = len(stages)
    what = {"ladder": "the ladder (stable run, cooldowns and scores at 1x / 2x / 4x) of every",
            "8x": "the 8x continuation of the",
            "seeds": "ladders with another training seed (the scores keep seed 1234: same validation set) for the",
            "wd": "ladders with a non-default weight decay (it is part of the run name) for the",
            "untied": "ladders with beta1 different from beta2 (both are part of the run name) for the"}[kind]
    head = [
        "# @package _global_",
        "#",
        f"# configs/{size}/{fname}.yaml : {what} {o['LABEL']} setting{'' if kind == 'ladder' else 's that were extended' if kind == '8x' else 's listed'} at {size.upper()}.",
        f"# GENERATED by gen_configs.py from settings/{size}.csv and templates/hyb{size}.yaml.",
        "# Do not edit this file: change the table or the template and rerun the generator.",
        "#",
        f"# Job index = setting_i x {n} + stage_i, stages in this order:",
        "#   " + ", ".join(f"{i} {s}" for i, s in enumerate(stages)),
        "#",
    ]
    for i, r in enumerate(rows):
        head.append(f"#   setting {i:<3} {describe(r, o['BKEY']):<30} jobs {i * n}-{i * n + n - 1}"
                    + (f"   # {r['note']}" if r["note"] and kind != "ladder" else ""))
    head += [
        "#",
        "# This file lists finished runs too, so always say which jobs you want. Inside tmux:",
        f"#   python scripts/run_autoexp.py --config-name {name} --array-subset <jobs> --dry-run",
        f"#   python scripts/run_autoexp.py --config-name {name} --array-subset <jobs>",
        "# The monitor starts each cooldown when its branch checkpoint exists, and each score after its cooldown.",
        "",
    ]
    return fname, "\n".join(head)


def with_wd(body, ladder):
    """The weight-decay variant: weight decay is swept and appears in the run names."""
    body = swap(body, '_bs${backend.aux.gbs}_${stage}"', '_wd${backend.megatron.weight_decay}_bs${backend.aux.gbs}_${stage}"')
    ladder = swap(ladder, '_bs\\\\${backend.aux.gbs}_\\\\${stage}"',
                  '_wd\\\\${backend.megatron.weight_decay}_bs\\\\${backend.aux.gbs}_\\\\${stage}"')
    return body + ladder


def with_untied(body, ladder):
    """The untied variant (AdamW): beta1 and beta2 are set separately and both appear in the run names."""
    body = swap(body, '_@@BKEY@@${backend.aux.@@BKEY@@}_bs${backend.aux.gbs}_${stage}"',
                '_b1-${backend.megatron.adam_beta1}_b2-${backend.megatron.adam_beta2}_bs${backend.aux.gbs}_${stage}"')
    ladder = swap(ladder, '_@@BKEY@@\\\\${backend.aux.@@BKEY@@}_bs\\\\${backend.aux.gbs}_\\\\${stage}"',
                  '_b1-\\\\${backend.megatron.adam_beta1}_b2-\\\\${backend.megatron.adam_beta2}_bs\\\\${backend.aux.gbs}_\\\\${stage}"')
    return body + ladder


VARIANTS = {"ladder": lambda b, l: b + l, "seeds": with_seed, "wd": with_wd, "untied": with_untied}
TAGS = {"ladder": "ladder", "seeds": "seeds,seed=${backend.aux.run_seed}", "wd": "wd", "untied": "untied"}


def generate(size, opt, rows):
    """-> [(file name, text, rows, stages)] : one file per kind of setting, plus the 8x file."""
    o = OPTIMIZERS[opt]
    body, ladder, x8, aux8 = read_template(size)
    m = re.search(r"\n    out_base:[^\n]*", body)
    default_out = fs_of(m.group(0)) if m else None
    common = dict(o, OPT=opt)
    out = []
    for kind in VARIANTS:
        krows = [r for r in rows if r["kind"] == kind]
        if not krows:
            continue
        if default_out is None and any(r["out"] != "scratch" for r in krows):
            sys.exit(f"{size} {opt}: this size has no backend.aux.out_base, every setting must be on scratch")
        fname, head = header(size, opt, kind, krows, LADDER)
        text = fill(VARIANTS[kind](body.replace("@@AUX_8X@@\n", ""), ladder), dict(
            common, SEED_CMD="", TAG=TAGS[kind],
            SETTINGS="\n".join(setting_line(r, o["BKEY"], default_out) for r in krows)))
        out.append((fname, head + text, krows, LADDER))
    rows8 = [r for r in rows if r["max_budget"] == "8x"]
    if rows8:
        src = fs_of(aux8)
        for r in rows8:
            if r["out"] != src:
                sys.exit(f"{size} {opt}: the 8x template continues stable runs on {src}, but this ladder is on "
                         f"{r['out']}: {r}")
        fname, head = header(size, opt, "8x", rows8, X8)
        text = fill(body.replace("@@AUX_8X@@", aux8) + x8, dict(
            common, SEED_CMD="${backend.aux.seed_cmd} ", TAG="ext8x",
            SETTINGS="\n".join(setting_line(r, o["BKEY"], None) for r in rows8)))
        out.append((fname, head + text, rows8, X8))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", metavar="SIZE", help="print the job indices for one size (for example 500m), write nothing")
    a = ap.parse_args()
    for size in ([a.list] if a.list else SIZES):
        for opt, rows in read_settings(size).items():
            for fname, text, frows, stages in generate(size, opt, rows):
                if a.list:
                    print(f"configs/{size}/{fname}")
                    for i, r in enumerate(frows):
                        n = len(stages)
                        print(f"  {describe(r, OPTIMIZERS[opt]['BKEY']):<30} jobs {i * n}-{i * n + n - 1}")
                    continue
                os.makedirs(f"{HERE}/configs/{size}", exist_ok=True)
                with open(f"{HERE}/configs/{size}/{fname}.yaml", "w") as fh:
                    fh.write(text)
                print(f"wrote configs/{size}/{fname}.yaml: {len(frows)} settings, {len(frows) * len(stages)} jobs")


if __name__ == "__main__":
    main()
