"""Settings tables of the opt_scale sweeps, built from what was actually submitted.

  python settings_from_runs.py --out DIR [--scores all_runs.csv]

--out is required and should point outside the repository: the tables are generated output.
Needs PyYAML (use the autoexp venv). Reads only; nothing is submitted or changed.

Source of truth: autoexp saves the fully resolved config of every job it submits as
`config-<jobid>.yaml` in the run folder, with the name of the config file the job came from
(`metadata.config_ref`). This script reads all of them under
  <base>/experiments/opt_scale/hyb{100,250,500}m_{sweep,rescore}/   (scratch and project1)
and groups the jobs into settings.

A setting = model size, optimizer, lr, beta, batch size, weight decay, seed.
Its ladder = one stable run with cooldowns at 1x / 2x / 4x, optionally continued to 8x, and one
scoring job per cooldown.

Writes:
  settings_<size>m.csv / .md   one row per setting
      optimizer, lr, beta (beta1 = beta2 for AdamW, momentum for Muon / Muown), beta2 (only when
      AdamW is untied), gbs, wd, seed,
      max_budget    longest budget a training job was submitted for
      scored        budgets with a score in --scores
      not_scored    budgets up to max_budget without one (a gap, or still to run)
      out           file system of the ladder (where the stable run lives); 8x runs are on scratch
      fs            all file systems holding run folders of the setting
      jobs          number of Slurm jobs submitted for the setting
      origin        config file of the first job;  also_in: other config files that submitted jobs for it
  configs_used.csv / .md       one row per config file under sweep*/ and rescore/
      jobs submitted, settings touched, first and last submission date; 0 jobs = never started
  not_submitted.csv            run folders that were rendered (dry-run) but never got a job
"""
import argparse
import collections
import csv
import datetime
import glob
import os
import re
import sys
from multiprocessing import Pool

import yaml

BASES = [
    "/e/scratch/e-aif-2026sc04-211/users/slaing",
    "/e/project1/e-aif-2026sc04-211/users/slaing",
]
HERE = os.path.dirname(os.path.abspath(__file__))
OPT_SCALE = os.path.dirname(HERE)
LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
STAGE = re.compile(r"^(stable|cooldown|score)(\d+)?x?(_rerun)?$")
BUDGETS = [1, 2, 4, 8, 16]


def read_job(path):
    with open(path) as fh:
        c = yaml.load(fh, Loader=LOADER)["config"]
    m, aux = c["backend"]["megatron"], c["backend"]["aux"]
    opt = aux.get("opt")
    if opt == "adam":
        beta, beta2 = m.get("adam_beta1"), m.get("adam_beta2")
        beta2 = "" if beta2 == beta else beta2
    else:
        beta, beta2 = aux.get("mom"), ""
    group = os.path.basename(os.path.dirname(os.path.dirname(path)))
    return {
        "size": int(re.match(r"hyb(\d+)m", group).group(1)),
        "kind": group.split("_")[-1],  # sweep | rescore
        "run": os.path.basename(os.path.dirname(path)),
        "fs": "project1" if path.startswith("/e/project1") else "scratch",
        "jobid": int(re.search(r"config-(\d+)\.yaml$", path).group(1)),
        "date": datetime.date.fromtimestamp(os.path.getmtime(path)).isoformat(),
        "stage": str(c.get("stage")),
        "ref": ((c.get("metadata") or {}).get("config_ref") or "?").split("opt_scale/")[-1],
        "key": (opt, m.get("lr"), beta, beta2, m.get("global_batch_size"), m.get("weight_decay"), m.get("seed")),
    }


def budgets_of(stage):
    """Budgets a stage belongs to: the plain stable run serves 1x, 2x and 4x."""
    s = STAGE.match(stage)
    if not s:
        return None, []
    what, k = s.group(1), s.group(2)
    if what == "stable" and k is None:
        return what, [1, 2, 4]
    return what, [int(k)] if k else []


def split_stage(run):
    """'hyb500m_sweep_adam_..._bs1024_cooldown2x' -> ('hyb500m_sweep_adam_..._bs1024', 'cooldown2x')."""
    m = re.match(r"^(.*)_((?:stable|cooldown|score)(?:\d+x)?(?:_rerun)?)$", run)
    return (m.group(1), m.group(2)) if m else (run, "")


def ladder_out(js):
    """File system of the setting's ladder: where its plain stable run was last submitted."""
    st = [j for j in js if j["stage"] == "stable" and j["kind"] == "sweep"]
    return max(st, key=lambda j: j["jobid"])["fs"] if st else ""


def fmt(ks):
    return " ".join(f"{k}x" for k in sorted(ks))


def write(path, header, rows):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    with open(os.path.splitext(path)[0] + ".md", "w") as fh:
        fh.write("| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(str(x) for x in r) + " |\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output folder (outside the repository)")
    ap.add_argument("--scores", help="all_runs.csv of build_scaling_csv.py; fills the scored / not_scored columns")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    files, folders = [], []
    for b in BASES:
        for g in glob.glob(f"{b}/experiments/opt_scale/hyb*m_sweep") + glob.glob(f"{b}/experiments/opt_scale/hyb*m_rescore"):
            for d in sorted(os.listdir(g)):
                cs = glob.glob(f"{g}/{d}/config-*.yaml")
                files += cs
                folders.append((g, d, len(cs)))
    with Pool(8) as p:
        jobs = p.map(read_job, files, chunksize=20)
    print(f"{len(jobs)} submitted jobs read from {len(folders)} run folders", file=sys.stderr)

    # Scored budgets per run-name prefix (the run name without its stage). Matching on the prefix,
    # not on the cooldown's own job config: a few run folders have lost their config-<jobid>.yaml.
    scored_by_prefix = collections.defaultdict(set)
    if a.scores:
        with open(a.scores) as fh:
            for r in csv.DictReader(fh):
                pre, stage = split_stage(r["train_source_run"])
                scored_by_prefix[pre].update(budgets_of(stage)[1])

    # ---- settings
    by = collections.defaultdict(list)
    for j in jobs:
        by[(j["size"],) + j["key"]].append(j)
    header = ["optimizer", "lr", "beta", "beta2", "gbs", "wd", "seed", "max_budget", "scored", "not_scored",
              "out", "fs", "jobs", "origin", "also_in"]
    for size in sorted({k[0] for k in by}):
        rows = []
        for k in sorted((k for k in by if k[0] == size), key=lambda k: (k[1], k[5], k[6], k[7], k[3], str(k[4]), k[2])):
            js = sorted(by[k], key=lambda j: j["jobid"])
            trained, scored = set(), set()
            for j in js:
                what, ks = budgets_of(j["stage"])
                if what in ("stable", "cooldown"):
                    trained.update(ks)
                if j["kind"] == "sweep":
                    scored.update(scored_by_prefix.get(split_stage(j["run"])[0], ()))
            refs = list(dict.fromkeys(j["ref"] for j in js))
            top = max(trained) if trained else ""
            want = [b for b in BUDGETS if top and b <= top]
            rows.append([k[1], k[2], k[3], k[4], k[5], k[6], k[7], f"{top}x" if top else "",
                         fmt(scored) if a.scores else "", fmt(set(want) - scored) if a.scores else "",
                         ladder_out(js), "+".join(sorted({j["fs"] for j in js})), len(js), refs[0], " ".join(refs[1:])])
        write(f"{a.out}/settings_{size}m.csv", header, rows)
        print(f"  {size}M: {len(rows)} settings", file=sys.stderr)

    # ---- config files
    per = collections.defaultdict(list)
    for j in jobs:
        per[j["ref"]].append(j)
    on_disk = set()
    for sub in ("sweep100m", "sweep250m", "sweep500m", "rescore"):
        for f in glob.glob(f"{OPT_SCALE}/{sub}/*.yaml"):
            on_disk.add(f"{sub}/{os.path.basename(f)[:-5]}")
    rows = []
    for ref in sorted(on_disk | set(per)):
        js = per.get(ref, [])
        rows.append([ref, "yes" if ref in on_disk else "no", len(js),
                     len({(j["size"],) + j["key"] for j in js}),
                     min((j["date"] for j in js), default=""), max((j["date"] for j in js), default="")])
    write(f"{a.out}/configs_used.csv", ["config", "file_exists", "jobs", "settings", "first_job", "last_job"], rows)
    print(f"  {len(rows)} config files, {sum(1 for r in rows if r[2] == 0)} never submitted a job", file=sys.stderr)

    # ---- rendered, never submitted
    rows = [[os.path.basename(g), d] for g, d, n in folders if n == 0]
    with open(f"{a.out}/not_submitted.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "run_folder"])
        w.writerows(rows)
    print(f"  {len(rows)} run folders without a submitted job", file=sys.stderr)


if __name__ == "__main__":
    main()
