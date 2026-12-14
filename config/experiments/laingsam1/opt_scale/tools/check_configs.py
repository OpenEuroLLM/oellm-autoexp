"""Check that a config describes the jobs that actually ran. Read-only: nothing is rendered to
disk, submitted or changed.

  cd <repo root> && python config/experiments/laingsam1/opt_scale/tools/check_configs.py \
      experiments/laingsam1/opt_scale/sweep500m/grid_adam [more config names ...] [--show N] [--coverage]

For every job of the config, autoexp resolves the job in memory (the same code path as a
submission, without the submission). The result is compared with the `config-<jobid>.yaml` that
autoexp saved in the run folder when that job was last submitted:

  identical        the config reproduces the job that ran, argument for argument
  differs          at least one compared value differs (listed per key)
  never submitted  the run folder has no saved job config

Compared: every Megatron argument, backend.aux, backend.env, the launcher script, the sbatch
options, slurm.env, the container image, job name, output folder and start condition.
Not compared: the sweep block itself, the job index, the name of the source config file and the
wandb tags (they name the config file).
"""
import argparse
import collections
import glob
import logging
import os
import re
import sys

import yaml

LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
SECTIONS = ["backend.megatron", "backend.aux", "backend.env", "backend.launcher_script", "slurm.sbatch",
            "slurm.env", "slurm.launcher_cmd", "container.image", "job.name", "job.base_output_dir",
            "job.start_condition"]
SKIP = {"slurm.env.WANDB_TAGS"}


def flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(flat(v, f"{pre}{k}."))
    else:
        out[pre[:-1]] = d
    return out


def pick(cfg):
    out = {}
    for sec in SECTIONS:
        node = cfg
        for part in sec.split("."):
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                break
        for k, v in flat(node, sec + ".").items():
            if k not in SKIP and v is not None and v != "":
                out[k] = v
    return out


def same(a, b):
    if a == b:
        return True
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return re.sub(r"\s+", " ", str(a)).strip() == re.sub(r"\s+", " ", str(b)).strip()


VISITED = set()   # run folders reached by a job of the checked configs


def uncovered():
    """Run folders with a saved job config, in the groups the checked configs write to (both file
    systems), that no job of the checked configs points at."""
    groups = set()
    for d in VISITED:
        g = os.path.dirname(d)
        groups.add(g)
        groups.add(g.replace("/e/scratch/", "/e/project1/") if g.startswith("/e/scratch/") else g.replace("/e/project1/", "/e/scratch/"))
    out = []
    for g in sorted(groups):
        for cfg in glob.glob(os.path.join(g, "*", "config-*.yaml")):
            d = os.path.dirname(cfg)
            if d not in VISITED:
                out.append(d)
    return sorted(set(out))


def check(name, show):
    from compoconf import asdict
    from oellm_autoexp.config.loader import load_config_reference
    from oellm_autoexp.config.schema import ConfigSetup
    from oellm_autoexp.orchestrator import build_execution_plan

    cs = ConfigSetup(pwd=os.path.abspath(os.curdir), config_name=name, config_dir="config", overrides=[],
                     monitor_state_dir="./monitor_state")
    plan = build_execution_plan(load_config_reference(config_setup=cs), config_setup=cs)
    n_same = n_never = 0
    diffs = collections.defaultdict(list)   # key -> [(job name, new, saved)]
    differing_jobs = set()
    for job in plan.jobs:
        cfg = asdict(job.config)
        new = pick(cfg)
        VISITED.add(os.path.normpath(cfg["job"]["base_output_dir"]))
        saved_files = glob.glob(os.path.join(cfg["job"]["base_output_dir"], "config-*.yaml"))
        if not saved_files:
            n_never += 1
            continue
        latest = max(saved_files, key=lambda p: int(re.search(r"config-(\d+)\.yaml$", p).group(1)))
        with open(latest) as fh:
            old = pick(yaml.load(fh, Loader=LOADER)["config"])
        bad = [k for k in sorted(set(new) | set(old)) if not same(new.get(k), old.get(k))]
        if bad:
            differing_jobs.add(cfg["job"]["name"])
            for k in bad:
                diffs[k].append((cfg["job"]["name"], new.get(k), old.get(k)))
        else:
            n_same += 1
    print(f"{name}: {len(plan.jobs)} jobs | identical {n_same} | differs {len(differing_jobs)} | never submitted {n_never}")
    for k, items in sorted(diffs.items()):
        print(f"    {k}: {len(items)} job(s)")
        for jn, a, b in items[:show]:
            print(f"        {jn}\n            config now: {str(a)[:150]}\n            job that ran: {str(b)[:150]}")
    return len(plan.jobs), n_same, len(differing_jobs), n_never


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="config names as given to run_autoexp.py --config-name")
    ap.add_argument("--show", type=int, default=1, help="examples printed per differing key (default 1)")
    ap.add_argument("--coverage", action="store_true",
                    help="also list run folders with a submitted job that none of the given configs reaches")
    a = ap.parse_args()
    logging.disable(logging.CRITICAL)
    tot = [0, 0, 0, 0]
    for name in a.configs:
        try:
            res = check(name, a.show)
        except Exception as e:  # a config that no longer loads is a finding, not a crash
            print(f"{name}: could not be expanded: {type(e).__name__}: {str(e)[:200]}")
            continue
        tot = [x + y for x, y in zip(tot, res)]
    if len(a.configs) > 1:
        print(f"TOTAL: {tot[0]} jobs | identical {tot[1]} | differs {tot[2]} | never submitted {tot[3]}")
    if a.coverage:
        left = uncovered()
        print(f"COVERAGE: {len(left)} run folder(s) with a submitted job are not reached by these configs")
        for d in left[:40]:
            print("    " + d)


if __name__ == "__main__":
    main()
