"""Submit the scoring job for every finished cooldown that has no score yet.

Why: the autoexp monitors died in the cluster outage of 27 Nov 2026, so scoring jobs for
cooldowns that finished afterwards were never submitted. A scoring job only reads a finished
checkpoint and needs no monitor, so its already-rendered job.sbatch is submitted directly.

  python3 submit_missing_scores.py            # print what would be submitted (default)
  python3 submit_missing_scores.py --submit   # run sbatch

Safe to run again: a cooldown is skipped if a score log with a result exists, or if a job
with the score's name is already in the queue.

A cooldown counts as finished when ckpt/latest_checkpointed_iteration.txt equals the
--ckpt-step the scoring script asks for and that checkpoint's .metadata file exists.
"""
import glob
import os
import re
import subprocess
import sys

ROOTS = ["/e/scratch/e-aif-2026sc04-211/users/slaing/experiments/opt_scale",
         "/e/project1/e-aif-2026sc04-211/users/slaing/experiments/opt_scale"]
LOGS = "/e/scratch/e-aif-2026sc04-211/users/slaing/logs"
REPO = "/e/scratch/e-aif-2026sc04-211/users/slaing/oellm-autoexp"   # job scripts use paths relative to it
SUBMIT = "--submit" in sys.argv


def scored_names():
    out = set()
    for f in glob.glob(f"{LOGS}/hyb*m_rescore_*.out"):
        m = re.match(r"(.*)-\d+\.out$", os.path.basename(f))
        with open(f, errors="ignore") as fh:
            if any("on validation set" in l and "lm loss value" in l for l in fh):
                out.add(re.sub(r"_rerun$", "", m.group(1)))
    return out


def queued_names():
    r = subprocess.run(["squeue", "--me", "-h", "-o", "%j"], capture_output=True, text=True)
    return {re.sub(r"_\d+$", "", n) for n in r.stdout.split()}


def find_script(score):
    size = score.split("_")[0]
    for root in ROOTS:
        p = f"{root}/{size}_rescore/{score}/job.sbatch"
        if os.path.exists(p):
            return p
    return None


def main():
    scored, queued = scored_names(), queued_names()
    todo, problems = [], []
    for root in ROOTS:
        for d in sorted(glob.glob(f"{root}/hyb*m_sweep/*_cooldown*x")):
            latest = f"{d}/ckpt/latest_checkpointed_iteration.txt"
            if not os.path.exists(latest):
                continue
            step = open(latest).read().strip()
            cool = os.path.basename(d)
            score = cool.replace("_sweep_", "_rescore_").replace("_cooldown", "_score")
            if score in scored or score in queued:
                continue
            script = find_script(score)
            if script is None:
                problems.append(f"{cool}: no rendered scoring script")
                continue
            text = open(script).read()
            load = re.search(r"--load (\S+?)\\?\s", text)
            want = re.search(r"--ckpt-step (\d+)", text)
            if not load or os.path.normpath(load.group(1)) != os.path.normpath(f"{d}/ckpt"):
                problems.append(f"{cool}: scoring script loads {load.group(1) if load else None}")
                continue
            if not want or want.group(1) != step:
                problems.append(f"{cool}: script wants step {want.group(1) if want else None}, "
                                f"checkpoint is at {step}")
                continue
            if not os.path.exists(f"{d}/ckpt/iter_{int(step):07d}/.metadata"):
                problems.append(f"{cool}: checkpoint {step} has no .metadata")
                continue
            todo.append((score, script))

    print(f"{len(todo)} scoring job(s) to submit:")
    for score, script in todo:
        if SUBMIT:
            r = subprocess.run(["sbatch", script], capture_output=True, text=True, cwd=REPO)
            print(f"  {score}: {(r.stdout or r.stderr).strip()}")
        else:
            print(f"  {score}")
    if problems:
        print(f"{len(problems)} skipped, need a look:")
        for p in problems:
            print("  " + p)
    if not SUBMIT:
        print("Nothing submitted. Add --submit to run sbatch.")


if __name__ == "__main__":
    main()
