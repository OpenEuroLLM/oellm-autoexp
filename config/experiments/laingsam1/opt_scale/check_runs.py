"""Read-only health check of the opt_scale ladders (100M sweeps, weight decay, 250M), from the
Slurm logs and the rendered job scripts. Changes nothing.

Usage (standard library only; run on a JUPITER login node):
  python3 check_runs.py                      # everything submitted since 2026-11-20
  python3 check_runs.py --min-job 3032000    # only jobs with a Slurm id at or above this
  python3 check_runs.py --only hyb250m       # only job names that contain this text
  python3 check_runs.py --list               # also one line per job

What it reports, per group of jobs (model size, kind of sweep, optimizer, stage):
  done      the log has a final validation at the job's last step
  running / pending   from squeue (not available -> counted as "ended?")
  WRONG CHECKPOINT    a cooldown whose log line "successfully loaded checkpoint ... at iteration N"
                      does not show the step in --ckpt-step. Such a result must not be used
                      (see LOG.md, "A cooldown can load the wrong checkpoint").
  bus error           the .err file contains "Bus error" (the job is normally resubmitted by the monitor)
  attempts > 1        more than one Slurm job for the same job name (restart or resubmission)
  stale               the job is running but its log has not been written for 10 minutes
  non-finite loss     the last logged training loss is nan or inf
"""
import argparse
import collections
import glob
import os
import re
import subprocess
import time

BASE = os.environ.get("OPT_SCALE_BASE", "/e/scratch/e-aif-2026sc04-211/users/slaing")
OUT_DIRS = [   # where the rendered job.sbatch of a job name can be (scratch for 100M, project for 250M)
    BASE + "/experiments/opt_scale",
    os.environ.get("OPT_SCALE_OUT", "/e/project1/e-aif-2026sc04-211/users/slaing") + "/experiments/opt_scale",
]
NAME = re.compile(r"(hyb\d+m)_(sweep|rescore)_(adam|muon|muown_classical)_(.+)_(stable(?:8x)?|cooldown\dx|score\dx)(_rerun)?-(\d+)\.out$")
LOADED = re.compile(r"successfully loaded checkpoint.*?at iteration (\d+)")
ITER = re.compile(r"iteration\s+(\d+)/\s*(\d+) \|")
FINAL = re.compile(r"validation loss at iteration (\d+) on validation set \| lm loss value: ([0-9.E+-]+)")
LOSS = re.compile(r"lm loss: ([0-9.E+a-z-]+)")


def sbatch_of(model, kind, jobname):
    for d in OUT_DIRS:
        p = f"{d}/{model}_{kind}/{jobname}/job.sbatch"
        if os.path.exists(p):
            return open(p).read()
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default=BASE + "/logs")
    ap.add_argument("--min-job", type=int, default=3019700, help="lowest Slurm job id to include (default: the grid of 2026-11-20)")
    ap.add_argument("--only", default="", help="only job names containing this text")
    ap.add_argument("--list", action="store_true", help="print one line per job")
    a = ap.parse_args()

    try:
        q = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%i %T %j"], capture_output=True, text=True, timeout=60).stdout
        queue = {l.split()[0]: l.split()[1] for l in q.splitlines() if l.strip()}
        queued_names = collections.Counter(re.sub(r"_\d+$", "", l.split()[2]) for l in q.splitlines() if l.strip() and l.split()[1] == "PENDING")
    except Exception:
        queue, queued_names = {}, collections.Counter()

    jobs = collections.defaultdict(list)   # job name -> [(job id, path)]
    for p in glob.glob(os.path.join(a.logs, "hyb*m_*-*.out")):
        m = NAME.search(os.path.basename(p))
        if m and int(m[7]) >= a.min_job and a.only in os.path.basename(p):
            jobs[os.path.basename(p).rsplit("-", 1)[0]].append((int(m[7]), p))

    now, rows = time.time(), []
    for name, runs in jobs.items():
        runs.sort()
        jid, path = runs[-1]
        m = NAME.search(os.path.basename(path))
        model, kind, opt, setting, stage = m[1], m[2], m[3], m[4], m[5]
        t = open(path, errors="replace").read()
        err = path[:-4] + ".err"
        e = open(err, errors="replace").read() if os.path.exists(err) else ""
        sb = sbatch_of(model, kind, name)
        ck = re.search(r"--ckpt-step\s+(\d+)", sb)
        loaded = LOADED.findall(t)
        its = ITER.findall(t)
        fin = FINAL.findall(t)
        loss = LOSS.findall(t)
        state = queue.get(str(jid), "")
        done = bool(fin) and (stage.startswith("score") or (its and its[-1][0] == its[-1][1] == fin[-1][0]))
        r = dict(name=name, jid=jid, model=model, opt=opt, stage=stage,
                 sweep=("weight decay" if "_wd" in setting else "sweep") if kind == "sweep" else ("weight decay" if "_wd" in setting else "sweep"),
                 state="done" if done else (state.lower() if state else "ended?"),
                 wrong=bool(ck and loaded and loaded[-1] != ck[1] and not stage == "stable"),
                 ck=ck[1] if ck else "", loaded=loaded[-1] if loaded else "",
                 bus="Bus error" in e, attempts=len(runs),
                 stale=state == "RUNNING" and now - os.path.getmtime(path) > 600,
                 nonfinite=bool(loss) and not loss[-1][0].isdigit(),
                 it="/".join(its[-1]) if its else "", final=fin[-1][1] if fin else "")
        rows.append(r)

    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["model"], r["sweep"], r["opt"], r["stage"])].append(r)
    order = ["stable", "cooldown1x", "cooldown2x", "cooldown4x", "score1x", "score2x", "score4x", "stable8x", "cooldown8x", "score8x"]
    print(f"{len(rows)} job names with logs (Slurm id >= {a.min_job}); squeue shows {len(queue)} jobs of yours\n")
    print(f"{'model':8} {'sweep':13} {'optimizer':16} {'stage':11} {'logs':>5} {'done':>5} {'running':>8} {'ended?':>7} {'pending now':>12}")
    for k in sorted(groups, key=lambda k: (k[0], k[1], k[2], order.index(k[3]))):
        g = groups[k]
        c = collections.Counter(r["state"] for r in g)
        pend = sum(v for n, v in queued_names.items() if n.startswith(f"{k[0]}_") and f"_{k[2]}_lr" in n and n.endswith(k[3])
                   and (("_wd" in n) == (k[1] == "weight decay")))
        print(f"{k[0]:8} {k[1]:13} {k[2]:16} {k[3]:11} {len(g):5d} {c['done']:5d} {c['running']:8d} {c['ended?'] + c['completing']:7d} {pend:12d}")
    print("\n'ended?' = no final validation at the last step and not in the queue: crashed, hit a limit, or squeue was not available."
          "\n'pending now' counts queued jobs of that group, including ones that have no log yet.")

    def show(title, sel, fmt):
        sel = [r for r in rows if sel(r)]
        print(f"\n{title}: {len(sel)}")
        for r in sorted(sel, key=lambda r: r["name"])[:60]:
            print("   " + fmt(r))

    show("WRONG CHECKPOINT (do not use these results)", lambda r: r["wrong"], lambda r: f"{r['name']}  asked {r['ck']}  loaded {r['loaded']}  job {r['jid']}")
    branched = [r for r in rows if r["stage"] != "stable" and r["loaded"]]
    print(f"\ncooldown / scoring logs with the right checkpoint loaded: {sum(1 for r in branched if not r['wrong'])}"
          f" of {len(branched)} that have loaded one")
    show("bus error in the latest attempt", lambda r: r["bus"], lambda r: f"{r['name']}  job {r['jid']}  {r['state']}  at {r['it']}")
    show("more than one attempt", lambda r: r["attempts"] > 1, lambda r: f"{r['name']}  attempts {r['attempts']}  latest job {r['jid']}  {r['state']}")
    show("ended without a final validation and not in the queue", lambda r: r["state"] == "ended?", lambda r: f"{r['name']}  job {r['jid']}  at {r['it']}")
    show("running with a stale log (> 10 min)", lambda r: r["stale"], lambda r: f"{r['name']}  job {r['jid']}")
    show("non-finite training loss", lambda r: r["nonfinite"], lambda r: f"{r['name']}  job {r['jid']}")
    if a.list:
        print()
        for r in sorted(rows, key=lambda r: r["name"]):
            print(f"{r['name']:78} {r['jid']} {r['state']:9} it {r['it']:13} loaded {r['loaded'] or '-':6} final {r['final']}")


if __name__ == "__main__":
    main()
