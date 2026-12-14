"""Per-job progress and GPU-hour table for the opt_scale runs (read only: sacct + Slurm logs).

  python3 job_tracker.py --out DIR                       # all hyb* jobs since 2026-11-01
  python3 job_tracker.py --out DIR --since 2026-11-25 --match hyb500m --split

--out is required and should point outside the repository: the tables are generated output, not source.

Modelled on tools/progress_tracker.py (same column names where the meaning is the same), but for this
study's layout: every job logs to  <logs>/<job name>-<jobid>.out / .err  and Slurm accounting is the
source for state, time and GPUs. No sweep config is parsed, so jobs that were never submitted do not appear.

Writes to --out:
  jobs.csv     one row per Slurm job
  runs.csv     one row per run name (all attempts added up)
  README.md    totals: GPU-hours by model size, stage and outcome; the costliest unfinished jobs
  jobs.md, runs.md   the same tables as readable Markdown (fewer columns, grouped by stage)
With --split, also by_group/moe_<N>B_<optimizer>_{jobs,runs}.{csv,md}: one set per model size and optimizer.

Columns of jobs.csv
  Run, JobID        run name (Slurm job name without its array index), job id
  Size, Opt, Stage  100/250/500, optimizer, stable | stable8x | cooldownKx | scoreKx
  N_ne(B), N(B)     active non-embedding parameters; all parameters as printed by Megatron
  D(B), C(10^18)    token budget of this stage (TotIter x GBS x sequence length); 6 x N_ne x D
  LR, GBS, Nodes, GPUs
  TotIter, StartIter, CurIter, LastCkpt
                    planned last iteration; iteration this job started from; last logged iteration;
                    last checkpoint this job saved
  Prog%             (CurIter - phase start) / (TotIter - phase start); a cooldown's phase starts at its
                    branch checkpoint. Scoring jobs: 100 if they printed a result.
  JobIters          iterations this job itself trained (CurIter - StartIter)
  TrnLoss, ValLoss  last training loss; last validation loss in the log (scoring jobs: the fixed-set score)
  s/iter, TFLOP/s/GPU, Tok/s/GPU   medians over the logged iterations read (start and end of the log)
  TTFI(min), TTFI-GPU-h            job start (sacct) to first logged iteration, and its cost
  Elapsed(h), GPU-h                from sacct: elapsed x allocated GPUs
  GPU-h/1k-iter     GPU-h per 1000 iterations trained by this job
  GPU-h-lost        estimate, unfinished jobs only: the share of the job's GPU-h spent after its last saved
                    checkpoint (all of it if the job saved none). Start-up time is not counted as lost when a
                    checkpoint was saved, and a saved checkpoint is assumed to have been usable.
  Start, End, State sacct
  Status            DONE | PARTIAL | TRAINING | QUEUED | FAILED | TIMEOUT | CANCELLED | NODE_FAIL | OOM
                    (PARTIAL: the job exited cleanly before the last iteration, to be resumed)
                    (a job that timed out after saving its last checkpoint counts as DONE)
  Action            RESTARTED if a later job has the same run name, else NONE
  Error             short reason taken from the .err / .out tail
"""
import argparse
import csv
import datetime as dt
import glob
import os
import re
import statistics
import subprocess
from collections import defaultdict
from multiprocessing import Pool

LOGS = "/e/scratch/e-aif-2026sc04-211/users/slaing/logs"
HERE = os.path.dirname(os.path.abspath(__file__))
N_NE = {100: 101_061_472, 250: 245_850_000, 500: 485_795_000}

NAME = re.compile(r"hyb(\d+)m_(?:[a-z0-9]+_)??(adam|muon|muown_classical)_.*?_((?:stable|cooldown|score|eval)\w*?)(?:_rerun)?$")
ARGS = {k: re.compile(r"^\S*\s+" + k + r" \.+ (\S+)", re.M) for k in
        ("train_iters", "lr", "global_batch_size", "micro_batch_size", "seq_length", "ckpt_step", "num_workers")}
NPARAMS = re.compile(r"number of parameters on .* model parallel rank \(0(?:, 0)*\): (\d+)")
ITER = re.compile(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)[.\d]*\] iteration\s+(\d+)/\s*(\d+) \|.*?elapsed time per iteration \(ms\): ([0-9.]+)"
                  r".*?TFLOP/s/GPU\): ([0-9.]+).*?Tok/s/GPU\): ([0-9.]+).*?lm loss: ([0-9.E+-]+)")
VALID = re.compile(r"validation loss at iteration (\d+)(?: on validation set)? \| lm loss value: ([0-9.E+-]+)")
SAVED = re.compile(r"successfully saved checkpoint from iteration\s+(\d+)")
ERRS = [("TIME LIMIT", "time limit"), ("NODE FAILURE", "node failure"), ("NODE_FAIL", "node failure"),
        ("ALLGATHER TIMEOUT", "DeepEP allgather timeout"), ("CUDA out of memory", "CUDA out of memory"),
        ("oom_kill", "host out of memory"), ("Out Of Memory", "host out of memory"), ("Bus error", "bus error"),
        ("Segmentation fault", "segmentation fault"), ("Disk quota exceeded", "disk quota exceeded"),
        ("EOFError", "EOFError"), ("NCCL error", "NCCL error"), ("CANCELLED AT", "cancelled")]
EXC = re.compile(r"^(?:\[\w+\]:)?\s*((?:\w+\.)*[A-Z]\w+(?:Error|Exception)): (\S.{2,90})", re.M)
SIGNAL = re.compile(r"got signal: (\d+)|Killed by signal (\d+)|signal (\d+) \(")
SRUN = re.compile(r"srun: error: .*?: (task \d+: .{0,60}|.{0,80})")

JOB_COLS = ["Run", "JobID", "Size", "Opt", "Stage", "N_ne(B)", "N(B)", "D(B)", "C(10^18)", "LR", "GBS", "Nodes", "GPUs",
            "TotIter", "StartIter", "CurIter", "LastCkpt", "Prog%", "JobIters", "TrnLoss", "ValLoss", "s/iter",
            "TFLOP/s/GPU", "Tok/s/GPU", "TTFI(min)", "TTFI-GPU-h", "Elapsed(h)", "GPU-h", "GPU-h/1k-iter", "GPU-h-lost", "Start", "End",
            "State", "Status", "Action", "Error"]
RUN_COLS = ["Run", "Size", "Opt", "Stage", "LR", "GBS", "Attempts", "TotIter", "CurIter", "Prog%", "ValLoss", "GPU-h",
            "GPU-h-lost", "Status", "LastJobID", "LastError"]


def read_ends(path, head=1_500_000, tail=3_000_000):
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        h = fh.read(head)
        fh.seek(max(0, size - tail)); t = fh.read()
    return h.decode("utf-8", "replace"), t.decode("utf-8", "replace")


def sacct(since):
    fmt = "JobID,JobName%200,State%30,Start,End,ElapsedRaw,NNodes,AllocTRES%200"
    out = subprocess.run(["sacct", "-X", "-n", "-P", "-S", since, "-o", fmt], capture_output=True, text=True).stdout
    jobs = []
    for line in out.splitlines():
        p = line.split("|")
        if len(p) < 8 or not p[0].isdigit(): continue
        g = re.search(r"gres/gpu=(\d+)", p[7])
        jobs.append({"jobid": p[0], "name": p[1], "state": p[2].split()[0].rstrip("+"), "start": p[3], "end": p[4],
                     "elapsed": int(p[5] or 0), "nodes": int(p[6] or 0), "gpus": int(g.group(1)) if g else int(p[6] or 0) * 4})
    return jobs


def parse_job(job):
    """Log-derived fields for one job (empty dict if it has no log)."""
    out_path = job.get("log")
    r = {}
    if not out_path: return r
    head, tail = read_ends(out_path)
    for k, rx in ARGS.items():
        m = rx.search(head)
        if m: r[k] = m.group(1)
    m = NPARAMS.search(head)
    if m: r["n_total"] = int(m.group(1))
    its = ITER.findall(head)
    its_tail = ITER.findall(tail)
    seen = {(a[0], a[1]) for a in its}
    allit = its + [a for a in its_tail if (a[0], a[1]) not in seen]
    if allit:
        first, last = allit[0], allit[-1]
        r["first_time"], r["first_iter"] = first[0], int(first[1])
        r["cur_iter"], r["tot_iter_log"], r["trn_loss"] = int(last[1]), int(last[2]), float(last[6])
        body = allit[min(50, len(allit) // 4):] or allit           # skip the first iterations (warm-up of the job)
        r["s_iter"] = statistics.median(float(a[3]) for a in body) / 1000
        r["tflop"] = statistics.median(float(a[4]) for a in body)
        r["tok"] = statistics.median(float(a[5]) for a in body)
    v = VALID.findall(tail) or VALID.findall(head)
    if v: r["val_iter"], r["val_loss"] = int(v[-1][0]), float(v[-1][1])
    r["scored"] = "on validation set | lm loss value" in tail or "on validation set | lm loss value" in head
    s = SAVED.findall(tail) or SAVED.findall(head)
    if s: r["last_ckpt"] = int(s[-1])
    err_path = out_path[:-4] + ".err"
    etail = ""
    if os.path.exists(err_path):
        with open(err_path, "rb") as fh:
            fh.seek(max(0, os.path.getsize(err_path) - 4_000_000)); etail = fh.read().decode("utf-8", "replace")
    blob = etail + tail[-200_000:]
    reason = next((label for pat, label in ERRS if pat in blob), "")
    if not reason:
        sg = SIGNAL.findall(blob)
        if sg: reason = "killed by signal " + next(x for x in sg[-1] if x)
    if not reason:
        e = [x for x in EXC.findall(blob) if "signal" not in x[1]]
        if e: reason = f"{e[-1][0]}: {e[-1][1].strip()}"[:110]
    if not reason:
        sr = SRUN.findall(blob)
        if sr: reason = "srun: " + re.sub(r"\s+", " ", sr[-1])[:80]
    r["error"] = reason
    return r


def fmt(x, nd=3):
    return "" if x is None or x == "" else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2026-11-01")
    ap.add_argument("--match", default="hyb", help="only jobs whose name starts with this")
    ap.add_argument("--out", required=True, help="output directory (outside the repository)")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--split", action="store_true",
                    help="also write jobs/runs CSV and Markdown per model size and optimizer into <out>/by_group/")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    logs = {}
    for f in glob.glob(f"{LOGS}/*.out"):
        m = re.search(r"-(\d+)\.out$", f)
        if m: logs[m.group(1)] = f
    jobs = [j for j in sacct(a.since) if j["name"].startswith(a.match)]
    for j in jobs:
        j["log"] = logs.get(j["jobid"])
        j["run"] = (os.path.basename(j["log"]).rsplit("-", 1)[0] if j["log"] else re.sub(r"_\d+$", "", j["name"]))
    with Pool(a.procs) as pool:
        parsed = pool.map(parse_job, jobs, chunksize=8)
    later = defaultdict(list)
    for j in jobs: later[j["run"]].append(int(j["jobid"]))

    rows = []
    for j, p in zip(jobs, parsed):
        m = NAME.match(j["run"])
        size, opt, stage = (int(m.group(1)), m.group(2), m.group(3)) if m else (None, "", "")
        score = stage.startswith("score")
        tot = int(p["train_iters"]) if p.get("train_iters", "").isdigit() else p.get("tot_iter_log")
        gbs = int(p["global_batch_size"]) if p.get("global_batch_size", "").isdigit() else None
        seq = int(p["seq_length"]) if p.get("seq_length", "").isdigit() else None
        ck = int(p["ckpt_step"]) if p.get("ckpt_step", "").isdigit() else None
        cur, first = p.get("cur_iter"), p.get("first_iter")
        start_iter = (first - 1) if first else None
        phase0 = ck if (ck is not None and stage.startswith("cooldown")) else 0
        if score:
            prog = 100.0 if p.get("scored") else (0.0 if j["log"] else None)
        else:
            prog = 100.0 * (cur - phase0) / (tot - phase0) if (cur is not None and tot and tot > phase0) else None
        job_iters = (cur - start_iter) if (cur is not None and start_iter is not None and not score) else None
        gpuh = j["elapsed"] * j["gpus"] / 3600
        ttfi = None
        if p.get("first_time") and j["start"] not in ("", "Unknown", "None"):
            try:
                ttfi = (dt.datetime.strptime(p["first_time"], "%Y-%m-%d %H:%M:%S") - dt.datetime.fromisoformat(j["start"])).total_seconds() / 60
            except ValueError:
                ttfi = None
        st = j["state"]
        finished = (p.get("scored") if score else (cur is not None and tot and cur >= tot and p.get("last_ckpt") == tot))
        status = {"COMPLETED": "DONE", "RUNNING": "TRAINING", "PENDING": "QUEUED", "OUT_OF_MEMORY": "OOM"}.get(st, st)
        error = p.get("error", "") if status not in ("DONE", "TRAINING", "QUEUED") else ""
        if status == "DONE" and not finished and j["log"] and not score:
            if cur is not None and tot and cur < tot:
                status, error = "PARTIAL", "clean exit before the last iteration (resumes from LastCkpt)"
            # otherwise: nothing left to train (run was already complete, or an evaluation-only job)
        if status in ("TIMEOUT", "FAILED", "CANCELLED") and finished:
            status, error = "DONE", f"{st.lower()} after the final checkpoint"
        if status == "CANCELLED" and j["elapsed"] == 0: error = "cancelled before start"
        lost = None
        if status not in ("DONE", "TRAINING", "QUEUED"):
            kept_to = max(p.get("last_ckpt") or 0, start_iter or 0)
            if job_iters and cur is not None and cur > (start_iter or 0):
                lost = gpuh * max(0, cur - kept_to) / job_iters if p.get("last_ckpt") else gpuh
            else:
                lost = gpuh
        d = tot * gbs * seq if (tot and gbs and seq and not score) else None
        rows.append({
            "Run": j["run"], "JobID": j["jobid"], "Size": size or "", "Opt": opt, "Stage": stage,
            "N_ne(B)": fmt(N_NE[size] / 1e9, 4) if size in N_NE else "", "N(B)": fmt(p["n_total"] / 1e9, 4) if p.get("n_total") else "",
            "D(B)": fmt(d / 1e9, 3) if d else "", "C(10^18)": fmt(6 * N_NE[size] * d / 1e18, 3) if (d and size in N_NE) else "",
            "LR": p.get("lr", ""), "GBS": gbs or "", "Nodes": j["nodes"], "GPUs": j["gpus"],
            "TotIter": tot or "", "StartIter": "" if start_iter is None else start_iter, "CurIter": "" if cur is None else cur,
            "LastCkpt": p.get("last_ckpt", ""), "Prog%": fmt(prog, 1), "JobIters": "" if job_iters is None else job_iters,
            "TrnLoss": fmt(p.get("trn_loss"), 4), "ValLoss": fmt(p.get("val_loss"), 4), "s/iter": fmt(p.get("s_iter"), 2),
            "TFLOP/s/GPU": fmt(p.get("tflop"), 1), "Tok/s/GPU": fmt(p.get("tok"), 0),
            "TTFI(min)": fmt(ttfi, 1), "TTFI-GPU-h": fmt(ttfi * j["gpus"] / 60, 2) if ttfi is not None else "",
            "Elapsed(h)": fmt(j["elapsed"] / 3600, 2), "GPU-h": fmt(gpuh, 2),
            "GPU-h/1k-iter": fmt(gpuh / job_iters * 1000, 2) if job_iters else "", "GPU-h-lost": fmt(lost, 2),
            "Start": j["start"], "End": j["end"], "State": st, "Status": status,
            "Action": "RESTARTED" if max(later[j["run"]]) > int(j["jobid"]) else "NONE", "Error": error,
            "_gpuh": gpuh, "_lost": lost or 0.0, "_prog": prog, "_cur": cur, "_tot": tot, "_val": p.get("val_loss")})
    rows.sort(key=lambda r: (r["Size"] or 0, r["Run"], int(r["JobID"])))
    with open(os.path.join(a.out, "jobs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=JOB_COLS, extrasaction="ignore"); w.writeheader(); w.writerows(rows)

    runs = []
    by = defaultdict(list)
    for r in rows: by[r["Run"]].append(r)
    for name, rs in by.items():
        last = rs[-1]
        done = next((r for r in reversed(rs) if r["Status"] == "DONE"), None)
        live = next((r for r in reversed(rs) if r["Status"] in ("TRAINING", "QUEUED")), None)
        status = "DONE" if done else (live["Status"] if live else last["Status"])
        best = done or last
        waste = sum(r["_lost"] for r in rs)
        runs.append({"Run": name, "Size": last["Size"], "Opt": last["Opt"], "Stage": last["Stage"], "LR": best["LR"], "GBS": best["GBS"],
                     "Attempts": sum(1 for r in rs if r["_gpuh"] > 0) or len(rs), "TotIter": best["TotIter"], "CurIter": best["CurIter"],
                     "Prog%": best["Prog%"], "ValLoss": best["ValLoss"], "GPU-h": fmt(sum(r["_gpuh"] for r in rs), 2),
                     "GPU-h-lost": fmt(waste, 2), "Status": status, "LastJobID": last["JobID"],
                     "LastError": "" if status == "DONE" else last["Error"], "_gpuh": sum(r["_gpuh"] for r in rs), "_waste": waste})
    with open(os.path.join(a.out, "runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RUN_COLS, extrasaction="ignore"); w.writeheader(); w.writerows(runs)
    write_readme(os.path.join(a.out, "README.md"), rows, runs, a)
    stamp = f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `job_tracker.py`. All columns: the CSV of the same name."
    write_md(os.path.join(a.out, "runs.md"), "Runs", stamp, runs, RUN_MD)
    write_md(os.path.join(a.out, "jobs.md"), "Jobs", stamp, rows, JOB_MD)
    if a.split:
        gdir = os.path.join(a.out, "by_group"); os.makedirs(gdir, exist_ok=True)
        groups = sorted({(r["Size"], r["Opt"]) for r in rows}, key=lambda g: (g[0] or 0, g[1]))
        for size, opt in groups:
            stem = f"moe_{SIZE_LABEL[size]}B_{OPT_LABEL[opt]}" if (size in SIZE_LABEL and opt in OPT_LABEL) else "other"
            jr = [r for r in rows if (r["Size"], r["Opt"]) == (size, opt)] if stem != "other" else \
                 [r for r in rows if not (r["Size"] in SIZE_LABEL and r["Opt"] in OPT_LABEL)]
            rr = [r for r in runs if (r["Size"], r["Opt"]) == (size, opt)] if stem != "other" else \
                 [r for r in runs if not (r["Size"] in SIZE_LABEL and r["Opt"] in OPT_LABEL)]
            for name, cols, data, mdcols in ((f"{stem}_jobs", JOB_COLS, jr, JOB_MD), (f"{stem}_runs", RUN_COLS, rr, RUN_MD)):
                with open(os.path.join(gdir, name + ".csv"), "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(data)
                g = sum(r["_gpuh"] for r in data)
                title = f"{stem.replace('_', ' ')}: {name.rsplit('_', 1)[1]} ({len(data)}, {g:,.0f} GPU-h)"
                write_md(os.path.join(gdir, name + ".md"), title, stamp, data, mdcols)
        print(f"split into {len({('other' if not (s_ in SIZE_LABEL and o in OPT_LABEL) else (s_, o)) for s_, o in groups})} groups in {gdir}")
    tot = sum(r["_gpuh"] for r in rows)
    print(f"{len(rows)} jobs, {len(runs)} runs, {tot:,.0f} GPU-h since {a.since}; "
          f"{sum(1 for r in rows if not r['TotIter'] and r['Status'] not in ('QUEUED',) and r['_gpuh'] > 0)} jobs with GPU time but no readable log")


SIZE_LABEL = {100: "0.1", 250: "0.25", 500: "0.5"}
OPT_LABEL = {"adam": "adamw", "muon": "muon", "muown_classical": "muown"}
# reduced column sets for the Markdown views (the CSVs keep everything)
RUN_MD = ["Run", "LR", "GBS", "Attempts", "CurIter", "TotIter", "Prog%", "ValLoss", "GPU-h", "GPU-h-lost", "Status", "LastError"]
JOB_MD = ["JobID", "Run", "CurIter", "TotIter", "Prog%", "ValLoss", "s/iter", "Elapsed(h)", "GPU-h", "GPU-h-lost", "Status", "Action", "Error"]


def write_md(path, title, stamp, data, cols):
    """Readable Markdown table, grouped by stage; run names lose their common prefix."""
    out = [f"# {title}", "", stamp, ""]
    stages = sorted({r["Stage"] or "other" for r in data}, key=lambda s: ({"stable": 0, "cooldown": 1, "score": 2}.get(kind(s), 3), len(s), s))
    for st in stages:
        sub = [r for r in data if (r["Stage"] or "other") == st]
        g = sum(r["_gpuh"] for r in sub)
        done = sum(1 for r in sub if r["Status"] == "DONE")
        out += [f"## {st} ({len(sub)}, {done} done, {g:,.0f} GPU-h)", "", "| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
        for r in sub:
            cells = []
            for c in cols:
                v = str(r.get(c, ""))
                if c == "Run": v = "`" + re.sub(r"^hyb\d+m_(?:sweep\d*_|rescore_)?", "", v) + "`"
                if c == "Status" and v != "DONE": v = f"**{v}**"
                cells.append(v.replace("|", "/"))
            out.append("| " + " | ".join(cells) + " |")
        out.append("")
    open(path, "w").write("\n".join(out) + "\n")


def kind(stage):
    return "stable" if stage.startswith("stable") else "cooldown" if stage.startswith("cooldown") else "score" if stage.startswith("score") else "other"


def write_readme(path, rows, runs, a):
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    tot = sum(r["_gpuh"] for r in rows)
    out = ["# Job progress and GPU-hours", "",
           f"Generated {now} by `job_tracker.py` (jobs named `{a.match}*` since {a.since}); rerun the script to refresh. "
           "Column definitions: docstring of the script.", "",
           f"**{len(rows)} jobs, {len(runs)} runs, {tot:,.0f} GPU-h.**", "",
           "## GPU-hours by model size and kind of job", "",
           "| size | kind | jobs | GPU-h | in jobs that did not finish | estimated lost | share of all GPU-h |", "|---|---|---|---|---|---|---|"]
    agg = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    for r in rows:
        k = (r["Size"] or 0, kind(r["Stage"])); agg[k][0] += 1; agg[k][1] += r["_gpuh"]
        if r["Status"] not in ("DONE", "TRAINING", "QUEUED"): agg[k][2] += r["_gpuh"]
        agg[k][3] += r["_lost"]
    for (size, kd), (n, g, wst, lost) in sorted(agg.items()):
        out.append(f"| {size or '-'}M | {kd} | {n} | {g:,.0f} | {wst:,.0f} | {lost:,.0f} | {100 * g / tot:.1f}% |")
    tl = sum(r["_lost"] for r in rows)
    out.append(f"| all | | {len(rows)} | {tot:,.0f} | {sum(v[2] for v in agg.values()):,.0f} | {tl:,.0f} | 100% |")
    out += ["", "A job that did not finish is not necessarily lost work: a stable run that timed out resumes from its last "
            "checkpoint. `JobIters` and `LastCkpt` in `jobs.csv` show what each attempt kept.", "",
            "## Jobs by outcome", "", "| status | jobs | GPU-h | estimated lost |", "|---|---|---|---|"]
    st = defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows: st[r["Status"]][0] += 1; st[r["Status"]][1] += r["_gpuh"]; st[r["Status"]][2] += r["_lost"]
    out += [f"| {k} | {n} | {g:,.0f} | {l:,.0f} |" for k, (n, g, l) in sorted(st.items(), key=lambda kv: -kv[1][1])]
    out += ["", "## Reasons for jobs that did not finish", "", "| reason | jobs | GPU-h | estimated lost |", "|---|---|---|---|"]
    er = defaultdict(lambda: [0, 0.0, 0.0])
    for r in rows:
        if r["Status"] not in ("DONE", "TRAINING", "QUEUED"):
            e = er[r["Error"] or "(no reason found in the logs)"]; e[0] += 1; e[1] += r["_gpuh"]; e[2] += r["_lost"]
    out += [f"| {k} | {n} | {g:,.0f} | {l:,.0f} |" for k, (n, g, l) in sorted(er.items(), key=lambda kv: -kv[1][1])[:15]]
    out += ["", "## Runs not finished", "", "| run | status | attempts | progress | GPU-h so far | estimated lost | last job | last error |", "|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in runs if r["Status"] != "DONE"), key=lambda r: -r["_gpuh"])[:40]:
        out.append(f"| `{r['Run']}` | {r['Status']} | {r['Attempts']} | {r['Prog%'] or '-'}% | {r['_gpuh']:,.0f} | {r['_waste']:,.0f} | {r['LastJobID']} | {r['LastError']} |")
    out += ["", "## Twenty most expensive jobs", "", "| job | run | status | progress | GPU-h | s/iter |", "|---|---|---|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["_gpuh"])[:20]:
        out.append(f"| {r['JobID']} | `{r['Run']}` | {r['Status']} | {r['Prog%'] or '-'}% | {r['_gpuh']:,.0f} | {r['s/iter']} |")
    open(path, "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
