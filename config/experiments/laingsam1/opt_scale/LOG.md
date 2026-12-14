# opt_scale: log

What was run, what came out, what went wrong, which results to use, and how to find and
recover everything. Design and per-phase detail of the 100M sweep are in `sweep100m/README.md`.

Last updated 2026-11-20, 19:00.

Contents: [Where things stand](#where-things-stand) | [Where the monitors run](#where-the-monitors-run) |
[Check and recover](#check-and-recover) | [Where things are](#where-things-are) |
[Which results to use](#which-results-to-use) | [Results](#results) | [Throughput and cost](#throughput-and-cost) |
[Known traps](#known-traps) | [History](#history) | [Not submitted and planned](#not-submitted-and-planned)

## Where things stand

State 2026-11-20, 18:48. "Muown" is `muown_classical`. A ladder is one stable run (constant
learning rate) with cooldowns branched at the 1x, 2x and 4x budgets (20 / 40 / 80 tokens per
active parameter) and one scoring job per cooldown.

| Part | Size | Ladders | State |
|---|---|---|---|
| Phase 1: 6 learning rates x batch 128 / 256 / 512 at beta / momentum 0.95; AdamW, Muon, Muown | 100M | 54 | done, valid |
| Phase 2: beta / momentum 0.9 and 0.975 at two learning rates; AdamW, Muon; untied AdamW reference at batch 256 | 100M | 26 | done, valid after reruns |
| Grid: completes 4 learning rates x {0.8, 0.9, 0.95, 0.975} for all three optimizers (`sweep100m/grid_*.yaml`) | 100M | 84 | running: 63 stable runs done, 74 of 84 1x cooldowns done, 10 2x done, 4x not started |
| Weight decay 0 / 0.03 / 0.3 (0.1 exists) x 2 learning rates x 3 batch sizes; AdamW, Muon (`sweep100m/wd_adam.yaml`, `wd_muon.yaml`) | 100M | 36 | submitted 17:47 / 17:51, all pending |
| First ladders at 250M: 3 learning rates per optimizer, batch 512, 4 nodes (`sweep250m/taste_*.yaml`) | 250M | 9 | submitted 18:17 to 18:44, all pending |
| Throughput tuning (`smoke_test/19_tput_tuning.yaml`) | 250M, 500M | 18 jobs | submitted 12:27, all pending |
| Phase 1 scoring on the fixed validation set (`rescore/`) | 100M | 162 jobs | not submitted; scripts were rendered before the checkpoint fix and need re-rendering first |

## Where the monitors run

A monitor process submits the cooldowns and scoring jobs of its file once the checkpoints they
need exist, and resubmits failed jobs (at most 3 attempts). It must keep running, in tmux.

tmux sessions exist only on the login node where they were started. The general login address
lands on a different node each time, so connect to the node by name:
`ssh -o HostName=login04.jupiter.fz-juelich.de <your JUPITER ssh alias>`.

| tmux session | Login node | Config | Monitor session id | Job ids at submission | Submitted |
|---|---|---|---|---|---|
| `grid_muon` | `jpbl-s01-04` = `login04` | `sweep100m/grid_muon` | 1795132253 | stable 3019734-3019757 | 2026-11-20 00:47 |
| `grid_muown` | `login04` | `sweep100m/grid_muown_classical` | 1795132385 | stable 3019767-3019826 | 2026-11-20 00:48 |
| `grid_adam` | `login04` | `sweep100m/grid_adam` | 1795132394 | stable 3019785-3019828 | 2026-11-20 00:50 |
| `wd_muon` | `login04` | `sweep100m/wd_muon` | 1795193217 | stable 3032492-3032509 | 2026-11-20 17:47 |
| `wd_adam` | `login04` | `sweep100m/wd_adam` | 1795193493 | stable 3032523-3032540 | 2026-11-20 17:51 |
| `t250_muon` | `login04` | `sweep250m/taste_muon` | 1795195024 | stable 3032758-3032760 | 2026-11-20 18:17 |
| `t250_adam` | `jpbl-s02-02` = `login06` | `sweep250m/taste_adam` | 1795196636 | stable 3032994-3032996 | 2026-11-20 18:43 |
| `t250_muown` | `login06` | `sweep250m/taste_muown_classical` | 1795196648 | stable 3032997-3032999 | 2026-11-20 18:44 |
| none needed | | `smoke_test/19_tput_tuning` | 1795174056 | 3028335-3028353 | 2026-11-20 12:27 |

The two job-id ranges of `grid_muown` and `grid_adam` interleave. Jobs submitted later by a
monitor (cooldowns, scoring, resubmissions) have higher ids.

Old tmux sessions on `login04` with nothing left to do, safe to close: `p1_first`, `p2_untied`,
`wandbsync`, `wsd_adamw`, `wd_muown` (idle shells); `p2_adamw`, `p2_muon` (phase 2 monitors, all
their jobs finished). The phase 2 rerun sessions `fix_untied`, `fix_adam`, `fix_muon` are on
`jpbl-s01-03` = `login03`, finished.

## Check and recover

All commands from the repository root, on any login node unless stated. The first three change
nothing.

**Is everything healthy?**

```bash
python3 config/experiments/laingsam1/opt_scale/check_runs.py
```

Counts per sweep and stage, and lists: cooldowns that loaded the wrong checkpoint (must be 0),
bus errors, jobs with more than one attempt, jobs that ended without a final validation and are
not in the queue, running jobs with a stale log, non-finite losses. `--only hyb250m` or
`--min-job 3032000` narrow it down; `--list` prints every job.

**Is a monitor alive?** A live monitor rewrites its state files about once a minute, and this
works from any login node:

```bash
ls -lt --time-style=+%H:%M monitor_state/1795195024 | head -3
```

**What is in the queue?** `squeue --me` (cluster-wide).

**A monitor has stopped** (its state files are older than a few minutes, or its tmux session is
gone). Jobs already in the queue keep running, but no further cooldowns or scoring jobs are
submitted. Resume it in a tmux session, with the id from the table above:

```bash
source /e/scratch/e-aif-2026sc04-211/users/slaing/venvs/autoexp/bin/activate
python scripts/monitor_autoexp.py --session 1795195024
```

The state is on the shared file system, so it can be resumed from any login node. Do not run
two monitors for the same session id.

**A job failed more than 3 times, or was cancelled** (the monitor does not restart cancelled
jobs). Find its index in the header of the config file and resubmit just that job, in tmux:

```bash
python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/sweep100m/grid_muon --array-subset 77
```

A stable run resumes from its own newest checkpoint. A cooldown starts again from its branch
checkpoint. Give all 7 indices of a ladder if its cooldowns and scoring jobs are also missing.

**Starting a launcher:** start `tmux` first, as its own command. After pasting the launch
command, press nothing until the `Proceed? [y/N]` prompt appears; a stray Enter counts as "no".

**Refresh the result figures** (writes a new dated folder each time):

```bash
uv run --no-project --with matplotlib python config/experiments/laingsam1/opt_scale/sweep100m/plot_beta_grids.py --logs /e/scratch/e-aif-2026sc04-211/users/slaing/logs --out /e/scratch/e-aif-2026sc04-211/users/slaing/figures/sweep100m/$(date +%Y-%m-%d_%H%M)
```

The curves (loss against learning rate, one line per beta / momentum) are written by
`sweep100m/plot_sensitivity.py` with the same `--logs` and `--out`; add `--source fixed` to either
script for the fixed validation set.

**Read the throughput tests:**

```bash
python3 config/experiments/laingsam1/opt_scale/smoke_test/collect_scale_throughput.py --logs /e/scratch/e-aif-2026sc04-211/users/slaing/logs
```

**Regenerate the config files** (they are generated; edit the generators, not the yaml):

```bash
python3 config/experiments/laingsam1/opt_scale/sweep100m/gen_sweep100m.py config/experiments/laingsam1/opt_scale
python3 config/experiments/laingsam1/opt_scale/sweep250m/gen_sweep250m.py config/experiments/laingsam1/opt_scale
```

Check with `git diff --stat` afterwards that files of submitted sweeps did not change.

## Where things are

| What | Where |
|---|---|
| Repository | `/e/scratch/e-aif-2026sc04-211/users/slaing/oellm-autoexp`, branch `optimizer_scaling_laws` |
| Megatron checkout | `/e/scratch/e-aif-2026sc04-211/users/slaing/NVIDIA-Megatron-LM-hybrid` (branch `oellm/v0.19-hybrid`) |
| Environment | `/e/scratch/e-aif-2026sc04-211/users/slaing/venvs/autoexp` |
| Slurm logs, all sizes | `/e/scratch/e-aif-2026sc04-211/users/slaing/logs/<job name>-<job id>.out` and `.err` |
| 100M output (checkpoints, TensorBoard) | `/e/scratch/e-aif-2026sc04-211/users/slaing/experiments/opt_scale/hyb100m_sweep/<job name>/` |
| 100M scoring jobs | `.../experiments/opt_scale/hyb100m_rescore/<job name>/` |
| 250M output | `/e/project1/e-aif-2026sc04-211/users/slaing/experiments/opt_scale/hyb250m_sweep/` and `hyb250m_rescore/` (project file system, 20 TB quota; about 28 GB per checkpoint and 225 GB per ladder, estimated) |
| Throughput test output | `.../experiments/opt_scale/smoke_test/` on scratch |
| Data index cache | `/e/scratch/e-aif-2026sc04-211/users/slaing/cache/megatron_index` |
| Monitor state | `oellm-autoexp/monitor_state/<monitor session id>/` |
| Figures | `/e/scratch/e-aif-2026sc04-211/users/slaing/figures/sweep100m/` (dated subfolders) |

Job names say what a job is: `hyb100m_sweep_<optimizer>_lr<learning rate>_<beta|mom><value>[_wd<weight decay>]_bs<batch>_<stage>`.
Scoring jobs start with `hyb100m_rescore_`. 250M jobs start with `hyb250m_`.

Files in this folder:

| File | What |
|---|---|
| `LOG.md` | this file |
| `check_runs.py` | read-only health check of all ladders |
| `issues/01_hp_sweep_100m.md`, `02_throughput_250m_500m.md`, `03_operational_problems.md` | write-ups of the results and problems, in a form to post as issues (state 2026-11-20 16:15) |
| `sweep100m/gen_sweep100m.py` | generates every `sweep100m/*.yaml` |
| `sweep100m/phase1_*.yaml`, `phase2_*.yaml`, `phase2_fix_*.yaml`, `grid_*.yaml` | the 100M sweeps, in the order they were run |
| `sweep100m/wd_adam.yaml`, `wd_muon.yaml` | weight decay sweep, submitted |
| `sweep100m/wd2_adam.yaml`, `wd2_muon.yaml` | the same at two more learning rates, not submitted |
| `sweep100m/wd_muown_classical.yaml` | must not be submitted, see Known traps |
| `sweep100m/plot_beta_grids.py`, `plot_sensitivity.py`, `make_sweep_page.py` | figures (PDF: heatmaps, and loss-against-learning-rate curves) and an interactive page (HTML) |
| `sweep250m/gen_sweep250m.py`, `taste_*.yaml` | first ladders at 250M |
| `smoke_test/17_*`, `18_*`, `19_*`, `collect_scale_throughput.py` | throughput tests for larger models and their read-out |
| `data_order_check/`, `rescore/` | the repeated-data check, and scoring of phase 1 on the fixed validation set |

Git: the state up to 17:28 on 2026-11-20 is committed as `df0bde73` ("sweeping at 100M active").
Changed or new since then: `LOG.md`, `check_runs.py`, both generators, the three
`sweep250m/taste_*.yaml` (output moved to the project file system), `sweep100m/wd2_*.yaml`, and
the note in `sweep100m/wd_muown_classical.yaml`.

## Which results to use

- Read results with `sweep100m/make_sweep_page.py` (HTML), `sweep100m/plot_beta_grids.py` (PDF)
  or `rescore/collect_rescore.py`. All three accept a cooldown only if its log shows that it
  loaded exactly the checkpoint step it asked for, and prefer a `_rerun` over the first attempt.
- Do not read checkpoints from a `..._cooldown2x` folder that has a `..._cooldown2x_rerun` folder
  beside it: the plain one branched from the wrong step (21 folders, phase 2 only).
- Two loss numbers exist. The in-training validation at the end of a cooldown (2,560 sequences)
  exists for every run. The fixed-set score (25,600 sequences, same for every checkpoint) exists
  for phase 2 and everything after it. The fixed-set loss is 0.013 to 0.052 higher; rankings agree.
- Differences below about 0.005 should not be read as real: there are no seed repeats, and the
  one controlled comparison (data order, below) moved the loss by 0.003.
- The figure scripts match job names without `_wd`, so the weight decay runs and the 250M runs
  do not appear in them until the scripts are extended.

## Results

The full tables with the winning learning rate per cell, as of 2026-11-20 16:15, are in
`issues/01_hp_sweep_100m.md`. Summary, final in-training validation loss at the best learning
rate, 1x / 2x / 4x; "-" = not finished:

| Optimizer | Batch | 0.8 | 0.9 | 0.95 | 0.975 |
|---|---|---|---|---|---|
| AdamW (beta1 = beta2) | 128 | 2.401 / - / - | 2.342 / 2.173 / 2.089 | 2.338 / 2.161 / 2.074 | 2.371 / 2.166 / 2.072 |
| | 256 | 2.389 / - / - | 2.365 / 2.171 / 2.083 | 2.388 / 2.177 / 2.077 | 2.446 / 2.197 / 2.084 |
| | 512 | 2.508 / 2.237 / - | 2.459 / 2.208 / 2.096 | 2.523 / 2.232 / 2.102 | 2.706 / 2.309 / 2.134 |
| Muon | 128 | 2.259 / - / - | 2.256 / 2.100 / 2.032 | 2.265 / 2.104 / 2.035 | 2.285 / 2.118 / 2.046 |
| | 256 | 2.279 / - / - | 2.272 / 2.100 / 2.026 | 2.284 / 2.110 / 2.030 | 2.315 / 2.128 / 2.043 |
| | 512 | 2.331 / 2.143 / - | 2.322 / 2.131 / 2.041 | 2.344 / 2.139 / 2.047 | 2.390 / 2.166 / 2.062 |
| Muown | 128 | 2.259 / - / - | 2.252 / - / - | 2.257 / 2.101 / 2.035 | 2.274 / - / - |
| | 256 | 2.283 / - / - | 2.276 / - / - | 2.278 / 2.107 / 2.032 | 2.302 / - / - |
| | 512 | 2.343 / - / - | 2.324 / - / - | 2.336 / 2.136 / 2.047 | 2.380 / - / - |

Untied AdamW (beta1 0.9, beta2 0.95), batch 256: 2.374 / 2.171 / 2.075.

The 2x and 4x entries outside the 0.95 column rest on two learning rates until the grid finishes.

What this shows:

- Muon and Muown are about 0.05 below AdamW at 4x and about 0.08 at 1x. The two are within 0.006
  of each other wherever both have been run.
- Muon and Muown: momentum 0.9 is best in nearly every cell. 0.8 is 0.003 to 0.009 worse at 1x,
  so the optimum is bracketed. The gain of 0.9 over 0.95 shrinks from about 0.01 at 1x to about
  0.004 at 4x. Momentum moves the loss by about 0.01 between 0.8 and 0.95.
- AdamW: beta matters more (0.05 or more). The best tied beta depends on the number of steps:
  few steps (batch 512, 1x) favour 0.9, many steps (batch 128 at 4x) favour 0.95 to 0.975. 0.8 is
  worse wherever it has finished, by 0.02 to 0.06.
- Untied AdamW is level with the best tied setting at 2x and 4x and 0.009 behind at 1x. Comparing
  (0.9, 0.9), (0.9, 0.95) and (0.95, 0.95) at 4x suggests the gain from a higher tied beta comes
  from beta2, not from beta1. One batch size, two learning rates: a hint, not a result.
- Lower momentum prefers a higher learning rate; larger batches prefer a higher learning rate;
  longer budgets prefer a lower one (about one factor-2 step between 1x and 4x).
- Batch 512 costs 0.015 to 0.024 against the best batch size at 4x, and 0.07 to 0.12 at 1x.
- Not bracketed: Muon and Muown at momentum 0.8 and 0.9, batch 256 and 512, where the best
  learning rate is 8e-3, the top of the grid.

## Throughput and cost

Detail: `issues/02_throughput_250m_500m.md`. All speeds are tokens per second per GPU; TFLOP/s is
the value Megatron prints in its log lines. Do not compute it as 6 x active parameters x
tokens/s: that leaves out the 262k-vocabulary output layer and comes out about half.

| Model | Setting | Tokens/s/GPU | TFLOP/s per GPU | Cost of one ladder |
|---|---|---|---|---|
| 100M (640 x 4) | 1 node, micro-batch 16, Liger loss | about 60,000 | about 100 (10 %) | 45 to 52 GPU-h measured |
| 250M (896 x 5) | 4 nodes, experts split inside a node, HybridEP, micro-batch 8 | 35,000 to 49,000 (batch 256 to 1024) | 107 to 151 (11 to 15 %) | about 155 GPU-h at batch 512 (estimate) |
| 500M (1152 x 6) | the same, micro-batch 4 | 23,000 to 29,000 | 115 to 143 | about 485 GPU-h at batch 1024 (estimate) |

- Real 100M ladders were billed 1.06 to 1.2 times their pure training time.
- Doubling the micro-batch at 250M / 500M runs out of GPU memory.
- GPU-h used up to 2026-11-20 17:40: 6,906 at 100M (phase 1 2,571; phase 2 and reruns 1,329; grid
  so far 2,809; pilots and checks 197), 118 for the throughput tests.
- Budget: usage is booked against the oldest month first. On 2026-11-20 the October allowance had
  47,200 GPU-h left, which is lost on 1 December; November's 51,400 expires next.
- Queue: among jobs of the same QOS the order is set by waiting time (about 190 priority points
  per hour); fairshare is counted per project and is a small term. A queued job can be moved
  behind others with `scontrol update jobid=<id> nice=<points>`.

## Known traps

**A cooldown can load the wrong checkpoint (found 2026-11-19).** With
`--non-persistent-ckpt-type global`, Megatron ignores `--ckpt-step` whenever the folder it loads
from has a rolling checkpoint at the same or a later step, and loads that instead
(`megatron/training/checkpointing.py`, `_load_base_checkpoint`). The job exits normally with a
plausible loss. A cooldown that waits in the queue while its stable run moves on therefore
branches too late. Phase 2: 21 of 26 `cooldown2x` were affected (16 branched one rolling interval
late, 5 loaded a step past their end and trained nothing). Phase 1: all 162 cooldowns checked,
none affected. Fix: `non_persistent_ckpt_type: null` on cooldown and scoring stages
(`gen_sweep100m.py`); confirmed by 24 reruns that loaded from folders with newer rolling
checkpoints, and all 164 cooldown and scoring logs of the grid up to 2026-11-20 18:50 loaded the
requested step. Check for any new run: `check_runs.py`, or by hand the log line "successfully
loaded checkpoint ... at iteration N" must show the step in `ckpt_step`.

**Bus error after a checkpoint save (2026-11-16, 2026-11-20).** A job dies with "Fatal Python
error: Bus error" on one GPU process 10 to 15 seconds after a permanent checkpoint has been
written. On 2026-11-20: 6 of 51 stable runs at their 2x save, and at least 4 more at the final
save or at the clean exit. The checkpoint is complete every time and cooldowns load it
correctly. The monitor resubmits the run; a run that had already finished just loads its last
checkpoint and ends within minutes. Cause unknown; host memory was not exhausted (325 GB
available). Cost: queue time.

**Slow nodes (2026-11-20).** 15 of 84 stable runs ran a constant 1.4 to 1.45 times slower than
the rest from their first steps (6.2 against 4.4 s per step at batch 256). No pattern by
optimizer, batch size or rack, and Slurm describes the nodes identically. Results are
unaffected. Such a run costs 45 % more and may need a second job; plan time limits with that
margin. The same effect probably explains swings of 20 to 30 % between short throughput jobs.

**The 12-hour limit: a clean stop is not resubmitted (found 2026-11-20 19:35).** Jobs stop
themselves after 11.5 hours (`exit_duration_in_mins: 690`) and save a checkpoint. If the job
then exits normally, Slurm reports COMPLETED and the monitor records the run as finished: it is
not resubmitted, and its remaining cooldowns wait for a checkpoint that never comes. (The restart
rule looks for "exiting program after" in the `.err` file, but Megatron prints it to `.out`.)
Runs that crashed with a bus error at that point were resubmitted, through the failed-job rule.
`check_runs.py` lists such a run under "ended without a final validation and not in the queue".
Fix by hand: resubmit only the stable job with its index and `--submit-and-exit`; it resumes from
the checkpoint it saved, and the original monitor then starts the waiting cooldowns. Affected on
2026-11-20: Muon (8e-3, 0.8, batch 128), stopped at step 11752 of 12336 (`grid_muon`, index 21),
and Muown (8e-3, 0.8, batch 256), stopped at 6017 of 6168 (`grid_muown_classical`, index 105). Both resubmitted on 2026-11-20 at 19:54 as jobs 3033568 and 3033569.
On a slow node a batch 128 stable run needs about 11.8 hours, so expect this for about one in six
batch 128 runs of the weight decay sweep too.

**Weight decay for Muown.** For `muown_classical`, `--weight-decay` does not reach the weight
matrices (the optimizer runs them with weight decay 0). Its own settings are
`--muown-classical-v-weight-decay` (on the unnormalised direction; sets the rotation rate) and
`--muown-classical-g-weight-decay` (on the row magnitudes), both 0 by default.
`sweep100m/wd_muown_classical.yaml` sweeps the wrong flag and must not be submitted.

**Cooldowns repeat training data with the cyclic reader (checked 2026-11-18).** With
`dataloader_type: cyclic`, a job that resumes with a different `train_iters` gets a different
shuffle, so a cooldown rereads part of what the stable run saw (about 25 % / 50 % / 80 % of its
data at 1x / 2x / 4x). Measured cost at 4x: 0.0033, the same for AdamW and Muon. All runs at one
budget carry the same bias, so comparisons within a budget are unaffected; the
loss-against-tokens curve is slightly optimistic at 4x. All 100M sweeps, including weight decay,
keep the cyclic reader so that they compare directly. Detail: `data_order_check/README.md`.

**The 250M runs use the in-order reader** (`dataloader_type: single`) for the stable run and the
cooldowns, so a cooldown continues in the sample list where its branch checkpoint stopped and
rereads nothing. That reader does not wrap around on validation data; cooldowns therefore
evaluate at half the interval of the stable run. A whole ladder with this reader had not been
run before 2026-11-20. Every dataset of the mix holds at least 100 times what a 250M run at 4x
takes from it.

**Untested paths in the 250M runs** (as of submission): evaluation and checkpoint saving with
HybridEP on 4 nodes, `muown_classical` with split experts, the monitor's restart handling for
4-node jobs. The first job of a new size also builds the data index (20 to 30 minutes); jobs
starting at the same time wait for it.

**Slurm failures.** On 2026-11-19 three jobs hung at launch ("Unable to confirm allocation")
and two hung at exit until the time limit, out of about 180. They leave an empty log or a
finished result without a scoring job. A cancelled job is not restarted by the monitor.

**The launcher prompt.** `run_autoexp.py` asks "Proceed? [y/N]" for more than 100 GPU-h and
takes anything but `y` or `yes` as no, including an empty line typed or pasted while it was
still loading. It then prints "Aborted." and submits nothing.

**Validation loss is below training loss** by 0.03 to 0.08 in every run. It is not dropout and
not the data mix (train and validation mix agree within 0.08 percentage points). Cause unknown;
it cancels in comparisons.

**Validation coverage.** The fixed set is the first 25,600 held-out sequences. It covers all 54
collections, but the smallest languages are nearly or fully absent.

## History

| Date | What |
|---|---|
| 2026-11-16 | Loader memory fix and batched Muon step verified; phase 1 submitted. |
| 2026-11-17 | Phase 1 complete: 54 ladders, 216 jobs. |
| 2026-11-18 | Data-order check: repeated data costs 0.003 at 4x. Phase 1 stands. |
| 2026-11-19 | Phase 2 submitted (AdamW, Muon, untied reference). Wrong-checkpoint problem found in 21 cooldowns; fixed in the generator; 24 cooldowns and 26 scoring jobs rerun (`sweep100m/phase2_fix_*.yaml`); all valid by the evening. |
| 2026-11-20 00:50 | Grid submitted (84 ladders). |
| 2026-11-20 01:25 | Throughput test 18 submitted (60 jobs at 250M and 500M); all ran between 09:00 and 11:00. Result: experts split inside a node with HybridEP is fastest. |
| 2026-11-20 07:10 to 09:00 | 74 grid stable runs started. |
| 2026-11-20 11:11 to 11:18 | Six stable runs crashed with a bus error after their 2x checkpoint save; resubmitted by the monitor. |
| 2026-11-20 12:27 | Throughput test 19 submitted (18 jobs: diagnostics off, fused kernels, CUDA graphs, recompute with a larger micro-batch, timers, profiler). |
| 2026-11-20 afternoon | 15 stable runs found on slow nodes. Write-ups in `issues/`. Committed as `df0bde73` at 17:28. |
| 2026-11-20 17:47 / 17:51 | Weight decay sweep submitted for Muon and AdamW. The Muown file was found to sweep the wrong flag and was not submitted. |
| 2026-11-20 18:17 to 18:44 | First 250M ladders submitted for Muon, AdamW and Muown (output on the project file system). |
| 2026-11-20 18:15 to 18:50 | Slow stable runs reached the 11.5 hour stop or finished and crashed after the final save; the monitors resubmitted them and submitted their 4x cooldowns. |
| 2026-11-20 19:35 | Two stable runs that stopped cleanly at 11.5 hours were found not resubmitted (see Known traps). Throughput test 19: 16 of 18 jobs done. At 250M, switching the diagnostics off gave about 45,000 tokens/s per GPU against 35,000 to 41,000 with them; fused kernels and CUDA graphs for the MoE router added 0 to 2 % at 250M and about 10 % at 500M (single runs, some on slow nodes); recomputing MoE activations frees a third of the GPU memory at 13 to 15 % cost, and the doubled micro-batch then fits but is not faster. |

## Not submitted and planned

Ready, dry-run only:

- `sweep100m/wd2_adam.yaml`, `wd2_muon.yaml`: weight decay at two more learning rates (AdamW 5e-4
  and 4e-3, Muon 1e-3 and 8e-3), 18 ladders and about 900 GPU-h each.
- `smoke_test/17_scale_throughput.yaml`: throughput at four sizes up to 1.8B on 1 to 8 nodes. It
  uses DeepEP, which test 18 showed to be slower than HybridEP; rewrite before using.
- `rescore/`: fixed-set scoring of phase 1; re-render and check the scripts first.

To do when the first 250M results exist:

1. Check that a 250M stable run passes its first evaluation (step 268), that the first 1x
   cooldown reports "successfully loaded checkpoint ... at iteration 1876", and the real
   checkpoint size and time per ladder.
2. Then the full 250M grid: 5 learning rates x {0.9, 0.95, 0.975} x 3 optimizers at batch 512,
   plus the centre at half the batch; 48 ladders, about 7,400 GPU-h, about 11 TB.
3. The same at 500M (1152 x 6, batch 1024): about 23,000 GPU-h; ladders take about 30 hours on 4
   nodes (three chained jobs) and do not fit the project quota without pruning.

Open decisions and ideas:

- The 250M shape. Used: 896 x 5 (width / depth about as at 100M). The team's 230M config
  (Swagatam) is 640 x 9, deeper only. Not finally settled.
- Muown weight decay through its own two flags, if wanted at all.
- 8x and 12x budgets at 100M: low value for the scaling study (the larger sizes stop at 4x);
  needs a test of continuing a stable run past its planned end.
- AdamW beta1 x beta2 at batch 256, to separate momentum from the second-moment average.
- Successive halving (a design note was shared on 2026-11-20) from about 900M upwards, with grids
  at the smaller sizes. Missing for it: a driver that ranks a rung and extends only the
  survivors, trunks run in segments, a measured seed noise. The finished 100M grid can be used to
  replay halving offline and see whether it would have kept the 4x winner.
- Extend the figure scripts to weight decay and 250M runs.

## 2026-11-21 (Saturday)

- **250M trial crashed, all 9 runs, at the first checkpoint save (step 938).** Error: `NCCL Error 3: internal error` in `gather_object` during the torch_dist save. Monitors stopped and the queued copies cancelled by Sam about 12:00.
- **Cause (test 20, `smoke_test/20_ckpt_save_4node.yaml`):** not HybridEP; the standard all-to-all dispatcher fails the same way at step 20. The NCCL log says `PXN should not use host buffers for data` / `GPU Direct RDMA Disabled ... using PXN ..., distance 6 > 5`. The save is the first point-to-point transfer between nodes. With JUPITER's `NCCL_NET_GDR_LEVEL=2` (`config/slurm/jupiter.yaml`), NCCL's PXN route falls back to host buffers, which PXN refuses. Any multi-node job that saves with these settings is affected; 1-node runs are not.
- **Fix under test:** `smoke_test/21_ckpt_nccl_fix.yaml`: `NCCL_P2P_PXN_LEVEL=0`, `NCCL_NET_GDR_LEVEL=SYS`, or both (jobs 3042692-3042694). Then `smoke_test/22_ckpt_load_4node.yaml` (loads test 21's checkpoint like a cooldown; submit only variants that passed). After that, the passing setting goes into `sweep250m` (backend.env) and the trial is resubmitted.
- **Grid gaps:** two 2x cooldowns were marked cancelled by their monitors before submission (2026-11-20 12:49): `grid_adam` index 44 (+ score 47) and `grid_muown_classical` index 219 (+ score 222). Rerun with `--array-subset`.
- **8x budget (`sweep100m/gen_ext8x.py` -> `ext8x_{adam,muon,muown_classical}.yaml`, not submitted):** 12 settings (each optimizer's 4x best and one lr below, batch 256 and 512, weight decay 0.1). Continues the grid's finished stable runs. Folders `<setting>_stable8x` with a symbolic link to the original final checkpoint, so the originals are only read. In-order reader. No clean stop: the 12 h limit -> resubmit from the rolling checkpoint. About 1,000 GPU-h.
- **Weight decay, 1x (34 of 36):** 0.3 is better than 0.1, most at batch 256/512 and the higher lr (AdamW lr 2e-3 bs512: -0.034); 0 and 0.03 are worse. The optimum is probably >= 0.3.
- **500M trial written (`sweep500m/gen_sweep500m.py` -> `trial_{adam,muon,muown_classical}.yaml`):**
  - model 1152 × 6 blocks, about 486M active; batch 1024, 8 nodes, EP4 HybridEP, micro-batch 4
  - learning rates: AdamW 1e-3 / 2e-3 (beta 0.9); Muon and Muown 2e-3 / 4e-3 (momentum 0.9); 6 ladders, about 3,200 GPU-h
  - NCCL fix included: `NCCL_P2P_PXN_LEVEL=0` and `NCCL_NET_GDR_LEVEL=SYS` (the test 21 "both" variant)
  - no clean stop: a stable run is killed at the 12 h limit, resubmitted, and resumes from its rolling checkpoint (about every 40 min)
  - in-order reader; output on project (about 450 GB per ladder)
  - if test 21 shows "both" fails, cancel the trial before it starts
- **250M grid written (`sweep250m/gen_sweep250m.py` -> `grid_{adam,muon,muown_classical}.yaml`):**
  - per optimizer 16 ladders: batch 256 and 512; 4 learning rates at beta / momentum 0.9 (AdamW 5e-4 to 4e-3; Muon and Muown 1e-3 to 8e-3); the 2 middle learning rates also at 0.8 and 0.95
  - 48 ladders, about 8,200 GPU-h
  - NCCL fix (both variables) and the time-limit restart rule with no clean stop, as for 500M
  - contains the taste settings: `taste_*.yaml` regenerated with a SUPERSEDED / do not submit header
  - the crashed taste runs left only an unfinished `non_persistent/iter_0000938` with no tracker file, so the grid's stable runs start cleanly from step 0

### 2026-11-21 17:45: test 21 passed
All three NCCL variants (pxn_off 3042693, gdr_sys 3042692, both 3042694) saved at 20, 40 and 45
on 4 nodes and exited cleanly (COMPLETED; the "Stack (most recent call first)" lines in .err come
after the exit message and are harmless). The 250M grid and 500M trial use "both". Next: test 22
(load iter 45 on 4 nodes), variant both (array index 2).

### 2026-11-21 23:30: weight decay sweep at 100M complete
AdamW (lr 1e-3, 2e-3, beta 0.95) and Muon (lr 2e-3, 4e-3, momentum 0.9) at batch 128 / 256 / 512,
weight decay 0 / 0.03 / 0.1 / 0.3, budgets 1x / 2x / 4x (Muon: fixed-set score; AdamW: in-training
validation, since the AdamW grid baseline has no fixed-set score; 2x from the `_rerun` cooldowns).
- 0 and 0.03 are worse than 0.1 nearly everywhere (+0.003 to +0.016).
- 0.3 helps when lr x number of steps is small (batch 512, lower lr, 1x and 2x; up to -0.034) and
  hurts when it is large (batch 128, lr 4e-3, 4x; up to +0.056). Near the best lr at 4x, 0.1 and
  0.3 are within about 0.01.
- Consistent with the optimum depending on the decay timescale 1/(lr x wd) relative to the run
  length, not on wd alone. Extending to 0.6 / 1.0 is not needed.

### 2026-11-22 00:xx: MoE health by optimizer (100M, stable runs, momentum/beta 0.9)
From tensorboard (`moe/*`, definitions in Megatron `moe_health.py`: dead = experts with 0 tokens in
a step, near-dead = under 10 % of a uniform share, both summed over the 16 MoE layers of 1,536
experts; max_vio = (busiest expert - mean) / mean; load entropy normalised, 1 = uniform).
End of the stable run, batch 256:

| | dead | near-dead | load entropy min | max_vio |
|---|---|---|---|---|
| AdamW lr 1e-3 / 2e-3 | 0 / 0 | 0 / 0 | 0.998 / 0.996 | 0.5 / 1.1 |
| Muon lr 2e-3 / 4e-3 / 8e-3 | 0 / 0 / 0 | 0.04 / 0.10 / 0.27 | 0.996 / 0.994 / 0.992 | 1.2 / 1.3 / 1.8 |
| Muown lr 2e-3 / 4e-3 / 8e-3 | 0 / 0 / 34 | 0.2 / 11 / 51 | 0.992 / 0.852 / 0.707 | 1.5 / 7.8 / 17 |

Muown's expert load degrades over training and with the learning rate (at the 1x branch it is
much milder, except lr 8e-3); batch 512 shows the same order, milder (fewer steps). Muown's router
logit spread grows to 3-8 vs 0.6 for Muon. The loss is not affected (Muown lr 8e-3 is within 0.01 of
its best). Muown ran without matrix weight decay, the likely cause; to be tested.
