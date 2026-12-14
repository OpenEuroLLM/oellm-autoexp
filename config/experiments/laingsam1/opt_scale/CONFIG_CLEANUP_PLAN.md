# Plan: tidy the `opt_scale` configs

Status: proposal written 2026-12-06. Steps 1 to 4 were carried out on 2026-12-07 (new files only);
see section 0. Steps 0 and 5 (the restore-point commit and the move of the old files) are Sam's and
have not been done.
Scope: `config/experiments/laingsam1/opt_scale/`. No run, checkpoint, log or result is touched.

## 0. What was built on 2026-12-07, and where it departs from the plan below

Built (all new files; no old file was edited, moved or deleted):

| Path | What it is |
|---|---|
| `settings/{100m,250m,500m}.csv` | one row per setting: the input of the generator |
| `templates/hyb{100m,250m,500m}.yaml` | what a model size shares: model, data, schedule, stages, Slurm |
| `gen_configs.py` | the only generator: settings + template -> `configs/` |
| `configs/<size>/` | the generated configs (see `configs/README.md`) |
| `tools/settings_from_runs.py` | rebuilds the settings tables from what was actually submitted (`--out` required) |
| `tools/check_configs.py` | compares a config, job by job, with the jobs that ran (read-only) |

Departures from the plan:

- **Source of truth (step 1 and step 3).** autoexp saves the resolved config of every job it
  submits as `config-<jobid>.yaml` in the run folder, with the name of the config file it came from.
  The settings tables and the check are built on these files, not on `job.sbatch` (which a later
  dry-run overwrites) and not on reading the old YAML files.
- **No rendering to disk (step 3).** The check expands each config in memory through autoexp's own
  code (`build_execution_plan`) and compares the result with the saved job config. Nothing is
  written into a run folder.
- **More than nine files (section 4).** autoexp does not accept one sweep holding both ladders and
  8x continuations, and weight decay, untied betas and seeds are part of the run names. So per size
  and optimizer there is one ladder file, plus `_8x`, `_seeds`, `_wd` and `_untied` files where such
  runs exist: 24 files. They cover the 55 sweep configs that ever submitted a job; the 18 that
  never did are not carried over.
- **Live or record (step 4).** Read from the code, not tested by a submission: `submit_jobs` builds a
  job for every index it is given, with no check for finished runs. The new configs list finished
  runs too, so they must always be used with `--array-subset`. `python gen_configs.py --list <size>`
  prints the job indices of every setting.
- **Job indices changed.** The new files order the settings differently from the old ones, so index
  numbers in `LOG.md` and in old commands refer to the old files only.
- **18 of the 76 old configs never submitted a job** (list: `configs_used.csv` written by
  `tools/settings_from_runs.py`).

## 1. The problem

The folder grew one extension at a time, so its layout records the order of events and not the
design of the study.

- **76 configs**: 73 sweep configs in three folders (`sweep100m` 38, `sweep250m` 16, `sweep500m` 19)
  and 3 in `rescore/`. (An earlier version of this file gave 18 and 20: that counted the generator
  scripts in those folders.)
- **9 generator scripts**, chained: the 250M and 500M generators rewrite the text of the 100M grid
  files, and the extension generators read the grid files again. A change in one place can
  silently change files generated three steps later.
- **File names describe history**: `phase1`, `phase2`, `phase2_fix`, `run1x`, `taste`, `more`,
  `trial`, `grid`, `grid2`, `edge`, `ext8x`, `ext8xb`, `ext8x_grid`, `ext8x_edge`,
  `ext8x_edge512`, `ext16x`, `bs512`, `bs2048`, `wd`, `wd2`, `seeds`.
- **One setting lives in several files**: once where it was first run, again in each file that
  extended it. No single file says "these are all the settings at 250M".
- **The top level mixes four things**: tools, running notes, issue drafts and setup scripts.
- **45 files are untracked** in git, among them most of the 250M and 500M configs.

## 2. Goal and limits

Goal: a reader can answer "what was run, at which budgets, and how do I run or extend one
setting" from one table and one config file per model size and optimizer.

Limits that hold throughout:

- No run is renamed and no output folder moves.
- Nothing is deleted. Old files go to `archive/`.
- Claude creates new files only. Sam does every move, every git step and every submission.
- No file that a running tmux command or monitor refers to is moved while it is in use.

## 3. What makes this possible

Run names come from the setting, not from the config file. Example from `sweep500m/grid_adam.yaml`:

```
name: "hyb500m_sweep_${backend.aux.opt}_lr${backend.megatron.lr}_beta${backend.aux.beta}_bs${backend.aux.gbs}_${stage}"
base_output_dir: "${backend.aux.out_base}/experiments/opt_scale/hyb500m_sweep/${job.name}"
```

So a new config that lists the same settings produces the same run names and the same folders.
That is also the test of the whole plan (section 6).

## 4. Target layout

```
opt_scale/
  README.md              the study, the layout, how to run a slice, where results go
  settings/
    100m.csv             one row per setting: what was run and to which budget
    250m.csv
    500m.csv
  gen_configs.py         the only generator; reads settings/*.csv
  configs/
    100m/{adam,muon,muown_classical}.yaml
    250m/{adam,muon,muown_classical}.yaml
    500m/{adam,muon,muown_classical}.yaml
  tools/                 job_tracker.py, submit_missing_scores.py, build_scaling_csv.py,
                         check_runs.py, morning_check.sh, sync_wandb.sh
  docs/                  LOG.md, STATUS_*.md, DESIGN_ISSUES.md, issues/
  setup/                 setup_jupiter_hybrid.sh, data/
  smoke_test/            unchanged
  hyb100m/               unchanged (the reference ladder)
  rescore/, data_order_check/   unchanged
  archive/
    README.md            table: old file -> what it was for -> which settings it holds
    sweep100m/, sweep250m/, sweep500m/, gen_extend.py     as they are today
```

Nine config files in place of 76.

### The settings table

One CSV per model size, readable in a spreadsheet and by the generator:

| column | meaning |
|---|---|
| `optimizer` | `adam`, `muon`, `muown_classical` |
| `lr` | learning rate |
| `beta` | beta1 = beta2 for AdamW, momentum for the Muon family |
| `beta2` | only for untied AdamW runs; empty otherwise |
| `gbs` | global batch size in sequences |
| `wd` | weight decay; empty for the default |
| `seed` | empty for the default (1234) |
| `max_budget` | longest budget the ladder goes to: `4x`, `8x`, `16x` |
| `status` | `run`, `planned`, `do_not_run` |
| `origin` | the old file the setting first appeared in |
| `note` | free text, for example "wrong flag, see docs" |

Extending a setting to 8x becomes a change of one cell, followed by a rerun of the generator.

## 5. Where the current files go

| Current files | In the new layout |
|---|---|
| `sweep100m/{adam,muon,muown_classical}.yaml`, `phase1_*`, `phase2_*`, `grid_*`, `edge_*` | rows in `settings/100m.csv` |
| `sweep100m/phase2_fix_*` | no rows of their own: same settings as phase 2, rerun after the load race of 19 Nov. Recorded in `archive/README.md` |
| `sweep100m/ext8x_*`, `ext8x_grid_*`, `ext8x_edge_*`, `ext8x_edge512_adam`, `ext16x_*` | `max_budget` of the matching rows |
| `sweep100m/wd_*`, `wd2_*` | rows with `wd` set. `wd_muown_classical` gets `do_not_run` (wrong flag) |
| `sweep100m/phase2_adam_untied`, `phase2_fix_adam_untied` | rows with `beta2` set |
| `sweep100m/run1x_*` | to check: these are from-scratch 1x runs with a different stage; either a separate small config or archive only |
| `sweep100m/prebuild_index.yaml` | stays as a one-off under `setup/` |
| `sweep250m/grid_*`, `more_*` | rows in `settings/250m.csv` |
| `sweep250m/seeds_*` | rows with `seed` set |
| `sweep250m/ext8x_*`, `ext8xb_*` | `max_budget` of the matching rows |
| `sweep250m/taste_*` | archive only (superseded, never completed) |
| `sweep500m/trial_*`, `grid_*`, `grid2_*`, `bs512_*`, `bs2048_*` | rows in `settings/500m.csv` (`bs2048` as `planned`: never started) |
| `sweep500m/ext8x_*`, `ext8xb_*` | `max_budget` of the matching rows |
| the nine `gen_*.py` | replaced by `gen_configs.py`; originals to `archive/` |

## 6. Steps

Each step ends with a check. A failed check stops the plan at that step; everything before it is
still valid because nothing old has been changed.

**Step 0. Restore point (Sam).** Commit the folder as it is today, including the 45 untracked
files, before anything moves.

**Step 1. Build the settings tables (Claude, new files only).**
Source of truth is what is on disk, not the old configs: every run folder under
`experiments/opt_scale/hyb{100,250,500}m_sweep/` on scratch and project1, with whether a job ever
started in it. The old configs then supply the settings that were written but never started.
Check: every run folder with a started job maps to exactly one row, and no row is left without
either a run folder or a `planned` / `do_not_run` status.

**Step 2. Write `gen_configs.py` and generate `configs/` (Claude, new files only).**
One template per model size holds what really differs between sizes: model shape, node count,
time limits (12 h for the 500M 8x cooldown), output base (250M writes to project1), scoring batch
size. Per-setting values come from the table.

**Step 3. Prove the new configs describe the old runs (Claude, read-only on the runs).**
Render every job of the nine new configs into a scratch folder, not into the real run folders,
and compare each rendered job script with the `job.sbatch` on disk for the same run name, after
replacing the output-base prefix.
Check: for every run that finished, the scripts are identical apart from that prefix. Every
remaining difference is listed and explained, or fixed.
To confirm first: how to point a dry-run at another output base. A plain dry-run of a new config
would overwrite the existing `job.sbatch` files.

**Step 4. Decide whether the new configs are live or a record (Claude tests, Sam decides).**
Start nothing. Dry-run one new config and inspect what autoexp would submit for a setting whose
jobs all finished under an old config.
- If it skips finished jobs: the new configs can be used for further extensions.
- If it would resubmit them: the new configs are a clean record, and extensions keep using an
  explicit `--array-subset`, as now.

**Step 5. Move (Sam, with `git mv`, when no monitor is running).**
Old sweep folders and generators to `archive/`; tools to `tools/`; notes to `docs/`. Claude
supplies the exact command list and updates the paths inside the tools and the README in the
same pass.
Check: `job_tracker.py`, `submit_missing_scores.py` and `build_scaling_csv.py` run from their new
place and give the same output as before the move.

**Step 6. Documentation (Claude).**
New `README.md` (study, layout, quickstart, how to add or extend a setting) and
`archive/README.md` (old file, purpose, date, settings it held, any command in `LOG.md` that
refers to it).

## 7. Risks

| Risk | Handling |
|---|---|
| A new config renders a job differently from the run that produced the result | Step 3 compares every job script; the move in step 5 happens only after it passes |
| Job index numbers change, so `--array-subset` values in old notes no longer match | Old files stay in `archive/` unchanged, so old commands still refer to real files |
| A running monitor loses its config | Step 5 waits until no monitor is running |
| Special cases get lost in the merge (`phase2_fix`, `ext8xb`, per-size limits) | Each is a named line in section 5 and is either carried into the template or recorded in `archive/README.md` |
| The tools stop finding things after the move | They use absolute data paths today; only their own location and docstrings change, checked in step 5 |
| The cleanup is abandoned halfway | Steps 1 to 4 add files and change nothing, so stopping there leaves today's state intact |

## 8. Decisions needed from Sam

1. Keep never-started settings in the tables as `planned`, or leave them out and keep them only
   in the archive?
2. Should the tracked files in git keep their history through `git mv`, or is a fresh
   `configs/` plus an archived copy enough?
3. When to do step 5: after the current submissions finish, or later.
