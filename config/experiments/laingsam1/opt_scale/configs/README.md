# opt_scale configs

The sweep configs of the optimizer scaling-law study, one small set per model size. They describe
the same runs as the older `sweep100m/`, `sweep250m/` and `sweep500m/` files, gathered by what a
file is and not by when it was written.

Everything here is generated. Do not edit these files: change `../settings/<size>.csv` or
`../templates/hyb<size>.yaml` and run `python gen_configs.py` in the folder above.

## Files

Per model size (`100m`, `250m`, `500m`) and optimizer (`adam`, `muon`, `muown_classical`):

| File | Contains | Jobs per setting |
|---|---|---|
| `<optimizer>.yaml` | the ladder of every setting: stable run, cooldowns at 1x / 2x / 4x, one score per cooldown | 7 |
| `<optimizer>_8x.yaml` | the 8x continuation of the settings that were extended: stable8x, cooldown8x, score8x | 3 |
| `<optimizer>_seeds.yaml` | ladders with another training seed (250M) | 7 |
| `<optimizer>_wd.yaml` | ladders with a non-default weight decay (100M, AdamW and Muon) | 7 |
| `adam_untied.yaml` | ladders with beta1 different from beta2 (100M) | 7 |

The variants are separate files because the varied value is part of the run name, and the 8x
continuation is separate because autoexp does not accept one sweep holding both kinds of job.

A setting is one row of `../settings/<size>.csv`: optimizer, learning rate, beta (beta1 = beta2 for
AdamW, momentum for Muon and Muown), batch size, and where needed beta2, weight decay or seed.
`max_budget` says whether the setting has an 8x continuation; `out` says on which file system the
ladder's run folders live.

## Using a config

Each file starts with a table of its settings and their job indices. The same table for a whole
size: `python gen_configs.py --list 500m`.

The files list finished runs too, and autoexp submits every job it is given. So always name the
jobs you want. Inside tmux, from the repository root:

```
python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/configs/500m/adam --array-subset <jobs> --dry-run
python scripts/run_autoexp.py --config-name experiments/laingsam1/opt_scale/configs/500m/adam --array-subset <jobs>
```

Note that `--dry-run` writes `job.sbatch` into the run folders it touches.

To add a setting or extend one to 8x: add a row to the settings table, or set its `max_budget` to
`8x`, then rerun the generator. Job indices follow the order of the rows: append new rows after the
existing rows of that optimizer to keep the ladder indices. In an `_8x` file the indices follow the
order of the rows marked `8x`, so marking an earlier row shifts the later ones. Look the indices up
again after every change.

Job indices here are not those of the old `sweep*/` files: commands in `LOG.md` and older notes
refer to the old files.

## What was checked (2026-12-07)

`../tools/check_configs.py` expands a config in memory with autoexp's own code and compares every
job with the resolved config autoexp saved in the run folder when that job was last submitted
(`config-<jobid>.yaml`). Compared: all Megatron arguments, `backend.aux`, `backend.env`, launcher
script, sbatch options, container image, job name, output folder, start condition. Not compared:
monitor rules (restart and cancel events) and wandb tags.

| Size | Files | Jobs | Identical to what ran | Differ | Never submitted |
|---|---|---|---|---|---|
| 100M | 9 | 1572 | 1027 | 519 | 26 |
| 250M | 9 | 594 | 590 | 0 | 4 |
| 500M | 6 | 207 | 176 | 3 | 28 |

No difference is in a training hyperparameter. All of them:

| Value | Jobs | Explanation |
|---|---|---|
| `megatron.non_persistent_ckpt_type` (100M) | 463 | cooldowns and scores submitted before 2026-11-19 ran with `global`; the configs since then switch it off for these stages (the checkpoint load race, see `LOG.md`) |
| `megatron.exit_duration_in_mins` (100M) | 49 | the settings that came from `edge_*` ran without the clean-exit timer; the template keeps the grid's 690 minutes |
| `job.start_condition` and the helper variable `aux.src` (100M) | 165 (`aux.src`: 169) | the phase 1 scores were submitted from `rescore/rescore_*`, which had no start condition; same scoring job otherwise |
| `slurm.sbatch.time` (500M) | 3 | 8x cooldowns ran with an 8 h limit; it is 12 h since 2026-11-26 |

Run folders with a submitted job that these configs do not reach: 42. They are the 41 one-off
repair jobs of `sweep100m/phase2_fix_*` (stages `cooldown2x_rerun` and `score2x_rerun`), and the
abandoned first attempt of 250M AdamW lr 5e-4 beta 0.95 batch 512 on project1 (rerun on scratch).

To repeat the check (read-only, about 40 minutes for everything):

```
cd <repo root> && python config/experiments/laingsam1/opt_scale/tools/check_configs.py experiments/laingsam1/opt_scale/configs/500m/adam experiments/laingsam1/opt_scale/configs/500m/adam_8x --coverage
```

## Which old files each new file gathers

| New | Old |
|---|---|
| `100m/<opt>.yaml` | `sweep100m/phase1_*`, `phase2_*`, `grid_*`, `edge_*` |
| `100m/<opt>_wd.yaml` | `sweep100m/wd_adam`, `wd_muon` |
| `100m/adam_untied.yaml` | `sweep100m/phase2_adam_untied` |
| `100m/<opt>_8x.yaml` | `sweep100m/ext8x_*`, `ext8x_grid_*`, `ext8x_edge_adam` |
| `250m/<opt>.yaml` | `sweep250m/grid_*`, `more_*` (and the runs first tried from `taste_*`) |
| `250m/<opt>_seeds.yaml` | `sweep250m/seeds_*` |
| `250m/<opt>_8x.yaml` | `sweep250m/ext8x_*`, `ext8xb_muown_classical` |
| `500m/<opt>.yaml` | `sweep500m/trial_*`, `grid_*`, `grid2_*`, `bs512_*` |
| `500m/<opt>_8x.yaml` | `sweep500m/ext8x_*`, `ext8xb_*` |

Old files with no counterpart here:

- One-off repairs: `sweep100m/phase2_fix_*` (reran 21 cooldowns after the load race) and
  `rescore/rescore_*` (scored phase 1 afterwards; the score jobs of `100m/<opt>.yaml` point at the
  same folders).
- Never submitted a job: `sweep100m/{adam,muon,muown_classical}`, `phase2_muown_classical`,
  `run1x_*`, `wd2_*`, `wd_muown_classical` (wrong flag: do not submit), `ext16x_*`,
  `ext8x_edge512_adam`; `sweep500m/bs2048_*`.
- Not a sweep: `sweep100m/prebuild_index` (builds the data index once).

The 500M template has one monitor rule fewer than the earliest 500M files: `trial_*` cancelled
pending cooldowns when the stable log showed a fatal error; later files dropped that rule and the
template follows them. The 100M template adds the restart-on-node-failure rule that the 100M 8x
and edge files already had.
