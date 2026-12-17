# Data-order experiment: decay re-reads

How much did the way we launched decays change their loss?

A main-grid decay to budget B branches off a stable run trained for budget S, but sets its own
`--train-iters` (T_B). With `--dataloader-type cyclic` that gives it its own, smaller deck and an
unrelated sample order, so 0.8·B/S of its decay samples were already read in the stable phase
(details: `dense_multilingual_models_scaling_results/training/challenges/data_order/README.md`).
These sweeps decay the same branch checkpoints so that they continue the stable's order instead,
and compare.

## Runs

One existing LUMI stable per size, chosen because it is a single data order (one job, or a resume
with unchanged settings), split `99,1,0`, its branch checkpoint is on scratch, and its decay
re-reads a large share (r = 0.8·B/S):

| size (Porian / ne) | stable | decay | r | existing decay val loss |
|---|---|---|---|---|
| 0.21B / 0.1B_ne | lr 5e-4, gbsz 128, stable12BT (dp 32, mbs 4) | 6BT, branch iter 9156 | 40% | 2.9713 (split 100,0,0 retrain, see below) |
| 0.39B / 0.2B_ne | lr 5e-4, gbsz 256, stable30BT (dp 64, mbs 4) | 20BT, branch iter 15259 | 53% | 2.6527 |
| 0.71B / 0.4B_ne | lr 5e-4, gbsz 256, stable50BT (dp 128, mbs 2) | 30BT, branch iter 22888 | 48% | 2.4675 |

The 0.1B decay6BT directory was retrained in July with split `100,0,0` (job 20435634), which
overwrote the original `99,1,0` decay (job 19855141). It is therefore rerun here (`rerun_decay`).

## Stages (training)

| stage | what | key settings |
|---|---|---|
| `ordered_decay` (Exp 1) | decay from the stable's branch checkpoint, continuing the stable's order | `train_iters` = T_S, `lr_decay_iters` = `exit_interval` = T_B, `lr_wsd_decay_iters` = int(0.2·T_B), `load` = stable dir, `ckpt_step` = int(0.8·T_B) |
| `rerun_decay` (control, 0.1B) | the old method, rerun with today's code and data copies | the main sweep's decay stage: `train_iters` = T_B |
| `ordered_e2e` (Exp 2, 0.1B) | the same data stream as `ordered_decay`, trained from scratch in one job | `train_iters` = T_S, `lr_decay_iters` = `exit_interval` = T_B, no load; saves the branch checkpoint |

Why these settings:
- **Same deck and order as the stable.** The cyclic order depends on N = `train_iters`·gbsz, dp and
  mbs, so `train_iters` stays T_S and gbsz/mbs (hence nodes and dp) equal the stable's. The run
  then reads at iterations 0.8·T_B+1 … T_B exactly the batches the stable read there.
- **Same LR schedule as the old decays.** WSD anneals over the last `lr_wsd_decay_iters` before
  `lr_decay_iters`; with `lr_decay_iters` = T_B the LR is identical step by step to a decay with
  `train_iters` = T_B. `override_opt_param_scheduler` makes the loaded scheduler take these values.
- **Stop at T_B.** Megatron saves and exits at `exit_interval`. The default finish check looks
  for a save at `train_iters`, so these stages use `scripts/checkpoint_reached.sh` instead;
  otherwise a relaunch would resubmit them and Megatron would train on to 2·T_B.
- **Data.** The stables read `datamix4-lumi.txt` (project_462000963 copies, no longer readable).
  `1TT-option-4.sh` lists the same 156 datasets in the same order with the same weights, from the
  project_465002530 copies; per-dataset document counts are identical (1,554,721,888 documents).
  Check 1 below confirms the deck.

Output: `/scratch/project_465002530/multilingual_scaling/data_order/<ne>/{training,validation}/<job.name>`,
outside the main grid (names like `..._stable12BT_ordered_decay6BT` are not parsed as grid decays).

## Stages (validation)

Every number compared is evaluated with the main grid's val set and settings: `decay` (the existing
decay, re-evaluated), `branch` (the stable's branch checkpoint), `ordered_decay`, `rerun_decay`,
`ordered_e2e`, `ordered_e2e_branch` (Exp 2 at the branch iteration).

## Launch

From the `oellm-autoexp` checkout that has `submodules/Megatron-LM` (jobs run it from the launch dir):

```bash
for s in 0.21B 0.39B 0.71B; do
  python scripts/run_autoexp.py --config-name experiments/multilingual_scaling/data_order/training/lumi/qwen3_dense_$s
  python scripts/run_autoexp.py --config-name experiments/multilingual_scaling/data_order/validation/lumi/qwen3_dense_$s
done
```

Validation jobs wait for their checkpoint (`FileExistsCondition`), so both can be launched at once.
To add Exp 2 at 0.2B/0.4B, set `aux.run_e2e: true` in both the training and the validation entry.

Approximate cost (LUMI GPU-h): 0.1B 22 + 22 + 110, 0.2B 145, 0.4B 340; validation < 20.

## Checks, before reading the result

1. **Deck.** Per-step loss residuals (loss minus a 201-step rolling mean) of `ordered_decay` at
   iterations 0.8·T_B+1 … T_B must correlate ≈ 1 with the stable's logged losses at the same
   iterations (the stable trained on through them). Same for `ordered_e2e` from iteration 1, and
   for `rerun_decay` against the original decay job 19855141's log. ≈ 0 means a different deck.
2. **LR.** The logged LR of `ordered_decay` equals the old decay's, step by step.
3. **Eval.** `decay` reproduces the val loss in `results/val_loss/decay.csv`.
4. **Exp 2.** `ordered_e2e_branch` ≈ `branch` and `ordered_e2e` ≈ `ordered_decay`, up to GPU
   nondeterminism: stopping and loading a checkpoint changes nothing.

## Reading the result

Effect of the re-reads at r = 40/53/48%: `ordered_decay − rerun_decay` (0.1B) and
`ordered_decay − decay` (0.2B, 0.4B). Each pair starts from the same weights, so the difference is
the re-read effect plus the sampling noise of drawing different decay batches; the three sizes
show whether it is consistent. `ordered_e2e − ordered_decay` measures nondeterminism.
