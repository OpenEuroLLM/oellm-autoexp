## Sonata scaling laws: experiment configurations

Four dense models trained on Sonata's decontaminated flag mix, each at 460 tokens per parameter (TPP). Their final
validation losses are fitted with L(C) to predict the loss of Sonata (32B parameters, 15T tokens).

| Size (N_Porian) | Architecture | LR | Global batch size | Micro batch size | Nodes | Decay starts | Last iteration | Tokens |
|---|---|---|---|---|---|---|---|---|
| 0.21B | `qwen3_dense_0.1B_ne` | 4e-3 | 512 | 4 | 16 | 36,079 | 45,099 | 94.6B |
| 0.39B | `qwen3_dense_0.2B_ne` | 2e-3 | 512 | 4 | 16 | 67,989 | 84,987 | 178.2B |
| 0.71B | `qwen3_dense_0.4B_ne` | 4e-3 | 1024 | 2 | 16 | 62,209 | 77,762 | 326.2B |
| 1.26B | `qwen3_dense_0.9B_ne` | 1e-3 | 1024 | 2 | 16 | 110,701 | 138,377 | 580.4B |

File names use N_Porian, run names and output directories use N_NE, as in
[multilingual_scaling](../multilingual_scaling/README.md#what-ne-and-porian-mean).

### Before the first launch

1. Check the paths in `cluster/lumi.yaml` and `aux.root` in `common/base.yaml`.
2. Freeze the data mix. Changing the file later would change the data order and the validation set:
   ```
   mkdir -p /scratch/project_462001516/scaling_laws/sonata_scaling/data_mix && cd /scratch/project_462001516/scaling_laws/sonata_scaling/data_mix
   cp /scratch/project_465002530/users/vitiugin/datamix/flag-mix-decont-lumi.txt .
   sha256sum flag-mix-decont-lumi.txt | tee flag-mix-decont-lumi.txt.sha256
   ```

### Launch

```
python scripts/run_autoexp.py --config-name experiments/sonata_scaling/training/lumi/<config>
```

`<config>` is `smoke_0.21B` or `qwen3_dense_{0.21B,0.39B,0.71B,1.26B}`. Add `--dry-run` to render the job script
without submitting.

**Run the smoke test first** (300 iterations, decay from 240). autoexp submits it once and never resubmits it
(`common/smoke.yaml`). Once the log says `successfully saved checkpoint from iteration 100`, cancel the Slurm job with
`scancel` and launch it again by hand. Check that:
- it resumes from its last checkpoint without a jump in the loss;
- the LR is constant at 4e-3 until iteration 240, then falls linearly to 0 at 300;
- the log ends with `validation loss at iteration 300 on validation set`, and the job is not resubmitted;
- index building does not fail or hang. With 0.2% held out, a very small source can end up without validation documents.

### How it works

- **One run per size**: warmup, constant LR up to 80% of the token budget, then a linear decay to 0.
- **Token budget**: `common/base.yaml` computes all iterations from `aux.tpp` and the size's `aux.n_porian`. It also fixes
  the data order, so don't change it for a size that already has checkpoints.
- **Validation**: Megatron evaluates once, after saving the final checkpoint, on the 0.2% holdout of the training mix
  (`split: 998,2,0`). Every size uses the same 204,800 samples.
- **Logs**: each Slurm job writes `stdout-<jobid>.log` and `stderr-<jobid>.log` in the run directory; `current.log`
  points to the stdout of the latest job. Training progress, checkpoint saves and the validation loss are in stdout;
  tracebacks and srun/Slurm errors in stderr. autoexp reads only stdout, so its restarts on error messages (exit code 1,
  connection failure, segmentation fault, node failure) don't fire. It still restarts a job that fails or is cancelled
  while running, and one whose stdout is silent for 5 minutes.
- **If only the evaluation fails**: autoexp counts a run as finished once its final checkpoint is saved, so it won't retry.
  The checkpoint is safe, but the loss has to be computed in a separate evaluation job.
- **Restarts**: 0.71B and 1.26B need several 48 h jobs. autoexp resubmits them and they resume from the last checkpoint.
- **Checkpoint before the decay**: saved at the iteration where the decay starts, so the decay can be redone.

### Layout

- `common/base.yaml`: token budget, LR schedule, data settings, job name, finish check. `common/smoke.yaml`: smoke-test
  overrides.
- `cluster/lumi.yaml`: the multilingual ladder's LUMI settings with Sonata's account, data mix and cache.
- `model/`: architecture, hyperparameters and N_Porian per size.
- `training/lumi/`: one launchable file per size, plus the smoke test.
