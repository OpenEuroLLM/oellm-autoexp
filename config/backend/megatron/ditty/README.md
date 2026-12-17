# Ditty 4B on LUMI

The model and data fragments are composed by `experiments/ditty_4b_lumi`.
That production config targets 15 trillion nominal tokens: 894,070 iterations
at sequence length 4096 and global batch size 4096. Its peak learning rate is
intentionally unset. Set `backend.megatron.lr` there before a production run.

## One-node smoke run

```bash
uv run python scripts/run_autoexp.py --config-name experiments/ditty_4b_lumi_smoke
```

This requests one `dev-g` node for one hour, keeps the production global batch
of 4096, trains for at most 15 iterations, and saves a checkpoint at iteration
15. The single node needs 512 microbatches per GPU per iteration, so the time
limit may stop the run before that checkpoint. Add `--dry-run` before
`--config-name` to render the batch script without submitting it.

## Production preflight and launch

After setting the peak learning rate, use:

```bash
uv run python scripts/run_ditty_4b.py
```

This entrypoint checks the weighted data mix before invoking the normal
launcher. It fails if any train-split shard would require a second epoch to
meet the requested 15T-token mix, including Megatron's sample buffer. The
check reads only index metadata; it does not scan token data. It cannot detect
duplicate content already present across different shards.

Production uses 256 `standard-g` nodes and resumes from a shared checkpoint
directory after a clean wall-time exit or a time limit. Keep the launcher and
monitor process running until the final checkpoint is saved. The wrapper also
accepts `--dry-run` to run the preflight and render without submission.
