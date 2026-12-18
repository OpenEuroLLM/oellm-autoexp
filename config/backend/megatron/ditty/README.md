# Ditty 4B on LUMI

The model and data fragments are composed by `experiments/ditty_4b_lumi`.
That production config targets 15 trillion nominal tokens: 894,070 iterations
at sequence length 4096 and global batch size 4096. Its peak learning rate is
intentionally unset. Set `backend.megatron.lr` there before a production run.

## One-node smoke run

```bash
uv run python scripts/run_autoexp.py --config-name experiments/ditty/ditty_4b_lumi_smoke
```
