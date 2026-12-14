# Ambitious FLAG evaluation throughput on MN5

## Objective

Measure the time lm-eval spends inside vLLM and compare its scoring path with direct scoring of the same tokens. Measure decode under the two candidate parallel layouts using production benchmark prompts.

## Setup

One four-H100 node from the existing MN5 e264 pool. Use the same 105k FP8 export as the current FLAG jobs. Score 64 documents per task from German HellaSwag and German Global MMLU. Warm each scoring arm with the same task before measuring. The direct calls combine the same engine inputs into one submission and measure with and without prompt logprobs. Direct calls omit response processing. Disable the new mHC row kernel for the scheduler-budget sweep and enable it for a paired 8,192-token arm, all from one snapshot.

The decode arms render the first pass of GPQA Diamond and LiveCodeBench using the staged Evalchemy classes. Each drains the same 256 requests with fixed greedy 256-token continuations so the comparison controls for output length. TP4 serves at most 64 active requests. DP4 serves up to 256, with 64 per GPU. These are throughput probes and use a fixed output length and a 32k aggregate scheduler budget.

## Run log

- 2026-12-14. Created the scoring and decode probes. Each arm writes per-rank JSONL beneath `/gpfs/scratch/ehpc533/hybrid_nucleus/flag_eval_speed_020/` alongside its snapshot stamp.

- 2026-12-14 11:47 CET. Enqueued `mn5-pool-e264.0302` at the production eval's priority, 55, with one node and a two-hour limit under the existing pool host. Snapshot `autoexp_flag_eval_speed_020` records autoexp `0730f582` and vLLM `0660a874ee`. Checked the pinned container's adapter. Its `_model_generate` scores with vLLM `LLM.generate`, `prompt_logprobs=1`, `max_tokens=1` and `detokenize=False`.

```bash
r=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
base=/gpfs/scratch/ehpc533/hybrid_nucleus
cd "$r/autoexp_flag_eval_speed_020"
scripts/korbi/mn5_autoexp.sh scripts/run_autoexp.py --no-monitor \
  --monitor-state-dir "$r/pool_state" --pool "$base/pools/mn5_pool_e264" \
  --config-name experiments/korbi/production/evals/eval_job_mn5 --yes \
  aux.job=flag_eval_speed_020 \
  'aux.bench="bash /gpfs/projects/ehpc533/users/korbip/hybrid_v019/autoexp_flag_eval_speed_020/experiment/020_flag_eval_pool_speed/scripts/run.sh"' \
  slurm.sbatch.account=ehpc533 slurm.sbatch.nodes=1 slurm.sbatch.time=02:00:00
```

The pool run log is `/gpfs/scratch/ehpc533/hybrid_nucleus/flag_evals_oellm/logs/flag_eval_speed_020/slurm-mn5-pool-e264.0302.log`. The output directory is printed at worker startup and is unique per attempt.
