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

- 2026-12-14 11:47 CET. The pool started the benchmark on `as07r5b09`, host003, Slurm 49537468, pool step 50. Per-rank measurements are in `/gpfs/scratch/ehpc533/hybrid_nucleus/flag_eval_speed_020/as07r5b09_20261214T104822Z_104/`.
- 2026-12-14 12:13 CET. At 768 scheduler tokens per rank, warmed German HellaSwag used one vLLM call per rank for 256 requests and 22,571 input tokens. The maximum rank time was 1.81 s inside vLLM and 3.66 s for the full lm-eval call. Direct replay with prompt logprobs took 3.62 s on the slowest rank. Rank entry times were skewed, so use that direct result as observed wall time rather than an estimate of GPU-only prompt-logprob cost. Direct prefill with a single generated token and no prompt logprobs took 1.99 s.
- The production HellaSwag sample file contains 37,472 scored alternatives. Retokenizing the stored context and continuation gives approximately 3.39 million input tokens, or about 241 input tok/s over the logged 3h54m scoring phase. Prompt length ranged from 14 to 174 tokens, with median 100. This comparison uses different sample sizes, a newer runtime in the probe, and no response cache in the probe. The production path writes per-request partial results through an autocommitting SQLite cache on GPFS while processing each batch. Treat cache I/O as a hypothesis until tested with a paired cache run.
- Global MMLU applies the 64-document limit to each of 57 subjects. The resulting 14,592 score requests per pass make this arm larger than the per-task limit would suggest.
- 2026-12-14 12:15 CET. The warmed 768-token Global MMLU pass scored 9,952,032 input tokens in 656.20 s, with 643.85 s inside vLLM on the slowest rank. Each rank submitted 15 engine calls. The full harness scored 15,166 input tok/s node-wide. Engine time accounts for approximately 98% of this cache-disabled pass.
