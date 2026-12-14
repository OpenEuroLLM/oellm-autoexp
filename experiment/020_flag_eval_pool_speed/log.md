# Ambitious FLAG evaluation throughput on MN5

## Objective

Measure the time lm-eval spends inside vLLM and compare its scoring path with direct scoring of the same tokens. Measure decode under the two candidate parallel layouts using production benchmark prompts.

## Setup

One four-H100 node from the existing MN5 e264 pool. Use the same 105k FP8 export as the current FLAG jobs. Score 64 documents per task from German HellaSwag and German Global MMLU. Warm each scoring arm with the same task before measuring. The direct calls combine the same engine inputs into one submission and measure with and without prompt logprobs. Direct calls omit response processing. Disable the new mHC row kernel for the scheduler-budget sweep and enable it for a paired 8,192-token arm, all from one snapshot.

The decode arms render the first pass of GPQA Diamond and LiveCodeBench using the staged Evalchemy classes. Each drains the same 256 requests with fixed greedy 256-token continuations so the comparison controls for output length. TP4 serves at most 64 active requests. DP4 serves up to 256, with 64 per GPU. These are throughput probes and use a fixed output length and a 32k aggregate scheduler budget.

## Run log

- 2026-12-14. Created the scoring and decode probes. Each arm writes per-rank JSONL beneath `/gpfs/scratch/ehpc533/hybrid_nucleus/flag_eval_speed_020/` alongside its snapshot stamp.
