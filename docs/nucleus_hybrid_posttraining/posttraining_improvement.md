# Nucleus post-training improvements

Review date 2026-12-15. Scope covers the checked-in anneal, evaluation, teacher generation and RL setup at `33b558c9`. Findings come from code inspection, two local reproductions and read-only MN5 checks. The review did not submit any jobs.

| Priority | Change | Why it comes first |
|---|---|---|
| Before building the final mix | Fix the epoch guard and require a validated manifest for both ramp phases | A successful build can currently exceed a source's cap |
| Before the next teacher throughput run | Fix the request model name, fail on bad responses, and scope worker cleanup to its owning run | The client can report zero tok/s as a valid result, and stale workers have already made nodes unusable for subsequent attempts |
| Next eval change | Use 32,768 scheduler tokens per four-GPU node for post-training scoring after a memory and score check | Measured Global MMLU was 4.07× faster than the old budget |
| Before a full RL run | Run a trained-model learning and throughput canary with the intended mode and task mix | Reported async gains are from a tiny model, and collection deadlines have already skewed the task mix in tests |

## Anneal launch and data

### The file-existence check clears the epoch-cap result

`build_anneal_mix.py` stores the epoch violations in `bad` and reassigns it to the missing-file list when `--check-exists` is set. I reproduced this using the existing fixture. An 80-token source used at 5% of a 10,000-token arm is sampled **6.25 epochs** against a cap of 2. The default check returned 2 and left the mix absent. Adding `--check-exists` returned 0 and wrote the over-cap mix. The ramp-wide check also runs after per-phase files and the arms CSV are written, so a failed ramp can leave outputs at production-looking paths.

Keep the two checks independent. Validate the joint ramp before publishing either phase. Publish a manifest that names the exact phase files, their hashes, the token budget and the passing checks. Gate the production launch on that manifest so a failed rebuild cannot be mistaken for a previously successful one. Extend the existing test with the combined flags and an assertion about published artifacts after a failed joint ramp. [Mix builder](../../scripts/posttrain/anneal/build_anneal_mix.py#L400), [existing fixture](../../tests/unit/test_build_anneal_mix.py#L203)

### Use the configured data root and one dated readiness checklist

The main README still opens with the December 9 status. It lists ChatML masking, the template and refit as missing, although the implementation notes and current code show all three exist. The December 11 readiness table also predates the masked chat bundle and later exports. On MN5 on December 15, the `110000` and `115000` exports had `.downstream_ready`, the masked chat v1 bundle existed under the **configured** `/gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft_v1`, and the protected `branch_111899` tracker, configured `data/v8ml-fresh` directory and default RL data directory were absent. Pool host `49537468` was running with 263 nodes. These checks cover the named paths and markers.

Have one read-only preflight resolve the launch options and report the checkpoint tracker, source prefixes and loss sidecars, packing and index bundles, eval export/view, and snapshot stamp. Keep the older readiness tables as dated records. This would also catch path drift between the project data root and the `hybrid_v019` runtime tree before spending time on a pool attempt. [Readme readiness table](README.md#13-infrastructure-readiness-v-12-09-survey), [launch checklist](single_phase_anneal.md#7-launch-readiness-what-exists-what-is-missing-the-commands), [source config](../../config/posttrain/anneal_groups_v1.yaml#L19)

### Budget chat by source, sampled tokens and supervised tokens

The documented v1 pool has 4.53B tokens and a capped maximum of about 16.35B sampled tokens, dominated by B2 reasoning. The proposed 500B ramp at 5% chat for 70% of the run and 20% for the remaining 30% demands **47.5B sampled chat tokens**, leaving at least **31.2B sampled tokens** to supply under those caps. That difference is a capacity gap, with unique data required depending on each new source's epoch cap. The 6.6B unique-token estimate covers the proposed synthetic subset. Check the remainder against the actual per-block inventory before the final ramp. With `loss_token_floor: 1.0`, long prompts and tool outputs can use substantial packing and training capacity while contributing few supervised tokens. A share specified in loss tokens needs an explicit conversion for the sampler.

Produce a per-phase ledger with unique, sampled, retained-after-packing and supervised tokens, plus effective epochs and GPU-hours per billion supervised tokens. Set minimum coverage for no-think, multilingual bridge, instruction following and reading comprehension, and build the missing blocks before buying more broad reasoning traces. Choose the shorter or lower-chat ramp if the measured inventory cannot support the intended one. [Data capacity](data_plan_overview.md#21-the-chat-pool-is-the-binding-constraint), [synthetic generation budget](synthetic_data.md#7-proposed-shares-within-the-chat-group-ch-and-the-mass-generation-cost), [loss normalization config](../../config/experiments/korbi/posttrain/anneal_base_mn5.yaml#L108)

## Teacher serving and synthetic generation

### Repair the benchmark before choosing a serving layout

The teacher launcher advertises the model as `teacher`. It invokes `bench_client.py`, which sends `model: policy` and reads the body as a token stream without checking the HTTP status. A local mock of a 404 returned a normal-looking zero-token metrics record. The benchmark can also fall back to plain tokenization after any template exception, and its greedy check uses a zipped prefix comparison that accepts unequal-length outputs when their shared prefix matches.

Pass the served alias into the client and verify it against the readiness response. Require successful status, a valid completion stream and the expected token count for each fixed-length benchmark. Keep a template fallback explicit in the report. Compare complete token sequences, and record score or logprob deltas separately. Persist each completed level so cold startup or late preemption cannot erase earlier measurements. [Teacher launcher](../../scripts/posttrain/traces/pool_teacher.py#L209), [streaming client](../../scripts/posttrain/infer/bench_client.py#L51), [level runner](../../scripts/posttrain/infer/bench_client.py#L118)

### Measure node suitability and lifecycle as part of throughput

The teacher report records roughly 183 GiB of host commit headroom on one tested node and about 189 GiB of node-local Engram mappings with the upstream DP layout. DP12 still had the same per-node footprint. The fork's cross-node sharding reduced that footprint but a two-node attempt also hit GPU OOM, and serving successes took 700 s and 1,831 s to become ready. Several GPU teacher presets now opt into pool-excluded nodes. The pool exclusion flag can admit nodes excluded for GPU or NIC health, which makes these attempts poor baselines for a layout comparison.

Use healthy nodes for the reference run. Record host commit and `/dev/shm` headroom, cold and warm load time, first successful generation, and per-node HBM headroom before the speed sweep. The current cleanup uses node-wide process-name matching with `pkill -9`, and the standalone `serve` path terminates the process once readiness returns. Track the server tree by run or step ownership and verify it exits before freeing the node. Separate a readiness-only smoke from a serving lifetime with a client. Keep warm staging on the selected nodes and report its cost. Compare layout or DSpark only after a functioning full-model baseline, using real prompts and measured acceptance. [MN5 teacher incidents](teacher_speed_mn5.md), [cleanup and readiness](../../scripts/posttrain/traces/pool_teacher.py#L253), [standalone serve mode](../../scripts/posttrain/traces/pool_teacher.py#L418), [example pool preset](../../config/experiments/korbi/posttrain/teacher_bench_ds41flash_fork_mn5.yaml#L36)

For production data, measure **kept supervised tokens per node-hour** by recipe, including validation, retries and tail requests. The existing DeepSeek tool pilot documents hung requests, repeated seeds on retries and host metadata entering tool turns. Verify retry diversity, complete a bounded run with all attempted and finished counts, and run hygiene checks before export. A short max-token cohort for no-think and instruction following can run independently from the long reasoning cohort. That keeps a slow reasoning tail from consuming the slots needed for scarce chat blocks. [Tool pilot and costs](synthetic_data.md#6-tool-trace-generators-against-the-real-teacher-small-n)

## Evaluation

### Carry the measured scoring budget into the post-training fast panel

The post-training fast panel still inherits the typed launcher defaults of 2,048 active sequences and **3,072 scheduler tokens per node** with GPFS response caching. The main FLAG presets now explicitly use 256 active sequences and 8,192 scheduler tokens per node with that cache off. Subsequent output from the December 14 pool probe on `as07r5b09` gives a stronger budget result for the 105k export. Every row below used the same 9,952,032 input tokens, DP4 × EP4, 256 active sequences per node and a disabled response cache.

| Scheduler tokens per GPU | Global MMLU through lm-eval | Input tok/s per GPU |
|---:|---:|---:|
| 768 | 656.20 s | 3,792 |
| 2,048 | 265.39 s | 9,375 |
| 8,192 | 161.28 s | 15,427 |
| 8,192 with the new mHC row kernel enabled | 161.40 s | 15,415 |

The 8,192-per-GPU arm was **4.07×** faster than the old budget and **1.65×** faster than 2,048. The mHC toggle was effectively tied on this workload. The small HellaSwag sample showed faster engine calls as the budget went up, with enough harness overhead and timing variation to obscure the end-to-end difference. Set the fast panel's scoring parameters explicitly, then test a **32,768 node budget** on the supported short-scoring rows with the same snapshot used for the eval. Check row-level scores and GPU memory headroom before promotion. Measure the GPFS response cache separately from the scheduler sweep.

The decode arms produced startup measurements but no completed generation timings. A decode attempt used the plain export and failed when Evalchemy expected a chat template. A later retry also reported zero free `/dev/shm`. Re-run decode as its own short pool step using the production identity view for FLAG or the chat view for chat evals. Use matched prompts and support preemption recovery at arm boundaries. Keep the fast panel's 8k MATH500 track for comparability and use the separately versioned long-thinking preset to measure truncation and accuracy at a larger window. [Fast-panel config](../../config/evals/posttrain_fast_panel_mn5.yaml), [experiment protocol](../../experiment/020_flag_eval_pool_speed/log.md)

MN5 artifacts for the table are under `/gpfs/scratch/ehpc533/hybrid_nucleus/flag_eval_speed_020/as07r5b09_20261214T104822Z_104/`. Decode errors are in pool runs `mn5-pool-e264.0302` and `.0380`.

### Make stage gates executable from the actual eval inventory

The fast panel has 19 rows and already notes that HumanEval/MBPP, IFEval and RULER are missing from it. The plan's anneal-to-RL gate also requires mode compliance, visible-answer language, turn stops and tool-call parsing. The exporter now has logic to put the chat stop token in `generation_config.json`. Check the actual served export and view as part of the gate, including both EOS IDs, as older exports may predate the change. Materialize a versioned gate report with row coverage, fixed seeds and generation caps, worst-language results, and cap-hit and invalid-output counts. For judged chat, calibrate against human labels and measure bias by answer length and model family before using judge outputs for model selection. [Fast-panel rows](../../config/eval_tasks/posttrain_fast_panel.yaml#L9), [stage gates](README.md#73-gates-between-stages), [generation config](../../oellm_autoexp/hf_export/export_q35.py#L139), [judge measurements](judge_harness.md#4-first-real-runs-qwen3-8b-as-a-small-judge-alogin2-h100-vllm-fork-2026-12-11)

## RL scale-up

Start with a short trained-model canary on the intended thinking mode. The production config enables thinking, async ahead 1, 128 prompts × 8 responses, and up to 12,288 new tokens. The reported async speedup of about 1.29× came from a tiny-model run, and the documented 12.8B real-model learning run has no completed reward curve. Compare synchronous and async at the same rollout and optimizer budgets, measuring **usable mixed-reward groups per GPU-hour**, policy-version staleness, time in generation and refit, and rejection/truncation rates by environment. Test a weight-push failure during the broadcast as well as a server unavailable before the push. Those paths have different recovery guarantees.

For tool RL, track each environment's share of accepted training groups alongside latency. A tested deadline admitted only math groups because multi-turn episodes could not resume. The existing prefix-cache affinity is worth measuring on multi-turn workloads. The slice measurements show 2.63 s to 1.85 s at turn eight with caching, while the single-turn GRPO estimate gives little room for further cache optimization. Keep MTP and routing-replay tuning behind the trained-model canary and the relevant parity checks. [Production RL config](../../config/experiments/korbi/posttrain/rl_ambitious_mn5.yaml#L53), [validation and failure cases](rl_validation.md), [prefix-cache timings](prefix_caching.md#3-what-is-left-on-the-table)
