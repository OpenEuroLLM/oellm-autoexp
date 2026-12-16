# RL validation: learning signal, everything-on, failures / resume, full async RL

Companion to [`implementation.md`](implementation.md) §3 and [`rl_algorithms.md`](rl_algorithms.md). Written
2026-12-11. Status, results with numbers and open items for the RL stack (Megatron-RL trainer + remote vLLM rollout
servers + `oellm_autoexp.rl` environments).

| piece | file |
|---|---|
| vLLM server failover in the rollout client (retry, pool, `InferenceUnavailable`) | Megatron `megatron/rl/inference/vllm_remote.py` |
| infra-error rollouts from inference outages | Megatron `megatron/rl/agent/api.py` (`run_episode_safely`, `infra_error_rollout`), `adaptive_sampling.py` |
| fault-tolerant weight push (probe, restart detection, NCCL group rebuild, retry, live set) | Megatron `megatron/rl/vllm/weight_sync.py`, `nccl.py` (`ncclCommAbort`) |
| RL checkpoint state | Megatron `megatron/rl/rl_state.py`; hooks in `rl_utils.py` and `training/training.py` (`save_checkpoint_and_time`) |
| rebuilding carried prompts from a checkpoint | `params_for_task` in Megatron `reward_only_agent.py` and `oellm_autoexp/rl/agents.py`; `TaskSet.state_dict` in `oellm_autoexp/rl/tasks.py` |
| full async RL (producer thread, bounded staleness, in-flight weight updates) | Megatron `megatron/rl/async_rollouts.py`, `rl_utils.py` (`_async_rollouts`, `_vllm_inference_mode`) |
| restart of a dead vLLM server on a rollout node | `scripts/posttrain/rl/rl_node.sh` |
| frozen routed experts for small-scale runs (`--rl-freeze experts`) | Megatron `train_rl.py` |
| the RL switches as flags, env-var overrides | Megatron `megatron/rl/settings.py`, `arguments.py` |
| GPU suites `allon`, `robust`, `resume`, `async` | `scripts/posttrain/gpu_tests/rl_validation_suite.sh` (suite `rlval` of `run_gpu_tests.sh`) |
| real-model pass-rate probe, GSM8K tasks, s3 GRPO run | `scripts/posttrain/rl/signal/{probe_pass_rate.py,probe_login.sh,make_gsm8k_tasks.py,s3_grpo.sh}` |
| CPU tests | `tests/unit/rl_vllm/test_rl_robustness.py` (11) |

The RL switches are Megatron flags since 2026-12-13 (Megatron `c546f2fe2`). The older `OELLM_RL_*` environment
variables still work: a set, non-empty variable overrides its flag (`megatron/rl/settings.py`), so the GPU test
suites and job scripts keep running unchanged.

| flag | env override | default | `rl_ambitious_mn5` | meaning |
|---|---|---|---|---|
| `--rl-async-max-ahead` | `OELLM_RL_ASYNC_MAX_AHEAD` | 0 | **1** (`aux.async_max_ahead`) | > 0: full async RL with at most that many collections in flight |
| `--rl-vllm-server-wait-s` | `OELLM_RL_VLLM_SERVER_WAIT_S` | 600 | 600 | how long a push waits for at least one reachable server before failing |
| `--rl-vllm-probe-timeout` | `OELLM_RL_VLLM_PROBE_TIMEOUT` | 10 | 10 | per-server `/weight_info` probe timeout before a push (s) |
| `--rl-vllm-pause-mode` | `OELLM_RL_VLLM_PAUSE_MODE` | wait | wait | pause mode around a synchronous push (`keep` is used automatically in async mode) |
| `--rl-vllm-dp-ranks` | `OELLM_RL_VLLM_DP_RANKS` | from the endpoints | – | DP engines per server for the prefix-cache affinity header |
| `--[no-]rl-vllm-prefix-affinity` | `OELLM_RL_VLLM_AFFINITY` (0 = off) | on | on | one prompt group → one DP engine (prefix-cache reuse) |
| `--rl-state-digest` | `OELLM_RL_STATE_DIGEST` | off | off | log the RL state digest before every collection (resume tests) |
| `--rl-freeze {none,experts}` | `OELLM_RL_FREEZE` | none | none | `experts`: routed experts get no gradient (small-scale validation only) |
| `--rl-push-mtp` | `OELLM_RL_PUSH_MTP` | off | off (`aux.push_mtp`) | push `mtp.*`; the servers refit their MTP drafter (§5) |
| `--rl-infra-recollect` | `OELLM_RL_INFRA_RECOLLECT` | 3 | 3 | re-collections of a collection lost entirely to infra errors |
| `--rl-infra-wait-s` | `OELLM_RL_INFRA_WAIT_S` | 30 | 30 | wait before such a re-collection (s) |
| – | `OELLM_RL_TEST_FAIL_PUSH` | – | – | tests only: `"<version>:<server>,..."`, each entry fails one push attempt |
| – | `RL_VLLM_RESTARTS` (rl_node.sh) | 3 | 3 | restarts of a dead vLLM server per node |

Defaults in `rl_ambitious_mn5`: async RL on with max-ahead 1 (recommended: ×1.29 per iteration on the tiny test,
on the generation-bound 84B the training + push time is hidden; tokens at most one policy version stale); routing
replay off until τ is measured on the 84B; MTP push off until the servers run MTP speculative decoding.

## 1. Real learning signal at small scale

**Model choice.** No trained ≤ 3B model of our architecture exists. The smallest trained `oellm_ambitious` models
are the s3 midtraining testbed: hidden 1280, 48 layers (attention + CKDA 1:7, 24 MoE layers of 144 experts top-3,
shared expert, Engram [2,3], LDM residual), 12.8B total / about 1B active, 25.7 GB bf16. Used: the
`t16_s3_sparse_fixed/dense` run (dense attention, iteration 3000; its HF export `hf_exports/t16_s3_dense_3000`;
`t18a_s3_dense_7000` for the pass-rate probe). The screen5 / ds5 campaign models are 4B-token screens, and the 1.7B
recall ladder is a different architecture (`signed_kda`, no vLLM / weight-push path).

**Base pass rate** (`probe_pass_rate.py`, the RL path's exact prompt: OellmMathAgent system + boxed suffix, oellm
chat template, token ids to `/v1/completions`, `math_reward`; vLLM on one alogin2 H100, 64 tasks × 8 samples,
temperature 1, 512 tokens):

| task set | thinking | pass@1 | groups with mixed rewards | all solved | none solved | mean length | truncated |
|---|---|---|---|---|---|---|---|
| `(a + b) * c` arithmetic (GPU-test tasks) | off (empty think block) | **0.375** | **0.97** | 0.00 | 0.03 | 162 | 0.07 |

Almost every group has mixed rewards, so GRPO has signal from step one. Typical failures are arithmetic slips and
derailed derivations (the second sample below `(47 + 21) * 8` "replaces 21 with 47"). With thinking on (generation
prompt without the empty think block), the server died with `EngineDeadError` in the probe (not investigated; the
RL run uses `--no-rl-vllm-enable-thinking`), so GSM8K and the thinking variant were not measured.

**Where to run it.**
- alogin2: no. A 12.8B trainer + server does not start, load and train within the 300 s CPU limit per process.
- acc_interactive (alogin3, 1 job per user, 2 h): it accepts 40 CPUs + 2 GPUs (`-c 40 --gres=gpu:2`); 80 / 4 is
  refused ("Requested node configuration is not available").
- On 2 × 64 GB the full trainer does not fit next to vLLM (bf16 params + fp32 main + Adam + fp32 grads ≈ 45 GB/GPU
  with FSDP over 4 GPUs). `OELLM_RL_FREEZE=experts` therefore freezes the routed experts (11.9B of 12.8B): attention,
  CKDA, routers, shared experts, LDM and Engram gates train. This is a learning-signal test, not the production recipe.
- `scripts/posttrain/rl/signal/s3_grpo.sh` (+ `s3_grpo_job.sh` for sbatch): vLLM DP2 × EP2 on the same 2 GPUs
  (gpu-mem 0.35, max_model_len 2048), train_rl EP2 with NCCL pushes, 32 prompts × 8, gbs 256, Adam lr 2e-6, seq 1024,
  512 new tokens, mix of the arithmetic tasks and GSM8K train, arms `ngu` / `grpo` / `lenpen`.

**Status of the run: not run. The interactive node alogin3 cannot run the training image.**
- Job 50006184 (12-11 22:47) died after 1 min: the node could not mount the session home into the container. The
  wrapper now uses `--no-home`.
- Jobs 50019586 (12-12 10:49) and 50055959 (12-13 03:44) died after < 1 min. Inside the container,
  `dirname`, `seq` and `curl` were "command not found", python3 failed with "No module named 'encodings'", and
  reading the snapshot's scripts on /gpfs gave "Input/output error". `--cleanenv` + an explicit PATH (commit
  `143f6d58`) changed nothing.
- Diagnostic job 50056189 (10 min) ran on alogin3. On the host, reading the same /gpfs files works. In the
  container, every variant fails: with or without `--nv`, with or without `--bind /gpfs`. With the SIF copied to
  node-local /tmp, `singularity exec` hung until the time limit.
- On 12-10 the latent-reasoning jobs ran on alogin3 with the same image. Singularity on alogin3 has been broken
  since 12-11, a node problem for the MN5 admins.
- Job 50056667 (12-13 06:40, `s3_grpo_job.sh` with a fallback that unpacks the SIF into a node-local sandbox,
  commit `6edd0153`): the unpack works (26 s). `singularity exec` of the sandbox then hangs (it ignores
  `timeout 120`). The job ends at its 1 h 58 min limit; it was not cancelled.
- Consequently **no reward curve, no NGU on/off comparison, no length-shaping effect and no RLTL;DR format test on a
  real model exist yet**. Options: wait for alogin3 to be fixed, or run the same job script as a 1-node `acc_ehpc`
  job (4 GPUs, < 2 h; its singularity works, as the main runs show). The second option needs the user's go-ahead.

**Thinking-mode crash of the pass-rate probe (12-11).** This was not a thinking-mode bug. The EngineCore died with no
Python traceback ("engine core exited unexpectedly") 6 min after the server started. The cause is the MN5 login
node's 300 s CPU rlimit: an engine at `OMP_NUM_THREADS=8` accumulates its CPU time; first the arith think-off probe,
then the think-on probe. Measure the thinking variant in a Slurm job, or restart the server per probe on alogin2.

Commands, once the node is free:

```
cd $R/autoexp_rlval   # synced snapshot
for arm in ngu grpo lenpen; do   # one job at a time (1 job per user on acc_interactive)
  ITERS=60 sbatch -p accinteractive -q acc_interactive -A ehpc533 -N1 -c 40 --gres=gpu:2 -t 01:58:00 \
    -o <work>_$arm/job_%j.log scripts/posttrain/rl/signal/s3_grpo_job.sh <work>_$arm $arm
done
```

The summary at the end of the job log has one line per collection (`mean_raw_reward`, `mean_response_length`,
`truncated_fraction`, `ngu_give_up_rate`, `ngu_easy_rate`). Compare:
- `ngu` vs `grpo`: the share of all-failed prompts that NGU turned into accepted groups (`ngu_accept_rate`,
  `ngu_mean_accept_rounds`), and pass@1 on `arith_val.jsonl` before / after (`probe_pass_rate.py` against the
  last pushed weights);
- `lenpen` vs `ngu`: `mean_response_length`.

Expected time per iteration: ~30-60 s (256 completions of ≤ 512 tokens + one update of the non-expert ~1B
parameters).

## 2. "Everything on" integration test (suite `rlval`, mode `allon`)

One `train_rl.py` run on the tiny model with everything enabled at once:
- a sandbox service (rlimit + Landlock + seccomp, the image's backend) with the offline-web replay proxy and CA of
  the `netem_test` store (staged to node-local `/tmp`);
- three envs: `hash_math` (single turn), `tool_fs` (synthetic file-system tasks, `fs` + `exec` tools through the
  remote sandbox) and `tool_web` (search QA with `web` + `exec` against the offline store);
- NGU p 0.75 with carry-over, segmented generation (64 tokens) with a deadline at 75 % of the groups and carry;
- routing replay in threshold mode (τ 0.02), prefix-cache affinity (on by default), NCCL weight pushes;
- the sandbox service is killed during collection 2 and restarted 10 s later.

Checks: all three envs ran, NGU / deadline / replay metrics present, vLLM `prefix_cache_hits_total` grew, and the
killed sandbox produced dropped `infra_error` rollouts instead of a crash.

**GPU results** (alogin2, GPUs 2-3; tiny model).

`rlval_1211a` (a first try): every request was answered with 400. That found the DP-rank bug (§7). Rank 0 then hung
in WeightedMultiTask, and the hung ranks were killed by the CPU limit.

`rlval_1212a` (deadline at 75 %):
- 4 collections, 4 pushes; NGU 72 / 40 / 48 / 76 samples per collection; 16-20 deadline cuts, 8 continued.
- Routing replay forced 45 % of the (token, layer) pairs, flip rate 6.7-7.0 % (random router).
- **vLLM prefix cache: 5.80M of 6.19M queried prompt tokens hit (94 %)**: GRPO samples share their prompt, and every
  segment re-sends prompt + partial completion.
- But only `hash_math` emitted groups (4 / 3 / 4 / 3 of 8). The multi-turn tool episodes cannot be resumed, so the
  deadline masked them. The sandbox kill hit no episode.
- **Fixed 2026-12-16** ([`rl_algorithms.md`](rl_algorithms.md) §9, "Deadline per environment"):
  - tool episodes are now resumable across collections (`deadline: resume`, the default), or exempt / masked per
    environment;
  - each collection logs `<env>_group_share` against its target;
  - the mix guard warns when a deadline run's admitted-group mix drifts more than 10 pp from the target.

  Tested on CPU only (mocks). The GPU check is the trained-model canary.

`rlval_1212b` (deadline at 87.5 %, sandbox down for 40 s):
- All three envs emitted groups. Prefix cache 3.90M / 4.17M tokens hit (94 %); replay forced fraction 0.45.
- Collection 2 crashed: `SandboxServiceUnavailable` from the workspace creation of a `tool_fs` episode ended the
  whole collection. The verifier's `RemoteLost` was scored as reward 0 instead of an infra error.
- Both fixed (sandbox exceptions carry `is_infra_error`; `run_episode_safely` turns them into dropped
  `infra_error` rollouts; the verifier re-raises them).

**Final rerun `rlval_1212e`: `RL_ALLON PASS`** (4 collections, 4 pushes, all three envs emitted groups every
collection):

| collection | NGU samples | deadline cut / continued | replay forced / flip rate | infra_error samples | raw reward |
|---|---|---|---|---|---|
| 0 | 72 | 14 / 0 | 0.452 / 6.6 % | 0 | 0.19 |
| 1 | 44 | 16 / 6 | 0.449 / 7.0 % | 0 | 0.29 |
| 2 (sandbox killed, down 40 s) | 64 | 0 / 0 | 0.447 / 6.9 % | **48 (dropped)** | 0.30 |
| 3 | 52 | 19 / 0 | 0.450 / 7.0 % | 0 | 0.25 |

- vLLM prefix cache: 4.90M of 5.23M queried prompt tokens hit (94 %).
- The tool slots' infra errors no longer trigger the deadline.
- Collection 2 completed with the math groups; the sandbox service was back for collection 3.

## 3. Failures and resume

### 3.1 Behaviour (defined and implemented)

| failure | behaviour |
|---|---|
| vLLM server dies mid-collection | Its requests fail on transport; each is retried on another server (`max_retries` 3). The server fails a `/health` check and leaves the generation pool. Completions it was generating restart from scratch elsewhere; nothing is half-kept. If no server is left, `InferenceUnavailable` is raised; that rollout becomes an `infra_error` rollout and is dropped from its group (as for a lost sandbox). A collection only fails if every rollout of it is lost. |
| server dies between collections | The next push probes every server (`GET /weight_info`), skips the unreachable one and rebuilds the NCCL group over the others; generation continues on the live set. |
| server restarted (rl_node.sh restarts a dead server up to `RL_VLLM_RESTARTS` times) | It answers the probe with its export's weight version (not the last pushed one), so the push re-initializes the transfer engine, refits it and it rejoins the pool. |
| weight push fails on a server (HTTP error) | That server is retried once in the same push. If it fails again it keeps its old weights and stays out of the pool until a later push succeeds. Rank 0 never raises inside the gather (the other ranks are in collectives); the decision is broadcast. No server reachable for `OELLM_RL_VLLM_SERVER_WAIT_S`: RuntimeError on every rank. |
| server dies inside an NCCL broadcast | **Not handled**: the broadcast blocks until the distributed timeout. The disk push has no such window. |
| sandbox service dies | Episodes with open workspaces end in `infra_error` (dropped); rl_node.sh restarts the service on the same port and token. |
| a sub-agent raises | The collection fails with that exception. It used to hang: WeightedMultiTask's consumer waited forever on a queue the dead producer task never filled. |
| vLLM answers 4xx | A bad request, not an outage: logged with the body and raised. |

| a whole collection lost to infra errors | Collected again with the same weights, up to `OELLM_RL_INFRA_RECOLLECT` (3) times after `OELLM_RL_INFRA_WAIT_S` (30) s each; then the run fails. Slots that ended on infra errors only do not count toward the deadline (a dead sandbox made the tool slots "finish" instantly and cut every math slot). |
| every vLLM server gone within one collection | The re-collections cannot help: excluded servers rejoin only at the next push. **The run fails.** rl_node.sh restarts dead servers; a restart of the job continues from the last checkpoint with the full RL state. |

**GPU result, `robust`** (`rlval_1212d`, two DP1 servers on one GPU, disk push, 7 iterations):
- Server B was SIGKILLed during collection 1. Its in-flight requests failed with `RemoteProtocolError` and were
  retried on A (15 retries in that collection). B failed its health check, left the pool, and the collection
  finished on A.
- Pushes v2-v5 skipped B as unreachable; live servers per collection were 2 1 1 1 1 1.
- Push v3 failed once on A (injected); the retry succeeded.
- B, restarted at collection 3, answered the probe again; the v6 push refit it and B rejoined the pool
  ("rejoins the generation pool").
- The trainer's rank 1 was then SIGKILLed by the login node's 300 s CPU limit during collection 6: test length, not
  the feature. The suite now restarts B earlier and runs 6 iterations.
- The first try with the NCCL push failed: NCCL refuses a group in which trainer rank 0 and a server share a GPU
  ("invalid usage"). The NCCL variant needs a third GPU.

**Rerun `rlval_1212e`: `RL_ROBUST PASS`.**
- B was killed during collection 1: 23 requests were retried on A.
- Live servers per collection: 2 1 1 1 1 2.
- The injected v3 push failure on A was retried and succeeded.
- B was restarted at collection 2 and rejoined at the v5 push.
- All 6 collections and pushes completed. The CPU limit then killed rank 1 at shutdown (rc 1, after the last
  iteration). On a compute node this limit does not exist.

### 3.2 RL checkpoint state and what "exact" resume means

Saved next to every Megatron checkpoint (`iter_X/rl_state.pkl`, rank 0) and restored on a non-finetune load:
- per sub-agent: the task sampler (RNG state + the rest of the current epoch's order) and the adaptive-sampling
  collection counter (it seeds the NGU coins);
- the NGU carry-over queue: each carried prompt's task row (rebuilt with `params_for_task`), its kept completions
  (tokens, vLLM logprobs, rewards, collection of origin), evicted-reward sums, and deadline-cut completions to
  continue;
- rank 0's Python and NumPy global RNG.

Megatron's checkpoint holds weights, optimizer, iteration and the torch / CUDA RNG.

**Exact** = the RL state digest after the restore equals the digest of the uninterrupted run at the same iteration.
The resumed run then draws the same tasks, resumes the same carried prompts and continues the same cut completions,
from the same weights and optimizer state. The *new* samples are not bit-identical to the uninterrupted run: vLLM
sampling depends on batch composition and is not reproducible across server restarts, and with NGU every later
decision depends on those samples. The tiny-model test checks the digest equality, not the later trajectories.

With full async RL a checkpoint stores the snapshot taken when the trainer took its last batch. Batches that were
generated ahead are regenerated after a resume, from the same sampler / carry-over state.

**GPU result** (`rlval_1212b`, mode `resume`, `RL_RESUME PASS`):
- Settings: tiny model, NGU p 0.75 with carry-over, 64-token segments, deadline at 75 % with carry.
- Run A: 4 iterations, checkpoints at 2 and 4.
- Run B: loads A's iteration-2 checkpoint (`--ckpt-step 2`) and runs iterations 3-4.

| | A at iteration 2 | B after the restore |
|---|---|---|
| RL state digest | `61328aa920360294` (saved) and before collection 2 | `61328aa920360294` (restored) and before collection 2 |
| contents | collection 1, 4 carried prompts with 16 kept completions, **8 deadline-cut completions**, 238 tasks left in the epoch | identical |
| collection 2 | 4 prompts resumed, 8 cut completions continued, 6 fresh prompts drawn, reward 0.22 | 4 prompts resumed, 8 cut completions continued, 9 fresh prompts drawn, reward 0.31 |

The carried state continues exactly. The fresh samples differ (vLLM sampling), and with them the NGU decisions
(6 vs 9 prompts drawn), as defined above.

## 4. Full asynchronous RL

**Design** (`OELLM_RL_ASYNC_MAX_AHEAD=k`, `megatron/rl/async_rollouts.py`):
- **Producer thread.** On rank 0 a producer thread with its own asyncio loop runs collections back to back, through
  the same agents / adaptive sampling / deadline code as the synchronous path. The trainer takes one finished
  collection per RL iteration; the other ranks receive it through the usual `broadcast_object_list`.
- **Bounded staleness.** At most k collections are started but not yet taken. With k = 1, collection b+1 is
  generated while the trainer updates on b. A token is at most k policy versions older than the update that uses it
  (plus the in-flight tokens of a collection that spans a push).
- **In-flight weight updates.** The push uses `/pause?mode=keep`: running requests freeze with their KV / CKDA
  state, the weights are refit, `/resume`. Generation stops only for the push itself (0.3-2 s on the tiny model; for
  the 84B the NCCL push time). vLLM's sampled-token logprobs belong to the weights that sampled each token, so
  π_old / π_inference stays the correct per-token IS weight. `policy_epoch` labels tokens per segment (the epoch at
  a segment's first request); use segments (`--rl-generation-segment-tokens`) for finer labels. A request that the
  server aborts (`mode=abort`) is continued by the client as a new segment.
- **Metrics:** `async_staleness_max` / `async_staleness_mean` (trainer iteration − token epochs),
  `async_wait_s` (trainer waiting for the batch), `async_gen_s`, `async_overlap_s`, `vllm_push_paused_s`.
- **Constraints:** synchronous-only features still work, because the producer runs the same code. KL with a
  reference model is unaffected. The deadline and NGU carry-over run inside the producer; the `rl_partial_rollouts`
  streaming path is not used.

**vs async-lite** (§9 of rl_algorithms.md):
- Async-lite keeps the collect → train alternation: the trainer GPUs idle during generation and the vLLM GPUs idle
  during the update. It only bounds how long a collection waits for stragglers (deadline, carry-over).
- Full async overlaps the two phases. Expected iteration time: max(T_gen, T_train + T_push) instead of
  T_gen + T_train + T_push. For a balanced split, up to 2×. For the 84B layout (32 trainer + 16 vLLM nodes,
  generation-bound), roughly T_train / (T_gen + T_train) saved, e.g. ~30 % if training is 30 % of the iteration.
- Cost: one extra policy version of staleness (the NGU paper's best T = 4 optimizer steps is already one
  collection).

**GPU result** (tiny model, alogin2 GPUs 2-3, `rlval_1212a`, mode `async`): 6 iterations of 8 prompts × 4 with
512 new tokens, hash_coin rewards, the same run synchronous and with `OELLM_RL_ASYNC_MAX_AHEAD=1`, `RL_ASYNC PASS`:

| | sync | async (max_ahead 1) |
|---|---|---|
| s / iteration (iterations 3-6) | 23.5 | **18.3 (×1.29)** |
| generation per collection | 8.5-8.9 s, serial | 8.5-8.9 s, fully overlapped (`async_overlap_s` = `async_gen_s` from iteration 2) |
| trainer waiting for rollouts (`async_wait_s`) | – | 8.9 s at iteration 1, then < 0.1 ms |
| staleness (trainer iteration − token epoch) | 0 | 0 at iteration 1, then 1 (max = mean = 1) |
| push pause (`vllm_push_paused_s`, mode keep) | – | 0.36-0.58 s |
| `pi_over_pi_old` | – | 0.99995-0.99999 |

On the tiny model training (~15 s with its fixed overheads) dominates generation (~9 s). The gain is therefore
T_gen / T_sync = 8.7 / 23.5 = 37 % at best, 22 % measured: the producer's thread competes with the trainer's rank 0
for the GIL / CPU. On the 84B, generation dominates, so the gain is the hidden training + push time.

## 5. MTP drafter weights in the push

The HF export writes an MTP head (`mtp.*`). With `--rl-push-mtp` the trainer gathers the `mtp.layers.*` tensors as
one extra group after the decoder layers. They are converted by `export_ambitious.convert_mtp` (Engram tables
skipped, `table=False`) to the drafter's names and pushed like the other groups.

**Server side (vLLM `0660a874ee`).**
- The worker hands the oellm engines (`oellm_nccl`, `oellm_disk`) a getter for the spec-decode drafter
  (`attach_draft_model`). The getter is resolved at every `start_weight_update`.
- Within the same update session, `mtp.*` tensors go to the drafter's in-place refit; the rest go to the target.
  The drafter's own (unshared) copies of target tensors are refit from the target's names as well: the embedding
  norm and the LDM boundary. The embedding and the output head are shared with the target by the proposer.
- `OellmAmbitiousMTP` has `begin_refit` / `refit_weights` / `finish_refit`: the target's code over the drafter's
  parameters. Tensors are copied into the existing storage (pointer check), and the derived copies are refreshed in
  place for CUDA graphs. Its `load_weights` now also loads the LDM boundary (an LDM export would have failed
  before).
- A server without a drafter skips `mtp.*` with a warning (`mtp_skipped` in the refit summary). The stock separate
  draft session (`/start_draft_weight_update`) is disabled for these engines.

**Switch.** `aux.spec_mtp_k` in `rl_ambitious_mn5` (default 0). k > 0 starts the rollout servers with MTP
speculative decoding (`RL_VLLM_SPEC_MTP=k` → `--speculative-config {"method":"mtp","num_speculative_tokens":k}` in
`vllm_server.sh`) and turns on `--rl-push-mtp`. It stays off until the policy checkpoint has a trained MTP head.

**GPU test** (alogin2, suite `refit_mtp` of `run_gpu_tests.sh`, `rl_mtp_refit_1213b`). The drafter track's tiny MTP
export (`posttrain_gpu_tests/drafter/mtp2/export`: hidden 256, 1 MTP depth [attention, moe], 34 `mtp.*` tensors)
was served with MTP k = 2, CUDA graphs (FULL_DECODE_ONLY), bf16 experts and no prefix caching. `refit_check.py
--mtp` then ran these steps:
1. Push the perturbed weights (scale 0.05) without `mtp.*`. This is the control: a stale drafter.
2. Push them with `mtp.*`.
3. Start a fresh server on the perturbed export.

Measurement: 16 real-text prompts × 64 greedy tokens, one request at a time.

| server | drafts | accepted | mean accepted length | per position |
|---|---|---|---|---|
| before the push | 392 | 632 | 2.6122 | 0.8546, 0.7577 |
| control: target pushed, drafter stale | 399 | 627 | 2.5714 | 0.8546, 0.7168 |
| refit: target + drafter pushed (NCCL) | 396 | 631 | **2.5934** | 0.8535, 0.7399 |
| refit: target + drafter pushed (disk) | 396 | 631 | **2.5934** | 0.8535, 0.7399 |
| fresh server on the perturbed export | 396 | 631 | **2.5934** | 0.8535, 0.7399 |

All checks passed (`REFIT_CHECK ALL PASS`) for both NCCL and disk:
- target prefill / decode logprobs refit vs fresh: max |Δ| 0.0000;
- greedy tokens identical: 16/16 prompts;
- spec-decode counters identical to the fresh server, so the refitted drafter proposes the same drafts;
- the control's counters differ from the fresh server's, so the pushed drafter weights matter. Its greedy output
  is still 16/16 identical, because verification is exact.

Command (from the snapshot root):

```
flock gpulocks/gpu0.lock flock gpulocks/gpu1.lock flock gpulocks/gpu3.lock env GPU_TESTS_ALLOW_BUSY=1 \
  GPU_TESTS_FOREGROUND=1 REFIT_MTP_EXPORT=<export with mtp.*> REFIT_MTP_SERVER_GPU=0 REFIT_MTP_FRESH_GPU=1 \
  REFIT_MTP_CHECK_GPU=3 REFIT_MTP_GPU_MEM=0.15 bash scripts/posttrain/gpu_tests/login_node.sh <workdir> refit_mtp
```

Not tested: EP > 1 drafter MoE refit (DP2 + EP), fp8 (w8a16) drafter experts, an LDM export with MTP, and the
trainer-side end to end (`train_rl.py --rl-push-mtp` → server). The trainer grouping is covered only by the CPU
test.

## 6. Tests

| test | where | result |
|---|---|---|
| `tests/unit/rl_vllm/test_rl_robustness.py`: failover / reroute / readmit, all servers dead → `InferenceUnavailable`, 5xx retried, abort → continued segment with epochs, infra-error episodes dropped, push skips a dead server and readmits a restarted one (version probe), injected push failure retried / dropped / nothing reachable → error, RL state round trip continues exactly (NGU carry + cut completion + sampler), changed task set refused, async producer order / bound / snapshots / error propagation, MTP push grouping | local CPU | 12 passed |
| `tests/unit/rl_vllm/test_vllm_rollouts.py` (adapted to the per-loop client and the push probe) | local CPU | 11 passed |
| `tests/unit/rl` + `tests/unit/rl_vllm` | local CPU | 248 passed, 9 skipped |
| Megatron `tests/unit_tests/rl` (with pytest-asyncio) | local CPU | 164 passed; 4 failed + 1 error need a working local NCCL / NVML, as before |
| GPU suites `rlval` | alogin2 (GPUs 2-3, then 0-1) | resume PASS (`rlval_1212b`), async PASS (`rlval_1212a`), allon PASS + robust PASS (`rlval_1212e`) |
| 12-13, after the flags: `tests/unit/test_megatron_mirror.py` + `tests/unit/rl` + `tests/unit/rl_vllm` (oellm env, fastapi) | local CPU | 255 passed, 4 skipped |
| 12-13, after the flags: Megatron `tests/unit_tests/rl` (pytest-asyncio) | local CPU | 164 passed; the same 4 failed + 1 error (local NCCL / NVML) |
| 12-13: GPU suite `refit_mtp` (§5) | alogin2 (GPUs 0, 1, 3) | ALL PASS nccl + disk (`rl_mtp_refit_1213b`) |
| 12-16: multi-turn deadline resume / exempt / mask + mix guard: `tests/unit/rl/test_deadline_resume.py` (11), Megatron `test_rl_algorithms.py` (+8) | local CPU | `tests/unit/rl` 247 passed, 12 skipped; `tests/unit/rl_vllm` 23 passed; Megatron `tests/unit_tests/rl` 172 passed + the same 4 failed / 1 error (local NCCL / NVML). No GPU run. |

Command (from the snapshot root, under flock on gpu2 + gpu3):

```
GPU_TESTS_ALLOW_BUSY=1 GPU_TESTS_FOREGROUND=1 RL_MODES=none RL_TRAIN_GPUS=2,3 RL_SERVER_GPUS=3 RL_SERVER_DP=1 \
  RLVAL_SUITES="resume robust async allon" bash scripts/posttrain/gpu_tests/login_node.sh <workdir> rl,rlval
```

## 7. Bugs found

- **Every vLLM request failed with 400 when the endpoint said DP 1.** The prefix-cache affinity code took the number
  of data-parallel engines from `--rl-vllm-workers-per-server`, whose default is 4. It sent `X-data-parallel-rank`
  0-3 to a DP1 server. The rank count now comes from the endpoint entries' worker counts.
- **A failing sub-agent hung the collection forever** (WeightedMultiTask, see §3.1). On alogin2 the hung ranks were
  then killed by the 300 s CPU limit, which hid the real error.
- The robust suite's first layout started two servers on one GPU at gpu-mem 0.5 each; the second could not start.
  Now one server per GPU.

## 8. Open items

- The s3 learning-signal run: alogin3 (acc_interactive) cannot run the image since 12-11 (§1). Decision: wait for
  the node to be fixed, or allow a 1-node `acc_ehpc` job per arm.
- NGU on/off, length-shaping and routing-replay τ on a trained router: see §1 for what ran. Replay needs the
  expert-bias router; the s3 testbed uses quantile balancing, which the trainer's replay refuses, so τ on a trained
  router stays open (measure on the 84B with `full` + `--rl-routing-replay-compare`).
- An RLTL;DR insight test on a real model was not run.
- A server dying in the middle of an NCCL broadcast blocks the push until the NCCL timeout.
- MTP refit: EP > 1, fp8 drafter experts and the trainer → server end to end are untested (§5). `aux.spec_mtp_k`
  stays 0 until the policy has a trained MTP head.
