# RL algorithm options in Megatron-RL: adaptive sampling, advantages, length-aware rewards, loss aggregation

Companion to [`implementation.md`](implementation.md) §3. Written 2026-12-10. Everything here is a flag of
`train_rl.py`. Every option is off by default except where noted. The 84B config
(`config/experiments/korbi/posttrain/rl_ambitious_mn5.yaml`) turns on the set in the last section.

| piece | file |
|---|---|
| dynamic sampling + Never Give Up (the collection loop) | Megatron `megatron/rl/agent/adaptive_sampling.py`, routed from `GroupedRolloutGenerator.get_grouped_rollouts` (`agent/api.py`) |
| reward shaping, advantages, loss-aggregation weights (pure numpy / torch) | Megatron `megatron/rl/advantages.py` |
| wiring: flags → configs, variable group sizes, metrics, per-collection log line | Megatron `megatron/rl/rl_utils.py`; `train_rl.py` (`loss_func` weights) |
| flags | Megatron `megatron/training/arguments.py` (`_add_rl_args`); mirrored in `config/backend/megatron/base_defaults.yaml` |
| test-only reward for the GPU smoke test | `oellm_autoexp/rl/rewards/__init__.py` (`hash_coin`) |
| CPU tests | Megatron `tests/unit_tests/rl/test_rl_algorithms.py` (41), `test_rollout_generation.py` (updated) |
| GPU test | `scripts/posttrain/gpu_tests/run_gpu_tests.sh`, rl suite, `RL_MODES=... ngu` |

## Bugs found on the way (fixed)

1. **`grpo_filter_groups_with_same_reward: true` crashed the first collection.** The 84B config set it, but the
   pipeline rejected it with an assertion: dropped groups were never regenerated. It now routes to dynamic
   sampling (below). It is still rejected for streaming collections (`--rl-partial-rollouts`).
2. **Every collection trained on the same prompts.** `get_rollout_generator` built a new agent per collection.
   Our agents' `TaskSet` is seeded, so each new agent restarted the sampler and served the same first
   `grpo_prompts_per_step` prompts again. The agent now lives for the whole run (`_ROLLOUT_AGENT`). NGU's
   carried-over prompts live in the agent too.
3. Not changed, but worth knowing: on the vLLM path the generation budget is `seq_length - prompt`
   (`vllm_remote`, needed for Megatron-RL's "a truncated rollout fills seq_length" invariant).
   `--inference-max-seq-length` (`aux.max_new_tokens`) is therefore not a hard cap. The overlong shaping below
   uses it as DAPO's `L_max` (`--rl-overlong-max-tokens`), which turns it into a soft one.

## 1. Dynamic sampling (DAPO) and Never Give Up (NGU)

**Where:** `agent/adaptive_sampling.py`. It is used when `--grpo-filter-groups-with-same-reward` is set or
`--grpo-ngu-p > 0`, and it needs synchronous collections.

A collection still returns `grpo_prompts_per_step` groups. Each output slot runs this loop:

1. **Draw a prompt.** A prompt carried over from an earlier collection comes first, then fresh ones. Sample
   K = `grpo_group_size` completions: one *round*.
2. **Classify the round** by its raw task rewards:
   - **easy:** every completion has reward ≥ `--grpo-ngu-success-threshold` (default 1.0). Drop the prompt and
     draw another (DAPO: no gradient from an all-solved group).
   - **accept:** the rewards differ (first round), or the round's best reward beats the best so far for this
     prompt (later rounds; open-instruct's `never_give_up_accept_on="better"`, which also covers partial
     rewards). Emit one group with all of the prompt's kept completions. Its size varies: K × rounds.
   - **unsolved:** all rewards equal and below the threshold.
     - Without NGU: drop it (DAPO).
     - With NGU (Noukhovitch et al. 2026, arXiv 2609.13443): sample K more with probability `p`
       (`--grpo-ngu-p`), else give up. This gives a geometric number of rounds, mean K/(1-p) samples, capped
       at `--grpo-ngu-max-samples` (default 8K).
3. **Carry-over ("async-lite")**, `--grpo-ngu-rounds-per-collection R > 0`. A prompt that is still unsolved
   after R rounds in this collection moves to `agent._ngu_pending`, with its completions, the collection each
   was generated in, and its reward counts. The slot draws a fresh prompt instead, and the pending prompt is
   resumed first in the next collection.
   - Completions older than `--grpo-ngu-staleness` collections (default 1) leave the trainable group. Their
     rewards stay in the group baseline (`ngu_baseline_sum` / `ngu_baseline_count` on the emitted
     `RolloutGroup`).
   - Stale completions keep their own vLLM logprobs. The update's IS weight π_old/π_inference (truncated at
     `--rl-importance-sampling-truncation-coef`) is therefore the off-policy correction for them; π_old is
     the trainer's logprob at collection time, as for fresh samples.
   - R = 0 is the synchronous variant: the slot keeps sampling within the collection until the prompt is
     solved, given up, or capped.
4. **Fallback.** A slot draws at most `--grpo-dynamic-sampling-max-draws` prompts (default 4). If its last draw
   is not accepted, the slot emits that draw's last round anyway (`ngu_outcome="fallback"`; zero advantage
   when the rewards are equal), so the batch shape stays fixed. With carry-over, the last draw's prompt is
   still carried to the next collection.

**Cost: collection wall time.** Rounds within a slot are sequential.
- With carry-over, a slot runs at most `max_draws × R` rounds per collection.
- Without carry-over, up to `max_draws − 1 + max_samples/K`.
- The paper's Table 1: synchronous NGU (p 0.75) *underperforms* plain GRPO. Its benefit comes from
  asynchronous RL, which replaces quickly filtered easy prompts with fresh ones without waiting for the hard
  ones. Carry-over moves that reallocation to collection granularity at bounded latency.
- **Fully asynchronous rollouts** (generation overlapping training, in-flight weight updates): implemented
  since 2026-12-11 as `OELLM_RL_ASYNC_MAX_AHEAD`, see [`rl_validation.md`](rl_validation.md) §4.

**Advantage for NGU groups:** `--grpo-advantage-mode ngu_anchor` (§2).

**Batch assembly with variable group sizes needs no change.**
- `prepare_data_for_update` flattens groups to turns, pads to a multiple of DP × micro-batch with inert rows,
  and sets the per-step batch to `ratio × total turns`, where ratio = gbs / (prompts × K).
- Sequence packing then splits the bins by the same ratio. The number of optimizer steps per collection
  therefore stays `prompts × K / gbs`; a step just holds more samples when NGU grew the groups.

**Metrics** (wandb, plus one `RL collection <iter>: ...` log line per collection):

| group | metrics |
|---|---|
| prompts and samples | `ngu_prompts_drawn`, `ngu_prompts_resumed`, `ngu_samples_generated`, `ngu_samples_per_slot`, `ngu_mean_samples_per_prompt`, `ngu_max_samples_per_prompt` |
| outcomes | `ngu_give_up_rate`, `ngu_easy_rate`, `ngu_accept_rate`, `ngu_accepted_first_round_frac` |
| rounds to solve | `ngu_mean_accept_rounds`, `ngu_max_accept_rounds`, `ngu_solved_within_{1,2,4}_rounds`, histogram `ngu_accept_rounds_hist` |
| carry-over and staleness | `ngu_carried`, `ngu_pending_dropped`, `ngu_evicted_samples`, `ngu_stale_sample_fraction` |
| fallback | `ngu_fallback_groups`, `ngu_fallback_group_fraction` |
| group sizes | `mean_group_size`, `min_group_size`, `max_group_size`, histogram `group_size_hist` |

Per-env give-up and easy rates are logged as `<env>_ngu_give_up_rate` and `<env>_ngu_easy_rate`.

**Expected effect** (paper):
- more hard prompts with non-zero gradient early in training, fewer easy prompts late;
- pass@1 gains concentrated on the hardest problems;
- on Deepscaler / AIME + BRUMO: 24.8 → 26.1-26.5 average for p 0.5-0.875, compute-matched;
- on code with per-test rewards it unlocks fully solved problems that GRPO never reaches.

## 2. Advantages

`--grpo-advantage-mode`:
- `group_mean` (default): A_i = r_i − mean(r), over the trainable group.
- `ngu_anchor`, NGU "anchoring the positives":
  - baseline r̄ = (Σ trainable r + Σ evicted r) / (n + n_evicted);
  - positives (r_i > r̄) keep r_i − r̄;
  - the others are scaled by −Σ pos / Σ neg, so the group sums to zero.
  - For binary rewards each negative gets −(n₊/n₋)(1 − r̄), the paper's formula; the CPU test checks it on
    1 positive + 7 negatives + 8 evicted.
  - Partial rewards use the same rule. This is the natural generalisation; open-instruct anchors only the
    max-reward samples, which can flip signs.
  - Without evicted samples, `ngu_anchor` equals the centered group mean.

`--grpo-adv-std-norm` (default true, the original GRPO) divides by std(r) + 1e-4.
`--no-grpo-adv-std-norm` is Dr. GRPO (Liu et al. 2025, arXiv 2503.20783), which removes the difficulty bias
of std scaling. The NGU paper uses centered advantages too.

## 3. Length-aware rewards

`advantages.shape_group` runs per group, after collection and before advantages. NGU's easy / solved decisions
use the *raw* task reward.

| term | formula | flags (per-env override key) |
|---|---|---|
| DAPO overlong shaping (Yu et al. 2025, arXiv 2503.14476) | R_len = 0 if \|y\| ≤ L_max − L_cache; (L_max − L_cache − \|y\|)/L_cache in between; −1 beyond; × penalty, added to the reward | `--rl-overlong-buffer` L_cache (`overlong_buffer`), `--rl-overlong-max-tokens` L_max (default: each rollout's own budget seq − prompt), `--rl-overlong-penalty` |
| DAPO overlong filtering | truncated responses (final turn not ending in eod, or the agent's `rollout.truncated`) get advantage 0 | `--rl-overlong-filter` (`overlong_filter`) |
| Kimi k1.5 length reward (Kimi Team 2025, arXiv 2501.12599 §2.3.3) | λ_i = 0.5 − (len_i − min_len)/(max_len − min_len) within the group; correct (reward ≥ threshold): λ_i, incorrect: min(0, λ_i); 0 if all lengths are equal; × coef | `--rl-length-penalty-coef` (`length_penalty_coef`), threshold `--grpo-ngu-success-threshold` |
| L1-Exact token budget (Aggarwal & Welleck 2025, arXiv 2503.04697) | −α · \|len − target\|, target = `rollout.length_budget` (an agent may set it from the prompt) or `--rl-length-target` | `--rl-length-target-coef` α (`length_target_coef`), `--rl-length-target` |

**Details:**
- **Length** = generated tokens summed over turns, counting the eod that `vllm_remote` appends.
- **Multi-turn groups get no length terms** unless their env entry sets `reward_shaping: {multi_turn: true}`.
  Their length sums every turn and has no single budget.
- **Per-env overrides:** an entry of the `--langrl-env-config` yaml may carry
  `reward_shaping: {<key>: <value>, ...}`, keyed by its `agent_args.env_id`. Unknown keys are errors.
- **Metrics:** `mean_raw_reward`, `mean_shaped_reward`, `mean_response_length`, `truncated_fraction`,
  `mean_overlong_reward`, `mean_length_bonus`.
- **Not implemented:** no agent sets `length_budget` yet. That would be a change to `oellm_autoexp/rl/agents.py`
  (owned by the environments track): read a per-task budget field and put it on the rollout.

**Expected effect:**
- DAPO shaping: fewer runaway / truncated responses and a less noisy reward. DAPO's ablation: +5 AIME points
  from overlong filtering + shaping.
- Kimi: shorter correct answers at equal accuracy. Kimi warms it up after an initial phase, because applied
  from the start it slows learning.
- L1: response length follows the requested budget.

## 4. Loss aggregation

**What Megatron-RL did** (`--grpo-loss-aggregation legacy`, still the default): per-token losses averaged
within each micro-batch, then averaged over micro-batches and DP.
- Unpacked with micro-batch 1, this is a mean of per-sequence token means: GRPO's per-sequence length
  normalisation, which Dr. GRPO shows biases toward long wrong answers.
- Packed, it is a token mean per packing bin, which depends on how the sequences happened to be binned.

The new options are per-token weights (`advantages.loss_token_weights`) with per-collection constants:

| mode | weight of a loss token | literature |
|---|---|---|
| `token_mean` | 1 / (loss tokens of the collection / optimizer steps per pass) | DAPO token-level loss |
| `seq_mean_token_mean` | 1 / (n_i × sequences per step) | GRPO |
| `seq_sum_const` | 1 / (`--grpo-loss-const-length` (default seq_length) × sequences per step) | Dr. GRPO |

**How the weights reach the gradient.**
- `train_rl.loss_func` returns Σ w·ℓ × DP × micro-batches with a token count of 1. Megatron's per-micro-batch
  mean and DP average then cancel exactly that factor (checked in a CPU test that simulates the schedule).
- `--calculate-per-token-loss` is deliberately not used: it would also rescale the MoE aux loss (by 1/tokens
  instead of 1/micro-batches).
- The constant is per collection, not per step. Steps of one collection differ by their token share, which
  keeps the per-token weight constant within a collection.
- Requires context parallel 1.

## 5. Other improvements checked

| item | status |
|---|---|
| clip-higher (DAPO asymmetric clip) | existed: `--grpo-clamp-eps-lower/upper` (config 0.2 / 0.28) |
| truncated IS correction vs the inference engine | existed (`--rl-inference-logprobs-is-correction`, `--rl-importance-sampling-truncation-coef`); now also logs `is_weight_truncated_fraction` (share of generated tokens whose π_old/π_inf exceeds the cap) next to the existing min / mean / max π_old/π_inf |
| entropy / clip-ratio logging | existed: `rl/entropy_term` (sampled-token −p log p, a proxy), `rl/truncated_from_above/below` (PPO clip fractions), `rl/pi_over_pi_old` |
| Dr. GRPO std normalization off | new: `--no-grpo-adv-std-norm` |
| DAPO dynamic sampling | new (was an assertion, see bugs) |
| semantic-diversity bonus | **not implemented, future work.** A group-level bonus for distinct final answers / reasoning would need an embedding model in the reward path, either on the trainer's rank 0 or as a service next to the vLLM servers. Cheapest first version: exact-match diversity of the extracted final answer among *incorrect* completions (no model). Its value is unclear next to NGU, which already pushes compute to hard prompts. |

## 6. Defaults in `rl_ambitious_mn5.yaml`

| setting | value | why |
|---|---|---|
| `grpo_filter_groups_with_same_reward` | true | DAPO dynamic sampling, now functional |
| `grpo_ngu_p` | 0.5 | Conservative: an all-failed prompt costs 2 rounds on average. The paper's Deepscaler gains are flat over p 0.5-0.875; a low p limits latency and staleness. |
| `grpo_ngu_max_samples` | 32 (4 K) | caps a hopeless prompt |
| `grpo_ngu_rounds_per_collection` | 1 | async-lite; the paper's sync NGU underperforms GRPO |
| `grpo_ngu_staleness` | 1 collection | = 4 optimizer steps at 128 × 8 / gbs 256, the paper's best T = 4 |
| `grpo_dynamic_sampling_max_draws` | 3 | at most 3 sequential rounds per collection |
| `grpo_advantage_mode` | ngu_anchor | uses evicted samples in the baseline (paper Fig. 6 / 12) |
| `grpo_adv_std_norm` | false | Dr. GRPO, as in the NGU paper |
| `grpo_loss_aggregation` | token_mean | DAPO; removes the per-sequence length bias and the dependence on packing |
| `rl_overlong_buffer` / `rl_overlong_max_tokens` | 2048 / `aux.max_new_tokens` (12288) | DAPO ratio (4096 / 20480 ≈ 20 %); turns the intended 12k cap into a soft one (the hard cap is seq − prompt) |
| `rl_overlong_filter` | false | DAPO's final recipe shapes rather than filters |
| `rl_length_penalty_coef` | 0 | Kimi applies it only after a warm-up; try 0.05-0.1 as an arm once accuracy has moved |

**Open decisions:**
- The learning rate (8.5e-6) was set before centered advantages. Advantages are now ≤ 1 in magnitude instead of
  ~1-3 with std scaling, so the effective step is smaller.
- Re-check `rl/pi_over_pi_old` and the gradient norm in the first iterations; consider raising lr ×1.5-2.

## 8. Routing replay with threshold compression (phase 2)

**Problem.** The trainer recomputes π_old with its own MoE router. Where vLLM and Megatron rank two experts
differently (near-tied selection scores, different kernels), the trainer scores experts the rollout never
used. This inflates the π_old / π_inference mismatch, which the IS correction then has to absorb.

**Mechanism.**

| step | where |
|---|---|
| vLLM records the routed experts (`--enable-return-routed-experts`, the stock capture covers OellmMoE's custom router) | vLLM `fused_moe/routed_experts_capturer.py` |
| threshold mode: only (token, layer) pairs whose selection margin (k-th selected minus best unselected score, `sigmoid(logit) + bias`) is below τ; other rows become sentinels, and the response carries sparse int32 rows `(position, layer, experts)` | vLLM `model_executor/layers/oellm_routing_replay.py`, hooks in `OellmMoE._route` / `.forward`, `serving.py` |
| decode dense or sparse rows per completion; merged across generation segments (each token from the segment that generated it) | Megatron `rl/inference/vllm_remote.py` (`decode_routed_experts`, `merge_routed_segments`) |
| per-turn rows on the rollout (`TokenRollout.routed_experts`) | `reward_only_agent.py`, `oellm_autoexp/rl/episode.py` |
| before each packed bin's old-logprob and training forward: `{layer_number: ids [tokens, k]}`; engine layer l → Megatron layer_number l + 1 (one HF layer per pattern symbol) | `rl_utils.build_replay_targets`, `set_routing_replay_for_bin` |
| the router uses the forced ids where given and its own top-k elsewhere. The weights are its own differentiable scores at the chosen experts, renormalised. Activation recompute in the backward pass sees the same targets (PP 1). | Megatron `core/transformer/moe/rl_routing_replay.py`, `TopKRouter.routing` |

**Settings.**

| | setting |
|---|---|
| server | `OELLM_ROUTING_REPLAY=off\|full\|threshold` and `OELLM_ROUTING_REPLAY_TAU` (`vllm_server.sh` adds the capture flag) |
| trainer | `--rl-routing-replay on`, `--rl-routing-replay-tau` (statistics), `--rl-routing-replay-compare` (diagnostic: an extra π_old forward without replay) |
| config | `aux.routing_replay` (default `off`), `aux.replay_tau` (0.02) |
| requirements | sequence packing; PP 1, CP 1, no SP; no fused router top-k; the expert-bias router (quantile balancing is refused) |

**Metrics.**

| metric | meaning |
|---|---|
| `replay_forced_fraction` | share of routed (token, layer) pairs that are forced |
| `replay_flip_rate` | forced pairs whose trainer top-k differed |
| `replay_flip_above_tau_rate` | flips where the trainer's own margin ≥ τ: in full mode, the choices threshold mode would leave unfixed |
| `replay_flip_margin_p50/p99/max` | the trainer's own margin at flipped pairs; this is the τ calibration |
| `mean_abs_logprob_diff` vs `noreplay_mean_abs_logprob_diff` | \|log π_old − log π_inf\| with / without replay |

**GPU result** (tiny model, alogin2, 2026-12-10, `rlimp_1210_0958`, 2 collections each, `GPU_TESTS PASS`):

| server mode | forced fraction | flips | \|logp_old − logp_inf\| without → with replay |
|---|---|---|---|
| full | 0.9995 | 2.96 % of pairs | 0.01312 → 0.01141, 0.01282 → 0.01123 (−13 %) |
| threshold τ 0.02 | 0.455 | 6.5 % of forced pairs = the same absolute flips; 0 above τ | 0.01312 → 0.01141, 0.01294 → 0.01129 |

- Flip margins: p50 0.0015, p99 0.0089, max 0.0148. τ = 0.02 therefore captures every flip with less than
  half the entries; **default τ = 0.02**.
- The remaining mismatch (0.011) is kernel numerics, not routing.
- The random tiny router has small margins, so 45 % of pairs are recorded. A trained 84B router should need
  far fewer.
- **Re-measure on the 84B:** one collection with `full` + `--rl-routing-replay-compare`, then set τ just
  above `replay_flip_margin_max`.
- Not tested: DP4 × EP servers (the capture's DP/EP row layouts are vLLM's stock logic) and the transport
  size at 16k tokens.
- Unit tests: `tests/unit_tests/transformer/moe/test_rl_routing_replay.py` (forced rows, own weights, flip
  statistics, own choice replayed = unchanged); written, but not yet run (see §7). CPU tests (margin,
  sentinel capture, sparse rows, decode, packed targets) are in `test_rl_algorithms.py`.

## 9. Async-lite collections: segments, deadline, marker-gated abort (phase 2)

**Segmented generation** (`--rl-generation-segment-tokens S`):
- `vllm_remote` generates S tokens per request and re-sends prompt + partial tokens for the next segment.
- `policy_epoch` records (generated-token index, weight epoch) per segment, so a completion continued after a
  weight push carries its earlier tokens' older logprobs. The per-token IS weight π_old/π_inf is then the
  correction.
- Cost: one prefill per segment (no prefix caching assumed for the hybrid model). Use S ≥ 1-2k on the 84B.

**Deadline** (CoPRIS, arXiv 2511.05589), `--rl-collection-deadline-frac f`:
- Once a fraction f of the collection's groups are complete, in-flight completions stop at their next segment
  boundary (`finish_reason="deadline"`).
- Without carry, cut completions are masked: they are dropped from their group, with no penalty.
- With `--rl-deadline-carry` (single-turn agents with the default episode), the slot emits nothing. Its
  prompt, the round's finished rollouts and the cut episodes go to the agent's pending queue. The next
  collection continues the cut completions (`InferenceRequest.resume_from`) and then classifies the round.
- Carried completions older than `--rl-deadline-max-staleness` collections are dropped.
- Requires adaptive sampling (any of its options turns it on) and segments.

**Deadline per environment: multi-turn episodes** (2026-12-16; Megatron `076be9288`, autoexp `0f37db18`).
Before, only single-turn episodes could be resumed. A deadline therefore masked every cut tool episode, and a
deadline run admitted almost only math groups (`rlval_1212a`, [`rl_validation.md`](rl_validation.md) §2).
Each environment now sets how its episodes meet the deadline: `deadline` in its `agent_args` in the env yaml
(`OellmToolUseAgent`; default `resume`):

| mode | what happens to a cut episode |
|---|---|
| `resume` | The episode is carried, like a single-turn completion (needs `--rl-deadline-carry`). Its state is kept: conversation so far, completed turns with token ids / logprobs / `policy_epoch`, the cut turn's partial response, turn index, token budgets, prefix-cache affinity key, tool context (call log, mock-API state) and the workspace. A remote workspace is pinned on the sandbox server for `deadline_keep_s` (default 3600 s, capped at 6 h) past its idle TTL; a local one stays on disk. The next collection continues the episode where it stopped (`resume_episode=`): the partial turn via `resume_from`, or the next turn if the cut came between turns. |
| `exempt` | Requests carry `ignore_deadline`: the episode is never cut and the collection waits for it. Tasks with MCP servers or a browser are always exempt in `resume` mode (their external sessions do not survive a collection boundary). |
| `mask` | The old behaviour: the cut episode is dropped, and its workspace is freed at once. |

Details:
- **Where the cut lands.** A turn cut mid-generation (`finish_reason="deadline"`) is continued. A deadline
  reached while tools run stops the episode before its next turn (`deadline_passed()`), so no new turn starts
  after the deadline.
- **Staleness.** An episode cut again after its resume is carried once more while it is at most
  `deadline_max_staleness` collections old: per environment, default `--rl-deadline-max-staleness`. The tool
  env yamls set 2. Otherwise it is masked. Single-turn behaviour is unchanged (staleness 1: cut again = masked).
- **IS correction.** Turns generated under older weights keep their logprobs, and `policy_epoch` records the
  epoch per segment and turn. The per-token π_old/π_inf weight corrects them, as for single-turn carry.
- **Freeing state.** Cut episodes that will not be continued are handed to `agent.release_cut_episode`:
  masked, too stale, or with their prompt dropped from the pending queue. This deletes the remote workspace or
  the local directory. Leftovers expire with the pin TTL.
- **Failures.** A workspace that is gone at the resume (sandbox server restarted, TTL expired, unknown
  endpoint) is an infrastructure error. The rollout is dropped, never scored 0.
- **Checkpoints.** The carried episodes are part of the RL checkpoint state (`rl_state.pkl`). A restored run
  continues them if their workspaces still exist: remote ones within the pin TTL, local ones on the same node.
- **Evaluation.** The deadline flag of the last collection is reset before RL evaluation (sync mode), so it no
  longer cuts evaluation completions.

**Admitted-group mix** (`megatron/rl/mix_guard.py`):
- Logged per collection:
  - `<env>_group_share`: the environment's share of the groups admitted to the batch (non-empty, not only
    infra errors);
  - `<env>_group_share_target`: its WeightedMultiTask weight;
  - `<env>_group_share_window`: the share over the last `OELLM_RL_MIX_GUARD_WINDOW` (8) collections;
  - `group_mix_max_dev` and `groups_admitted`.
- **Guard.** It logs a warning and sets `group_mix_guard_warn=1` when all of these hold over the window:
  - a deadline cut happened;
  - the window holds at least 32 groups;
  - an environment's share differs from its target by more than `OELLM_RL_MIX_GUARD_TOL`, in absolute share
    units (default 0.10 = 10 percentage points; 0 turns it off).

**Tests (CPU, 2026-12-16).**
- `tests/unit/rl/test_deadline_resume.py`: 11 passed. A math agent + a tool agent under WeightedMultiTask, a
  fake ChatML interface with the vLLM deadline surface (the math slots trigger the cut while the tool turns are
  mid-generation), and the sandbox service in a thread. Checked:
  - `resume`: the tool episodes are carried and finish in the next collection (reward 1). The cut turn
    holds epochs [(0, 0), (k, 1)], and its logprobs are contiguous across the cut;
  - the same through an `rl_state` pickle round trip into fresh agents (identical digest);
  - remote workspaces pinned (a GC with TTL 0 removes none), resumed, then deleted;
  - a lost remote workspace becomes 4 dropped infra errors; `release_cut_episode` frees the pinned
    workspaces;
  - `exempt` is never cut; `mask` drops the cut episodes and leaves no workspace;
  - a cut between turns resumes to rollout fields identical to an uninterrupted episode.
- Megatron `test_rl_algorithms.py`, 8 new tests:
  - multi-turn resume as a whole;
  - re-carry within a per-agent staleness;
  - masked + released beyond it, and without carry;
  - `ignore_deadline` on segmented vLLM generation;
  - mix-guard target / shares / window / warning.
- The full suites:
  - Megatron `tests/unit_tests/rl`: 172 passed; the 4 known failures + 1 error (local NCCL / NVML);
  - `tests/unit/rl`: 247 passed, 12 skipped.
- **No GPU run.** The end-to-end check on vLLM is the trained-model canary, as a pool run. Until then this path
  is tested only against the mocks above.

**Marker-gated abort** (DUET, arXiv 2605.08441):
- `--rl-abort-after-tokens N` stops a completion that still shows no answer marker (`--rl-abort-markers`,
  default `</think>` and `\boxed`) after N tokens.
- `--rl-abort-trailing-tokens M` stops M tokens after the first marker.
- Aborted rollouts carry `truncated=True` and train as truncated negatives; the overlong filter masks them
  if enabled.

**Caveat, Budget Internalization (arXiv 2611.26172).** A fixed generation cap, abort threshold or deadline is
learned as a budget and suppresses test-time scaling. Keep caps at or above the evaluation budget, or raise
them on a curriculum. The deadline only masks or carries; it does not penalise.

**GPU result** (tiny model, alogin2, `rlimp_1210_1019`, mode `async`, 3 collections, `RL_TRAIN PASS async`):
- Settings: 64-token segments, deadline at 75 % of groups with carry, abort after 160 tokens, dynamic sampling.
- Collection 0: 4 samples cut at the deadline, prompt carried, 7 groups emitted.
- Collection 1: the 4 cut samples resumed and the group accepted (`deadline_resumed_samples=4`).
- Collection 2: cut and carried again.
- Every collection: batch shapes OK, `pi_over_pi_old` 1.00003.

**Defaults:** all off. Full asynchronous rollouts: [`rl_validation.md`](rl_validation.md) §4.

## 10. RLTL;DR (arXiv 2609.37633, phase 2)

`--rl-tldr` (needs the vLLM backend and sequence packing; single-turn agents with the default episode, so
multi-turn tool agents keep plain sampling).

**Sampling** (`adaptive_sampling._fill_slot_tldr`):
- K = `grpo_group_size` sequential attempts per task.
- After a failed attempt, the policy itself writes an insight in a separate generation with the paper's
  verifier prompt (summary → feedback → wrong step → corrected step → JSON TL;DR), budget
  `--rl-tldr-insight-tokens` 4096. Only the one-sentence `hint` is kept.
- Later attempts see all insights as extra user messages ("==> A previous Attempt i on this same task FAILED
  the verifier. <==\nHint on what went wrong: …") while the task's running success rate is
  ≤ `--rl-tldr-success-cap` (0.5).
- The K attempts form one GRPO group.

**Insight SFT loss:**
- One SFT sample per group: the task (chat template), then one hint message per insight. Its mask marks
  exactly the insight tokens (built from separately tokenized pieces, `VLLMRemote.insight_sft_sample`).
- The sample carries `sft_weight` = λ (`--rl-tldr-sft-weight` 0.5) and is kept out of every GRPO group.
- `train_rl` replaces the GRPO token loss with −λ·log π on its insight tokens. This is the paper's
  L_GRPO + λ·L_SFT on π(f₁…f_I | g).

**Other details:**
- Positive-ratio filtering (`--grpo-positive-ratio-filter 0.75`): randomly chosen negative advantages are
  zeroed until 75 % of the nonzero ones are positive.
- Evaluation never shows insights (the evaluation path is unchanged).
- Verifier feedback without ground truth: `oellm_autoexp/rl/rewards.verifier_feedback` adds `info.feedback`
  ("The final answer X is wrong.", "No final answer was given in \boxed{}.", test stderr, failed workspace
  checks, …). `OellmVerifiableAgent` puts it on `rollout.verifier_info`.
- SFTL;DR: `--rl-tldr-export <jsonl>` appends each collection's (task messages, insights) pairs on rank 0,
  as SFT data for `build_sft_jsonl.py` (prompt = task, target = the insights).
- Known gap: the SFT rows' missing engine logprobs enter the π_old / π_inf mismatch statistics as zeros
  (statistics only, not the loss).

**GPU result** (`rlimp_1210_1054`, mode `tldr`, 2 collections, `RL_TRAIN PASS tldr`):
- 22 / 27 insights, conditioned attempts 20 / 23, 8 SFT samples per collection (batch 32 + 8 rows);
  `pi_over_pi_old` 1.00002, grad norm 0.47.
- The untrained model writes no parseable JSON, so `MEGATRON_RL_TLDR_TEST_INSIGHT` (test only) stands in for
  the hint text.
- The insight generation call, hint conditioning, the SFT rows and their loss ran end to end. Learning value is
  untested (that needs a real policy).

## 11. Infrastructure errors, per-task budgets, offline web (phase 2)

- **Infrastructure errors.** An episode whose sandbox failed (`info.infra_error`, e.g. a lost sandbox
  server, or `SandboxServiceUnavailable` in a verifier) gets `rollout.infra_error`. Megatron-RL drops it
  from the GRPO group and from NGU's counts instead of training a 0 reward. Logged as `infra_error_samples`.
- **Per-task token budget.** The task field `length_budget` / `token_budget` becomes `rollout.length_budget`,
  used by the L1 penalty (`--rl-length-target-coef`).
- **Offline web on the rollout nodes.** `aux.web_store` (default `""`, off) → `RL_WEB_STORE`. Before the
  sandbox service, `rl_node.sh` stages and serves the store and fails the step if that fails.
  `RL_SANDBOX_CONFIG` defaults to `netem env --proxy http://127.0.0.1:8765 --dir /tmp/oellm_rl_web/netem_ca
  --compact --assume-files`. Checked on alogin2 with the `netem_test` store: staged in 1 s, service healthy
  (161,735 pages), sandbox config with proxy + CA bundle. See
  [`network_emulation.md`](network_emulation.md).

## 7. Tests

**CPU** (`~/.miniconda3/envs/oellm/bin/python -m pytest submodules/Megatron-LM/tests/unit_tests/rl/test_rl_algorithms.py`),
41 tests:

| area | what is checked |
|---|---|
| advantages | `group_mean` equals the legacy GRPO function; Dr. GRPO; `ngu_anchor` binary formula, partial rewards, no extras = centered, no negatives unchanged; variable group sizes with multi-turn repetition and the overlong zero mask |
| shaping | DAPO overlong at the boundaries; Kimi λ (correct / incorrect / equal lengths); L1; composition; fixed `L_max`; per-env override validation; multi-turn groups skip length terms |
| loss aggregation | the three modes reproduce the global token mean / mean of sequence means / Dr. GRPO constant through a simulation of Megatron's schedule (micro-batches, packed bins, DP scaling) |
| adaptive sampling (mock agent) | dynamic sampling replaces easy and all-failed groups; the plain filter flag routes there; NGU resamples a hard prompt until solved (group = 3 rounds); cap and give-up; p = 0 is DAPO; the seeded give-up coin is reproducible and geometric (mean K/(1-p) within 10 %); fallback; carry-over across 3 collections with staleness eviction into the baseline; bounded rounds with carry-over; WeightedMultiTask forwarding; streaming rejected |
| wiring | `compute_group_stats` with NGU metadata + shaping + per-env override; env-yaml `reward_shaping`; flags → configs; the agent persists across collections |

Existing suites with these changes:
- Megatron `tests/unit_tests/rl` (oellm env + pytest-asyncio): 145 passed. 4 failures + 1 error are
  environmental / pre-existing: local NCCL / NVML, Triton compiler, and a stale `SimpleNamespace` lacking
  `rl_inference_backend`.
- `tests/unit/rl` + `tests/unit/rl_vllm`: 161 passed, 7 skipped. One vLLM round-trip test fails only in the base
  env (no fastapi); it passes in the oellm env.
- `tests/unit/test_megatron_mirror.py`: passed.

**GPU** (MN5 alogin2, GPUs 2-3 under flock, from snapshot `autoexp_rlimp`):

```
GPU_TESTS_ALLOW_BUSY=1 GPU_TESTS_FOREGROUND=1 RL_MODES="nccl ngu" RL_TRAIN_GPUS=2,3 RL_SERVER_GPUS=3 RL_SERVER_DP=1 \
  bash scripts/posttrain/gpu_tests/login_node.sh <workdir> rl
```

The command is wrapped in `flock` on gpu2.lock and gpu3.lock; the trainer (DP2 + EP2) and the vLLM server
share GPU 3.

Mode `ngu` runs the tiny model with:
- 4 collections of 8 prompts × 4;
- NGU p 0.75, cap 16, one round per collection, staleness 1;
- `ngu_anchor` without std normalization, `token_mean`, sequence packing, IS truncation 2;
- the env yaml's overlong shaping (buffer 256, no filter) and Kimi reward 0.1;
- rewards from the test-only `hash_coin` verifier (a pseudo-random 0/1 reward at rate 0.25 that gives a random
  model mixed, all-failed and all-solved groups).

**Results (2026-12-10, `GPU_TESTS PASS`):**

| run | outcome |
|---|---|
| `rlimp_1210_0832` | `RL_TRAIN PASS nccl` (3 pushes; the unchanged baseline path with the persistent agent, `pi_over_pi_old` 0.99998-1.000005); `RL_TRAIN PASS ngu` (4 pushes); `RL_NGU PASS`. This run still had the overlong filter on. The untrained model truncates ~97-100 % of its completions, so the filter zeroed nearly every advantage (grad norm 0.000 after step 1). Hence the second run without the filter. |
| `rlimp_1210_0852` (ngu only, snapshot Megatron b04957ce7) | `RL_TRAIN PASS ngu (4 pushes)`, `RL_NGU PASS (4 collections)` |

Per collection of the second run:

| collection | samples (global batch) | mean / max group size | NGU | raw → shaped reward | `pi_over_pi_old` | grad norm |
|---|---|---|---|---|---|---|
| 0 | 32 | 4 / 4 | 4 prompts carried | 0.25 → -0.72 | 1.000029 | 0.231 |
| 1 | 48 | 6 / 8 | 4 resumed, stale fraction 0.33, mean accept rounds 1.5 | 0.19 → -0.80 | 1.000034 | 0.169 |
| 2 | 40 | 5 / 8 | stale fraction 0.20 | 0.28 → -0.73 | 1.000034 | 0.207 |
| 3 | 40 | 5 / 8 | stale fraction 0.20 | 0.30 → -0.70 | 1.000026 | 0.208 |

What this shows:
- Variable group sizes go through sequence packing and the per-collection micro-batch reconfiguration
  (22 microbatches instead of 16 when the batch grew).
- The carried-over stale completions train with their own vLLM logprobs: the IS weight is never truncated
  (`is_weight_truncated_fraction` 0).
- `token_mean` gives finite, non-zero gradients.
- The overlong term dominates the shaped reward here, because almost every completion of the random model
  is truncated.

**Not covered by the GPU test:**
- `seq_mean_token_mean` / `seq_sum_const` (CPU only);
- synchronous NGU without carry-over;
- the 84B model;
- a learning signal: rewards are random.
