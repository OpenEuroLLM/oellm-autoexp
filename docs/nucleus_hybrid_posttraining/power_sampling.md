# Power sampling ("Reasoning with Sampling")

Karan & Du, *Reasoning with Sampling: Your Base Model is Smarter Than You Think*
([arXiv 2510.14901](https://arxiv.org/abs/2510.14901), code
[aakaran/reasoning-with-sampling](https://github.com/aakaran/reasoning-with-sampling)).
The paper samples from p(x)^α with block-wise Metropolis-Hastings (MH). It uses no training, no verifier and no
reward. On MATH500 this matches most of the gain that GRPO gets.

| | MATH500 | Base (T = 1) | Low temperature (T = 1/α) | Power sampling | GRPO |
|---|---|---|---|---|---|
| Qwen2.5-Math-7B (paper) | single shot | 0.496 | 0.690 | 0.748 | 0.785 |
| Qwen2.5-7B (paper) | single shot | 0.498 | 0.628 | 0.706 | 0.740 |

## Method

- **Target.** π(x) ∝ p(x)^α over completions x of a prompt, where p is the base model at T = 1. The paper uses
  α = 4 for math, and α ≥ 2 is robust. This is *not* low-temperature sampling. Low temperature sharpens each
  next-token distribution on its own. p^α sharpens whole sequences, so it prefers tokens that lead to
  high-likelihood futures (the paper's "pivotal token" argument).
- **Proposal.** Choose t uniformly among the generated positions, keep x[:t], and resample x[t:] from the base
  model at T = 1/α until EOS or the length cap.
- **Acceptance.** The shared prefix cancels, which gives

  log A = α·(Σ log p(x'[t:]) − Σ log p(x[t:])) + (Σ log q(x[t:]) − Σ log q(x'[t:])) + log n(x) − log n(x')

  where q is the per-token probability at T = 1/α, normalised at that temperature, and n(x) is the number of
  generated tokens of x. The last term corrects for choosing t uniformly from a state-dependent range.
- **Blocks.** Generation proceeds in blocks of B = T_max/16 tokens (192 for T_max = 3072). Block k first
  extends x by up to B proposal tokens. It then runs N_MCMC = 10 MH steps that target p^α restricted to at
  most kB generated tokens, with t ranging over the whole generated part. Sampling stops after the first block
  whose final state contains EOS.
- **Cost.** On average a proposal at block k resamples n_k/2 tokens, where n_k ≤ kB is the current length.
  An output of T tokens costs N_MCMC·Σ_k n_k/2 + T sampled tokens. The paper approximates this as
  N_MCMC·T²/(4B) and quotes **8.84×** standard sampling for T = 679, B = 192. The block sum is larger, because
  blocks are discrete and the last one is counted whole: 14.5× at T = 679, 23.9× at T = 1500 and 43.5× when the
  cap is reached (T = 3072) (`power.expected_tokens`). Proposals that stop at EOS early make it cheaper again.
  The measured numbers are below.

### Deviations of the reference implementation (we fixed both)

`power_samp_utils.mcmc_power_samp` in the reference repo has two differences from the ratio above:

1. When the proposal ends earlier than the current state (EOS), the ratio uses only the first len(x') − t
   tokens of the current suffix (`log_probs_norm[idx-c:s-c]`).
2. It drops the n(x)/n(x') position-choice factor.

Both only matter when the two lengths differ, but then the chain no longer leaves p^α invariant. On the toy
model (31 completions of at most 4 tokens, α = 2) our ratio reaches a total-variation distance of 0.001–0.003
from the exact p^α. The reference ratio reaches 0.02–0.17 (`tests/unit/sampling/test_power.py`).
`PowerConfig(reference_compat=True)` reproduces the reference ratio. Two smaller points:

- The reference prompt string is never `.format()`ed, so it literally ends in `\boxed{{}}.`. Ours ends in
  `\boxed{}.`.
- Its HF `generate` calls fall back to transformers' default `top_k=50` for every method. Ours sample from the
  full distribution (top_k = −1).

## Implementation

| File | Contents |
|---|---|
| `oellm_autoexp/sampling/power.py` | `PowerConfig`, `power_sample` (Algorithm 1), `log_accept_ratio`, `run_chains`, `expected_tokens` |
| `oellm_autoexp/sampling/hf_backend.py` | HF transformers backend: concurrent chains share one batch (left padding, one prefill, KV-cached decode with per-row caps / EOS); log p and log q come from the same logits, so they are exact |
| `oellm_autoexp/sampling/openai_backend.py` | vLLM `/v1/completions` backend (async httpx; token-id prompts; `return_tokens_as_token_ids`) |
| `oellm_autoexp/sampling/toy.py` | toy model with exactly known distributions (tests) |
| `scripts/posttrain/sampling/power_sample_math.py` | MATH-style evaluation: greedy / T = 1 / T = 1/α / power, resumable JSONL, time-limited chunks |
| `scripts/posttrain/sampling/summarize_power_math.py` | accuracy, pass@k, maj@k, token cost, equal-budget comparison |
| `scripts/posttrain/sampling/prefix_cache_probe.py` | prefix-cache hits and exactness of the reuse, for the requests one MH step makes |
| `scripts/posttrain/sampling/login_power_check.sh` | MN5 login-node plumbing check on a tiny `oellm_ambitious` export |
| `scripts/posttrain/sampling/run_power_84b.sh` | the 84B run on one node (not submitted) |
| `tests/unit/sampling/` | 18 CPU tests (toy stationary distribution, ratio terms, blocks, bookkeeping, resume, HF backend on a tiny random Qwen2, vLLM response parsing / normaliser) |

The backend interface is a single method: `async sample(prefix_ids, max_new_tokens, temperature) -> Segment`,
which returns tokens, log p at T = 1, log q at T, and whether the segment ended with EOS. Every chain is a
coroutine, so hundreds of chains keep one vLLM server (or one HF batch) busy.

**Getting both log p and log q from vLLM.** vLLM returns logprobs per `logprobs_mode`, a server setting whose
default is `raw_logprobs`: the T = 1 log-probabilities before any processing. We sample at T = 1/α with
top_p = 1 and top_k = −1, and request `logprobs = 20`. That gives the exact raw log p of every sampled token
plus the raw top-20. The T = 1/α normaliser is Z = Σ_v p_v^α. The top-K (plus the sampled token) give a lower
bound S. The tail adds at most R·p_min^(α−1), where R is the probability mass outside the top-K and p_min is the
smallest returned probability. We use the midpoint, so the error is at most half that bound. The bound is
tracked per run (`max_logz_gap`); at α = 4 it stays below 1e-3 in the tests. This needs one request per
proposal, no second scoring pass and no special server.

The alternative is a server started with `--logprobs-mode processed_logprobs`, which returns the exact log q
of the sampled tokens, plus a `prompt_logprobs` re-score of every proposal for log p. It needs a dedicated
server and costs one extra prefill per proposal. We do not use it.

**Prefix reuse.** On a transformer, vLLM's automatic prefix caching serves the shared x[:t] from cache in full
blocks of 16 tokens, so a proposal costs only its own decode tokens. The HF backend recomputes the prefix in
one batched prefill per call. That prefill is small next to the per-token decode forwards, so cross-call KV
reuse would not pay for its bookkeeping there.

## Results

### Toy model (exactness, CPU)

| | TV distance from the exact p^α |
|---|---|
| Our ratio (60k MH steps, 4 model / α settings) | < 0.015 asserted; 0.001–0.003 measured |
| Reference ratio | 0.02–0.17 |

### Qwen2.5-Math-1.5B, MATH500 subset (local RTX 3090 Ti, vLLM 0.21 backend)

**Setup.** Base model, the reference repo's plain-text prompt, the first 100 MATH500 problems (reference
`MATH500.json`), T_max = 3072, α = 4, B = 192, N_MCMC = 10. vLLM 0.21 runs with automatic prefix caching and
`VLLM_USE_FLASHINFER_SAMPLER=0` (plain torch sampling). Grading uses `oellm_autoexp/rl/rewards/math_verifier`
(last `\boxed{}`; the sympy fallback, since math_verify is not installed). One run, 2 × ~16 min of local GPU
time (all methods together, 256 concurrent requests).

| Method | Samples / problem | Accuracy | pass@2 | pass@4 | pass@8 | maj@4 | maj@8 | Output tokens | Sampled tokens / sample |
|---|---|---|---|---|---|---|---|---|---|
| Greedy | 1 | 0.640 | – | – | – | – | – | 562 | 562 |
| T = 1/α = 0.25 | 8 | 0.618 | 0.717 | 0.778 | 0.820 | 0.709 | 0.746 | 540 | 540 |
| T = 1 | 8 | 0.551 | 0.696 | 0.792 | 0.850 | 0.694 | 0.765 | 615 | 615 |
| **Power sampling** | 4 | **0.685** | 0.767 | 0.820 | – | 0.738 | – | 486 | **7953** |

**Paired accuracy differences** (power minus method, per-problem means, ± paired standard error over 100
problems):

| vs | Difference |
|---|---|
| Greedy | +0.045 ± 0.031 |
| T = 0.25 | +0.068 ± 0.020 |
| T = 1 | +0.134 ± 0.027 |

**Other measurements.**

- **Acceptance.** 0.557 of MH proposals were accepted. Power outputs average 3.2 blocks and have the highest
  likelihood: mean log p per token −0.055, against −0.061 for greedy, −0.069 at T = 0.25 and −0.27 at T = 1.
- **Cost.** 7953 sampled tokens per power sample: **12.9×** a T = 1 sample, 14.7× a T = 0.25 sample, and
  16.4× its own output length. That fits the block-sum estimate of ~15× at this length. The paper's 8.84×
  undercounts (see Method).
- **Latency.** A chain's wall time under 256-way concurrency was 255 s at the median, 440 s at p90 and
  1020 s at most.
- **Normaliser.** The bound on the error of the vLLM normaliser stayed ≤ 3.9e-4 nats per token for the
  T = 1/α proposals.
- **Backend check.** vLLM (bf16) against HF (fp32, CPU) on the same sampled tokens: |Δlog p| mean 0.005
  (max 0.05) per token; |Δlog q| at T = 0.25 mean 0.005; the top-20 normaliser gap bound was 3e-8.

**Reading.**

- **Single sample.** The paper's effect reproduces at 1.5B: power sampling beats low temperature by
  +6.8 points (3.4 standard errors) and T = 1 by +13.4. It also beats greedy, though less clearly
  (+4.5 ± 3.1).
- **Equal budget.** One power sample costs about 13 T = 1 samples. Our 8 samples per problem already beat it:
  maj@8 at T = 1 is 0.765 and at T = 0.25 is 0.746, against 0.685 for power sampling. With a verifier, best-of-8
  reaches 0.850. **Majority voting or best-of-n is better than power sampling at equal tokens on verifiable
  math.**
- **Where it wins.** Power sampling wins when only one answer can be emitted and no voting or verifier is
  possible: single-shot, free-form, long-form or agentic outputs, where majority voting is not defined. There
  it is the strongest training-free decoding we have.
- **pass@k.** Power sampling's pass@k stays above the per-sample baselines (pass@4: 0.820, against 0.792 at
  T = 1 and 0.778 at T = 0.25), so it does not collapse diversity the way RL does. Per token, though, it is
  far worse than pass@k from cheap samples.

## Our model (oellm_ambitious, vLLM fork)

Plumbing check on an MN5 login GPU (alogin2, H100), with a tiny random `oellm_ambitious` export (CKDA, MoE,
Engram, mHC, V layers; vocabulary 1024, so prompt ids are taken mod 1024). The script is
`scripts/posttrain/sampling/login_power_check.sh`; the run is in
`/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/power_sampling/run6`.

- **The OpenAI backend works on the fork.** `power_sample_math.py` on 3 MATH500 problems (greedy, T = 1 ×2,
  T = 1/α ×2, power ×2; 128 tokens, B = 32, N_MCMC = 3) wrote 21 rows from 99 requests in 4.5 s. The EOS
  token comes back with its logprob.
- **Do not enable prefix caching for the hybrid.** The vLLM model's docstring says "no prefix caching", and it
  is off unless `--enable-prefix-caching` is passed. When it is passed, the server starts and reports cache
  hits at block granularity (432 of 878, 864 of 1317 and 1440 of 1668 prompt tokens), but the reuse is not
  exact:

  | Server | Same request twice (cold, then warm) | Greedy proposal at t = 1668 vs the original continuation |
  |---|---|---|
  | Prefix caching off | identical, 64/64 tokens, max \|Δlog p\| 0.0000 | max \|Δlog p\| 0.15 (prefill vs decode kernels) |
  | Prefix caching on | tokens diverge at 41/64, max \|Δlog p\| 0.093 | max \|Δlog p\| 1.40 |

  Requests answered from the cache differ from the same requests on the no-cache server by up to 0.50 nats per
  token. The cached CKDA / Engram state at the block boundary (`mamba_cache_mode = align`) is evidently not the
  state the model would have computed. This needs a fix in the vLLM model, which is for the inference agent.
  Until then `run_power_84b.sh` passes `--no-enable-prefix-caching`.
- **Cost without prefix caching.** Every proposal re-prefills prompt + x[:t]. In the local run the server
  received 2.39 M prompt tokens for 2.51 M sampled tokens across all methods. Prefill runs at many times the
  decode rate per token, so recomputing the prefix adds roughly 5–15 % to the cost of a power sample. It does
  not change the picture.
- In a first attempt, unclipped prompt ids (≥ 1024) crashed the tiny server with a device-side gather assert,
  with and without prefix caching. That was the test setup, not the model.

**The 84B base (ready, not submitted).**

```bash
# one node, inside the training image, from a snapshot root (a pool run or an sbatch step)
POWER_N=100 POWER_METHODS=greedy,temp1:16,lowtemp:16,power:4 \
  bash scripts/posttrain/sampling/run_power_84b.sh <84B HF export> <out dir>
# -> <out>/results.jsonl (resumable: rerun the same command after a timeout), <out>/summary.txt
```

The script serves the export with `serve_vllm.sh` (kind `oellm`: DP4 × EP, Engram UVA, the fast decode
switches) and runs the client on the same node. Budget: per problem, 33 standard samples (~0.6k tokens each)
plus 4 power samples (~8k each) ≈ 50k tokens, so ≈ 5 M tokens for 100 problems. At a few thousand tokens/s per
node that is about one node-hour. Power chains are latency-bound: 160 sequential proposals per sample.

**Typed launcher.** `scripts/evals/launch.py` builds oellm-eval units over three harnesses (lm-eval, lighteval,
evalchemy). None of them can drive an MH chain. Plugging this in would need a fourth harness kind, e.g.
`power-sampling` in `spec.py`, whose unit runs `run_power_84b.sh` with `rows = (dataset, methods, n)` and
reads `summary.txt`. That is left to the chat-evals agent. Until then the script runs standalone as a pool run
on an idle host.

## Uses for us

Rule for all comparisons: **compare at equal sampled tokens.** A power sample costs N_MCMC·Σ_k n_k/2 + T
tokens, about 13–16× a standard sample on MATH-length outputs. Its rivals are maj@n and verifier best-of-n with
n ≈ 13, not a single standard sample.

1. **Eval-time boost / ceiling estimate: recommended (cheap, informative).** Power sampling measures how much
   of a post-trained model's gain is already in the base model's distribution: it is "RL = sharpening" without
   training. Run it on the 84B base and on the annealed checkpoint (`run_power_84b.sh`, ~5 M tokens / ~1
   node-hour per checkpoint for 100 MATH500 problems), and report it next to greedy, T = 1/α, maj@n and pass@n
   at the same token budget.
   - If power-sampled base accuracy ≈ RL accuracy, the RL stage mostly sharpens. Then its value is cheaper
     inference rather than new capability, and the RL budget should go to tasks where pass@k of the base is
     low (exploration, not sharpening).
   - If RL clearly beats power sampling and pass@k at large k, RL adds capability.
   - This costs little and directly informs the RL plan.
2. **Self-distillation / R0 rejection-sampling data: only where there is no verifier.**
   - **Verifiable tasks: use best-of-n.** Correct traces per sampled token at 1.5B: T = 1 gives 0.551 / 615 ≈
     0.90 correct traces per 1k tokens, T = 0.25 gives 1.14, power sampling gives 0.685 / 7953 ≈ 0.086. Best-of-n
     with the verifier is about 10× cheaper per correct trace. It also covers more problems at equal tokens:
     pass@8 at T = 1 is 0.850 at 4.9k tokens per problem, against 0.685 for one 8k-token power sample. Its traces
     are only slightly less likely under the model (−0.27 vs −0.055 per token at T = 1, but −0.069 at T = 0.25).
   - **Without a verifier** (open-ended answers, long-form writing, agentic plans), power sampling is a
     principled sharpening that needs no reward model, and its output can serve as a self-distillation target
     ("distil p^α into the policy"). Even there, compare it against maj@n-filtered or judge-filtered best-of-n
     at equal tokens before generating large data.
   - Recommendation: keep best-of-n with verification as the R0 / rejection-sampling pipeline (teacher-traces
     track). Run a small power-sampling arm only for the non-verifiable subsets.
3. **RL rollout sampler: not recommended.**
   - **Cost.** Our RL rollouts are 4k–16k tokens (T_max 16k, B = 1k). There one power-sampled rollout costs
     13.7× (T = 4k) to 43× (T = T_max) the tokens of a policy rollout: `expected_tokens`, 13.7× at 4k / 16k.
     Rollout generation already dominates RL wall time (`inference_speed.md`), so this is roughly an order of
     magnitude fewer policy updates per GPU-hour. The paper itself equates one power-sampled pass over MATH with
     one GRPO epoch of 8 rollouts.
   - **Off-policy.** Power samples come from p^α/Z with an unknown Z, so the policy-gradient importance weights
     cannot be computed exactly. The samples are "sharpened" and would bias GRPO advantages towards
     already-likely modes. That is the opposite of the exploration RL needs.
   - **Latency.** A chain makes N_MCMC·K sequential calls (160 at T_max/B = 16), so even with ample throughput
     a rollout's latency is ~100× a single call.
   - **Hybrid.** On our model, prefix caching cannot be used for the CKDA / Engram state yet (see above), so
     every proposal also re-prefills its prefix.
   - Use it at most as an evaluation-time reference for what the RL'd policy should reach.

**Open items.**

- 84B base / annealed runs (ready, not submitted).
- A fix for exact hybrid prefix caching (CKDA / Engram align-mode state) in the vLLM model (inference agent).
- A typed-launcher harness kind for power sampling (chat-evals agent).
- A comparison at α = 2 and with B = T_max/8. The paper reports α ≥ 2 as robust; this was not run here.
