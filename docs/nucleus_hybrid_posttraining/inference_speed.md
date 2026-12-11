# Rollout inference speed: batch size, expert offload, speculative decoding (84B ambitious, vLLM fork)

Written 2026-12-10. The question was: should we add MTP / DFlash and layerwise expert prefetching for larger
rollout batches?

This doc covers:
- the feasibility study, with numbers from the export, the code and experiment 012;
- what was built in the vLLM fork;
- what was tested, and where;
- what is still open.

The policy is `ambitious_v4b_fork_bg_fp8_*` (84B-A2.9B plus Engram 80B). RL serves it with one vLLM server per
node, DP4 x EP4 on 4 H100 64 GB, through `scripts/posttrain/rl/vllm_server.sh`.

## Decisions in short

| question | answer |
|---|---|
| What limits rollouts today? | Per-request decode latency and the long tail, not memory. RL runs 1024 rollouts per iteration over 16 nodes, which is 16 sequences per GPU. With today's bf16 experts, 33 full 16k sequences fit per GPU. Decode is latency-bound at small batch (10 ms/step at 1 request/GPU, about 31 % of the bandwidth roofline) and becomes expert-weight-bandwidth-bound as the batch grows. |
| Need more batch? | Use the FP8 experts that already exist (`OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1`). The KV budget goes from 7.8 to 26 GiB per GPU, i.e. 113 instead of 33 sequences at 16k. Experts also read half the bytes per step. The rollouts then run an FP8-quantized policy; the IS correction absorbs that. **This is a user decision.** |
| Layerwise expert offload / prefetch? | **No.** With uniform routing (expert bias), a decode step touches 5 experts per layer per GPU at 1 request/GPU and 53 at 16. Over PCIe that takes 2.2x to 9x the step time, even with perfect overlap. There is no hot set to cache. FP8 frees the same memory without moving any weights. |
| Speculative decoding? | **Yes, and the hard part is done.** The fork now verifies 1 + k tokens per request with CKDA and Engram state rollback, for any proposer: ngram and ngram_gpu today, an MTP head (inference path implemented), and EAGLE-3 / DFlash (aux hidden states exposed). **Measured** on an 18-layer real-weight slice of the 84B (§F.4): `ngram_gpu`, k = 3, gives 1.3-1.7x per generated token at 1-128 requests per GPU (mean accepted length 1.5-2.4). The CPU `ngram` method loses that gain to host overhead because it turns async scheduling off. Real drafters need training (§C). |
| General vLLM throughput? | Profiled per kernel at production shapes (§F). Fixed: a CUDA-graph illegal-address crash (router kernel on NaN padding rows) and the prefill mHC coefficient kernel (+33 % prefill, bit-identical). Decode is at the bandwidth roofline per component: fp8 MoE weights 47 %, CKDA state about 14 % at 128 requests. Prefix caching for GRPO groups is worth < 1 % for RL (§F.3); for agentic multi-turn it is the main prefill saving ([`prefix_caching.md`](prefix_caching.md)). |

---

## A. What limits batch size and throughput today

### A.1 Memory per GPU (DP4 x EP4, H100 64 GB, `--gpu-memory-utilization 0.85` = 53.8 GiB)

`scripts/posttrain/infer/rollout_capacity.py` derives the table below from the export's `config.json`.
The weights agree with vLLM's own log from experiment 012: "Model loading took 42.14 GiB" with bf16 experts,
a 2.3-3.4 GiB activation peak, and 8-9 GiB left for the KV cache.

| item | per GPU |
|---|---|
| embedding + lm_head (262k x 2048, bf16) | 2.00 GiB |
| CKDA, 42 layers (q/k/v/o + low-rank gates) | 1.40 GiB |
| attention, 6 layers, + kvshare, 6 layers | 0.58 GiB |
| shared experts + fp32 routers, 48 layers | 0.55 GiB |
| mHC phi + Engram projections | 0.14 GiB |
| **replicated total** | **4.67 GiB** |
| routed experts, 360/4 = 90 per layer per GPU x 48 layers, **bf16** (vllm_server.sh default) | **37.97 GiB** |
| routed experts, **fp8 w8a16** (E4M3 + 1x128 scales) | **19.58 GiB** |
| Engram tables (2 x 74 GiB) | host memory, UVA, 0 on the GPU |
| activation peak + CUDA graphs (012 log) | ~3.4 GiB |

The KV and recurrent state per sequence:
- **Attention KV cache.** Six attention layers own a cache: 2 KV heads x 256 dims x 2 (K, V) x bf16 = 12 KiB per
  token. The six kvshare layers read their source's cache. At 16k tokens that is 192 MiB per sequence.
- **No sparse-attention structures.** The export's `sparse_attention` block (page_maxpool, top 32) is not
  implemented in the vLLM port, so the port attends densely and keeps no page index.
- **CKDA state (vLLM mamba cache).** 16 heads x 128 x 128 x fp32 = 1 MiB recurrent state per layer, plus a
  36 KiB conv window. vLLM pads every mamba page to the largest one, so the 2 Engram layers also take
  1.04 MiB each. Over 44 layers that is **46 MiB per sequence**, independent of length.
  - With speculative decoding there are **1 + k slots per layer**: 188 MiB per sequence at k = 3.

| sequences per GPU that fit | bf16 experts (KV budget 7.8 GiB) | fp8 experts (26.1 GiB) |
|---|---:|---:|
| 16k context, no spec | 33 | 113 |
| 8k mean context, no spec | 56 | 189 |
| 16k context, spec k = 3 | 21 | 70 |
| 8k mean context, spec k = 3 | 28 | 94 |

Other limits:
- **max_num_seqs:** 256 by default. vllm_server.sh does not set it.
- **CUDA graphs:** vLLM falls back to FULL_DECODE_ONLY for this model, since it has no torch.compile support.
  The capture sizes are the defaults (up to 512 tokens).
- **RL demand:** `rl_ambitious_mn5` asks for 128 prompts x 8 samples = 1024 rollouts per iteration over 16
  server nodes, i.e. 16 sequences per GPU at the start of an iteration, dropping to 0 in the tail.
- **Conclusion:** memory does not bind at this configuration, even with bf16 experts. It would bind if the
  same 1024 rollouts ran on 4 nodes (64 per GPU); then FP8 experts are needed.

### A.2 Is decode bandwidth- or latency-bound?

Measured in experiment 012 (fast settings: fp8 experts, fused kernels, full decode graphs, ~256-token
contexts):

| requests per GPU | step | per-request tok/s | per-GPU tok/s | bytes per step (model) | at 1.63 TB/s peak | share of peak |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10.0 ms | 100 | 100 | 5.1 GB | 3.1 ms | 31 % |
| 8 | 16.4 ms | 61 | 486 | 11.0 GB | 6.7 ms | 41 % |
| 32 | 31.0 ms | 32 | 1,034 | 20.6 GB | 12.6 ms | 41 % |

How the bytes per step are counted:
- the replicated weights (3.95 GB read per step, the 1.07 GB lm_head included);
- the distinct experts that the step's tokens touch on this GPU. Routing is uniform: 4B tokens per node x 5
  picks over 360 experts.
  - At 1 request per GPU that is 4.9 experts per layer.
  - At 32 per GPU it is 75 of the 90.

MN5's H100 64 GB has HBM2e at 1593 MHz on a 4096-bit bus, about 1.63 TB/s peak.

- **At 1 request per GPU the step is latency-bound.** The 012 profile before fusion showed about 5,200 kernels
  per step and 1.3 ms of NCCL (two EP collectives per MoE layer).
- **From about 8 per GPU on, it is bandwidth-bound on expert weights**, at about 40-50 % of peak. The fused-MoE
  Triton kernel sees about 2 tokens per expert.
- **Model:** T(B) = 2.5 ms + bytes / 0.8 TB/s fits the three points to within 15 %. It is used below.
- **Long contexts add per-sequence traffic on top:**
  - KV: 12 KiB x context;
  - CKDA state: 84 MiB per token (1 MiB read + written in 42 layers), as much as a 7k-token KV read.

  At an 8k mean context and 64 requests per GPU this adds about 11 GB per step.

**What this means for RL:**
- At 16 requests per GPU a 12k-token rollout takes about 12,288 x 28 ms ≈ 6 min.
- The tail of an iteration runs at 1-4 requests per GPU, where the GPU is mostly idle (latency-bound).
- Neither a bigger batch nor offload shortens the tail. Fewer sequential steps per token do: speculative
  decoding.

---

## B. Layerwise expert offload / prefetch: not worth it on the H100 server

Suppose the routed experts lived in host memory and were prefetched layer by layer on a second stream into a
double buffer, over PCIe Gen5 at ~50 GB/s effective per GPU. Each layer's transfer would have to hide behind
the previous layer's compute (fp8 experts, 8k context; `rollout_capacity.py` §3).

| requests per GPU | experts per layer per GPU touched | transfer per step | step time on the GPU | transfer / step |
|---:|---:|---:|---:|---:|
| 1 | 4.9 | 1.1 GB (24 MB per layer) | 10.4 ms | 2.2x |
| 4 | 18.0 | 4.2 GB | 15.0 ms | 5.6x |
| 16 | 53.2 | 12.4 GB | 28.1 ms | 8.9x |
| 64 | 87.5 | 20.4 GB | 49.4 ms | 8.3x |

- **Layerwise overlap cannot hide it.** A layer computes for about 0.1-0.5 ms but would need 0.5-8.5 ms of
  transfer. With bf16 experts every number doubles.
- **There is no hot set to cache.** The expert-bias balancing keeps routing nearly uniform, which is its
  purpose. The R0/R2 router study (`docs/campaign_3b_hybrid_midtraining_results/r0r2_v4_2ph_8000/`) measured a
  45-65 expert union per layer at batch 16.
- **"Only the cold experts on the host" does not help either.** Any miss costs a 4.9 MB transfer in the
  critical path.
- **Host memory and PCIe are already taken.** The 2 x 74 GiB Engram tables sit in host memory (UVA), and their
  gathers already use PCIe.
- **What it would buy:** 19.6 GiB per GPU (fp8), i.e. about 84 more 16k sequences. Section A shows RL does not
  need them.
- **The cheaper alternative exists:** FP8 experts free 18.4 GiB of the 38 GiB bf16 experts with no transfer.
  They are faster too: half the expert bytes per step, and 012 measured them as part of its 100 tok/s setting.

**Decision: not implemented.**
- It would only pay off where the experts do not fit at all, e.g. the 24 GB consumer-GPU target in
  `docs/campaign_3b_hybrid_midtraining.md`. There the router-predicted prefetch of R0/R2 is the relevant study
  (next-layer R@10 0.91-0.95).
- For the RL servers, enable FP8 experts if a larger batch is ever needed. The vLLM refit already handles fp8
  experts; the GPU test `vlayer_fp8` passes, NCCL and disk.

---

## C. Speculative decoding (MTP / DFlash / EAGLE-3 / ngram)

### C.1 What exists

- **Megatron**
  - HybridModel supports MTP. The hybrid pattern `"<main>/<mtp>/<mtp>"` gives one depth per `/` part; a depth
    is a nested HybridStack, so any layer kind is allowed.
  - Each depth computes `eh_proj(cat(enorm(emb), hnorm(h)))`, then the inner stack, then a final norm, then the
    shared output head.
  - The loss is `mtp_loss_scaling_factor / depths`, with a fused Liger path. Code:
    `megatron/core/transformer/multi_token_prediction.py`, `megatron/core/models/hybrid/hybrid_model.py`.
  - **The production v4b model has no MTP.** No config in its chain sets `mtp_num_layers`. Only the
    `campaign_3b_hybrid_midtraining` t6/t8/t12-t14 test configs use it.
  - Known blockers on the production recipe (efficiency-roadmap survey of 11-04):
    - the 262k-vocabulary logits per depth (need the fused path);
    - Engram inside an MTP depth gets no input_ids, so MTP depths should be attention/MoE only;
    - an MTP depth is not an FSDP unit.
- **vLLM (the fork, base v0.32)**
  - Methods: ngram (CPU numba), ngram_gpu (async), suffix, draft_model, eagle / eagle3, mtp (per-model drafters),
    medusa, **dflash** (`v1/spec_decode/dflash.py`, drafters `qwen3_dflash*.py`, `laguna_dflash.py`), dspark,
    and custom_class.
  - Hybrid targets are supported. Qwen3-Next / Qwen3.5 (GDN, the closest analogue to CKDA) run MTP with
    **one state slot per draft token**:
    - every mamba layer gets 1 + k cache blocks per request;
    - the verify step reads the state from slot `num_accepted - 1` and writes the state after token i into
      slot i;
    - conv windows roll with `num_accepted_tokens`.
  - The GPU model runner updates `num_accepted_tokens` for any method, ngram included, and passes it to the
    GDN and ShortConv metadata.
  - Qwen3-Next's MTP layer is full attention: a drafter cannot have its own mamba state.
- **Our port, before this work:**
  - `assert m.spec_sequence_masks is None` in CKDA;
  - Engram refused batched decode under a speculative config;
  - the CKDA decode kernel handled one token per request.

### C.2 What a drafter costs on this model

The 262k x 2048 output head is 1.07 GB. Every draft forward that uses the full head reads it once: about
1.3 ms, roughly an eighth of a 10 ms decode step. This makes chained MTP drafting expensive:
- An MTP depth (attention + MoE) plus the shared head costs about 1.8 ms per draft token.
- k = 3 chained drafts cost about 5.4 ms.
- A reduced draft vocabulary (EAGLE-3 / DFlash `d2t`, e.g. 32k tokens) brings that to about 0.5 ms per token.
- DFlash drafts a whole block in one parallel pass.

`rollout_capacity.py` §5 combines the T(B) model with the drafter cost. Speedup per request, 8k context, fp8
experts. The accepted lengths are assumptions: typical literature values at temperature 1, not measured on our
model.

| drafter (k, mean accepted length incl. bonus) | B = 1 | B = 4 | B = 16 | B = 64 |
|---|---:|---:|---:|---:|
| ngram k=3, reasoning text at T=1 (~1.3) | 0.94 | 0.75 | 0.90 | 1.06 |
| ngram k=3, copy-heavy tool / code output (~2.5) | 1.81 | 1.45 | 1.72 | 2.03 |
| MTP, 1 depth, k=1, shared head (~1.7) | 1.30 | 1.20 | 1.29 | 1.51 |
| MTP chained k=3, shared head (~2.3) | 1.21 | 1.10 | 1.40 | 1.72 |
| MTP chained k=3, 32k draft vocabulary (~2.3) | 1.51 | 1.26 | 1.53 | 1.83 |
| DFlash block 8 (k=7), one pass (~3.5) | 1.75 | 1.49 | 2.09 | 2.25 |

Reading the table:
- **ngram drafts only when it finds a match**, so the reasoning row is pessimistic: requests without a match
  pay nothing. On copy-heavy rollouts (SWE edits, tool output, file contents) it is the cheapest win. CPU
  ngram turns async scheduling off; `ngram_gpu` keeps it.
- **B = 4 is the worst case.** A verify step there turns 4 tokens per GPU into 16 and touches about 3x more
  experts. From B = 16 on the experts are mostly hot already, and verify tokens are almost free in weight
  bandwidth.
- **The large-B column ignores compute**, so it is optimistic. 256 tokens per GPU x 5.8 GFLOP is about 1.5
  TFLOP, roughly 3-4 ms more per step.
- **The extra (1 + k) state slots cost memory** (§A.1): with bf16 experts and k = 3, 21 instead of 33 16k
  sequences per GPU.

### C.3 Recommendation

1. **ngram / prompt lookup (zero training): works in the fork now.** It needs no model change beyond the state
   rollback built here.
   - Use it in the tool-use / SWE environments: `--speculative-config` with method ngram_gpu (keeps async
     scheduling), k = 2-3, prompt_lookup 2..4.
   - Measure acceptance per environment first, with `bench_rollout_84b.sh` or the server's
     `vllm:spec_decode_*` metrics. Turn it off where the accepted length stays below about 1.5.
2. **An MTP head trained in the anneal / SFT: the best general-purpose option.** Megatron already supports MTP
   for HybridModel. The vLLM inference path is now implemented: `oellm_ambitious_mtp.py`, with the speculative
   config mapping `oellm_ambitious` + `mtp_num_layers` to it.
   - Train 1 depth (attention + MoE, or attention + dense MLP; no CKDA / Engram inside the depth).
   - Cheapest route: train the depth post hoc on the frozen trunk's hidden states, at about EAGLE cost.
   - Joint training in the anneal costs about +18 % FLOPs per depth through the 262k head, and needs the
     fused-CE path.
   - Serve it at k = 1-2. A 32k draft vocabulary would make k = 3 worthwhile; it needs a d2t map in
     `oellm_ambitious_mtp.py` (open item).
   - The exporter has to write the `mtp.*` tensors (open item, Megatron/export side).
3. **DFlash or EAGLE-3 trained post hoc on our model's outputs: the highest ceiling.** DFlash drafts a block
   per pass; the paper reports several times EAGLE-3 at batch 1 (greedy), and less at T = 1 and larger batch.
   - The target side is ready: `OellmAmbitiousForCausalLM` implements `SupportsEagle3`. It returns the residual
     stream entering the chosen layers (mHC: the streams' mean; LDM: x + r), which DFlash, EAGLE-3 and vLLM's
     `extract_hidden_states` consume.
   - The drafter is a small Qwen3-style transformer (DFlash about 5 layers at h = 2048, a few hundred million
     parameters) with our tokenizer.
   - It is trained on our model's own generations plus the target hidden states at 3-5 layers, typically
     100k-800k samples, i.e. a few hundred GPU-h. vLLM's `extract_hidden_states` method can produce the
     hidden states.
   - Use a reduced draft vocabulary.
   - The drafter checkpoint needs a config that maps onto `qwen3_dflash` (target_layer_ids, hidden size 2048).
     No hybrid restriction exists in vLLM's DFlash code.

**Interaction with RL:**
- **Refit.** `finish_refit` / `refit_weights` update the target only. The drafter (MTP head, EAGLE / DFlash) is
  not refit; the target's `load_weights` skips `mtp.*`. A stale drafter lowers acceptance as the policy
  drifts, but verification is exact, so correctness does not change.
  - Routing `mtp.*` through the refit to the drafter is the fix if MTP keeps training in RL (open item).
- **Logprobs.** vLLM's rejection sampler returns the **target** model's logprobs for every emitted token,
  drafted or not (`v1/sample/rejection_sampler.py`, `_get_logprobs_tensors` on the target logits). The tiny
  checks below compare them with prefill re-scoring.
- **Temperature 1.** Rejection sampling is lossless: the samples have the target distribution exactly. The
  random stream differs from the non-spec server, so samples differ, but the distribution is the same.
  Acceptance is lower than at T = 0: per position it is the overlap Σ min(p, q).
- **Determinism / replay.** Runs with and without spec decoding produce different (equally valid) samples.

---

## D. Implemented and tested

### D.1 vLLM fork (`submodules/vllm`, branch oellm/main)

| file | change |
|---|---|
| `vllm/model_executor/layers/oellm_ckda_spec.py` (new) | Triton multi-token CKDA recurrence for the verify step. Ragged runs of 1..1+k tokens per request; the initial state from slot `num_accepted - 1`; the state after token i into slot i; the signed-decay gauge as a **running sign product** per token, every stored state converted back to the true frame. Same per-token arithmetic as FLA's one-token `sign_decode` kernel. |
| `oellm_ambitious.py`, `OellmCKDA` | `_forward_spec`: the spec rows through `causal_conv1d_update(num_accepted_tokens=…)` (rolling conv window, state width conv-1+k) and the kernel above; prefills in the same step (non-spec rows) through the chunk path; outputs merged in token order. The state shape includes num_spec (also at class level). |
| `oellm_ambitious.py`, `OellmEngram` | `_spec_layout` / `_spec_rows` / `_spec_conv`: decode rows of 1 + k tokens with per-token n-gram id state and dilated-conv window, read from slot `num_accepted - 1`, written per token into the request's slots. No host sync, CUDA-graph safe. Padded tokens write the null block. The batched-decode refusal under speculative decoding is gone. |
| `oellm_ambitious.py`, model | `SupportsEagle3` + `EagleModelMixin`: aux hidden states for EAGLE-3 / DFlash / extract_hidden_states. `load_weights` skips `mtp.*`. |
| `vllm/model_executor/models/oellm_ambitious_mtp.py` (new) | The MTP drafter: per depth `eh_proj(cat(enorm(emb), hnorm(h)))`, then the inner blocks (`OellmAmbitiousLayer`, attention / moe only, mHC or LDM like the main model), then the final norm; embedding and head shared with the target. Weights `mtp.layers.<d>.*`, loaded by the target's own name mapping. |
| `vllm/config/speculative.py`, `models/registry.py` | `oellm_ambitious` + `mtp_num_layers` maps to `oellm_ambitious_mtp` / `OellmAmbitiousMTP` (`n_predict` = depths). |

### D.2 Scripts (`scripts/posttrain/infer/`)

| script | what |
|---|---|
| `rollout_capacity.py` | the memory, step-time, offload and speculative-speedup model of §A-C (from an export's config.json) |
| `test_ckda_spec_kernel.py` | the spec kernel vs FLA's token-by-token decode kernel and vs `fused_recurrent_kda` |
| `make_spec_tiny.py` | tiny export (the RL GPU test's layer mix, wide router) + a random MTP depth |
| `spec_decode_check.py` | vLLM offline runs (none / ngram / mtp / oracle) and their comparison: greedy identity, decode logprobs vs prefill re-scoring, T = 1 |
| `oracle_proposer.py` | test proposer (custom_class): drafts the reference continuation, half of them corrupted at a random position, so every accepted length 1..k+1 occurs |
| `login_spec_check.sh` | runs the checks on alogin2's GPUs inside the image (flock per GPU) |
| `bench_client.py`, `bench_rollout_84b.sh` | the 84B benchmark (server per arm, streaming client at 1/4/16/32 requests per GPU) |

### D.3 Test results

All runs were on alogin2's H100s (GPUs 0/1, per-GPU flocks), inside the training image, with the vLLM fork
runtime and vllm_server.sh's model switches (UVA Engram, Triton decode kernels, fused mHC). Logs are in
`/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/infer/{r1,r2,d2..d6}` and
`.../posttrain/infer_bench/prof/`.

| check | result |
|---|---|
| CKDA spec kernel vs FLA's one-token `sign_decode` kernel, run token by token (8 ragged runs of 1-4 tokens, initial slot `num_accepted - 1`, signed and unsigned) | **bit-exact**: outputs and every per-token state, max diff 0; also 0 vs `fused_recurrent_kda` with the gauge outside the kernel; slots past a run untouched |
| vLLM end to end, tiny export (attention, CKDA, MoE, Engram with per-stream gates, V layers, mHC-4; random weights), **fp32**, eager, oracle proposer (half the drafts corrupted, so accepted lengths 1..4 all occur: per position 104 / 89 / 65 of 125 drafts) | greedy **4/4 identical** to no speculative decoding, max \|Δlogprob\| 0.017 |
| same, 12 prompts (some prefill-chunked, mixed prefill + spec steps), ngram k = 3 and oracle | 11/12 identical. The divergent prompt flips at its 3rd token, where non-spec decode and prefill re-scoring already disagree by 0.40 (a near tie). 30 of 1152 positions are that sensitive, identically with and without spec. On the other positions: none vs ngram mean \|Δlogprob\| 1.5e-3 (max 0.045), none vs oracle 1.6e-3 (max 0.098). |
| bf16 + CUDA graphs, same tiny model | not judgeable: the random tiny model's bf16 noise dominates (no-spec decode vs its own prefill re-scoring: mean 0.15, max 12.4) |
| logprobs at temperature 1 (oracle proposer, fp32) | returned logprobs = prefill re-scoring within the no-spec noise, **except one token** (returned −0.47, re-scored −10.7) at a corrupted-draft position → open item E.7 |
| MTP drafter (`oellm_ambitious_mtp`, random depth on the tiny export) | first run failed at KV-cache binding (two integers in the layer names); fixed by numbering the drafter blocks after the target's layers. Retest (fp32, eager, k = 2): it loads and drafts (380 drafts, 760 draft tokens, 0 accepted: random head, as expected), and greedy output is **4/4 identical** to no speculative decoding (max \\|Δlogprob\\| 0.014). Not run with CUDA graphs. |
| prefill mHC kernel `_mhc_coeffs_rows` vs `_mhc_coeffs` (1-8192 tokens) | bit-identical; 18-layer slice: greedy tokens, decode logprobs and re-scored logprobs identical (12 prompts) |
| NaN-safe router kernel | the slice's CUDA-graph capture crashed with an illegal address before (bisected to the `route` decode kernel: expert id 512 on NaN rows); runs after the fix |
| `OELLM_CKDA_SPLIT=1` (decode tokens of mixed steps through the recurrent kernel) | slice greedy 12/12 identical (max \|Δlogprob\| 0.10) |


## F. Profile-driven vLLM throughput work (general, on top of the earlier speed work)

### F.1 Setup

`make_slice_export.py` cuts the real 84B export (`ambitious_v4b_fork_bg_fp8_105000`) to its first 18 layers.
That keeps the full model's layer mix at 1/6 scale: 1 attention, 1 kvshare, 7 CKDA, 8 MoE with all 360 fp8
experts, and 1 Engram. The real embedding and head are kept, and the Engram tables are cut to 1/16 of their rows.
The slice runs on one H100 (`profile_decode.py`): CUDA graphs FULL_DECODE_ONLY, fp8 experts, 1024-token prompts.

How it was measured:
- **Decode** is the difference of two runs that both include the prefill and the mixed (prefill-chunk +
  decode) steps.
- **The breakdown** groups CUPTI kernel names, which are visible inside CUDA graphs.

Caveat: on one GPU all experts are local. B requests here have about the MoE cost of B/4 requests per GPU under
EP4, without the EP all-to-all.

### F.2 Baseline breakdown (decode per step, B requests, fp8 experts)

| | B = 8 | B = 32 | B = 128 |
|---|---:|---:|---:|
| step wall (graph) | 3.9 ms | 5.3 ms | 10.0 ms |
| GPU busy | 97 % | 99 % | 103 % (overlap) |
| routed experts (fused_moe, fp8 w8a16) | 1.07 (29 %) | 2.08 (40 %) | 4.78 (47 %) |
| dense GEMMs (projections, 262k head) | 1.29 (34 %) | 1.35 (26 %) | 1.49 (15 %) |
| CKDA (recurrent decode, conv) | 0.16 | 0.37 | 1.39 (14 %) |
| mHC read / write / Sinkhorn | 0.44 | 0.48 | 0.75 |
| norm / elementwise / copies | 0.41 | 0.45 | 0.77 |
| router, attention, sampling + logprobs, Engram | 0.34 | 0.44 | 1.00 |

Prefill (128 x 1024 tokens) before the fix: 1838 ms of kernels. The largest item was **`_mhc_coeffs` at
601 ms (33 %)**, then fused_moe 317 ms and `_mhc_write4` 170 ms.

Reading the breakdown:
- **Decode** is weight-bandwidth bound (MoE + head) and state-bandwidth bound (CKDA). The CKDA decode kernel
  moves 2 MiB per sequence per layer at about 1.1 TB/s (128 sequences: 245 µs per layer); a block-size sweep
  found nothing faster.
- **Graph coverage:** GPU busy ≥ 97 %, so CPU / launch overhead is not visible without spec decoding.
- **Logprob cost:** 2-6 % of a step (logprobs=0 vs none), the same as sampling.

### F.3 Ranking (expected RL rollout gain) and what was done

| item | estimate | status |
|---|---|---|
| speculative decoding (ngram_gpu now, MTP / DFlash later) | 1.3-2x per token, mostly in the tail | **done** (§D), measured in §F.4 |
| fp8 experts in the RL server | half the MoE bytes: about -20-30 % step at ≥ 16 req/GPU, 3.3x the KV budget | exists; enabling it is a decision (E.2) |
| **CUDA-graph crash** (router kernel: NaN padding rows gave expert id 512, illegal address during vLLM 0.32's graph memory profiling) | robustness: any server with graphs can hit it | **fixed** (vllm d08c05077b) |
| **prefill mHC coefficients** (`_mhc_coeffs_rows`: all 24 coefficients of a token per program, the same fp32 lane loop) | prefill 70.2k → **92.7k tok/s (+32 %)**, bit-identical | **done** (vllm 3ea38e4faf; `OELLM_MHC_COEFFS_ROWS_MIN`, default 512) |
| `OELLM_CKDA_SPLIT=1` (decode tokens of mixed steps skip the chunk kernel and its 1 MiB / sequence state gather / where / scatter) | the prefill+mixed phase at B = 256: 3.64 → 3.35 s (-8 %), at B = 128 1.69 → 1.63 s; pure decode unchanged | measured, greedy identical; **recommended as server default** (one env) |
| prefix caching for GRPO groups (8 samples share the prompt) | prefill is about 1k of 13k tokens per rollout at 93k tok/s/GPU, i.e. < 1 % of rollout time; would need `mamba_cache_mode align` + an Engram state copy function | not done (low value) |
| CKDA state in bf16 (`mamba_ssm_cache_dtype`) | halves the CKDA traffic (14 % of a step at 128 req) and the spec slots' memory; numerics change | not done; candidate after RL numerics are validated |
| EP vs TP on 4 GPUs | TP4 would cut the replicated 4 GB of dense reads to 1 GB per GPU, but adds about 200 all-reduces per step (about 3 ms); a wash at small batch, worse at large | keep DP4 x EP4 |
| larger CUDA-graph capture sizes | default capture already covers 512 tokens (128 requests x 4 spec tokens) | nothing to do |

### F.4 Speculative decoding on the real-weight slice (temperature 1, k = 3, per generated token)

These are real weights and real kernel shapes. The prompts are random tokens, so acceptance comes from the
slice's own repetitive continuations (accepted length 1.5-2.4), not from real rollouts.

| requests | no spec | `ngram_gpu` k=3 | speedup | CPU `ngram` k=3 | verify step / normal step |
|---:|---:|---:|---:|---:|---:|
| 1 | 2.67 ms | 2.04 ms (acc 1.50) | **1.31x** | 2.95 ms | 1.15 |
| 8 | 3.76 ms | 2.21 ms (acc 2.20) | **1.70x** | 3.15 ms | 1.29 |
| 32 | 5.24 ms | 3.93 ms (acc 2.17) | **1.33x** | 5.70 ms | 1.63 |
| 128 | 10.38 ms | 7.62 ms (acc 2.39) | **1.36x** | 10.53 ms | 1.75 |

What the numbers show:
- **The verify step (1 + 3 tokens per request) costs 1.15-1.75x a normal step**, rising with the batch: more
  expert bytes and three extra CKDA state writes per sequence and layer. This is close to the model in §C.2.
- **Host overhead is what separates the methods.** The CPU ngram proposer and the custom test proposer
  (`RepeatProposer`) disable async scheduling. In a profile the GPU was then only 48-73 % busy, which ate the
  gain. `ngram_gpu` keeps async scheduling and is the method to use.
- **On the full 84B** a step is 3-4x longer, so the fixed host share is smaller still.

## G. Correctness follow-ups (2026-12-10)

### G.1 The "spec-decode logprob bug" at temperature 1: not speculative decoding

The report was one sampled token whose returned logprob was −0.47 while prefill re-scoring gave −10.7 (§D.3,
E.7). The cause is **MoE top-k routing flips between the decode and the prefill path on the random tiny model.**
It is not the rejection sampler, the processed / raw logprob mode, or the CKDA / Engram rollback.

- **That token came from a plain decode step.** The oracle proposer only drafts while a request still matches
  its greedy reference. At temperature 1 every request leaves the reference at its first token, so the whole
  T = 1 run made just 2 drafts.
- **Outliers of the same kind occur without speculative decoding.** In fp32 eager, no-spec decode vs prefill
  re-scoring disagrees by up to 4.2 nats at 24-35 of 1152 positions. Turning off the Triton decode kernels, the
  batched Engram decode or the CKDA split changes nothing. Changing batching or chunking moves them only where
  the prefill is chunked.
- **Instrumented (`dbg_route.py`):** every outlier window coincides with a top-k set that differs between the
  decode call and the prefill row of the same position. The tiny model's wide router (std 2) saturates, so the
  top-3 sigmoid scores print as 1.000, and the last fp32 bit of the router logits (cuBLAS shape-dependent
  reductions) decides. The Engram rows are identical.
- **Regression test:** `login_spec_check.sh <work> build logprob`. It uses `spec_dense`: the same tiny weights
  with every expert routed, so no discrete choice is left. Runs are fp32, eager, 12 x 192 tokens per run,
  T = 0 and T = 1.

  | run (T = 1, 2304 sampled tokens) | drafts / accepted | \|returned − re-scored\| p50 / p99 / max | > 0.5 nats |
  |---|---|---|---|
  | no speculative decoding | – | 0.0024 / 0.035 / 0.18 | **0** |
  | `ngram_gpu` k = 3 | 2,291 / 1 | 0.0024 / 0.036 / 0.18 | **0** |
  | `repeat` k = 3 (always 3 drafts: constant rejections and recovered tokens) | 2,286 / 6 | 0.0027 / 0.035 / 0.47 | **0** |
  | oracle k = 3 | 9 / 6 | 0.0025 / 0.034 / 0.09 | **0** |

  - At T = 0 the maximum is 0.066-0.082 in every run, and greedy output is 12/12 identical to no speculative
    decoding with all three proposers.
  - **Where the floor comes from:** prefill re-scoring runs CKDA's chunk kernel (TF32 dots inside FLA), while
    decode and verify run the fp32 recurrence. Setting `TRITON_F32_DEFAULT=ieee` and disabling cuDNN / cuBLAS
    TF32 did not lower it.
  - **Tolerance:** 0.5 nats. That is 2.5x the no-spec floor and 20x below the reported outlier. With
    thousands of rejected drafts per run, a rejection-path bug would show up as hundreds of multi-nat
    mismatches; there are none.
- **For RL:** routing flips also exist on the real model, between vLLM's decode and the trainer's forward.
  They are part of the inference-vs-trainer logprob mismatch that the IS correction covers. Routing replay
  (the RL agent's `oellm_routing_replay`) addresses them directly.

### G.2 Prefix caching: on by default, exact reuse, chunking noise

- **It is on by default for this model.** vLLM 0.32 enables prefix caching for every generative hybrid model and
  sets `mamba_cache_mode=align` with mamba block size 144 (`pc_default.py` on the tiny export: True / align /
  144). The fork's docstring says "no prefix caching"; that is wrong about the default. Every vLLM run of the
  ambitious model that did not pass `--no-enable-prefix-caching` (or `enable_prefix_caching=False`) had it
  on: FLAG / lm-eval / oellm-eval rows and the RL server until 90d5eb95.
- **The reuse is exact.** `prefix_cache_check.py` runs the same requests cold, then warm, then with new suffixes
  behind the cached prompts, against a no-cache run and a no-cache run chunked at another boundary:

  | export | warm vs cold | cache vs no cache | no cache, other chunking (floor) |
  |---|---|---|---|
  | tiny, CKDA layers (fp32, dense routing) | 2.6e-2 | 2.5e-2 | 2.7e-2 |
  | tiny, Engram layers | 1.2e-3 | 1.3e-3 | 1.5e-3 |
  | tiny, full mix | 9.8e-3 | 2.6e-2 | 1.6e-2 |
  | **84B 18-layer slice, bf16, real weights** (544 tokens from cache) | **0.0 (bit-identical)** | 0.41, greedy diverges at tokens 15 / 41 / 11 | 0.19, greedy diverges at tokens 15 / 37 / 11 |

  Reading the table:
  - With caching on, align mode splits every prefill at mamba-block boundaries, the cold run included. So a
    warm hit computes exactly what the cold run did.
  - The differences against a no-cache server have the size and the positions of a different chunked-prefill
    split, as the floor column shows.
  - There is no stale or wrong state: CKDA, Engram n-gram ids, the Engram conv window and kvshare all restore
    correctly.
  - The power-sampling probe's numbers (Δ 0.093 warm vs cold, up to 0.5 nats vs no cache) were bf16 on the
    random tiny export. Its own decode-vs-prefill noise reaches 12 nats (§D.3), so they fit this explanation.
- **Server default (updated 2026-12-10, [`prefix_caching.md`](prefix_caching.md)):** `vllm_server.sh` turns prefix
  caching **on**, with dense retention (`RL_VLLM_PREFIX_CACHING=0` turns it off).
  - The block is 544 tokens on the 84B. The 144 above is a tiny export's value.
  - A resend is bit-identical in fp32 (tiny) and bf16 (slice), also with `ngram_gpu`. CKDA and Engram negative
    controls are detected.
  - Single-turn GRPO gains < 1 %. Agentic multi-turn: the prefill share of rollout time drops from ~36 % to ~5 %,
    provided an episode stays on one server + DP rank.
  - Natural-boundary checkpoints would add ≤ 2 % and are not implemented.
- **Past evals: no rerun needed.** Affected are all vLLM evals of the ambitious exports: FLAG suite rows through
  lm-eval / evalchemy / oellm-eval, the fast panel, recall-surgery evals, and `humaneval_sampling.py`, which
  sets the flag explicitly.
  - **The effect is a different prefill chunking, not wrong state:** bf16 logprob noise of up to a few
    tenths of a nat at sensitive tokens, with no systematic bias.
  - **Loglikelihood / MC rows:** near-tie items can flip either way. oellm-eval's MMLU shared-context study
    measured this class of layout change at 102 of about 14k predictions changed and 8,799 vs 8,800 correct
    (`submodules/oellm-eval/docs/mmlu-shared-context.md`). That is about ±0.01 % on aggregate accuracy.
  - **Generative rows:** greedy text forks at near-tie tokens. Expect ±1-2 items on 164-500-item benchmarks,
    within run-to-run noise.
  - **Comparisons across exports run the same way stay valid.**

---

## H. Follow-ups (2026-12-11)

- **Decode baseline:** the user's settings are now the server defaults (w8a16 fp8 experts, vLLM FULL_DECODE_ONLY
  graphs up to 1024, `--max-num-seqs 1024`, tuned MoE tiles). Measured on the login node, and the unseeded-T=1
  question resolved (benchmark artifact): [`decode_baseline.md`](decode_baseline.md).
- **Drafters:** E.3 (MTP head) and E.4 (DFlash) are done end to end on a tiny model: MTP export + vLLM accepted length
  1.83 (k=1) / 2.53 (k=2) greedy; a DFlash pipeline with 4.19 (k=4). The anneal recommendation is in
  [`drafter.md`](drafter.md).

## E. Open items

1. **84B measurements (needs a compute node; nothing was submitted).** From a synced snapshot root:

   ```
   SIF=/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif
   sbatch -A ehpc533 -q acc_ehpc -N 1 --gres=gpu:4 -c 80 -t 01:30:00 -J bench_spec84 --wrap \
     "module load singularity/4.1.5; singularity exec --nv --bind /gpfs $SIF bash scripts/posttrain/infer/bench_rollout_84b.sh \
      /gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_105000 \
      /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/infer_bench/v4b_105000"
   ```

   - Arms: base (bf16 experts), fp8, fp8 + ngram k=3, fp8 + ngram_gpu k=3.
   - Output: per-request decode tok/s at 1/4/16/32 requests per GPU, aggregate tok/s, mean accepted length,
     and the KV budget from the server log.
   - Note: ehpc533 was over quota on 12-08 (only `acc_interactive` accepted). That queue fits this run (1
     node, 2 h).
2. **FP8 experts in the RL servers.** This is a decision: rollouts from the FP8-quantized policy vs bf16, with
   the IS correction. It costs nothing to enable (`OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1` in the server
   env) and gives 3.3x the KV budget. Also recommended for the server env: `OELLM_CKDA_SPLIT=1` (§F.3) and,
   once E.7 is cleared, `--speculative-config '{"method":"ngram_gpu","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}'`.
3. **An MTP head.** Train one depth in Megatron (post hoc on the frozen trunk, or in the anneal). Export
   `mtp.*` plus `mtp_num_layers` / `mtp_block_types`. Add a draft-vocabulary map. Route `mtp.*` through the RL
   refit.
4. **DFlash / EAGLE-3 drafter.** Generate the data with vLLM `extract_hidden_states` on our policy, train with
   the DFlash / speculators recipe, and add the config mapping.
5. **Prefix caching / `mamba_cache_mode align` with spec decoding:** exact on the tiny export, eager
   (`login_pcache_check.sh`, [`prefix_caching.md`](prefix_caching.md) §2). Not yet run on the slice with CUDA graphs,
   nor with DP + EP.
6. **KronLSTM layers** still refuse speculative decoding. The v4b policy has none.
7. ~~Spec-decode logprobs at temperature > 0~~: resolved, not a speculative-decoding bug (§G.1). The regression
   test is `login_spec_check.sh <work> build logprob`.
8. **Spec-step host overhead.** The GDN / mamba metadata builders sync to the host (`.item()`) in spec steps,
   and the Engram spec layout adds about 15 small ops per Engram layer. Profile with ngram_gpu on the 84B.
9. **The 84B verify cost and acceptance on real rollouts** (benchmark item 1 above). It now includes the
   `ngram_gpu` arm.

