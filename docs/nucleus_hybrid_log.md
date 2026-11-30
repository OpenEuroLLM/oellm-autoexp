# Nucleus hybrid log: from small screens to the ambitious v4b main run

**What this is.** A post-hoc, compressed record of the decisions behind the current main model,
**ambitious v4b**: an 84B-total / ~3B-active hybrid MoE with CKDA linear attention, an mHC-4 residual,
Engram n-gram memory, Muown, and six inserted shared-KV attention layers. Since 11-22 it trains with
per-token sparse attention on cross-document packed sequences, and since 11-26 as the **Engram fork**
(per-stream Engram gates). It covers 2026-10-14 to 2026-11-30, mostly on MareNostrum 5 (MN5), with some
work on JUPITER.

**How it was compiled (read-only).** Sources, cross-checked against each other:
- user messages and compaction recaps from 27 Claude Code sessions and 14 pi sessions;
- the git history: ~2,390 superproject commits in Oct–Nov, plus the Megatron-LM and other submodule logs;
- the campaign and plan docs in `docs/`, and the ~175 auto-memory notes;
- read-only inspection of the run directories and logs on MN5 and JUPITER.

**Update 2026-11-30.** §1, §2, §7, §9–§11 and the figures were refreshed; §4.13–§4.22 are new and cover
11-18 → 11-30. The 11-18 text of §4.1–§4.12 is unchanged.

Detailed records stay in the source docs; this log points to them:
- [`hybrid_moe_3b_campaign.md`](hybrid_moe_3b_campaign.md): screens and main-run sections;
- [`ambitious_stabilization.md`](ambitious_stabilization.md);
- [`recall_surgery_ambitious.md`](recall_surgery_ambitious.md);
- [`campaign_3b_hybrid_midtraining.md`](campaign_3b_hybrid_midtraining.md);
- [`v4b_plan.md`](v4b_plan.md), [`v4c_plan.md`](v4c_plan.md), [`v4b_36000_crash.md`](v4b_36000_crash.md);
- [`pp_vs_fsdp.md`](pp_vs_fsdp.md), [`ep_fp8_speed.md`](ep_fp8_speed.md);
- [`flag_post_decontamination.md`](flag_post_decontamination.md), [`pool_allocation.md`](pool_allocation.md);
- since 11-18: [`cross_doc_seqs/README.md`](cross_doc_seqs/README.md),
  [`engram_main_run_trial_plan.md`](engram_main_run_trial_plan.md),
  [`hiccups/20261124_marenstrum_v4b_ambitious.md`](hiccups/20261124_marenstrum_v4b_ambitious.md),
  [`pool_allocation_improvement.md`](pool_allocation_improvement.md), [`mn5_renice.md`](mn5_renice.md),
  [`loss_extrapolation/v4b_backtest/README.md`](loss_extrapolation/v4b_backtest/README.md),
  [`math_en_decon_analysis.md`](math_en_decon_analysis.md), [`mgsm_en_probe.md`](mgsm_en_probe.md),
  [`recall_decon_check.md`](recall_decon_check.md).

**Conventions.**
- Dates are 2026, written MM-DD. Loss deltas are in nats; negative is better.
- **(user)** marks a decision the user made or explicitly approved. Everything else was proposed by an
  agent and accepted.
- Screen sizes:

  | size | active params | total (MoE rounds) |
  |---|---|---|
  | s1 | ~85M | ~2.1B |
  | s2 | ~230M | ~5.7B |
  | s3 | ~490M | ~12B |

- Abbreviations: AM = angular MuOwn; QB = quantile balancing; pab = bounded post-activation norm;
  LDM = Linear Depth Memory residual.

---

## 1. Where we are (2026-11-30)

**Current model: ambitious v4b, Engram fork** (`recall_surgery/v4b_learned_fork_bg_learned`, MN5 p264
host012, 256 nodes). It is the v4_2ph main run (0 → 35,900), continued as v4b with six inserted V layers
(35,901 → 62,900) and, from 62,900, as the fork with per-stream Engram gates. **Step 79,618 ≈ 5.34T tokens
at 11-30 14:19**; train loss 1.038 (last 100 steps, packed data), validation "all" **1.1648** at 79k
(long_64k 1.1861); 16.16 s/step ≈ 4,060 tok/s/GPU.

| | |
|---|---|
| Body | hidden 2048. 48 mixer blocks, 7:1 with attention first (6 attention + 42 CKDA). Each block is followed by a MoE. Engram before blocks 1 and 24. **Plus 6 inserted "V" layers** (since v4b, 35,900): shared-KV attention that reads K/V from the existing attention layers, copy-initialized, behind two learnable gates. 104 Megatron layers. |
| Attention | 16 q heads × **256** (widened from 128 at step 9,815), GQA with 2 KV heads, NoPE, qk-norm, XSA, output gate. KV cache 12 KiB/token in bf16; the V layers add none. **Sparse since 52,000:** page_maxpool selection per token and KV group (page 64, top 32, window 512, 1 sink), rowmask kernel. |
| CKDA | 16 × 128, signed gates, shipped α init, bias-free β (β > 1 is load-bearing), low-rank output gate. |
| MoE | 360 routed experts × 768, top-5 + 1 shared. Sigmoid router in fp32. Expert bias 1e-3 + `global_aux_loss` 1e-4. pab inside SwiGLU, clamp 10. Routed-expert spectral cap (ramp 80 → 15). |
| Residual | mHC-4 (4 streams, log-space Sinkhorn), mixer lr ×0.25. |
| Engram | [2,3,4]-grams × 8 hash heads × 25,973,845 rows × 64 dims × 2 layers = 79.8B params. Sign hash, row-norm cap 7, own grad clip 1.0, lr ×1. **Since 62,900:** a gate per mHC stream, learned query mix, scale-invariant query norm, learnable `logit_scale`. |
| Size | **84B non-Engram total ("84B-A2.9B-E80B", ~164B with tables).** ~3.0B active per token (with the V layers). |
| Optimizer | `muown_classical`, constant lr 8.5e-4, no warm-up, no weight decay on Muown parameters. Embedding and router WD 0. Output z-loss 1e-5. |
| Data | option8_1 ("opt81"): v8ml, the 15T mix (80 % English v8 + 20 % multilingual flag), decontaminated, agent tokenizer (262,144 vocab). **Since 51,000** cross-document semantic packing (no masking inside a group of related documents); since 61,001 copy-pool plans with ~54k-token groups. Plans are built to the configured end. |
| Schedule | phase 1 at 8k (gbs 8192) to step 23,691 (~1.59T tokens); phase 2 at 64k (gbs 1024), 67M tokens/step. Configured to 236,733 steps (~15.9T); ~6.5–7T look reachable on the remaining compute. No decay plan yet. |
| Parallelism | Megatron-FSDP (ZeRO-3) + MoonEP EP4 (short-routing fix). FP8 expert-weight all-gather, **bf16 expert-gradient reduce-scatter** (fp32 main grads). Failure handling: in-place retry of single-rank NaN steps, NaN watch, skip of reproducible NaN batches. |

Since 11-18, by step (details in §4.13–§4.22, speed in [the v4b figure](#7-main-runs)):

| step | date | change |
|---:|---|---|
| 35,901 | 11-17 | v4b branch (with v4a, v4c and the v4_cont control); v4b chosen on 11-18, the others retired (v4_cont at 39,218) |
| 51,000 | 11-22 | cross-document packing, group mode |
| 52,000 | 11-22 | per-token sparse attention (+0.002–0.003 in paired branches) |
| 54,400–55,021 | 11-23 | dense again while hunting illegal-address crashes |
| 56,000 | 11-24 | MoonEP / Megatron short-routing fix (+2.9 % step) |
| ~59,000 | 11-25 | bf16 expert-gradient reduce-scatter: 18.9 → 15.8 s/step |
| 61,001 | 11-26 | copy-pool packing plans (enqueued with the run started at 59,801, no restart) |
| 61,383 | 11-26 | code-only speed fixes (15.7 s/step) |
| 62,900 | 11-26 | Engram fork (128 nodes, then 256 from 63,377); v4b's own tree stops at 64,083 |
| 79,203 | 11-30 | first reproducible NaN (CKDA layer 46); batches skipped |

**Next (user, 11-30):** find the origin of the layer-46 NaNs before choosing a counter-measure; secure a
host for the main run after cns144 expires on 12-01 (parked 264-node queue on ehpc533); rebuild plan window
121k; a decay plan for the remaining compute.

---

## 2. Timeline at a glance

![Campaign timeline](nucleus_hybrid_log/timeline.svg)

| phase | dates | one line |
|---|---|---|
| 0 Pre-history | 2025-10 → 2026-10-13 | autoexp tooling; Qwen3 MoE speed work; 32B dense flagship (JUPITER); mHC / AttnRes / nGPT residual sweep; ComplexKDA release + scaling ladder |
| A Build-out | 10-14 → 10-16 | hybrid stack in Megatron 0.19 (L/C/N symbols, Engram, PKM, XSA, MLA, routed residual …); move to MN5 ehpc533; speed suites |
| B Rounds 1–4 | 10-17 → 10-19 | Megatron over torchtitan; round 1 invalidated (warm-up); AM optimizer; CKDA always; MoE shape; mHC-4 wins residuals |
| C Round 5 → decision day | 10-19 → 10-24 | s1/s2/s3 grid; LDM, KronLSTM, IAT, SSMax tried; classical Muown; 7:1 attention-first; FSDP + MoonEP; recipe frozen; both main runs launched |
| D GQA restart, pools, LDM | 10-25 → 10-29 | silent MHA bug; sub-Slurm pools; LDM chosen after the rematch; expert collapse |
| E Size vote, v2, v3 | 10-30 → 11-01 | pab; 84B-A2.9B-E80B; QB fails at scale; bias + global aux; 4k/16k/64k curriculum; v3 (LDM) unstable |
| F v4_2ph main run | 11-02 → 11-08 | mHC-4, 8k → 64k; 256 nodes; spectral cap + z-loss; head dim 256; inference / eval stack |
| G Hardening, recall gap | 11-09 → 11-13 | per-layer diagnostics; **8k → 64k switch at 23,691**; **Engram row-norm cap + clip + lr ×1 at 25k**; sparse-attention T-series; CKDA-branch and recall surgeries |
| H Testbeds, V layers | 11-14 → 11-18 | JUPITER testbeds; 84B on JUPITER; main run stops at 36,000; v4a → v4b / v4c; sparse audit |
| I v4b main line: sparse + packing | 11-18 → 11-23 | v4b chosen; per-token sparse attention studies; **cross-document packing at 51,000**; **per-token page_maxpool at 52,000**; illegal-address crashes |
| J Hardening, Engram fork | 11-24 → 11-30 | MoonEP short-routing fix; the 11-24 pool incident; **bf16 expert-gradient comm (+20 % with fixes)**; **Engram fork = main run from 62,900**; LDM post-fix parked; NaN retry; reproducible CKDA NaN; cns accounts expire 12-01 |

---

## 3. Pre-history (2025-10 → 2026-10-13)

- **2025-10 → 2026-02.** `oellm-autoexp` built: Hydra sweeps, SLURM submission, monitor and restart
  actions, multi-cluster support (JUPITER, LEONARDO, LUMI, MN5), cooldown chaining.
- **2026-03 → 06.** Qwen3-30B-A3B / 235B MoE speed comparisons (Megatron vs torchtitan, DeepEP) and the
  9B "baby" run on LEONARDO.
- **2026-07 → 08.** First hybrid comparison runs (07-29) and the residual-architecture sweep:
  - fused mHC went from 94.9 to 195.8 TFLOP/s and gave +0.055 at matched tokens;
  - no residual scheme moved the speed Pareto frontier.

  Also: the oellm 32B dense flagship on JUPITER, and the port to Megatron 0.19.
- **2026-09.** ComplexKDA (CKDA) released in the FLA fork (09-21), then the CKDA Megatron scaling
  ladder (09-28): 180 cells, 47M–1.7B × 6–50B tokens.
  - Offsets vs attention: CKDA −0.059, CKDA 3:1 hybrid −0.071 nats; hybrid vs pure ≈ −0.019, constant
    in scale.
  - Fit exponents: α 0.52 vs 0.40 for attention.
  - HP law: η* ∝ N^−0.417.

  This is the prior the campaign started from.

---

## 4. Phase log

### 4.1 Build-out (10-14 → 10-16)

- 10-14/15 **(user)**: build a broad ablation platform on Megatron `oellm/v0.19-hybrid` +
  autoexp `feat/hybrid-v0.19`:
  - all mixers (attention, GDN, mLSTM, KDA / CKDA, Mamba, short conv);
  - optimizers (AdamW, Muon, Muown, angular MuOwn);
  - residuals (mHC, AttnRes, nGPT, looped);
  - Engram, PKM, Canon, XSA, MLA, routed residual streams, LatentMoE, PLE, SWA, triadic and power
    attention, each with kernels and tests.

  No MTP in pre-training (user, "DeepSeek 4.1 also doesn't use MTP in pre-training").
- 10-15 **(user)**: move to MN5 account **ehpc533**, because the old ehpc390 scratch was full
  (4.20 / 4.00 TB). Code rules:
  - edit locally, mirror with `sync_to_marenostrum.sh` and a `SYNC_STAMP`;
  - every run goes through autoexp + monitor;
  - all CuTe / TileLang kernels live in the new `cute_kernels` submodule.
- 10-16: speed suite. Optimized 130M dense reference: 310–329 TFLOP/s (plain Megatron: 186).
  - **(user)** goal: every feature at ≥ 0.7× dense throughput.
  - Below that bar: power 0.40, triadic 0.42–0.46, mHC-4 0.54–0.58, KDA / CKDA ~0.66, Mamba2 0.59
    (user: "keep Mamba2 off").
  - MoE reference: 120M active / 1.2B total.

### 4.2 Framework, round 1, the redo (10-17)

- **Megatron over torchtitan.**
  - 130M: 320–344k vs 271–320k tok/s/GPU.
  - A3B-30B: ~6.6k vs ~3.6k tok/s/GPU (titan at 0.55×).
  - **(user)**: tok/s/GPU, not TFLOP/s, is the speed metric.
- **(user) goal**: speed-test a 3B-active model at 30–100B total, then pick the best ~3B-active hybrid
  MoE for ~10T tokens. Decisions made at small scale for **< 10k GPU-h** (round 1: 2k).
  - Feature gate: beat the parameter-matched base by > 2σ at equal lr / bs, at ≥ 0.7× speed.
  - Later sharpened: win at **two sizes** by > ~0.006.
- Round 1 (AdamW, s1/s2, datamix4): every feature beat attention. KDA + XSA −0.064, attention + XSA
  −0.051, GDN −0.032, CKDA −0.032.
- **(user) "38 steps warm-up is way too little."** Round 1 was declared invalid and redone with a 1k
  warm-up, stable phase only, comparisons at equal tokens, and per-run fits
  L = E + A(τ + t0)^−α. The stable-phase ranking matched the cooled ranking (Spearman 0.98–1.00).
- **AM beats AdamW by 0.10–0.12 nats** at each optimizer's best warm-up (AM wants none). Under AM the
  hybrid gains halve, and two features fail the gate:
  - GDN (+0.013 / +0.006);
  - the plain-attention output gate.
- **(user) "CKDA always", standard init.** The screen's CKDA had a spread α init and a linear gate;
  that is why KDA looked better. KDA vs CKDA is never offered as a choice again.
- **(user)** recipe for round 3:
  - all hybrids NoPE; attention gets qk-norm + XSA + output gate;
  - "fewer heads, head dim 128 everywhere". This is the origin of the production 16 × 128 attention.
    It was a fairness and kernel choice and was never screened.

### 4.3 Rounds 3 / 3B / 3C / 4 (10-17 → 10-19)

- **Round 3** (s1, 2.1B tokens, vs attention):

  | arm | AM delta | note |
  |---|---:|---|
  | CKDA 3:1 hybrid | −0.022 | |
  | CKDA 5:1 hybrid | −0.017 | |
  | mHC-4 | −0.059 | −23 % speed |
  | Engram (unmatched) | −0.070 | |
  | Qwen3.5-like GDN | +0.005 | |
  | nGPT | +0.24 | |

  **(user)**:
  - 5:1 is acceptable;
  - drop XSA inside CKDA;
  - nGPT gets its own lr sweep. It still ended 0.13 behind AdamW and diverged at 2× lr, so it was
    dropped.
- **Round 3B, MoE shape** (32 runs). At equal active size MoE gives −0.144 at 16×, with diminishing
  returns: 32× −0.157, 64× only −0.008 more.
  - Finer experts are slightly better.
  - Shared expert: yes.
  - **Sigmoid router + expert bias + aux 1e-4** is best (max_vio 0.6).
- **Round 3C.** Under AM the residual mixers ran ~4× too hot. `residual_mixer_lr_mult 0.25` recovers
  mHC-4 to −0.048.
- 10-18 **(user) production target**:
  - **beat Qwen3.5-35B-A3B on inference cost and quality at Q4** (24–32 GB GPUs, DGX Spark);
  - ~600k (up to 1M) GPU-h;
  - kernels written in-house.

  The sizing doc recommended 39B-A2.7B (160 × 768, top-5 + 1) over 80B-A3B: it fits 24 GB at Q4, and
  64× sparsity gains only 0.008.
- 10-18: a "political" Qwen3.5-arch baseline runs in parallel ("conservative").
- **fp8 rejected** (10-18): −5 to −8 % at A3B, because quantize overhead exceeds the GEMM gain at
  expert width 512–768. bf16.
- **Round 4 / 4R** (s1, step 4000, vs `h5_moe`):

  | arm | delta |
  |---|---:|
  | mHC-4 | **−0.049** (after the log-space Sinkhorn NaN fix) |
  | routed 3-of-8 keyed + mixing | −0.030 |
  | mHC-2 | −0.025 |
  | LatentMoE | −0.021 |
  | routed 1+1-of-8 | −0.004 |

  The user had preferred the routed residual for its novelty. 10-19 **(user) "so mHC is a go-to
  here"**: routed residual called off.
- 10-18/19 **(user)**: pre-training at 8k, then 16k, with document masking. BOS at every document
  start; `eod_mask_loss` off.

### 4.4 Round 5 and follow-ups (10-19 → 10-24)

Round 5 protocol: flag mix, 8k, document masking, AM without warm-up, s1/s2/s3, equal active and total
MoE parameters, 4000 steps. See [screen deltas](#6-screen-results-in-one-figure).

- **mHC-4 ×0.25**: −0.051 / −0.040 / −0.037 (s1/s2/s3), shrinking ~N^−0.18.
- **Qwen3.5-like GDN 3:1**: +0.023 / +0.012 / +0.004, i.e. CKDA leads at every size. The lead narrows
  with size and grows with tokens.
- **LDM** (Linear Depth Memory, our institute's paper; user asked for it 10-19): ×2 lr −0.068 vs
  plain, ahead of mHC-4 at s1/s2.
  - But it had the **worst retrieval from 8k up**: 64-fact at 32k, 0.24 vs 0.76.
  - Speed: 81 % of mHC-4 under FSDP.
- **Engram**: replacing experts at equal total parameters gives −0.012 to −0.018. The gain shrinks with
  tokens.
  - 10-20 **(user)** "go for Engram as it's such a clear improvement".
  - 10-22: Engram at 30 % of parameters.
- **KronLSTM / CKLSTM**:
  - loss ≈ CKDA (+0.004 at s2/s3);
  - 64k long-document NLL +0.42;
  - 64-fact retrieval at 64k 0.04 vs 0.30.

  10-23 **(user) "CKDA it is."**
- **IAT** (internal attention, user-requested, parameter-matched by cutting whole experts): +0.010 to
  +0.084 behind mHC-4 and slower. **(user) "stay with mHC-4, DeepSeek did a good job there."**
- **SSMax**: dropped by the user, because the qk-norm gain already provides a temperature. log-n
  scaling is used at eval only.
- Cooled s3 downstream: CKDA + mHC-4 mean 50.3 vs Qwen-like 48.4. Multi-key retrieval at 32k: **0.84**
  vs 0.24 for plain CKDA. 4-bit RTN costs every architecture the same (+0.004–0.006).
- **7:1 vs 5:1** (s2 + mHC-4): +0.003 loss, but **better on every long-context metric** (64-fact at
  64k: 0.62 vs 0.12).
  - **(user)**: 7:1, NSA-style sparsification later on top.
  - 10-23 **(user)**: block 0 is always attention ("attention first"; neutral in loss).
- **Optimizer.**
  - The user found a hidden 1/(1 + 0.001t) direction-lr decay in angular MuOwn and called it "crazy"
    for 10T.
  - A long-horizon tiny study (100k steps) showed **classical Muown −0.075 vs AM p = 1**, AdamW
    +0.094. Crossover ~18–20k steps.
  - 10-24 **(user) "No weight decay, classical Muown it is."**
- **Parallelism** (10-23/24): PP4×VPP2 carries the 4× / 8.5× wide residual stream in its p2p traffic.
  Megatron-FSDP ZeRO-3 + MoonEP + double buffering reached **7,537 vs 6,151 tok/s/GPU** at 8 nodes.
  The EP agent built per-matrix-owner Muown for FSDP.
- **EP backends**:
  - HybridEP is the best vendor library in-node;
  - DeepEP / HybridEP internode are impossible on MN5 (4 GPUs per node, no NVSwitch, no IBGDA);
  - the in-house **MoonEP** reached 195–236 TFLOP/s on Qwen3-30B-A3B.
  - Manual GC + no mmap: +16 % tok/s on the document-masked hybrid.
- **Data.** 10-22: the flag data contained verbatim GSM8K / MATH500. Decontamination by whole-document
  drop against all benchmarks, with a 70 % verbatim-run rule (user) → **flag-decon-v1** (0.133 % of
  13.5T tokens dropped), the production default from 10-24.

### 4.5 Decision day and launch (10-24 → 10-25)

**(user) "full go"**: the recipe frozen on 10-24.

| axis | decision | why |
|---|---|---|
| mixer / ratio | CKDA, 7:1, attention first | long context at 7:1; CKLSTM / GDN / KDA rejected |
| residual | mHC-4, mixer lr ×0.25 | LDM rejected for retrieval and speed (reversed 10-27, see §5.1) |
| optimizer | `muown_classical`, no WD, constant lr **8.5e-4** (η ∝ N^−0.417 law, no sweep), no warm-up | long-horizon study |
| details | untied embedding / head, head-wise QKV Muon (−0.005), SwiGLU clamp 10, fp32 router, Engram lr ×5 (DS-V4.1) | screens / DS-V4.1 |
| batch / context | gbs 64M tokens (4096 × 16k), document masking, BOS | batch law; 49 % of flag tokens in documents > 8k |
| MoE | sigmoid + bias + aux 1e-4 | round 3B |
| data | flag-decon-v1 | decontamination |
| systems | FSDP + MoonEP EP4, async checkpoints | 7.5k tok/s/GPU at 8n |

Launched the same day:
- **ambitious v1** = 51B-A2.9B-E40B (216 experts, Engram 40B), 32 → 128 nodes, ~5,000 tok/s/GPU;
- **conservative q35** = the colleague's Qwen3.5-35B-A3B replica (GDN 3:1, 256 × 512 top-8, AdamW 1e-3,
  2048 × 8k). On HSDP it ran at 6,430 tok/s/GPU on 32 nodes, then ~4,100 on 128 nodes.

Before the launch, the colleague's original q35 run had died at its first save: MoonEP replica ids came
from the dense DP rank. The fix (44a703806) would otherwise have killed ambitious too.

Campaign budget for the decisions: 2k → 3k → 5k → 7k → 7.5k → 8k → 9k GPU-h. ~8.4k had been used by
10-24. The cap reached 10k on 11-09 with the fp16 screen.

### 4.6 GQA bug, pools, the LDM flip (10-25 → 10-29)

- 10-25: equal-token eval marks (ambitious 500·2^n = conservative 2000·2^n), hard-linked into
  `ckpt_eval`.
- **10-26: the silent GQA bug**, found during the HF export. `num_query_groups` is ignored without
  `group_query_attention: true`, so both main runs and every campaign screen had trained MHA. For q35
  that meant 8× the KV cache and +6.7 % active parameters.
  - **(user) "major problem, we'll have to restart it all."** Both runs restarted fresh with GQA.
  - Ambitious v1 ran to ~2.6k steps (~176B tokens) before being cancelled.
  - The q35 run_2 MHA run (10.1k steps) is kept as a reference.
- 10-26/27: **sub-Slurm-job pools**. Multi-day host allocations run many runs; queued cns144 jobs are
  adopted; `pool_ctl` handles singleton, preempt and packing.
  - One degraded NIC (as02r4b16) had halved 128-node speed. Only `fsdp_comm_bench` found it.
- **10-27: GQA rematch** (final recipe, classical Muown). LDM ×1 vs mHC-4: s1 +0.0003, s2 −0.0149,
  s3 −0.0075.
  - LDM has the best long-document NLL.
  - The retrieval deficit disappears with GQA.
  - Authors' CuTe-under-recompute path: 92 % of mHC-4 speed.
  - **(user) "LDM is the residual."**
- 10-28: **ambitious restarted on LDM** (`main_ldm`, 64 nodes, 5,450 tok/s/GPU).
  - Grad spikes from ~600 (max 22k); cancelled at 1,038.
  - Normalized / nGPT streams on LDM: +0.145 or divergence. Rejected.
- 10-28 **(user)**:
  - ambitious configured for 12T (~630k GPU-h); train past 10T, then decide;
  - q35 may stop at ~1T;
  - no late node-count switches (the cyclic sampler repartitions data). The reference-layout sampler
    lifted this rule on 11-01.
- 10-29: **flag-decon-v2** (v6 references, 0.234 % dropped) + **agent tokenizer** (59 chat / agent /
  FIM delimiters in unused slots) = default data (user). A comparison with OpenEuroLLM's "-pure" sets:
  theirs drop 7–15× more documents, with little overlap.

### 4.7 Stability, the size vote, v2 and v3 (10-28 → 11-01)

- **Expert runaway diagnosed (10-29/30): single-expert spectral collapse.**
  - One expert per deep layer: stable rank 200–300 → single digits, gain ~10× the median.
  - Frobenius and row norms stay flat, so norm caps cannot see it.
  - Step-driven: Muown without WD rotates ~1/√t.
  - Fix: **pab** (h ← h / max(rms(h), 1) inside SwiGLU): s3 −0.005, −0.1 % speed. **(user)** into
    production 10-30.
  - Spectral cap κ 2/3/5, stable-rank floors, peri-LN, v / g WD and clamp 5 lost or faded.
- **QB** (quantile balancing): −0.013 to −0.018 at s1/s3. 10-29 **(user) "we should really use QB
  alone"**. EMA 0 blew up in the reproducer, so EMA 0.9 + pab.
- **Size.**
  - 64-node sweep: step ≈ 33 s + 0.081 s × experts; 288 experts is the uncapped limit.
  - NCCL / MoonEP hold ~11.5 GiB outside PyTorch, hence `per_process_memory_fraction 0.80`.
  - **(user) maximize size at ≥ 4,500 tok/s/GPU**: experts can be offloaded at inference, and Engram is
    cheap at batch 1 (host RAM / NVMe).
  - 10-30/31 vote → **e360 + Engram 80B ([2,3,4] + sign hash, never screened) = 84B-A2.9B-E80B**, cap
    0.80, 8 NCCL channels: 4,535 tok/s/GPU at 128 nodes.
- **FP8 expert-weight all-gather** (E4M3 1×128): +5.4 % speed, +0.005 loss (≈ a one-step delay).
  Adopted (user): "somewhat QAT; inference is FP8 anyway". fp8 GEMMs stay rejected (0.82× bf16).
- **v2 starts (10-31), all killed within hundreds of steps:**
  - QB at 360 experts × 128 nodes: max_vio 35, 1,811 near-dead and 788 ghost slots;
  - plain `aux_loss` at mbs 1 × 64k turned out to be per-sequence balancing, forbidden by the batch-1
    inference target (user);
  - `global_aux_loss` was 1/DP too weak (Megatron 24a814eba).

  **(user)**: QB dropped. Balancing = **expert bias 1e-3 + fixed global aux 1e-4**, never per-sequence.
- **ambresid** (16 nodes, ~300 steps): mHC-4 led LDM by 0.019–0.031. **(user) "LDM one final time in
  v3, else mHC-4."**
- **Context from scratch** (`ctxlen4n_s3`): short context learns faster; a 4k start beats
  64k-from-scratch by 0.04 at 64k. **(user)** curriculum **4k → 16k → 64k (2 / 8 / 90 %)**, 2^26 tokens
  per step.
- **Data v8ml** (10-31): 80 % OpenEuroLLM v8 English (12T, decontaminated, 1.73 % dropped) + 20 % flag
  multilingual, split by document into frozen curriculum stages. Seven fixed held-out validation sets
  from 11-01: all, web_en, multilingual, code, math, reasoning, long_64k.
- **v3** (10-31 20:25): 84B-A2.9B-E80B, LDM width 128, pab, bias + fixed global aux, CKDA β on Adam.
  - Phase 1 at 28.6 s/step.
  - **11-01: destabilized**: grad norm 0.22 → spikes of 190 at 1,730, loss 1.51 → 1.59, front MoE
    routers collapsed, front LDM write ratio 1.3 → 8.2.
  - **(user) "we should go with mHC-4 now."**

### 4.8 The v4 / v4_2ph main run (11-01 → 11-13)

- 11-01 23:35: **v4** = the v3 recipe with mHC-4 (27.1 s/step), plus `v4_ldm` (embedding RMSNorm) as
  a last LDM try.
- 11-02: replaced by **v4_2ph** (user, prompted by an external request):
  - 8k (gbs 8192) → 64k (gbs 1024) at step 23,691, restarted from scratch;
  - **option8_1** data mix;
  - embedding / router WD set to 0 (user).

  Packed checkpoint scalars cut 128-node save / load from 10 min / 43 min to 90 s / 13 min.
- 11-03 **(user) policy**: never reschedule, update, requeue or cancel Slurm jobs without permission
  (priority). Recorded in `AGENTS.md`.
- 11-04: **v4_ldm stopped for good at 2,244** (user: "indeed broken"). LDM led by 24 mnat at step 500
  but fell behind by step 2,200. **mHC-4 is final.**
- 11-04: **q35 ended for good** (user). Its last segment trained to 65,266 (~1.10T tokens) on 11-03
  and failed on a network error. The notes cite 63,897; see §7.
- 11-04: watchdogs removed except critical ones, none on cns144 (user). Watchdog auto-cancels had
  released held hosts and drained priority.

v4_2ph lineage by step:

| step | date | change |
|---:|---|---|
| 0 | 11-02 | 8k phase, 128 nodes (p129) |
| 5,909 | 11-04 | **128 → 256 nodes** via `pool_ctl`, same data order (reference-layout sampler): 14.65 s/step, 4,474 tok/s/GPU |
| 6,000 | 11-04 | save-after-validation host OOM (persistent validation workers, +120 GB/node) → fixed |
| 9,118 / 9,789 | 11-05 | **routed-expert spectral cap ramp 80 → 15 + output z-loss 1e-5** (one runaway expert per deep layer, fc2 σ 43–47× init; deep stream RMS 2 → 7.5) |
| 9,815 | 11-05 | **attention head dim 128 → 256**, function-preserving widening (loss 1.220 vs 1.221, +1 % step time) |
| 12,360 | 11-06 | k re-seed: new q/k channels were stuck (bilinear, no first-order gradient) |
| 14,900 | 11-07 | ~1T tokens (train 1.176, matching the 11-04 forecast of 1.18) |
| 18,578 | 11-08 | 256 nodes on p264. A flapping IB port (as07r2b24) had slowed steps to 15.75 + spikes; excluded → 14.9 s |
| 22,304 | 11-09 | restart for per-layer grad-norm diagnostics. Spikes come from layer-0 attention and the Engram tables (~60 % of spike norm²) |
| 23,691 | 11-09 | **8k → 64k context switch** (phase 2: gbs 8192 × 8k → 1024 × 64k, same 67M tokens/step, opt81 stage-2 data). 17.2 s/step (−13 %): attention straggler on long documents, one sequence per rank. Train loss +0.013 at first (1.138 → 1.151) |
| 25,000 | 11-10 | **Engram row-norm cap 13 → 7** + own Engram grad clip 1.0 + Engram lr ×5 → ×1 (user, "all in one go at 25k"); details below |
| 32,105 / 32,462 | 11-11 | GPU faults, automatic retries from rolling saves |
| 35,900 / 36,000 | 11-13 | host OOM at the persistent save (~70 GB/rank) killed nodes; the pool marked all nodes dead. **Main run stopped**; continued only through the V-layer arms from the 35,900 save |

**The 8k → 64k switch (step 23,691, 11-09 ~21:00).**
- Planned since 11-02. The phase-1 document set holds exactly 1.59T tokens (23,691 steps).
- On 11-09 the user considered postponing the switch to 2T (step ~29,800) for "one clear second phase".
  Moving it would have repeated ~26 % of the stage-1 documents or needed a re-split, so the user kept
  23,691: "maybe we should just keep going".
- The two interventions were deliberately separated: the user put the Engram restart at 25k, not 24k,
  "so we can distinguish the effect of the ctx extension and the stabilization".
- Validation long_64k improved from 1.363 at 20k to 1.295 at 24k and 1.247 at 35k.
- The −13 % throughput comes from one 64k sequence per rank, so the longest document sets the step time.
  Only sparse or linear attention fixes that (§4.12).

**The Engram row-norm cap (step 25,000, 11-10).**
- **Why.** The 11-09 diagnostics showed the Engram tables carrying ~60 % of the gradient-spike norm² and
  leading most spikes at the end of phase 1.
  - Nothing normalizes between the Engram output and the residual stream or the LM head, so a few heavy
    rows feed in directly. At checkpoint 24,000: mean row norm 4.37, p99.999 7.03, max 9.5 / 12.8.
  - Engram lr ×5 had been copied from DS-V4.1, where it scales a Sinkhorn-balanced update. Our Adam took
    5–18× larger steps than intended.
- **What (user, 11-09/10, "all Engram fixes in one go at 25k").** The restart happened exactly at
  25,000; it was queued at 04:19 and started at 10:16 on host004.
  - Per-row L2 norm cap ramped from 13 to 7 over 1000 steps (≈ the p99.999 of the checkpoint;
    DS-V4.1-like magnitudes). Megatron `7c67b1193`.
  - Separate Engram gradient clip 1.0 (`--engram-clip-grad`, `d2081946c`), so table spikes no longer
    clip the dense model's update.
  - `engram_lr_mult` 5 → 1.
  - A Sinkhorn ×5 table optimizer (DS-V4.1 style) was screened at s3 (+1.9 to +2.7 mnat vs Adam) and not
    deployed. An untested Adam → Sinkhorn resume was the other reason.
  - From 11-10 on, continuations use `p2cont` (latest checkpoint).
- **Effect.**
  - A transient at 25,006–25,036: grad norm up to 20.8, loss +0.003 at peak, +0.0009 on average.
  - Train loss 1.141 (24.9–25.0k) → 1.138 (25.0–25.1k).
  - By 26.1k the cap touches only ~10.3k of 1.247B rows per step (0.0008 %); max pre-cap norm 7.003.
  - Grad-norm spikes > 1 became more frequent (2.8 % → ~5–7 % of steps), but smaller. The Engram-led
    share fell from 69 % to 49 %, and the own clip isolates them from the dense update.
  - The user still saw heavy spiking at 26k (11-10). The later spikes come from layer-0 attention, and
    the QK-norm gains already bound logits at ~20.
  - Open from this thread: a loss penalty on capped rows (a real downward gradient), the Sinkhorn
    optimizer, and converting the first MoE layer to dense.

**Ambitious vs conservative, loss.** v4 losses are recalibrated to q35's flag mix: opt81 trains
~0.09–0.11 nats lower at equal tokens.

| tokens | v4 (recalibrated) | q35 | gap |
|---|---:|---:|---:|
| 67B | 1.639 | 1.699 | −0.060 |
| 537B | 1.344 | 1.484 | −0.140 |
| 1.07T | 1.284 | 1.452 | **−0.168** |

- Raw tail slope: v4 0.105 vs q35 0.045 nats per e-fold of tokens.
- On the fixed validation set "all", v4 reached q35's 1T level after ~2.65k steps (~180B tokens).
- The 10-29 q35 "plateau at 1.473" fit was falsified on 10-30. Fit only the tail.

### 4.9 Inference and evaluation stack (11-01 → 11-09)

- **HF / vLLM exports** match Megatron to 3e-5 – 7e-5.
  - vLLM fork `oellm/main` (v0.32) carries the `oellm_ambitious` and `oellm_q35` ports.
  - A Triton current-device bug in the FLA fork caused silent NaNs in multi-GPU HF; fixed.
- **Fast decode** (exp 012): **100 tok/s per request at batch 1 per GPU** (was 20), via full decode
  CUDA graphs, UVA Engram tables, fused kernels and FP8 w8a16 experts.
  - HF prefill fast path: 22–34k tok/s.
  - vLLM engine start 1298 s → 209 s.
- **FLAG eval suite**:
  - 438 rows in grouped one-load runs, with queue workers;
  - typed launcher (`scripts/evals`);
  - oellm-eval node-local runner on MN5 pools and JUPITER (11-09).
- **Eval-context bug**: every ambitious vLLM eval before 11-06 16:50 ran at `max_model_len` 2048 (the
  export had no `max_position_embeddings`), while q35 used 8192. Fixed with a 64k–100M limit (NoPE).
- **Winogrande closer-mention bias**: every ambitious checkpoint picks the nearer entity 66–74 % of the
  time (gold 49 %); q35 and the 32B sit at ~50 %. It reproduces in Megatron itself, so it is a model
  property. The 0-shot gap mostly vanishes at 5-shot (72.2 vs q35 73.1).
- Aggregate FLAG score (normalized): ambitious 13k–15k ≈ 0.45 vs 32B@300k 0.498.
  - Ambitious is ahead on knowledge, MMLU, multilingual and math, and +18 pp on IFEval.
  - It is behind on reading comprehension and coreference.

### 4.10 The recall gap and surgeries (11-09 → 11-16)

**Gap at 35,603 vs our 32B dense:** CoQA F1 −15.3, SQuAD v2 F1 −13.2, Winogrande −3.6.

- Contamination explains none of the SQuAD / Winogrande / WSC gap and 10–18 % of the CoQA gap
  (contamination split, 11-10).
- **CKDA branch post-fit** (11-09/10, from 23,300; budget 6k → ~8.4k GPU-h): attention, KronLSTM or
  kvshare replacing CKDA at layers 9/25/41, with crossfade and calibration. No arm beat the `drop`
  control by more than ±1.5 pp.
- 11-10/11 **(user) /goal**: find an architecture intervention worth +8 pp on SQuAD / CoQA /
  Winogrande. Constraints:
  - "brain surgery", not a retrain;
  - keep the early complex-eigenvalue CKDA layers;
  - Engram stays (user 11-11 / 11-15).
- **Inference knobs** at 23,500:
  - Engram ×0 → Winogrande +4, Belebele −30;
  - capping CKDA β at 1 → −10 on everything. **β > 1 is load-bearing; CKDA is not the culprit.**
- **Broad session** (11-12/13; kv8, kv16, post4, cgqa arms from 23,300): decision rule not met.
  Plain phase-2 training itself gave +3.5 CoQA.
- **Diagnosis** (11-14):
  - SQuAD v2 is ~⅔ over-abstention (21–24 % vs 4–7 % for the Qwens) and ~⅓ precision.
  - SWDE / FDA copying is at Qwen level.
  - A 1.7B fine-tuning probe closes the hybrid's SQuAD deficit with a general SFT mix.
  - User correction (11-14): the CoQA / SQuAD gap to our **own** 32B is substantial and flat over
    1.9T tokens. It was not dismissed as post-training behaviour.
- **a31** (11-13): 3:1 surgery from step 1000 with random attention layers. Inconclusive; queued.
- **JUPITER small31 testbed** (0.5B, 20B tokens, 11-14/15):
  - 3:1 from scratch beats 7:1 by +5–7 CoQA. But q35c (3:1, same data) at 1T is **not** better than
    ambitious, so the ratio does not explain it at scale.
  - Stitching arms: K (additive kvshare) −0.0071 val, +2 FDA; D2, DK2, W, T.
  - No arm passed the +2 pp gate.
- 11-15/16: **84B brought up on JUPITER** (checkpoints and data byte-identical; step 35,901 Δ 1e-6).
  - DK03 (K + rest dropout 0.3) on 256 nodes reached 35,999.
  - It crashed at the 36,000 validation (`misaligned address`), then stale GPU processes and an async
    save with no metadata followed.
  - **(user)** cancelled JUPITER and moved back to MN5.

### 4.11 V-layer insertion: v4a → v4b → v4c (11-16 → 11-18)

- 11-16 22:32 **(user)**: drop the parallel K branch, which was unconventional and hard to integrate.
  Instead, **insert shared-KV attention as first-class "V" hybrid layers** (v4a), at 9/25/41/58/74/90,
  reading K/V from attention 0/18/35/53/70/87.
  - Effective attention share goes from 12.5 % to 22 %; no extra KV cache.
  - **(user)**: it must be a real open-ended continuation, not a test.
- Surgery bugs found along the way:
  - missing mHC mixer keys;
  - a rename chain that lost 118,650 keys;
  - doubled optimizer FQNs;
  - `num_layers` 98 → 104;
  - **Engram hash seeds derive from `layer_number`**: the insertion re-seeded the second Engram layer
    (+0.16 loss), fixed by pinning;
  - V layers had no input norm.

  V6 verified 1:1: +152,188,578 params.
- **v4a was inert.** Under Muown a zero-init `o_proj` has zero row magnitude and zero direction, so it
  gets no update. Readouts at 35.9k–36.9k: parity. RULER: a niah_multiquery regression (−41 pp at 4k).
- 11-17 **(user)**: wrap the whole block in a gate, with tests showing no change when unconfigured.
  - **v4b** (`v4b_learned`, host008): copy-init (q / gate / o / q-norm copied from the source
    attention) + two learnable zero-init gates. Step 35,901 = control exactly (1.102696 vs 1.102695).
    The gates open only at Adam's scalar step size (`g_v` 0.012 → 0.12 by 37,000).
  - **v4c** (11-17 23:47, user, replacing v4a): the same copy-init with a deterministic 100-step ramp,
    so the branch carries full weight from 36,000.
- **36,000 crash, root cause** (11-18): the user insisted it lay in the v4a → v4b code diff, and was
  right.
  - A `torch.compile`d unfused mHC coefficient kernel got a misaligned buffer under recompute, but
    only on arch-metrics steps (interval 500).
  - Fix: eager mHC on metrics steps (1f7bcd072), plus DTensor-safe gate metrics.
  - A separate OOM gave the rule **one save per boundary step**: two async saves one step apart double
    the resident state-dict copy.
- **11-18 readouts at 36,900** (paired vs control):

  | arm | mean of 11 rows | SQuAD v2 F1 |
  |---|---:|---:|
  | v4a | +0.32 pp | |
  | v4b | +0.9 pp (10 of 11 up) | +1.47 |
  | v4c | −0.15 pp | |

  The same arm's paired delta flips sign from checkpoint to checkpoint; the drift is ≥ 1 pp.
  Validation is the one consistent signal: **v4b long_64k −0.015** at 36k and 37k, better on 6 of 7
  sets.
  - Eval agent's reading: the gap to Qwen / 32B is tokens × data (~2.4T vs ~36T for Qwen3), not
    attention capacity.
  - **(user)** keeps the insertion for long context and picks the survivor after the matched 38,000
    evals.

### 4.12 Efficiency and attention sparsification (11-04 → 11-18)

Midtraining / efficiency campaign ([`campaign_3b_hybrid_midtraining.md`](campaign_3b_hybrid_midtraining.md)).

- **Targets (user, 11-04):** 10M context at batch 1 and 500k at batch 16 on a 24 GB RTX 3090 / 4090.
  No FP4.
- **(user) 11-05:** retrofit on v4 only, no pre-training restart.
- **Expert offload**, the "practical recipe": one-layer-ahead prefetch from the previous router
  (R@10 0.91–0.95), a recency cache, and substitute-on-miss (+0.001–0.004 NLL).
  - 3090 Ti bench: ~45–48 tok/s at batch 1, PCIe-bound.
- **Sparse attention**:
  - T1: dense v4 extrapolates to 512k without collapse.
  - T2: training-free page selection is loss-neutral at 64k.
  - Selectors at s3 (t11, 2000 steps, gap to dense):

    | selector | gap |
    |---|---:|
    | **page_mean_pg** | **+0.017** |
    | learned indexer | +0.019 |
    | NSA | +0.027 |
    | LSA | +0.047 |
    | CSA2 | +0.052 |

  - **No sparse arm is faster than dense at 64k** on the production shape, so phase 2 stays dense.
- **MTP**: parallel latent MTP matches depth MTP at half the cost; neither improves the main loss.
  **INT4 QAT** through the FSDP gather: +0.4 % step time, recovers ~40 % of the PTQ gap.
- **11-18 sparse audit, Phase A** (user: "be suspicious"). Each "fancy" method had a concrete flaw in
  our setup:
  - NSA: Muown trained its new matrices;
  - CSA2: entry logits miss +log m, and averaged keys have 0.49× RMS, so entries get ~32 % of the
    dense mass;
  - LSA: ~1000 tokens before the window were unreachable.

  page_mean is exactly MoBA. Fixes landed in Megatron. **Phase B (t16, on the v4b data mix) is
  queued.**
  - Decision rule: switch from page_mean_pg only if a faithful method wins by > 0.01. KV size is not
    a criterion, since the shared KV is already small.

### 4.13 v4b becomes the main run (11-18 → 11-21)

- 11-18 16:09 **(user)** stopped v4c: "It didn't give a 'clear advantage' and v4b seems to grow its new
  attention layers in impact decently". 16:55 **(user)**: "the v4b run should now take over as the 'new
  main' run". 23:39: "v4a and v4c are retired now, also v4. So v4b is our choice now."
  - The choice was made on validation, not recall: v4b was better on 6 of 7 sets at 37k, long_64k
    −0.015. The matched recall readouts (v4b@38k +2.26 SQuAD F1, @39k +1.45 pp mean) sat inside the
    adjacent-checkpoint swing (−1.66 pp SQuAD in 100 steps).
  - v4_cont was retired at 39k rather than the proposed 40k (user: "We'd save quite a bit on compute");
    final save 39,218.
- 11-18 **(user)**: a persistent checkpoint every 1000 steps, each hard-linked into `ckpt_eval`; v4b always
  on 256 nodes, "using the best nodes we have". 11-20 **(user)**: restarts must load the run's own latest
  checkpoint (`--load main/ckpt`); pool restarts had reloaded the source tree.
- Hosts: host008 → **host009** (11-20 16:22, exit save 44,576) → host010 (11-23) → host011 (11-25) →
  host012 (11-28). A promoted 264-node successor starts the moment its predecessor frees its nodes.
- host009 ran 7 % slower (20.8–21.0 vs 19.3–19.5 s/step) from the handover on, with identical arguments.
  One GPU at PCIe x8 (as02r2b25), found by a live `srun --overlap` probe, explained most of it
  (→ 19.65 s on 11-22); the rest was never explained.
- 11-19 22:04: overlapping retries died in `torch.cuda.set_device` (the previous processes still held the
  GPUs) → pool `retry_delay_s` (180 s). 11-20: a GPU full before the run (as01r2b12) crash-looped the host
  for ~4 h.

### 4.14 Sparse attention: from t16 to per-token selection at 52k (11-18 → 11-23)

- **t16 (Phase B, s3, paired vs dense at 3000):** page_maxpool_pg +0.015, page_mean_pg +0.019, LSA +0.028,
  NSA +0.033, CSA2 +0.048. The audit fixes did not change the ranking. **(user) 11-19: CSA2 not
  adopted** (its 4× KV saving is cheaper via host offload of a page method plus FP8 KV).
- **Inference.** The HF model carries the sparse selector (parity with Megatron ≤ 4e-4 on all six arms).
  Block-wise selection breaks retrieval at inference for every selector (2–4 %, passkey included): the
  question token reuses a selection its block's first query made before the question. Selecting per token
  for the prompt tail and at decode restores it. Beyond 64k (t22/t23, up to 1M), the learned selectors
  (page indexer, D-LSA, CSA2) never beat parameter-free page_maxpool; per-token page_maxpool matches dense
  on kv retrieval at 128k–1M after adaptation.
- **(user) 11-19:** "we should have also per token selection in training … train faster (reasonably)
  than dense for 64k". A rowmask Triton kernel and a token backend followed.
  - **Causality leak** (11-20): the per-token arms trained *below* dense (−0.014). Block candidates were
    voted by all queries of the block, so a later query decided what an earlier one could see, through a
    non-differentiable mask. Fixed (first-query candidates) with a test that every selection mode is
    causal.
  - s3 gaps at 3000: pure per-token +0.002, block page_maxpool +0.015, Quest per token +0.0065.
- **Speed.** 24 host syncs per forward (fixed, sync-free), and a Triton autotune that ran mid-step on the
  first rank to meet a short document (a 1.5 s straggler for everyone; fixed with a warm-up). After that,
  at 64k on trained weights: dense 18.35 s; one selection per 16 queries 15.4 s (−16 %); block-wise 15.75 s;
  per token ≈ 17.0 s with spikes.
- **Production-scale cost, paired branches of the main run** (main-run data order, the main run's logged
  losses as the dense arm): t21 from 46,000: block +0.009, per 16 +0.0056, per 8 +0.0043, per token
  **+0.0022**; t24 from 51,500 on the cross-document data: per token +0.0025 (last 20 steps +0.0018).
- **11-22 (user):** "I think per token should be our first target", then "prepare it and do the switch at
  52k". From 52,000 the main run uses page_maxpool, per KV group, selected per token, rowmask kernel
  (page 64, top 32, window 512, 1 sink).
  - The first hours ran 20.9–21.9 s: allocator fragmentation from per-token tensor sizes that changed with
    every layout. **(user):** no capping of page unions ("they are real attention patterns"), memory cap
    stays 0.80, "Ideally, we'd want constant tensor sizes". Constant-size fix on 11-23 01:11: 17.8 s median
    (3,680 tok/s/GPU).
  - Validation shows a +1.2 mnat plateau at 51k–52k (the backtest, §4.21), in line with the branches.

### 4.15 Cross-document packing (11-21 → 11-26)

- **Why.** At 64k with document masking, the rank holding one long document sets the step time (§4.8).
  Attention across related documents fills that idle time with useful context.
- **(user) 11-21:** remove document masking, pack semantically similar documents, "replay _just the
  dataloader_", no metadata, never hardcode the start step. Pipeline (`docs/cross_doc_seqs/`):
  - exact replay of the run's sampler, blend and GPTDataset indices (checked against Megatron);
  - one vector per document (Qwen3-Embedding-0.6B, Matryoshka 256 / 128 dims, vLLM pooling ~790
    docs/s/GPU);
  - hierarchical spherical k-means + centroid chains, near-duplicate classes and copy placement;
  - Megatron `--packing-plan-path` / `--packing-plan-boundaries {doc,group,none}`: the plan only reorders
    which pieces share a sequence; the same documents and token counts per window are kept. Megatron
    refuses a plan whose sampler geometry differs from the run's.
- **11-22 (user): "Go ahead with the switch at 51k in group mode"**, one window 51,000–61,000
  (`q3e256_g51000`, coherence 0.22 → 0.52, checkplan 0 failures). Group mode cuts `cu_seqlens` at group
  ends (attention, CKDA state, conv, Engram n-grams); a document end inside a group is only a BOS.
  Train loss drops ~8 mnat without learning (easier context); validation is the comparable curve.
- Embeddings for the rest of the run (63k → 236,733) were done the same day in 1,738 one-node jobs
  (user's design); all 19 plan windows to the end were built by 11-23.
- **11-25: the groups were short.** 15.7 segments per 64k sequence, token-weighted 17.7k, 16 % of tokens in
  segments ≥ 32k: near-duplicate copies were scattered as one-document groups. **(user):** "change the plan
  from there on - so B". Rebuilt as copy pools + groups up to 131,072 tokens (`q3e128p2_g<start>`,
  61,000 → 236,733): 2.2–2.4 segments per sequence, token-weighted 53.5k, 84 % of tokens in segments
  ≥ 32k, coherence 0.63, 0 conflicts. Live from step 61,001 without a restart: the run started 11-26 at
  59,801 already carried the new plan list (**(user)** "I'd like to reach 60k steps first"). Window 121k still has 2,814 copy clashes (code fixed in 98f4edad) and must be
  rebuilt before step 121,000.
- **Index bundle** (user: "for cache generation, we should always use a one node job ahead"): one mapped
  file for all 3,211 cached indices; dataset build 37 s vs 86 s at 128 nodes, same data order. The
  main run's 12–25 min dataset starts were mostly GPFS contention.

### 4.16 Illegal addresses, MoonEP and the 11-24 incident (11-20 → 11-25)

- From 11-20, `cudaErrorIllegalAddress` crashes on different nodes (45,293, 45,902, then four in a row
  from ~54,400). The dense crash at 54,913 cleared the sparse code; **(user)** "stop the restart now and
  'branch out' … use CUDA_LAUNCH_BLOCKING" (t29: no crash in 33 steps). CUDA core dumps were armed.
- 11-24 03:07 the first core dump: an out-of-bounds store in MoonEP's planning kernel. The fence fix
  (MoonEP e9e8238) then trapped deterministically at ~56,472 and exposed the real bug in Megatron's
  `dispatch_preprocess`: a token routed to fewer than k = 5 experts got junk indices from
  `masked_fill(-1).topk(k)`, while `tokens_per_expert` counted the real ones. Fix
  `dense_topk_from_routing()` (pads at weight 0 on a routed expert, bit-identical on k-hot rows), +2.9 %
  step time; **(user)** "Ok let's keep it then." The crashes had only appeared after packing (51k), which
  produces such short rows more often.
- **11-24, a day lost to the pool** (15 blockers, `docs/hiccups/20261124_marenstrum_v4b_ambitious.md`):
  - successor submissions silently dropped the enqueue overrides: dense attention, no packing plans
    (20.7 s); wrong-recipe saves set aside, restart from 56,000;
  - `meta.env` held two `EXCLUDE=` lines and the last one (292 entries) won: "needs 256 node(s), only 2
    usable"; duplicate main records `_q2…_q18`; a cancelled run restarted because its record lived on;
    two of the agent's own supervisor scripts fought, one preempting the main run itself;
  - zero slack: 264 − 3 Slurm-dropped − 5 excluded = 256, so one eval on a usable node blocks the run.
  - **(user):** "We need a system where a cancel means a cancel"; no further preempts of the main run
    unless nodes are insufficient or failing; naming **job / pjob / sjob**. This became the pool redesign
    P0–P3 (§4.22).
- Host-RAM OOMs killed the run at the 57k and 59k persistent saves (+34 GB per save); `--gc-before-save`
  collected nothing. Not root-caused.
- 11-25 host010 → host011 (**(user)** "We'll have to 'make the sacrifice' … just of the host").

### 4.17 Speed: the 64k step is network-bound (11-24 → 11-30)

- 11-23 progress review: 3.71T tokens by step 55,333 in 21.8 days (0.17T/day vs 0.3–0.39 at full speed).
  Comparable losses each: the 5-day V-layer pause, 20–25 % downtime, −24 % per-GPU speed (64k + V
  layers) and 128-node phases. The agent projected **~6.5–7T reachable** on the remaining compute, so
  10T is out; **(user)** asked for a ~20 % speed push.
- **(user) 11-25:** "attention should be the only operation that makes a difference in speed …". Profiles
  (64 nodes, trained weights) showed it: the GPU idles 5.7–7.2 s of an 18 s step, mostly waiting on the
  fp32 expert-gradient reduce-scatter (1.7 GB per GPU per MoE layer at NIC line rate); attention is
  0.3–1.6 s. 64k and 8k at equal tokens per GPU are within 1 %, and an 8-node slice settled "switch back
  to 8k?": sparse 64k 1.00×, dense 8k 1.02×, sparse 8k 0.89×, dense 64k 0.85× → keep sparse 64k.
- **bf16 expert-gradient reduce-scatter** (**(user)** "we can afford the precision change (when
  monitoring everything else)"; as CLI flag `--megatron-fsdp-grad-comm-dtype-experts-only`; MoonEP got a
  bf16 main-grad path). bf16 only on the wire for the expert buckets (~88 % of the bytes), fp32 main
  grads and optimizer. Live 11-25 ~19:25.
- Code-only fixes (snapshot `autoexp_v4bbf16c`, 11-26): gradient views instead of clones in the packed
  sparse path, MoE health report from host copies, MuOwn overheads. **15.7–15.8 s ≈ 4,150 tok/s/GPU, +20 %
  vs 18.9 s on 11-24.** Kept: MoE logging (user). No gain: global aux counts from the forward, CUDA graphs
  between MoonEP calls (≤ 1 %), static `cu_seqlens`.
- Saves and starts: a save-path cache for the checkpoint relayout (8.2 → 2.1 s), GC before validation
  only, precompiled snapshot caches (startup 42 → 24 min), index bundle. Three "startup" flags
  (lazy groups at 1,024 ranks, sequential DCP read, dataset node stagger) were harmful (35.5 min start).
- **cuDNN Hopper KDA** (11-30, user-requested): NVIDIA cudnn-frontend's sm90 KDA kernels drive CKDA
  through `--linear-fla-kda-backend cudnn` (sign as a q/k gauge, no kernel change). One 64k layer fwd+bwd
  35.7 → 16.7 ms (2.1×), gradients within 0.3–1.3 % of FLA. Training A/B pending.

### 4.18 The Engram fork becomes the main run (11-20 → 11-28)

- **Diagnosis** (11-24): the early Engram gate (layer 2) sits at a constant ~0.5. Its query is the mHC read,
  whose RMS fell below the RMSNorm floor (√ε) as H_pre collapsed, so the logits stay within ±0.02. The
  layer still carries a lot: zeroing it costs +0.38 nats. A scale-invariant query norm plus a learnable
  `logit_scale` restores the gate's spread offline, not its ranking.
- A colleague's per-stream Engram gates (`feat/nucleus-engram`) were tested from v4b 44,000 on 128 nodes
  (11-20/21): validation all +0.0003. **(user):** "consider it for 'a restart that is planned anyways'".
- **Fork trial on the main trajectory** (`docs/engram_main_run_trial_plan.md`): **(user)** "in no case we'd
  run until the end and only evaluate then … evaluate after 1k steps … then we'd reset or just continue".
  Arm `bg_learned` (gates for all four mHC streams, learned query mix λ = 0 at init, query eps 1e-12,
  learnable `logit_scale`; **(user)** "Double zero gating leads to non-learnability", "I'd open strongly
  with 0.3" for layer 2; layer 52 at its mean 0.47). Forked from the rolling save 62,900, first 128 nodes
  on c136, then (**(user)** "use the 256 nodes to finish until 64k, then continue the better one") on
  host011 in place of the main run, which stopped with a clean save at **64,083**.
- **Result at 64k** (paired eval-only validation, same samples): fork − main = **+0.00003 (tie)**; layer-2
  Engram off costs +0.392 (main) vs +0.365 (fork). **(user) 11-27:** "given this tie and the 'hope' for
  some later improvement, I think it's good that we are continuing the fork." The fork is the main run;
  v4b's tree stays the fallback at 64,083.
- Learned gates at 66k: layer 52 opened all four streams (0.47 → 0.62–0.83); layer 2 split into one
  selective stream (0.61) and two at the neutral `logit_scale` ≈ 0 (= gate 0.5, not closed); λ within
  ±0.04. Cost +2.5 % step time, memory 0.90 vs 0.83 of the cap. HF export and vLLM support the gates.
- Recall (11-row mean): main@64k 58.02, fork 57.7–57.8 over 64k–68k (noise floor 1.3–1.7 pp), one real
  step down in SQuAD v2 HasAns (~−3 pp). Knowledge / multilingual subset: no measured Engram benefit.
  **(user):** "Let's just continue."
- 11-28 **(user):** segments run 72 h (a pool segment ends with its host).

### 4.19 LDM post-fix: prepared, then parked (11-26 → 11-27)

- **(user) 11-26:** "give LDM another shot in a post-fix manner". PR #82 (mHC → LDM surgery, FP16 M, M
  checkpoints under recompute) merged; defaults keep mHC runs unchanged.
- The PR's conversion is not function-preserving on a trained mHC. **(user):** "Can't we initialize the LDM
  parameters in a way that they 'imitate' mHC4?" mHC's structure lives in its token-dependent term (the
  static coefficients are ~uniform), so the imitation was fitted on activation dumps: held-out per-token
  cosine with mHC-4's layer input: PR collapse 0.665, fixed-coefficient ceiling 0.976, LDM K = 8 fit
  0.9758. Slot duplication is exact; only query noise is safe (key noise is amplified ~700× by the RLS
  write).
- Step-0 NLL at fork step 66,000: mHC-4 1.135, PR conversion 9.86 (+8.7), imitation 1.479 (+0.34).
  **(user) 11-27:** "We keep the LDM switch off for now, just the speed improvements and save caching."

### 4.20 NaNs: transient, then reproducible (11-24 → 11-30)

- **Single-rank NaN losses** ("found NaN in local forward loss calculation"): ~1 per 175 steps at 56–58k,
  each on a different node across racks; 5 more at 72.9k in the fork (~2 h of 256 nodes). They did not
  reproduce on restart and node exclusion did not help: transient, not hardware. The non-finite region
  runs from one token to the end of the 64k row.
- `--nan-trace` (CLI, not env, user) first cost 2× through hooks; **(user)** "the nan trace should only be
  'retrospect'" → rewritten to walk saved tensors after a NaN. Its parameter scan read freed FSDP
  storage and produced "MMU fault" core dumps (fixed; 157 GB of dumps deleted with the user's go).
- **(user) 11-29:** "reduce the number of NaN restarts in the future to safe compute!" →
  `--rerun-mode retry_transient` (rerun the step in place with router biases restored) + `--nan-watch`
  (per-layer device slots name the first non-finite module); < 1 % cost. Live 11-30 05:39.
- **11-30: the first reproducible NaN** at 79,203 (also in the in-place rerun) looped 21 restarts from
  06:51 to 10:02 (~4.5 h of 256 nodes) with nobody watching. **(user):** "it's failing! Please fix
  immediately!" Skipped 79,203–79,204; further reproducible NaNs at 79,323 / 79,354 / 79,378 →
  `--rerun-skip-reproducible-max`. Every one originates in **decoder layer 46 (CKDA)** with a finite input:
  non-finite from a token at a multiple of 64 (a chunk boundary) to the end of the row. No parameter drift
  in layer 46. Suspects: the bf16 64 × 64 chunk inverse, or state growth in heads with |α| ≈ 1 and β ≈ 2.
  **(user):** "crucial to understand the origin of the NaNs so that we can implement effective
  'counter-measures'". `--nan-watch-capture-dir` captures the layer's inputs; an offline replay (kernel vs
  fp32 recurrence, counter-measure trials) runs on one node.

### 4.21 Evals and the loss outlook (11-19 → 11-30)

- **Full FLAG suite** (360 comparable tasks), mean delta of the main line:

  | vs | 56k (v4b) | 70k (fork) |
  |---|---:|---:|
  | 32B dense @ 90k | +5.88 | +6.23 |
  | 32B dense @ 300k | +2.14 | **+2.50** (239 W / 114 L) |
  | Qwen3-14B | −5.77 | −5.57 |
  | Qwen3-30B-A3B | −4.77 | −4.56 |
  | Qwen3.5-35B-A3B | −7.22 | −6.20 |

  ~3.0B active parameters per token; Engram tables are 48.5 % of the 164B parameters and 0.47 % of
  the active compute.
- **Recall gap.** Recall means over 40k–64k move within noise (SQuAD v2 27–29, CoQA 64–68). The recall evals
  are ~98 % uncontaminated (QA-pair scan); SWDE / FDA / squad_completion were added to the decontamination
  list. **(user) 11-19:** CoQA and SQuAD v2 "are really 'the problematic ones'" → extractive-QA SFT sources
  collected for a paired SFT test (`docs/extractive_qa_sft_sources.md`).
- **English math.** MGSM English 54 % vs 79 % for the same problems in Spanish. Template mimicry is
  refuted (0-shot 22.6 %, 4-shot 59.0 %). 99.6 % of GSM8K *questions* are verbatim in the training tree but
  only 12.6 % of the solutions, and seen vs unseen questions score the same (80.7 vs 82.2 %): the overlap
  is inert, the lever is English worked solutions. MATH500 22.0 % plain vs 62.4 % with a CoT prefill
  (32B: 50.6 %); **(user)** "It's a bit bad behavior that the model does try to answer without thinking".
  Zeroing the layer-52 Engram does not change GSM8K (81.3 vs 80.9 %).
- **Loss backtest** (11-29, validation "all" across v4_2ph → hd256 → v4b → fork): a power law with a fixed
  exponent 0.3 fitted on 5k–40k predicts 75k within +3.3 mnat; log-linear is always too optimistic (−17).
  The slope per token doubling went −60 → −42 → −33 mnat: flattening on trend. **Forecast at 236,733
  steps (15.9T) with constant lr: ~1.12** (1.1673 at 75.3k). Code validation is nearly flat since 64k.
  No decay plan yet.

### 4.22 Allocation, pools and accounts (11-18 → 11-30)

- **Parking** (11-18; `docs/mn5_renice.md`): Nice only offsets priority and resets nothing (submit and
  accrue times stay); it floors at 1 above Nice ~210k and cannot be negative. **(user)** "please park all
  of the non-running ones" — "No, scancel or hold". `pool_ctl park / promote`; promotion only with the
  user's go.
- **Pool redesign after 11-24** (`docs/pool_allocation_improvement.md`): P0 `pool_ctl doctor` and a
  one-line run `EXCLUDE`; P1 multi-user pools (colleagues submit into our cns143 pools through an inbox,
  hold until permit, no GPU-h cap); P2 the job as the unit (`cancel --job` tombstones, `--replace`); P3 a
  placement failure is not an attempt, backoff only after run faults, unfit idle hosts released after
  15 min. **(user)** "Just one job in a pool, all pools isolated". Committed, not yet deployed.
- Shrinking a running host works with active steps when the busy and batch nodes are kept (11-26);
  136-node c136 hosts release after 5 min idle, only 264-node hosts are frozen (user).
- **(user) 11-27:** "if it's not our job, then please leave it" (colleagues' runs in our pools).
  **11-30:** multi-node tests on idle pool hosts, not the dev queue.
- **Accounts (11-30):** cns144 and cns143 expire 12-01 (cns144 at 342 % of its 4,000 khours, never
  enforced through Slurm limits); ehpc533 to 2028-03 at 83 %. In Slurm 25.05 running jobs survive an
  account removal (refused while jobs are active), while pending jobs of an invalidated account or QOS stay
  queued but never start. **(user):** "submit more 264 node jobs from now on on ehpc533 so that they
  accumulate priority": pool `mn5_pool_e264`, 20 hosts, 19 parked. `acc_xehpc` allows 3 running jobs per
  user across ehpc533 + cns144.

---

## 5. Decision registers by topic

### 5.1 Residual stream: the longest-running back-and-forth

```mermaid
flowchart LR
  A["10-18 routed residual<br/>(user favourite)"] -->|"10-19 R4: mHC-4 −0.049 vs routed −0.013"| B["mHC-4"]
  B -->|"10-20 R5: LDM ×2 −0.068 at s1"| C["LDM candidate"]
  C -->|"10-24 worst retrieval ≥8k, 81 % speed"| D["mHC-4 final"]
  D -->|"10-27 GQA rematch: LDM −0.015 s2 / −0.0075 s3"| E["LDM is the residual (user)"]
  E -->|"10-28 main_ldm spikes, cancelled at 1,038"| F["pab added"]
  F -->|"10-31 ambresid: mHC-4 leads by 0.02–0.03"| G["LDM one final time (v3)"]
  G -->|"11-01 v3 front-stream blow-up at 1,750"| H["mHC-4 (v4)"]
  H -->|"11-04 v4_ldm broken at 2,244"| I["mHC-4 for good"]
  I -->|"11-27 post-fix LDM imitation: step-0 NLL +0.34"| J["LDM switch parked (user)"]
```

Also tried and dropped: IAT (10-22), Block AttnRes, mHC-2 / mHC-8, nGPT / normalized streams, per-layer
mHC (keeps only ~½ of the gain), and fp16 LDM storage (+0.003, 11-10). The 11-26/27 post-fix attempt
(§4.19) converts a trained mHC-4 into an LDM fitted to imitate it; it was prepared and not switched.

**Lesson.** Small screens favoured LDM by 0.008–0.015. At production shape LDM's tiny front stream
(RMS ~0.02) produced front-of-network feedback that no screen reproduced.

### 5.2 Other axes

| axis | sequence of decisions |
|---|---|
| Optimizer | AdamW (round 1) → angular MuOwn (10-17, −0.11) → hidden u-decay found → **classical Muown, no WD** (10-24) → embedding / router WD 0 (11-02) → Engram Adam lr ×1 (11-10). Residual mixers lr ×0.25; CKDA β on Adam (v3+). |
| Engram | unmatched test (R3) → 20–34 % of parameters replacing experts (R5) → 30 % in production (10-22) → 40B with 216 experts (v1, 10-24) → **80B, [2,3,4]-grams + sign hash** (10-31, unscreened) → accent-preserving map tested, not adopted (11-07) → **row-norm cap 13 → 7, own grad clip 1.0, lr ×5 → ×1** (25k, 11-10) → kept untouched (user 11-15: no fade or damp) → **per-stream gates, learned query mix, scale-invariant query + `logit_scale`** (fork at 62,900, tie at 64k, kept by the user 11-27) |
| Mixer | KDA "wins" (misconfigured CKDA) → **CKDA always** (10-17) → GDN / Qwen3.5-like, KronLSTM / CKLSTM, triadic all rejected → CKDA confirmed 10-23 |
| Ratio | 3:1 → 5:1 (10-18, half the KV for +0.005) → **7:1 attention-first** (10-22/23, long context) → +6 V layers (22 % effective attention, v4a / b / c, 11-16) |
| Attention | NoPE + qk-norm + XSA + output gate; head dim 128 (fairness, 10-17) → **256** at 9,815; GQA 2 (the flag was silently off until 10-26); SSMax no; log-n at eval only; +6 shared-KV V layers (v4b, 35,900) |
| Sparse attention | dense through phase 2 (11-09/10: no speedup) → audit, page_mean_pg recommended (11-18/19) → CSA2 rejected (user 11-19) → per-token selection in training wanted (user 11-19) → **page_maxpool, per token, rowmask kernel from 52,000** (11-22; +0.002–0.003 paired) |
| Packing | document masking, one document set per stage → **cross-document semantic packing, group mode, from 51,000** (11-22) → copy pools + 128k groups from 61,000 (11-25/26) |
| MoE / balancing | sigmoid + bias + aux 1e-4 (R3B) → QB (10-29) → QB EMA 0.9 + pab (10-30) → **bias + fixed global aux 1e-4** (10-31); never per-sequence aux; pab (10-30); spectral cap ramp (11-05) |
| Size | 80B-A3B → 39B-A2.7B (10-18, Q4 fit) → 35B "home use" (10-21) → **51B-A2.9B-E40B** v1 (10-24) → **84B-A2.9B-E80B** (10-31 vote: maximize size at ≥ 4.5k tok/s/GPU) |
| Context | 4k screens → 8k document masking (10-18) → 16k (10-19/22) → 64k (10-31) → 4k / 16k / 64k curriculum (v3) → **8k → 64k at 23,691** (v4_2ph, 11-02). The user considered moving the switch to 2T and kept it (11-09) |
| Data | datamix4 (screens) → flag (452 shards, 13.5T) → flag-decon-v1 (10-24) → v2 + agent tokenizer (10-29) → v8ml (10-31) → **option8_1** (11-02) |
| Parallelism | PP4 × VPP2 + HybridEP → **Megatron-FSDP ZeRO-3 + MoonEP** (10-24); q35 on HSDP; FP8 expert gather (10-30); MoonEP short-routing fix (11-24) |
| Precision | fp8 compute rejected (10-18 / 10-30); bf16 with FP8 expert gather; fp16 LDM screen: no gain; **bf16 expert-gradient reduce-scatter** with fp32 main grads (11-25) |
| Survivor | v4a inert → v4b (copy-init + gates) over v4c and v4_cont on validation (user 11-18) → v4b fork with per-stream Engram gates (user 11-27) |

---

## 6. Screen results in one figure

![Screen deltas](nucleus_hybrid_log/screen_deltas.svg)

Most architecture gains **shrink with model size or with tokens**: hybrid vs attention, Qwen3.5-like
GDN, Engram, LDM.

mHC-4 is the exception: it holds −0.037 at s3. That made it the safest bet. It was also the
residual the main run finally converged on.

---

## 7. Main runs

Harvested read-only from the MN5 Megatron logs, 11-18 16:28 CET; the v4b-era rows were refreshed on
11-30 14:21 CET. Run root:
`/gpfs/scratch/ehpc533/hybrid_nucleus`. Units:
- tokens = step × 67.1M for every ambitious variant, × 16.8M for q35;
- train = mean over the last 100 steps;
- speed = steady-state median.

![Main-run loss curves](nucleus_hybrid_log/main_runs_loss.svg)

| run | recipe | nodes | dates | last step | tokens | train / val | speed | end |
|---|---|---|---|---:|---:|---|---|---|
| v1 `ambitious_e216_eng40` | 51B-A2.9B-E40B, mHC-4, **MHA (bug)**, 16k, flag-decon-v1 | 32 → 128 | 10-25 → 10-26 | 2,630 | 176B | 1.506 / 1.467 | 26.2 s, 4,996 tok/s/GPU at 128n | cancelled: GQA restart, then the LDM decision |
| LDM restart (`main_ldm`) | same, LDM residual, GQA | 64 | 10-28 → 10-29 | 1,038 | 70B | 1.780 | 49.8 s, 5,267 | grad-norm blow-up (max 22k) |
| v2 / v2_64k / v2b / v2c | 84B-A2.9B-E80B; QB → bias + aux → bias + global aux | 128 | 10-31 | 47 / 340 / 77 / 238 | ≤ 23B | – | 30–32 s, ~4.3k | router balancing defects (§4.7) |
| v3 | 84B, LDM H128, 4k → 16k → 64k curriculum, v8ml | 128 | 11-01 | 2,027 | 136B | 1.508 / 1.510 | 28.6 s, 4,583 | front-of-network blow-up |
| v4 (3-phase) | v3 recipe on mHC-4 | 128 | 11-01/02 | 209 | 14B | – | 27.0 s, 4,846 | replaced by v4_2ph |
| v4_ldm | LDM + embedding norm, 8k | 128 | 11-02 → 11-03 | 2,244 | 151B | 1.411 / 1.481 | 29.3 s, 4,466 | user: "broken" |
| **v4_2ph** | mHC-4, 84B, 8k → 64k, opt81 | 128 → 256 | 11-02 → 11-05 | 9,814 | 659B | 1.217 / 1.308 | 256n 14.6 s, ~4,470 | continued as hd256 |
| **v4_2ph_hd256** | + cap + z-loss, hd256, 64k from 23,692, Engram package at 25k | 128 → 256 | 11-05 → 11-13 | 36,000 | 2.42T | 1.110 / 1.208 | 8k: 14.9 s; 64k: 16.8–17.0 s (~3,870) | host-RAM OOM at the save after validation |
| v4_cont | vanilla continuation from 35,900, same data order | 128 | 11-17 → 11-18 | 39,218 | 2.63T | 1.104 / 1.203 (39k) | 31.4 s, 4,176 | retired 11-18 at 39k (user: v4b is the new main) |
| **v4b main tree** | + 6 V layers (copy-init, gates); packing 51k; per-token sparse 52k; MoonEP fix; bf16 expert RS | 256 | 11-17 → 11-26 | 64,083 | 4.30T | 1.053 / 1.1750 (64k) | 15.7 s, 4,167 | stopped with a clean save when the fork took its host; fallback |
| **v4b Engram fork** = main | + per-stream Engram gates from 62,900 | 128 → 256 | 11-26 → running | **79,618** | **5.34T** | **1.038 / 1.1648** (79k) | 16.2 s, 4,056 | running (host012, ends 12-01 17:51) |
| q35 run_2 | Qwen3.5-like, **MHA (bug)** | 32 → 128 | 10-25 → 10-26 | 10,100 | 169B | 1.553 / 1.493 | 128n 8.0 s, 4,107 | GQA restart |
| **q35 main_gqa** | Qwen3.5-35B-A3B-like, AdamW, 8k × 2048 | 32 → 128 | 10-27 → 11-03 | **65,266** | **1.10T** | 1.447 / 1.399 (split val) | 128n 5.6 s, ~5,870 | last segment failed on a network error 11-03; user 11-04: not continued |

Notes on the table:
- The memory notes and several docs give q35's end as step 63,897. The logs show one more segment,
  63,898 → 65,266, on 11-03, with persistent checkpoints at 64,000 and 65,000.
- Validation is not comparable across runs. q35 and v1 use Megatron split validation; v3+ use the
  seven fixed held-out sets.
- Loss milestones on the v4 line (100-step means):

  | step | event | train | val-all |
  |---:|---|---:|---:|
  | 1k | | 1.566 | 1.607 |
  | 9,814 | | 1.217 | |
  | 23,691 | end of the 8k phase | 1.138 | |
  | 23,692+ | start of the 64k phase | 1.151 | |
  | 30k | | 1.118 | 1.2183 |
  | 38.9k (v4_cont) | | 1.1015 | 1.2041 |
  | 51k (v4b) | end of masked data | 1.0825 | 1.1855 |
  | 51.1k | cross-document packing (−5 mnat train, no learning) | 1.0778 | |
  | 61k → 61.1k | copy-pool plans (−11 mnat train, no learning) | 1.068 → 1.057 | 1.1761 |
  | 64k | fork vs v4b tree: paired eval-only tie (+0.00003) | | 1.1751 |
  | 79.6k (fork) | | 1.0387 | 1.1648 (79k) |

  long_64k validation: 1.363 at 20k → 1.247 at 35k → 1.216 at 51k → 1.186 at 79k. Train losses after
  51k are on packed sequences and read lower than masked ones; use validation across that point.

**The v4b main line since 35,900** (validation every 1k steps; speed per 25-step bin, 256 nodes):

![v4b main line](nucleus_hybrid_log/v4b_main_line.svg)

| segment | steps | median s/step | tok/s/GPU |
|---|---|---:|---:|
| dense 64k, document-masked, host008 | 36,001–44,576 | 19.42 | 3,374 |
| same, host009 (one GPU at PCIe x8 and unexplained) | 44,577–51,000 | 20.80 | 3,151 |
| cross-document packing, dense (PCIe-x8 node excluded) | 51,001–52,000 | 19.46 | 3,369 |
| per-token sparse, variable tensor sizes | 52,001–52,989 | 18.51 | 3,540 |
| per-token sparse, constant sizes | 52,990–54,400 | 17.80 | 3,683 |
| dense again (crash hunt) | 54,401–55,000 | 19.55 | 3,353 |
| sparse, host010 | 55,022–56,000 | 17.77 | 3,688 |
| + MoonEP short-routing fix | 56,001–58,950 | 18.92 | 3,464 |
| + bf16 expert-gradient RS, host011 (copy-pool plans from 61,001) | 58,951–61,382 | 15.83 | 4,141 |
| + code-only fixes | 61,383–64,083 | 15.72 | 4,170 |
| Engram fork, host011 / host012 | 63,377–79,618 | 16.03–16.16 | 4,056–4,089 |

**V-layer arms**: all branch from the 35,900 rolling save on identical batches, paired with v4_cont.

![V-layer arms](nucleus_hybrid_log/v_arms.svg)

| arm | host, nodes | last step | val-all 36k / 37k | speed | state |
|---|---|---:|---|---|---|
| v4a_v6_pin | host007, 256 | 37,563 | 1.2240 / 1.2058 | 19.3 s | preempted 11-18 01:29 for v4c; checkpoint kept |
| **v4b_learned** | host008, 256 | → main line | 1.2067 / **1.2045** | 19.5 s | chosen 11-18; 1.2018 at 39k vs control 1.2031 |
| v4c_ramp | host007, 256 | 36,966 | 1.2121 / – | 19.3 s | stopped 11-18 16:09 |
| (v4_cont) | host006, 128 | 39,218 | 1.2069 / 1.2050 | 31.4 s | retired 11-18 19:29 |

**Slurm snapshot** (11-30 14:09, read-only):
- Running: p264 host012 (cns144, 264 nodes, the main run, ends 12-01 17:51) and p134c host020 (cns144,
  shrunk to 36 nodes, tests).
- Queued, all parked at Nice 250000 except one: the new ehpc533 queue e264 host001–020 (host001
  promoted, priority ~61k, mostly fair-share), p264 host013–019 and p134c (cns144), c136 (cns143).
  cns144 and cns143 expire 12-01.
- JUPITER ran no main-line training (16-node smokes at 35,901–35,910 on 11-15 and the DK03 arm on 11-16).

---

## 8. Rejected ideas (condensed)

| idea | when | why |
|---|---|---|
| torchtitan | 10-17 | 0.55× at A3B-30B |
| AdamW / plain MuOwn / nGPT | 10-17/18 | AM −0.11; nGPT +0.13–0.18 and diverges at 2× lr |
| angular MuOwn (p = 1 decay) | 10-24 | wins short screens, loses long horizons (crossover ~18–20k steps) |
| GDN / Qwen3.5-like mixer | 10-17 → 10-20 | fails under AM; lead shrinks linearly in tokens |
| KDA, triadic CKDA, XSA in linear layers | 10-17/18 | CKDA rule; no gain inside a hybrid under AM |
| KronLSTM / CKLSTM | 10-24 | loss tie, much worse 64k NLL and retrieval |
| routed residual, Block AttnRes, IAT, mHC-2/8 | 10-19 → 10-22 | behind mHC-4 at matched cost |
| LDM | 11-01 / 11-04 | production instability (front stream), twice |
| SSMax | 10-22 | qk-norm gain = temperature; log-n at eval |
| quantile balancing, per-sequence aux | 10-31 | fails at 360 experts × 128 nodes; batch-1 inference target |
| router lr warm-up | 10-31 | collapse comes from hidden states, not router weights |
| fp8 GEMMs | 10-18 / 10-30 | 0.82–0.96× bf16 on H100 at expert width 512–768 |
| 64k from scratch | 11-01 | +0.04–0.12 vs a short-context start |
| Sinkhorn Engram optimizer | 11-10 | +1–2.5 mnat vs Adam ×1 |
| sparse attention in the 64k phase | 11-09/10 | no speedup at 7:1 on the production shape; +0.017–0.02 loss |
| MTP in pre-training | 10-15 / 11-10 | user rule; latent MTP no main-loss gain |
| CKDA replacement / additive branches at 23,300 | 11-10 → 11-15 | recall within noise |
| accent-preserving Engram map, larger Engram | 11-07/08 | capacity explains ~85 % of the gain; held-out flat |
| v4a zero-init V layers, v4c ramp | 11-18 | v4a inert under Muown; v4c no clear advantage over v4b |
| CSA2 (and learned selectors: page indexer, D-LSA) | 11-19 / 11-22 | worst or second-worst quality, slower than dense in training; never beat page_maxpool beyond 64k |
| block-wise sparse selection | 11-21 / 11-22 | breaks retrieval at inference; +0.009 vs +0.002 per token in the main-run branch |
| Quest (max + min key pooling) | 11-22 | +0.0065 vs +0.002 for page_maxpool per token |
| switching back to 8k context | 11-25 | dense 8k only 1.02× sparse 64k at equal tokens; long context lost |
| `--moe-global-aux-counts-from-forward`, CUDA graphs, static `cu_seqlens` | 11-24 → 11-26 | ≤ 1 % gain each; the wait moves to the next collective |
| LDM switch on the trained model | 11-27 | best imitation still +0.34 nats at step 0 |

Never screened for loss: Mamba2 (0.61× speed, off), mLSTM, PKM, power attention. LatentMoE stayed a
candidate (−0.007 to −0.008) and was never used.

---

## 9. Infrastructure and standing policies

**Clusters and accounts.**
- MN5: 4× H100 64 GB per node, pairwise NVLink without NVSwitch, one NDR200 NIC per GPU.
- ehpc533 is the main account since 10-15.
- cns144 priority was too low for daily work (10-23); its 134–264-node 3-day jobs were adopted into
  pools.
- cns143 since 11-13: `acc_xlarge` ≤ 200 nodes.
- JUPITER (GH200): testbeds and the 84B bring-up. Its 12 h QOS limit is hard: longer jobs are
  rejected, not capped.

**Pools.** `pool_ctl`-managed sub-Slurm-job hosts (p33, p129, p132, p134c, p264, o260c, c136, host00x).
Each holds a multi-day allocation and runs many runs. Recurring failure modes:
- self-release when the queue empties;
- small runs starving a waiting 256-node run;
- false node-check exclusions on just-freed hot GPUs;
- Slurm `--no-kill` node removals that stale supervisors keep handing out.

Fixes: run pinning (`pool_ctl pin`, 11-18), held-host protection.

**Standing user rules** (chronological):

| date | rule |
|---|---|
| 10-16 | edit locally, sync via `sync_to_marenostrum.sh`; all runs through autoexp + monitor |
| 10-17 | compare at equal tokens; stable phase only; W&B project names need approval |
| 10-18/20 | commit and push continuously, with the Claude co-author trailer; Megatron pushes of our work approved |
| 10-21 | stop runs whose curve is already predictable |
| 10-22 | match parameters by cutting whole experts, never expert width |
| 10-27/30 | verify a run works in the new pool before cancelling the old copy; one main run per model at the maximum node count |
| 11-03 | **never reschedule, update, requeue or cancel existing Slurm jobs without permission** (`AGENTS.md`) |
| 11-04 | no main-run watchdogs except critical ones; none on cns144; `pool_ctl` only |
| 11-06 | ≤ 150 running MN5 nodes (that period); an unattributed cancel is most likely the user's |
| 11-12 | keep every 1k-step checkpoint |
| 11-13 | don't touch queued jobs (accumulated priority) |
| 11-15 | Engram stays as it is; rank surgery arms by recall F1 |
| 11-17 | targeted, frequent commits; never commit `.pi/` or `.coverage`; sync before enqueueing |
| 11-18 | one save per boundary step; restarts resume from the latest complete checkpoint |
| 11-18 | a persistent checkpoint every 1k steps, hard-linked into `ckpt_eval`; main run always on 256 nodes ("the best nodes we have"); park every non-running job, promote only with the user's go, never scancel or hold |
| 11-19 | keep monitoring long efforts and report when things finish; shrink hosts only when nothing runs (refined 11-26) |
| 11-20 | restarts load the run's own latest checkpoint |
| 11-22 | build caches in a 1-node job ahead; full node + interconnect check before every host switch |
| 11-24 | jobs longer than 2 min run in the background; no preempts of the main run unless nodes are insufficient or failing; a cancel must mean a cancel; vocabulary job / pjob / sjob |
| 11-25 | Megatron options as CLI arguments, not environment variables; keep the MoE health logging |
| 11-26 | pools isolated, one job in one pool; 136-node hosts are released after 5 min idle, only 264-node hosts are frozen |
| 11-27 | leave colleagues' jobs alone; after a failure, an analysis and ideally a fix |
| 11-28 | main-run segments run 72 h |
| 11-29 | reduce NaN restarts (retry in place) |
| 11-30 | multi-node tests on idle pool hosts, not the dev queue; keep submitting parked 264-node jobs on ehpc533 |

---

## 10. Lessons learned

1. **Silent config no-ops cost the most.** Without `group_query_attention`, `num_query_groups` does
   nothing: two main runs and every screen trained MHA. Check the built model (e.g. the `linear_qkv`
   shape), not the YAML.
2. **The override scheduler was a no-op on resume** (11-11): the checkpoint restored min_lr = lr, so
   new decays did nothing. Read the logged lr.
3. **Eval context 2048**: an export without `max_position_embeddings` silently biased every early
   comparison.
4. **Screens did not reproduce production failures.** None showed:
   - single-expert spectral collapse;
   - deep runaway experts;
   - QB imbalance at 360 experts;
   - LDM front feedback.

   Run a production-shaped reproducer before a big start.
5. **Norm caps miss spectral collapse**, and grad-norm spikes are not the instability signal. Watch
   `routed_expert_output_rms_max` and bound the activation (pab) or the spectrum.
6. **Plain `aux_loss` at mbs 1 × 64k is per-sequence balancing**, and `global_aux_loss` was 1/DP too
   weak.
7. **Memory outside PyTorch** (NCCL / MoonEP ~11.5 GiB) OOMs while the PyTorch cache holds memory.
   Cap with `per_process_memory_fraction`.
8. **Host-RAM OOMs at saves**:
   - a 904-dataset blend at 42 GB/rank;
   - persistent validation workers;
   - two saves one step apart;
   - ~70 GB/rank at 256 nodes.

   Smoke-test the real path (data → eval → save → next step) before scaling.
9. **One bad NIC or flapping port halves a 128–256-node run.** Matmul and all-reduce benches miss it;
   `fsdp_comm_bench` and NCCL async IB events find it. Never thorough-check just-freed hot nodes.
10. **Zero-init is dead under Muown** (v4a). "Verify PASS" checked tensors, not function: H_res =
    Sinkhorn(5I) ≠ I. Use copy-init + gates.
11. **Function-preserving surgery has hidden state**: Engram hash seeds from `layer_number`, a missing
    input norm, `args.num_layers`, optimizer FQNs.
12. **Compiled kernels under recompute** can hit misaligned buffers only on metrics steps (the 36,000
    crash on JUPITER, then v4b). Diagnose with `CUDA_LAUNCH_BLOCKING` at full scale.
13. **Data order depends on `train_iters`, gbs, seed and DP × mbs.** Pair arms explicitly
    (reference-layout sampler).
14. **Watchdogs that cancel are dangerous**: exact-name matching missed phases, stale thresholds killed
    v4_ldm, and auto-cancels released 3-day hosts.
15. **Negative claims need positive controls**: "GSM8K not in agenttrove" was wrong, and "32B 300k is
    annealed" was inferred from a directory name.
16. **The shared working tree and snapshots**:
    - re-syncing a snapshot under queued jobs deleted its built `.so`;
    - `git stash pop` applied someone else's WIP;
    - `commit -a` pushed others' edits.
17. **A selection mask can leak the future without any gradient path.** Any sparse arm at or below dense
    is a leak until proven otherwise; every selection rule gets a causality test before training.
18. **Kernel benchmarks miss host syncs and cross-rank stalls.** A conditionally run `@triton.autotune`
    kernel became a 1.5 s straggler under data parallelism; only an all-rank profile found it.
19. **Shapes that change every step fragment the allocator**: the per-token path ran 15 % slow with
    memory at the cap until its tensor sizes were made constant.
20. **Packing changes the data distribution under the code**: short routing rows from cross-document
    batches exposed a latent MoonEP / Megatron out-of-bounds bug (§4.16), and the train loss shifts at
    every packing change (51k, 61k). Compare on the fixed validation sets.
21. **A successor submission must be diffed argument by argument** against the run it replaces: on 11-24
    the main run trained without sparse attention and packing because the overrides lived only in the
    old submission. Lists read at render time (excludes, `PYTHONPATH`) need a re-render.
22. **Know what the comm wall is before optimizing compute**: the 64k step waited on the expert-gradient
    reduce-scatter, not on attention; bf16 on the wire gave +15 %.
23. **A reproducible NaN loops forever under automatic restarts** (21 restarts, 4.5 h on 11-30). Retry in
    place, skip a batch that fails twice, and keep a health watcher on the main run.

---

## 11. Open threads (as of 11-30)

Closed since 11-18: the survivor choice (v4b, then the Engram fork), the sparse-attention method (per-token
page_maxpool), restarts loading the run's own latest checkpoint, and the illegal-address crashes.

- **CKDA layer-46 reproducible NaN** (§4.20): capture and offline replay pending; counter-measure
  candidates are a forget-gate offset (~1e-3) or an fp32 chunk inverse. The skip cap is a CLI override.
- **Host after cns144 expires (12-01)**: host012 ends 12-01 17:51; whether a promoted cns144 successor can
  still start, or the run moves to the parked ehpc533 queue (e264), is open.
- **Token budget and decay**: ~6.5–7T reachable on the remaining compute (10T is out); the backtest
  forecasts ~1.12 at the configured end with constant lr. No decay plan yet; code validation is flat since
  64k (an epoch check was offered).
- **Packing**: rebuild plan window 121k before step 121,000; extend the config's plan horizon (91k) in time.
- **Recall gap** to the 32B / Qwen (CoQA, SQuAD v2) and the English-math deficit: paired extractive-QA SFT
  test, English worked solutions in the data. The Winogrande closer-mention bias is still open.
- **Engram fork**: whether layer 2's revived selective stream pays off; the paired layer-2 on/off
  validation of fork vs main.
- **Speed**: cuDNN KDA training A/B; the 64-node all-gather A/B result was never reported; attention
  imbalance between ranks (1.5–2 s); vLLM per-token sparse decode is not ported; a vLLM attention
  discrepancy (up to 0.05 in fp32) affects all v4b exports.
- **Main-run health**: host-RAM growth at persistent saves (+34 GB each, not root-caused); grad-norm spikes
  (layer-0 attention, Engram); WD on Muown magnitudes discussed, not added.
- **Ops**: pool P0–P3 committed but not deployed on the MN5 monitors; P4 (reserve-before-fill) designed;
  the `meta.env` writer must replace keys, not append; /gpfs/scratch near full at times.
- **Data**: tokenizer-v2 re-tokenization (approved 11-02; outcome not recorded); v7 decontamination
  references built, the scan not finished.

---

## Appendix: source index

| source | covers |
|---|---|
| Claude session 86a08104 (10-15 → 11-10) | main build-out / campaign / allocation-controller / main-run owner session |
| a39e2abd (10-18 → 11-06) | EP / FP8 speed → FSDP + MoonEP → ambitious v1 → LDM rematch → pab → v2 / v3 / v4 configs → checkpoint I/O → FLAG infrastructure |
| 69f7d294 (10-24 → 10-28) | conservative q35 takeover, HSDP, GQA bug |
| db51fc2d (10-22 → 11-02) | decontamination, agent tokenizer, datamix v8 / v8ml / opt81, curriculum splits, fixed validation sets |
| f65dfa3e (10-28 → 11-06) | speed owner: size sweeps, FP8 gather, e360, 256-node move, node checks, spectral cap |
| d9745051 (10-29 → 11-10) | loss extrapolation, mix recalibration, spike diagnostics, Engram package |
| 44d76cd3 / 93564efd | head dim 256 widening, k re-seed, Engram accent map |
| aaef3ba9 (11-04 → 11-15) | HF / vLLM speed, FLAG evals, CKDA branch, recall surgery, JUPITER testbeds and the 84B bring-up |
| b62de962 (11-04 → 11-18) | midtraining / efficiency, sparse attention T-series and audit |
| 4545b856, 13db3fe3, abf75a23, 9ec9f5a4, 9152872b, 11e54095, 92ac5b83, eb36920e, fa1c1b84 | LDM numerics + QB; FLAG comparisons + Winogrande bias; resume test + vLLM port; HF export; fp16 screen; CKDA eigenvalues; HF prefill; inference sizing; node-loss audit |
| pi sessions 11-10 → 11-18 (8) | v4a / v4c lead agent, v4b agent, eval agent, v4_cont control, pool mutation audit, Engram cap health |
| b62de962 (11-18 → 11-30) | sparse attention t16–t24, the 52k switch, the 64k speed work, cuDNN KDA |
| 130dd7df (11-20 → 11-30) | Engram stream arm, the Engram fork as main run, NaN retry / watch / skip, pools, e264 |
| fa1c1b84 (11-18 → 11-27) | park / promote, v4b ops 11-20 → 11-22, LDM post-fix and imitation |
| f67f89d7 (11-25 → 11-26) | multi-user pools P0–P3 |
| d9745051 (11-29) | loss backtest |
| 33755be7 (11-21 → 11-30) | cross-document packing, plans to the end, cns expiry |
| pi sessions 11-18 → 11-30 (6 hybrid) | v4_cont retirement → v4b main-run owner (MoonEP, 11-24 incident, bf16); eval agent (full suite, recall, math decon); v4b arm agent; speed agent (8k vs 64k); renice test; Engram gate fix + fork plan |
| git: superproject `feat/hybrid-v0.19`, Megatron `oellm/v0.19-hybrid` | config first-adds (`campaign_3b` 10-17, `production` 10-22, `pool` 10-26, `recall_surgery` 11-11), main-run start commits (v1 `f207436b`, q35 `b5881af9`, v3 `97792065`, v4_2ph `7bfc0cd8`, hd256 `c9d42e0d`, v4a `e6f97954`, v4b `44718ecd`, v4c `bc7dc5ac`); since 11-18: packing switch `47693e8f`, sparse switch `413c99f2`, MoonEP fix `236ed909`, bf16 config `09cc213e`, Engram fork `ca3c05d8` / `f881e39a`, NaN retry `a13dfddf` |

**Figures.**
- Regenerate with `python docs/nucleus_hybrid_log/src/fig_{timeline,screens,runs}.py`.
- The curves in `docs/nucleus_hybrid_log/data/` were harvested read-only from the MN5 run logs on
  2026-11-18 16:28 CET; `v4b_learned*`, `v4_cont_main*` and `v4c_ramp*` were refreshed on 2026-11-30
  14:21 CET. `v4b_learned.tsv` is the lineage the main line carries (v4b tree to 62,900, then the Engram
  fork); `v4b_learned_maintree.tsv` is v4b's own tree to 64,083. Each file's header lists its segments.
- `FIG_PNG_DIR=<dir>` also writes PNG previews.
- Each curve file holds at most 2000 binned rows and keeps only the lineage the checkpoints carry.
- `runs.tsv` is the machine-readable run table.
