# Campaign: 1M-context inference on consumer hardware (midtraining + next pretraining)

**Status:** plan, 2026-11-04. Updated 2026-11-05: user targets (§0), phase split (§4), R0/R2 enqueued (§3.1,
§7). It follows
[`hybrid_moe_3b_campaign.md`](hybrid_moe_3b_campaign.md), which covers the architecture search up to the
ambitious main run (referenced below as "campaign"). It builds on
[`inference_model_size.md`](inference_model_size.md) and the inference experiments `experiment/008`-`013`.

- **Configs:** `config/experiments/korbi/campaign_3b_hybrid_midtraining/`.
- **Running main run:** `config/experiments/korbi/production/hybrid_ambitious_v4_2ph_256_mn5.yaml`. Nothing in
  this document changes it. A restart of the main run or any change to its Slurm jobs needs the user's explicit
  go (AGENTS.md).

Labels used throughout:
- **[V]** verified from a source or measured by us.
- **[est.]** my own arithmetic, to be replaced by measurements.
- **[open]** a decision is still needed.

## 0. Goal and constraints

**Goal (user, 2026-11-04 / 11-05):**
- Two end-state operating points:
  - **10M tokens of context** for a single stream;
  - **500k tokens at batch 16**, with decode **and** prefill reasonable.
- The **"ultimate" device is an RTX 3090 / 4090 (24 GB)**, with large host RAM and disk available for offloading.
  - Weights are stored quantized; matmuls still run in BF16 (3090, Ampere) or FP8 (4090, Ada).
  - Expert offloading must therefore be pushed as far as possible, with both **next-layer** and **next-token**
    router prediction (§3.1).
- The model is ambitious v4 (84B-A2.9B-E80B). The campaign has two outputs:
  1. a **midtraining stage** run from a v4 checkpoint: long-context extension, sparse attention, quantization,
     offload robustness;
  2. the design input for any **next pretraining run**, covering the decisions that only pay off from scratch.

**Hardware classes:**

| class | example | memory | link to the weights that do not fit |
|---|---|---|---|
| **A0, the target** | RTX 3090 / 4090, 24 GB (~0.94 / 1.0 TB/s), 128-256 GB DDR4/5 host RAM, NVMe | ~15 GB for experts after weights, state, index and activations | PCIe 4 x16, ~25 GB/s effective; host DDR ~50-90 GB/s for host-side expert compute; NVMe ~7 GB/s |
| A, larger discrete GPU | RTX 5090 32 GB (1.8 TB/s) | as A0, more cache | PCIe 5 x16, ~50 GB/s |
| B, unified memory | Strix Halo / DGX Spark 128 GB at ~256-273 GB/s; Mac Studio up to 512 GB at ~800 GB/s | everything in one pool | no transfer; bandwidth-bound |

**Precision (user, 2026-11-05):** no FP4 in the (still long) midtraining, since H100s have no FP4. KV quantization
is FP8. 4-bit **storage** of the weights for A0 comes from post-training quantization; the measured RTN cost is
+0.004-0.005 (campaign). An optional fake-quant QAT pass runs in BF16 and needs no FP4 hardware.

**Feature gate** (same spirit as the first campaign):
- An inference feature that changes the LM is adopted only if its loss and eval cost stays within seed noise
  (~0.002-0.003 at s3) or is clearly paid back on the inference metric.
- An inference feature that leaves the LM unchanged (probes, drafters, engine work) needs no loss gate.

**Budget [open]:** the first campaign's 9k GPU-h cap was ~8.4k spent by 2026-10-24. This campaign needs its own
budget line. Rough per-item costs are given in §5.

## 1. Byte and FLOP budget of v4 at the target [est.]

**Model numbers [V]:**
- hidden 2048, 48 blocks;
- 6 GQA attention layers: 16 query heads, 2 KV heads × 128, NoPE;
- 42 CKDA layers: 16 heads, 128 × 128 state;
- 48 MoE layers: 360 experts × 768 wide, top-5, plus a shared expert;
- 2 Engram layers: 80B table parameters;
- untied vocabulary of 262k.

**Assumptions for the estimates:**
- One routed expert = 3 × 2048 × 768 = 4.72M parameters, about 2.5 MB at 4.25 bit (Q4 plus scales).
- Routed experts in total: 17,280, i.e. 81.5B parameters, about 43 GB at Q4.

| component | size | decode read per token, batch 1 | per step, batch 16 | where it lives |
|---|---|---|---|---|
| non-expert weights, 2.34B (head 0.54B) | ~1.3 GB Q4 | ~1.3 GB, the head being ~25 % at 4 bit | same, shared by the batch | GPU |
| routed experts | ~43 GB Q4 | 240 reads, ~0.6 GB | ~72 distinct per layer if routing were uniform, so ~8.6 GB touched per step | class A: a GPU cache plus host; class B: unified |
| Engram, 80B | 80 GB FP8 / ~40 GB Q4 | 2 layers × 24 rows × 64, a few KB | ×16 | host RAM or NVMe; addresses depend only on token ids, so **exactly prefetchable** |
| attention KV | 6 KB per token (bf16) | full attention at 1M reads 6.3 GB per token | 100 GB per step at 1M | must be offloaded; see §3.2 |
| attention KV, sparse (top-k 2048 + window 512) | as above, plus an index | ~13 MB fetched (bf16; the window stays on the GPU) | ~200 MB, i.e. ~4 ms over PCIe 5 | GPU index plus host KV |
| CKDA state | 42 MiB per sequence (fp32) | read (and written) every token | 0.7 GB | GPU |

**Consequences:**

1. **Sparse attention is mandatory at 1M, for prefill and for decode.**
   - Prefill of 1M tokens costs ~5.9 PFLOP in the non-attention part.
   - Dense causal attention in the 6 layers adds **~26 PFLOP**. Sparse attention with 2.5k attended keys adds
     ~0.13 PFLOP.
   - Decode without sparse attention reads 6.3 GB of KV per token per sequence.
   - At 64k, by contrast, attention is only ~1/4 of the forward FLOPs. This is why sparse attention barely
     speeds up training at 64k (LSA reports 1.1× per layer at 64k).
2. **At batch 16 the binding constraint is the union of experts per step, not the KV.**
   - 16 tokens × top-5 touch ~70 of the 360 experts per layer, about 8.6 GB per step.
   - Class B at 256 GB/s: ~34 ms per step, so ~470 tok/s total, ~30 tok/s per sequence.
   - Class A, with ~50 % of experts cached on the GPU: a 20-30 % miss rate means ~1.7-2.6 GB per step over PCIe,
     so ~35-50 ms per step. Misses can also be computed on the host CPU, in parallel with the transfer.
   - The levers are:
     - the cache hit rate (prediction and cache policy);
     - fewer bytes per expert (Q4 → Q3 with QAT);
     - fewer active experts per token: adaptive k through zero experts, see §3.1 R4.
3. **Speculative decoding helps at small batch, less at batch 16 with offloaded experts.**
   - Verifying B draft tokens per sequence grows the expert union. At batch 16 with 4 verified tokens, ~213
     distinct experts per layer (uniform estimate) serve ~3 accepted tokens per sequence. That is roughly
     break-even in expert bytes per accepted token against plain decode.
   - At batch 1 with resident experts the engine is launch-bound (experiment 009), so speculative decoding pays
     off there.
   - **Verification length must therefore be load-aware** (as with DSpark's confidence head), and decided per
     batch and per hardware class.
4. **Long prefill at batch 16** (16 × 1M tokens):
   - ~95 PFLOP of MoE and dense compute, i.e. ~10 min at ~150 TFLOP/s effective on class A, and several times
     that on class B.
   - Experts are streamed once per prefill chunk: 43 GB per 64k chunk is ~0.9 s over PCIe, which can overlap
     with compute.
   - Whether this is "reasonable" sets the target. [open: TTFT targets]

### 1.1 The target points on a 24 GB 3090 / 4090 [est.]

**500k at batch 16:**
- **KV:** 6 KB × 500k × 16 = 49 GB (bf16) or 25 GB (FP8). It lives in host RAM. The sparse fetch is ~100-200 MB per
  step, i.e. 4-8 ms over PCIe 4.
- **GPU index for all 16 streams:** must stay at ~1-1.5 GB.
  - A CSA2-like FP8 indexer key of 128 dimensions at m = 2 is 32 MB per layer per stream, 3 GB in total. That is
    too much next to the expert cache.
  - Index dimension ≤ 64 and compression m ≥ 4 (or LSA centroids) fit.
  - **Index size is therefore a training-time choice** (S4).
- **Experts:** ~15 GB of GPU cache holds ~35 % of the 43 GB (Q4).
  - A step touches ~70 experts per layer, ~8.6 GB.
  - Prediction plus cache leave maybe 30-45 % misses, ~3 GB per step. That is ~120 ms over PCIe 4 alone, or
    ~35-45 ms when the misses are split between PCIe fetch and host-CPU computation (KTransformers-style).
  - The result is ~25 steps/s, i.e. ~400 tok/s in total and ~25 tok/s per stream. **R2's substitute policy and R4
    (adaptive k) are the levers that would move this most.**

**10M at batch 1:**
- **KV:** 61 GB (bf16) or 31 GB (FP8) in host RAM.
- **GPU index:** LSA's 246 MiB per layer at 10M (the paper) is 1.5 GB for 6 layers. CSA2-like keys (FP8, 128
  dimensions, m = 2) would be 3.8 GB.
- **Prefill:** ~60 PFLOP outside attention.
  - Sparse attention adds ~1.3 PFLOP.
  - **A flat indexer that scores every key costs ~40 PFLOP** (64 dimensions, 6 layers, T²/2), which is as much as
    the rest of the model.
  - At 10M the selection must therefore be hierarchical: LSA's tree search, or a coarse-to-fine block index like
    V4.1's hierarchical indexer.
  - That is ~5-10 min at ~150-300 TFLOP/s effective (FP8 on the 4090, BF16 on the 3090 is half). Streaming all
    experts per 256k-token chunk adds ~70 s over PCIe 4, which overlaps with compute.
- **Decode:** the KV fetch (~13 MB per step) and a flat index read (~2 ms) are small. The expert misses dominate
  (§1, batch 1: 240 expert reads per token, ~0.6 GB).

## 2. Starting point

- **Routing locality** [V] (campaign §"Expert offloading by MoE granularity", traces from s1/s2):
  - consecutive tokens share only **14-17 %** of their experts;
  - a 256-token window touches **~75 %** of all experts;
  - an LRU GPU cache of 30 % / 50 % of the expert bytes serves ~2/3 / ~0.83 of the reads;
  - LRU beats static pinning;
  - MoE granularity is not a tie-breaker.
- **Server decode today** [V] (`experiment/012`): ~100-108 tok/s per request at batch 1 on 4 × H100 with EP4.
  Going from 1 to 8 requests per GPU raises the step time from ~10 to ~16 ms. The engine is launch-bound.
  - Remaining costs: MoE, CKDA, the mHC read, NCCL.
  - Neither the HF export nor the vLLM port has a multi-token, speculative or offload path yet.
- **Retrieval depends on the 6 attention layers** [V]:
  - 7:1 retrieves 0.62 of the 64 facts at 64k, against 0.12 for 5:1;
  - pure CKDA is ~0.045 worse than the hybrid at s1.

  Sparsifying the few attention layers is therefore riskier than in a dense transformer.
- **NoPE plus qk-norm:** eval-time log-n scaling helps retrieval beyond 8k (campaign).
- **mHC-4 costs ~20 % of training throughput** at the production layout [V], and its read was ~20 % of the
  batch-1 decode profile in 008. This matters for the next model (§3.4).
- **v4 training constraints:**
  - full recompute in 2-layer chunks, with input offload;
  - strict `fsdp_dtensor` load and a packed optimizer-scalar format (`ac1020efc`);
  - MoonEP dispatch, where zero experts are not supported (alltoall / allgather only);
  - **CKDA and Engram do not support packed sequences under context parallelism** (`fla_cp` raises;
    Engram gathers the full sequence). This blocks >64k training with document masking.

## 3. What goes into (pre/mid-)training, and what can stay post-hoc

The question is which pieces must be in the model's training and which can be added later.

**Short answer:** most model-side items belong in training:
- sparse attention and its selection layout;
- KV compression and quantization;
- the long-context extension;
- expert-miss robustness and adaptive k;
- 4-bit QAT.

Two items are better post-hoc, because they never change the LM and must be retrained after post-training anyway:
- the **drafter**;
- the **expert predictor probe**.

MTP in pretraining is doubtful for us (§3.3).

| item | changes the LM | where | why / gate |
|---|---|---|---|
| native sparse attention: selection + window (LSA / NSA / CSA2-like, §3.2) | yes | **next pretraining: from scratch at 64k** (V4.1 recipe); **v4: midtraining conversion**, unless S2 shows conversion late is clearly worse than native, in which case it goes in at a v4 restart [open] | needed for 1M prefill and decode |
| selection granularity and layout suited to offload (pages, one index per token shared by all heads) | via the above | fixed **before** training the sparse layers | PCIe/DMA efficiency of the KV fetch |
| KV compression (m = 2 entries) | yes | with the sparse attention | KV bytes: 6 KB → 3 KB per token |
| KV quantization (FP8 + scales; **no FP4 in midtraining**, user 2026-11-05) | small | FP8 QAT at the end of midtraining | 2× less host KV and fetch |
| context extension to 1M (CP for packed CKDA / Engram, data, NoPE length generalization) | yes | midtraining | the target itself |
| expert-miss robustness (simulated misses, handoff change 2) | yes, a regularizer | pretraining tail / midtraining | skip a missed expert instead of stalling |
| adaptive k through zero experts (`moe_zero_expert_num`, exists in the fork) | yes | next pretraining; a v4 restart only if very cheap | fewer expert bytes per token; needs MoonEP support |
| pre-gated / look-ahead routing (layer L picks L+1's experts) | yes | next pretraining only | exact prefetch; ablation R1 |
| detached next-router predictor (+ previous tokens, + look-ahead) | no | **post-hoc, offline** (R0); retrain after post-training | the handoff patch conflicts with full recompute (§3.1) |
| MTP / Soft-MTP | yes; +~20 % FLOPs per depth because of the 262k head | only if M1 shows a quality gain ≥ its compute | DFlash beats MTP on Qwen3.5-A3B; V4.1 dropped MTP |
| drafter (DFlash / DSpark) | no | post-training, backbone frozen, long-context and multilingual data | must match the final chat model |
| 4-bit weight storage (experts, then the rest) | small | PTQ after training; optional fake-quant QAT in BF16 at the end | RTN costs only +0.004-0.005 (campaign); matmuls stay BF16 / FP8 |
| Single-Pass mHC; YOCO / CED-like KV sharing | yes, architecture | next pretraining candidates (ablation N1, N2) | training speed and prefill |
| CKDA delayed-state verify, Engram multi-token, expert cache, KV offload engine | no | inference engine | §3.3, §3.2 |

### 3.1 Expert prediction and offload

**Handoff patch** (`dump/handoff-next-router-prefetch`, Huu) [V, 2026-11-04 survey]:
- **Change 1** predicts layer L+1's router logits from layer L's router input. The input is detached, so the LM
  is unchanged.
- **Change 2** drops the experts the predictor would have missed.
- Both apply cleanly on Megatron `209683c90`. They **raise at start-up with `recompute_granularity: full`**,
  which production and the s1/s3 screens all use.
  - With 2-layer chunks, every L → L+1 pair crosses a checkpoint.
  - The first pass runs under `no_grad` and the recompute runs in reverse order.
- Further issues:
  - Change 2 probably mismatches MoonEP's top-k slot handling (`moonep.py:756`). A dropped expert still gets an
    index, while `tokens_per_expert` counts the reduced `routing_map`.
  - The new parameters break `strict_fsdp_dtensor_load`.
  - `cli_metadata.py` and `config_schema.py` must be regenerated.
- A recompute-compatible design:
  - stash layer L+1's targets (top-K plus logits, ~8 MiB per layer at 64k) in the first pass;
  - attach the loss during layer L's recompute;
  - `router_replay.py` is the existing pattern for this.

**R0 / R2 as implemented** (`scripts/korbi/campaign_midtraining/router_probe.py`):
- **Setup:** one MN5 node on the HF export of v4_2ph step 8000, with the export's fast kernels.
  - The probe replaces every MoE forward with the router's own rule in torch. A parity check against the export's
    forward is written to the summary.
  - Data are the fixed validation sets (web_en, multilingual, code, math, reasoning: 16 rows × 2k, i.e. 16 decode
    streams at the same position; long_64k: 1 × 64k).
  - Config: `config/experiments/korbi/campaign_3b_hybrid_midtraining/r0_r2_router_probe_mn5.yaml`.
- **R0 targets:** layer m's own top-5.
- **R0 features**, i.e. what a decoder knows before layer m runs for token t:

  | feature | what it is | prediction type |
  |---|---|---|
  | `x<d>` | the router input of the MoE layer d = 1 / 2 / 4 below, same token | next layer |
  | `xprev` | layer m's router input at t-1 | next token |
  | `selprev` | layer m's experts at t-1 | next token |
  | `emb` | token t's embedding, known once the token is sampled | — |
  | `xlastprev` | the last MoE layer's input at t-1 | R0 only |

- **R0 predictors:**
  - **free:** the target router on `x<d>` / `xprev`, the previous token's experts, a decayed 16-token history, an
    oracle;
  - **learned online** (prequential: every batch is scored before it is trained on; each starts at its free
    baseline; two learning rates, the best one goes on to R2):
    - `lin_d<d>`, `lin_prev`;
    - `tokahead` = xprev + selprev: before token t is sampled, i.e. prefetch across the token boundary;
    - `start` = emb + xprev + selprev: at the start of t's step;
    - `start_deep`;
    - `combo_d<d>` = start + x<d>: next-layer **and** next-token information.
- **R0 metrics:**
  - recall@K and gate-weighted recall@K for K = 5-64;
  - batch-16 union coverage and union size;
  - cache windows (last 1-64 positions, per stream or over the batch) as the reference;
  - top-5 traces of the first batches, for offline LRU / Belady simulation with `expert_cache_sim.py`.
- **R2:** forwards in which each token and layer may only use an available set, built from:
  - a predictor's top-K, per stream or the batch-16 union;
  - and / or a cache window.

  Misses are skipped (renormalized or not) or substituted by the router's top-5 within the available set. Also
  run: drop-the-lowest-1/2 as calibration. Reported: ΔNLL, miss rate (by count and gate weight), available-set
  size. Skips propagate through the layers.
- **Not yet covered:**
  - drafted future tokens as a prefetch source (needs the drafter);
  - host-CPU computation of misses (an engine question, not a loss one).

**Engine:**
- a GPU expert cache, asynchronous prefetch over CUDA streams or UVA, and host-CPU computation of misses
  (llama.cpp / KTransformers-style);
- Engram rows from host or NVMe with exact one-token-ahead prefetch (the UVA Engram path from 012 already exists).

### 3.2 Sparse attention and KV offload at 1M

**Sources:**
- **DeepSeek-V4.1 "CSA2"** [V; the report has no "NSA2"]:
  - a compressed main KV (m = 2 in the encoder half, m = 1 in the decoder half);
  - a lightning-style indexer (32 heads × 128, FP4) picks the top 512 entries;
  - plus a 128-token sliding window;
  - Full / Reindex / Reuse layer modes share KV and top-k across layers;
  - FP4 main KV, 890 B per token;
  - **trained sparse from scratch at 64k, with no dense warm-up**;
  - it is built around MLA-like 512-dimensional shared-latent attention.
- **LSA** (arXiv 2610.42147) [V]:
  - keys are L2-normalized, pooled 4:1 and clustered (Ward linkage) within 512-key blocks; queries score the
    bucket centroids in a 64-dimensional index space, take the top 1024 buckets, and expand them to ≤ 4096 keys,
    plus 4 sinks and a 512-token window;
  - one index list per token, shared across heads (max over query heads);
  - no auxiliary loss; gradients stop through the selection;
  - **N-LSA was tested on a GDN 1:3 hybrid with NoPE and 1 KV head**, which is close to us: equal validation
    loss, RULER 32.2 vs 34.7 (full) at 128k, 1.6× per layer at 128k, 1.1× at 64k;
  - **D-LSA** trains only the index projections plus a temperature, with KL to the frozen model's attention
    (352M tokens), and also has a training-free PCA variant.
- **NSA** (2502.11089) [background]: compression, block selection and window branches with learned gates;
  selection shared per GQA group.
- **V3.2 DSA** [background]: token-level top-2048, dense indexer warm-up with KL, then sparse training.
  Megatron's DSA kernels are MLA/MQA-only (`unfused_dsa_fn`).

**Fit to v4:**
- GQA with 2 KV heads suits one index per token (LSA / NSA style) better than per-head selection.
- Only 6 attention layers sit 8 blocks apart, so CSA2's cross-layer reuse is less natural. Reindex-style reuse of
  one compressed KV is still worth an arm.

**Design for KV offload with the indexer in place:**
- **On the GPU:**
  - the index structure: LSA centroids, ~25 MiB per layer per sequence at 1M (scaled from the paper's
    246 MiB at 10M), or compressed indexer keys in FP8 (~32 MB per layer per sequence at m = 2 and 128 dims; ≤ 64 dims and
    m ≥ 4 for the batch-16 budget of §1.1);
  - the window and sinks;
  - an LRU cache of recently selected KV pages;
  - the CKDA state and the speculative tail.
- **On the host:** the full KV (FP8 + scales), written page by page during chunked prefill. The index is
  built incrementally: LSA clusters per 512-key block, or the CSA2 compressor per entry.
- **Per decode step:** score the index on the GPU, then gather the selected pages through UVA zero-copy (the same
  mechanism as 012's UVA Engram) or batched DMA.
  - ~13 MB per sequence per step at bf16 (6 layers × 2048 keys × 1 KB), ~200 MB at batch 16, ~4 ms over PCIe 5.
  - Less in practice: FP8 KV and page reuse between consecutive steps.
- **Training-side requirements** (they decide which variant can be served efficiently):
  - the selection unit must be a contiguous page of 64-128 tokens, or LSA's 4-token pools stored cluster-ordered
    so that a bucket is one contiguous read;
  - a fixed top-k budget;
  - one index per token;
  - measured selection overlap between consecutive steps (how much of the cache survives).
- **Long-context infrastructure:**
  - CP for packed CKDA (`fla_cp`) and for Engram (local n-gram hashing, with a halo of 3 tokens);
  - CP for the new sparse module (Megatron's DSA CP is all-gather only);
  - 1M-token data: concatenated repositories and books, plus synthetic retrieval;
  - long-context evals beyond 64k: RULER and an extension of the campaign's `prepare_tasks.py longctx` (64-fact
    retrieval, passkey) to 128k-1M.

### 3.3 Speculative decoding

**CKDA multi-token verify with a delayed state update** (the user's proposal). There is no snapshot and no
rollback:
- Keep the committed state S_c at position c. Keep the newest tokens c+1..t (accepted but not yet folded, plus
  the draft) as a **tail cache** of (k, v, gates, β) per layer and head.
- For every tail position i, compute the output with the chunk form, exactly as in the training kernel:
  - the decayed read of S_c;
  - plus the intra-chunk term over the tail (the WY / UT-transform lower-triangular solve over ≤ C + B tokens).
- **Rejection:** drop the rejected tail entries. Nothing is undone.
- **Folding:** once the accepted tail reaches the chunk size C (e.g. 64), fold it into S with one chunk-state
  update.
- **Benefits:**
  - state writes drop by a factor of C;
  - the same path serves batched prefill/decode mixing;
  - tree verification works with a tree mask on the intra term (a solve per branch).
- **Caching the tail's WY factors** makes each new token O(n·d) plus the read of S_c.
- **Things to verify:**
  - the sign gauge and `signed_sigmoid2` gates with β up to 2 (negative eigenvalues) in the tail solve; fp32 at
    C = 64 is what training already uses;
  - tail memory: ~66 MB per sequence (bf16, 128 tokens);
  - the short-conv states (kernel 4, 3 tokens of history) and Engram's n-gram history, which simply live in the
    tail as well;
  - attention KV truncates trivially; mHC is stateless.
- This is the prerequisite for every drafter (`experiment/012` open items).

**Drafter:**
- **DFlash** [V]:
  - 5 draft layers, with KV injection of fused hidden states from 5 target layers;
  - block 16 with bidirectional attention inside the block;
  - trained post-hoc on target-regenerated responses;
  - Qwen3.5-35B-A3B: 2.3× vs MTP's 1.6× speedup;
  - degrades beyond its training length (4k → 16k) unless fine-tuned on long data.
- **DSpark** [V, V4.1's drafter]: 3 SWA blocks, a Markov head, and a confidence head driving load-aware
  verification length.
- **Open points for us:**
  - which mHC stream to tap (collapsed vs per-layer read);
  - long-context training of the drafter;
  - multilingual acceptance;
  - a reduced draft vocabulary (the 262k head);
  - verification length per batch and hardware class (§1.3).

**MTP in pretraining:**
- the upstream code runs our hybrid stack, but on the production config it needs:
  - `recompute_num_layers` 1;
  - Liger fused cross-entropy (full-vocab logits are ~32 GiB per depth at 64k);
  - `input_ids` for Engram;
  - an FSDP unit.
- **Soft-MTP** (2610.38331) [V]: a straight-through KL gradient-recovery trick at zero extra cost.
  - Acceptance length +2 %; zero-shot average +0.5 at 1.2B.
  - Perplexity is still worse than next-token prediction.
  - Dense ≤ 1.2B only.
- **Decision through M1:** pretraining MTP only if it is loss-neutral or better at s3 at equal wall clock.

### 3.4 Next-model architecture candidates (from V4.1)

- **Single-Pass mHC:** shift the input-mixing coefficients by one block so that a fused kernel reads and writes
  the residual once. This halves residual traffic. It targets our ~20 % mHC throughput cost. → N1.
- **CED / YOCO-like:** global KV from the middle layer serves the decoder half. In a hybrid this saves prefill
  compute only if the decoder half has no recurrent layers (SWA plus cross-attention only). That is a large change,
  but halving 1M prefill is a big win for consumer TTFT. → N2.

## 4. Order of work

**Context phases of the model (user, 2026-11-05):**
- The 64k extension is already v4_2ph's phase 2: 64k with gbs 1024 from step 23,691, i.e. 90 % of the tokens.
- **C1, dense long context:** extend beyond 64k with dense attention, to 256k-512k. This needs packed-sequence CP
  for CKDA and Engram, long data, and NoPE length generalization (log-n scaling).
- **C2, attention sparsification:** convert the 6 attention layers to sparse attention at the end of C1's length.
  - Indexer warm-up against the dense attention (DSA-style KL, or D-LSA-style index distillation), then joint
    sparse training.
  - Then extend to 1M-2M. 10M is reached through the sparse layers' length generalization and verified by evals;
    training at 10M is not planned.
- **C3, deployment hardening** (each item only if its ablation pays off):
  - FP8 KV QAT;
  - miss / substitute robustness;
  - a fake-quant pass;
  - then post-training and the drafter.
- S2 (native vs converted) remains the check that converting late is good enough. If not, the next pretraining
  run trains sparse from scratch.

**Phase 0** (now, on the v4 checkpoint; no LM change, cheap):
- R0 + R2 (§3.1): enqueued 2026-11-05;
- S0: profile v4 attention at 64k-1M in the HF/vLLM path;
- B4: D-LSA retrofit on v4, PCA variant first;
- KV FP8 PTQ eval;
- the CKDA delayed-state verify kernel, with a parity test against sequential decode on the local GPU.

**Phase 1** (screens, 8k, s2/s3, see §5):
- R1: miss robustness and pre-gating;
- R3: routing locality;
- R4: adaptive k;
- M1: MTP / Soft-MTP;
- N1: Single-Pass mHC.

**Phase 2** (s3 long-context mirror of C1 / C2; needs the CP work):
- S1: sparse variants;
- S2: conversion timing;
- S3: KV FP8 QAT;
- S4: selection granularity, index size and layer reuse, under the 24 GB GPU-index budget of §1.1.

**Phase 3:**
- v4 midtraining: a C1 pilot on 16-32 nodes, then C1 / C2 at scale;
- the drafter (ablation M2) on the final post-trained model.

## 5. Ablation plan

The screens follow the first campaign:
- flag data, 8k with document masking, gbs 64 × 8k, 4000 steps (2.1B tokens), stable schedule;
- paired data order;
- s1 768 × 12 (~13-27 GPU-h per arm), s2 1024 × 18 (~27-54 GPU-h), s3 1280 × 24 with 7:1 × 3 (~50-126 GPU-h);
- seed noise ~0.002-0.003.

The handoff patch needs either the recompute-compatible redesign (§3.1) or recompute off at the screen sizes.

| ID | question | scale and arms | metrics | cost [est.] |
|---|---|---|---|---|
| R0 | How predictable is routing? | v4 checkpoint and an s3 checkpoint; `router_trace.py` on 8k/64k text, code, math and multilingual data; features 1-6 of §3.1 | recall@K, union recall at batch 16, simulated stall time for class A/B, bytes per token | ≤ 50 GPU-h |
| R2 | Do we need to train for misses? | v4: skip missed experts (renormalized) at prefetch budgets K; compare with CPU computation | Δ validation loss and evals at each budget | small |
| R1 | Offload-aware training | s3: reference / detached predictor (loss must match) / predicted miss-drop p = 0.1 / random-drop control / undetached predictor / pre-gated routing | loss; degradation under the skip policy; recall | ~6 × 50-126 |
| R3 | Routing locality | s3: reference vs a temporal-locality term at two strengths (e.g. a per-token stay bonus) | loss vs LRU hit rate and union at batch 16 | ~3 × 50-126 |
| R4 | Adaptive k | s3: zero experts (identity / zero, 1-2× k) vs reference, at equal mean active compute | loss; mean real experts per token; bytes per step at batch 16 | ~3 × 50-126; dispatcher support |
| R5 | CED-style pre-routing | s3: decoder-half MoE layers route from the middle layer's state (same token) vs reference; also d = 2 / 4 pre-gating | loss; lookahead gained; prefetch exactness | ~3 × 50-126 |
| R6 | Chunk-causal expert subsets | s3: per chunk of 256 / 1024 tokens, M = 32 / 64 / 128 experts per layer from the prefix, top-5 within | loss vs M; resident bytes at batch 1 / 16 | ~4 × 50-126 |
| R7 | Hash routing in the lowest layers | s3: token-id (or bigram-hash) routing for MoE layers 0-2 vs learned | loss; prefetch at token time | ~2 × 50-126 |
| M1 | MTP in pretraining? | s2/s3: next-token only / MTP-1 λ 0.1 / Soft-MTP-1 / Soft-MTP-2 | loss at equal tokens and equal wall clock; evals; self-speculative acceptance | ~4 × 50-126 |
| N1 | Single-Pass mHC | s3: mHC-4 vs Single-Pass mHC-4 | loss; tok/s | ~2 × 126 |
| S0 | Where does attention time go? | v4 HF/vLLM at 64k, 128k, 256k, 1M; prefill and decode | ms per layer by component | dev queue |
| B4 | Retrofit sparse attention | v4 + D-LSA (PCA → trained index); top-k 2048/4096 | 64-fact retrieval, passkey, RULER at 64k-256k vs full; selection overlap between steps | ~50-100 |
| S1 | Which native sparse attention? | s3 extension 64k → 128k: full / N-LSA / NSA-style pages + window / CSA2-like (m = 2 + indexer + SWA 128) / SWA-only control | position-binned NLL, retrieval, RULER, per-layer speed, offload fetch bytes | ~5 × 150+ |
| S2 | Native vs converted | s3: sparse from scratch / converted at 50 % / converted at the end (DSA-style indexer warm-up + sparse training) | as S1 | ~3 × 150+ |
| S3 | KV quantization | s3 / v4: FP8 per-page / per-channel scales; PTQ vs QAT (no FP4, user 2026-11-05) | Δ long-context metrics | small-medium |
| S4 | Selection layout | s3: page size 64 / 128 / LSA 4-pools; per-layer vs one shared index (Reindex / Reuse) | quality vs DMA efficiency | ~3 × 150 |
| M2 | Which drafter? | frozen s3 target first, then v4: post-hoc MTP head / DFlash (block 8/16, 3/5 layers, mHC tap) / DSpark-like / EAGLE-3 | τ, real speedup at batch 1/4/16 per hardware class, expert bytes per accepted token, per language, 8k/32k | ~100-200; for v4, regenerating target responses dominates (~200+ GPU-h) |

## 6. Open decisions

1. Targets: the points are set (10M at batch 1, 500k at batch 16, on a 3090 / 4090); the tok/s and TTFT
   numbers to aim for are still open.
2. Budget line for this campaign.
3. Whether the rest of v4's pretraining gets any change, e.g. sparse attention at a restart if S2 favours
   native. A restart needs the user's go. Otherwise everything goes into midtraining.
4. Whether a next pretraining run (v5) is in scope, which decides R1 / R4 / N1 / N2.

## 7. Log

- **2026-11-04:** campaign opened. Surveys:
  - the handoff patch (applies cleanly, conflicts with full recompute and MoonEP);
  - Megatron MTP blockers;
  - papers: Soft-MTP 2610.38331, DFlash 2602.06036, V4.1 CSA2 / DSpark, LSA 2610.42147.

  Nothing run.
- **2026-11-05:**
  - User targets: 10M context at batch 1 and 500k at batch 16; 3090 / 4090 as the target device; no FP4 in
    midtraining; a dense long-context phase before sparsification.
  - R0 / R2 implemented (`router_probe.py`) and checked locally on a reduced random-weight model:
    - the oracle recall is 1.0;
    - the probe routing matches the export forward (ΔNLL 0 to 2e-4);
    - short and long domains both run.
  - Enqueued into `mn5_pool_o260c` as `campaign_mid_r0r2_v4_2ph_8000_8c9181`: 1 node (a buffer node of the 260; the
    main run uses 256), snapshot `autoexp_midr0r2`, ≤ 3 h, export `ambitious_v4_2ph_fp8_8000`.
    - Output: `/gpfs/scratch/ehpc533/hybrid_nucleus/campaign_midtraining/r0r2_v4_2ph_8000/`
      (`r0_summary.md`, `r2_summary.md`).
    - It waits behind another session's FLAG-eval shards on the other buffer nodes.

- **2026-11-05, R0 / R2 results** (o260c.0030, 1 node, 59 min; full summaries in
  `docs/campaign_3b_hybrid_midtraining_results/r0r2_v4_2ph_8000/`):
  - **How the run went:** two earlier attempts (.0023, .0027) were preempted when the main run took its nodes back.
  - **Parity:** probe routing vs the export forward differs by +3e-4 NLL on one web_en batch.
  - **R2 noise:** 2 batches × 32k tokens per domain, so ΔNLL of about ±0.002 is noise.
  - **R0: next-layer prediction works without training.** The free baseline is layer m's router on the input of
    the MoE layer below.

    | lookahead | R@5 | R@10 | gate-weighted R@10 |
    |---|---:|---:|---:|
    | d = 1 | 0.78-0.82 | 0.91-0.95 | 0.96-0.97 |
    | d = 2 | 0.69-0.76 | 0.84-0.91 | — |
    | d = 4 | 0.58-0.68 | 0.74-0.83 | — |

    - By depth (web_en): R@10 is 0.47 / 0.62 / 0.64 at MoE layers 0-2, ≥ 0.91 from layer 3, and ~0.99-1.00 in the
      top 16 layers. The first 3 layers are the hard part; keep them resident.
  - **R0: next-token prediction is weak.**
    - The previous token's experts give R@5 0.25-0.32, against 14-17 % at s1 / s2. It rises with depth, from 0.05
      at layer 0 to ~0.35 at layers 19-22.
    - The best learned token-ahead predictor (`start_deep`: emb + xprev + selprev + previous last-layer input)
      reaches R@5 0.29-0.42 and R@10 0.42-0.57.
  - **R0: the learned next-layer predictors did not beat the free baseline.** Online training at 3e-6 / 3e-5 is
    flat to slightly worse, e.g. lin_d1 code R@5 0.764 vs 0.775. This setup (online, domain-interleaved,
    prequential, a listwise loss) is not the way to learn them; an offline-trained, held-out-tuned version is still
    open.
  - **Batch 16:** the true expert union per step is **45-65 per layer** (code 45, web 65), below the 72 of the
    uniform estimate in §1. The per-stream top-10 of the d = 1 baseline covers 96-97 % of the assignments with
    78-111 experts.
  - **R2: robustness to dropping experts.** Dropping the lowest 1 of the top-5 costs +0.004-0.015 NLL; dropping 2
    costs +0.018-0.052. Long 64k and multilingual are the most sensitive.
  - **R2: policies** (ΔNLL; miss rate; available experts per layer):

    | policy | ΔNLL | miss | available |
    |---|---|---|---|
    | d = 1 prefetch top-10, per stream, skip | +0.002-0.008 | 5-7 % | 10 |
    | same, substitute | +0.001-0.004 | 5-7 % | 10 |
    | d = 1 top-10 + the last 16 positions' experts, per stream, substitute | +0.000-0.002 | 3-4 % | 40-49 |
    | batch 16: combo_d1 top-10 union + the last 4 positions, substitute | ≤ +0.002 | 2 % | 138-182 of 360 |
    | d = 2 top-10, substitute | -0.003-+0.009 | 10-14 % | 10 |
    | caches alone (window 64, bs1) | +0.04-0.14 | | ~75-103 |
    | token-ahead-only prefetch (top-16) | +0.3 to +1.1 | 48-53 % | 16 |

  - **R2: substitute (re-route within the available set) beats skipping everywhere,** roughly halving the cost.
  - **Consequences:**
    1. Layer-ahead prefetch (d = 1, top-10, plus a small recency cache) with substitute-on-miss is already within
       noise of the full model on the unchanged v4. **R1 (miss-drop training) is not needed for d = 1.**
    2. **Token-ahead prefetch is the gap.** It decides how much latency a 3090 / 4090 can hide beyond one layer.
       It is where training could help: R3 locality, pre-gating, or a learned predictor done properly.
    3. Batch 16 needs ~40-50 % of the experts resident per step at 2 % misses. That makes the GPU cache size and
       the host-side computation of misses the real budget (§1.1).

- **2026-11-05, prefill-informed (non-causal) expert prediction** (user question;
  `scripts/korbi/campaign_midtraining/prefill_working_set.py` on the R0 traces):
  - **Setup:** per layer, pin the C experts most used in the prompt (first half of a row) for the continuation
    (second half). Compare with an LRU cache of C warmed on the prompt, and with global popularity (other domains).
  - **Results** (hit rate of the continuation's assignments, C = 64 of 360 per layer):

    | policy | short domains (1k → 1k) | long_64k (32k → 32k, one document) |
    |---|---:|---:|
    | prompt-pinned | 0.52-0.72 | **0.24** |
    | LRU | 0.72-0.85 | 0.78 |
    | global popularity | 0.07-0.21 | — |

    - Global popularity falls *below* random (0.18): balancing flattens it, and the experts are domain-specific.
    - With one pinned set for 16 streams, C = 192 reaches 0.86-0.94.
  - **Reading:** the working set drifts within a document. Locality is temporal, not prompt-global, so a whole-
    prompt summary does not beat recency. The lower layers (0-2) are the worst for every cache policy (LRU at
    C = 64: 0.58-0.75).
    - Caveat: the short rows concatenate documents, which favours LRU a little. The long_64k test is clean.
  - **Prefill itself needs no expert prediction.** A chunk of a few thousand tokens touches nearly every expert,
    so prefill streams all experts per chunk anyway. The lever there is the chunk size (§1.1).
  - **Training-side non-causal routing is excluded.** A routing choice that depends on future tokens leaks them
    into the LM (top-5 of 360 per layer is ~35 bits per layer per token). V4.1's CED is causal as well: it is a
    prefill-compute trick (decoder global KV from the middle layer).
  - **The causal analogues go to the ablation list (§5):**
    - **R5, CED-style pre-routing:** decoder-half MoE layers route from the middle layer's hidden state of the same
      token. That gives ~24 layers of exact lookahead for half the experts. (R0's untrained d = 4 baseline
      already drops to R@10 0.74-0.83; trained routing would be exact by construction, at some quality cost.)
    - **R6, chunk-causal expert subsets:** per chunk of C tokens, a selector on the prefix picks M experts per
      layer, and the tokens route within them. This gives exact per-chunk prefetch, e.g. M = 64 → ~7.7 GB
      resident on a 24 GB card. It helps batch 1 (the 10M point) more than batch 16, where the subsets of 16
      streams union up.
    - **R7, hash / token-id routing for MoE layers 0-2:** the layers that neither layer-ahead (R@10 0.47-0.64) nor
      caching predict. Routing is known as soon as the token (or a drafted token) is. Inference-only fallback:
      keep layers 0-2 resident (3 × 360 experts ≈ 2.7 GB at Q4).

- **2026-11-05, decision (user):** retrofits only, with no pretraining restart.
  - Expert offload follows the **practical recipe**:
    - one-layer-ahead prefetch (the free router-on-previous-layer baseline, top-10);
    - plus a recency cache;
    - substitute-on-miss;
    - MoE layers 0-2 resident.
  - R1 and R3-R7 change the model from scratch; they are out of scope for v4 and kept only as notes for a future
    model.
- **2026-11-05, DS-V4.1 Single-Pass mHC and CED vs ours** (report §2.2, §2.4.1):
  - **Our mHC is DS-V4's formulation** (A = h_pre, B = h_res Sinkhorn, C = h_post, all from X_l). Ours runs per
    sublayer (98 per forward) as two kernels: read (coefficients + mixing + input norm, 5d) and write (5d read,
    4d write), i.e. **(3n + 2)d = 14d per sublayer**.
  - **Single-Pass** feeds block l with A_{l-1}, so the write of l-1, the mixing of l and the coefficients of l
    become one pass: (2n + 2)d = 10d. That changes the function, so a retrofit would need fine-tuning.
  - **For us an exact fusion is likely possible** (to be verified with a kernel): one token's streams are only
    4 × 2048 bf16 = 16 KB. They can stay on-chip between the write of sublayer l-1 and the read of l, which
    removes the second read without the shift.
  - **Gain:** fewer launches in decode (196 → 98 mHC kernels), and ~5.6 → ~4 MB of activation traffic per token
    in prefill (~13 % → ~9 % of a 1M prefill on a 4090) [est.].
  - **CED retrofit:** the prefill skip requires that every cross-token path of the upper half come from the
    encoder output or a bounded window. For us that means 3 attention layers' KV **and 21 CKDA layers' k / v /
    β / gates** projected from H_24, plus a replay of the last few tokens for the short convolutions.
    - The gain would be ~45 % of prefill compute.
    - It is large surgery on the information flow, untested as a conversion (DS trained CED from scratch), and
      would need a cheap offline probe first (regress the upper layers' k / v / gates from H_24: R², ΔNLL), then
      an s3 conversion ablation.
    - Not before the sparse-attention path.

- **2026-11-05, CED retrofit probe** (`scripts/korbi/campaign_midtraining/ced_probe.py`, dev queue job
  48550946, 11 min; `docs/campaign_3b_hybrid_midtraining_results/ced_v4_2ph_8000/`):
  - **Setup:**
    - per-layer ridge maps from the 4 mHC streams entering sublayer 49 (8192 dims, 1.84M fit tokens) to the
      24 upper mixers' inputs (3 attention, 21 CKDA);
    - evaluated on held-out documents;
    - the predicted input is used **only on the state-writing path** (attention k / v; CKDA k / v / β / f), while
      queries and gates keep the true input.
  - **Held-out R²:**

    | target | R² |
    |---|---|
    | the input x itself | 0.97 → ~0.5, falling with depth |
    | attention k | 0.84-0.98 |
    | CKDA k | 0.80-0.94 |
    | v | 0.64-0.98 |
    | CKDA β | 0.92-0.98 |
    | CKDA f | 0.89-0.98 |

  - **ΔNLL, one layer substituted at a time (web_en):** mostly ≤ +0.002. The outliers are sublayer 56 (+0.016),
    60 (+0.005) and attention 66 (+0.004).
  - **ΔNLL, all 24 substituted together:** +0.05 (code) to +0.14 (reasoning); +0.10 web_en, +0.11 long_64k.
    - CKDA accounts for +0.04-0.11 of that, and the 3 attention layers for +0.006-0.009, or **+0.036 on long_64k**
      (retrieval).
    - The first and second halves of the upper mixers add roughly.
  - **Reading:**
    - A linear CED initialization keeps most of the state-writing signal: k, β, f are very predictable, v less so.
    - But the zero-training gap of ~0.1 nats would have to be healed by continued training. Long context is the
      most sensitive part.
    - Whether healing works, and how fast, needs an s3 conversion ablation (linear init from these maps → heal N
      tokens → loss and long-context retrieval vs the unconverted model). A small MLP map or jointly trained
      projections would start closer.
    - Priority stays behind the sparse-attention path.
- **2026-11-05, fused mHC kernel** (`experiment/014_fused_mhc/log.md`):
  - **Exact write(l-1) + read(l)** in 3 tiled kernels (write with partial coefficients + Gram, coefficients /
    Sinkhorn, mix); streams bitwise equal, x within 1-2 ulp.
  - **Decode critical path:** ~11 µs vs ~18-20 µs per sublayer (3090 Ti), mostly from moving Sinkhorn off the
    critical path (vLLM's split path already does that). Prefill is slower: keep the unfused path there.
  - **Not wired into the model yet.** Next: a faster Sinkhorn, vLLM decode-graph integration, epilogue / prologue
    fusion.
  - **Side finding:** at 16-256 tokens, cuBLAS's bf16 coefficient GEMM uses split-K with bf16 partials, so 40 % of
    the coefficients are mis-rounded vs fp64.

- **2026-11-05, budget and order (user):**
  - ~1k GPU-h for tests first, then a few thousand for C1 / C2.
  - **Proposal: sparsify first at 64k (C2), then extend sparse.**
    - The attention layers have no RoPE to adapt.
    - Sparse attention bounds the number of attended keys, so the softmax entropy no longer grows with length.
      That was the reason for log-n scaling beyond 8k.
    - Training beyond 64k is then cheap sparse training, mainly for the indexer and the CKDA states.
    - V4.1 likewise trains sparse at 64k and extends later.
    - Context parallelism is still needed for activations at ≥ 256k.
  - **Ablation:** sparse@64k → extend vs a short dense extension → sparsify. Zero-shot length generalization
    (128k-512k) of each sparse variant is the first measurement.
  - **Candidate variants:** dense; SWA-only (lower bound); page selection on mean-pooled keys (MoBA / InfLLM-v2
    style, no new parameters); a learned page indexer with KL warm-up; CSA2-like (compressed main KV m = 4 +
    indexer + SWA); DSA token top-k (selection-quality ceiling, offload-unfriendly); LSA. LSA is screened
    post-hoc (T2) before any training implementation.

- **2026-11-05, packed-sequence context parallelism survey** (read-only):
  - **FLA already does it for CKDA:** `fla.ops.cp`, varlen via `build_cp_context`, the sign gauge (`fla/ops/cp/sign.py`), β up to 2, short-conv halos. Tests in `flash-linear-attention/tests/context_parallel/test_cp_kda_layers.py`.
  - **Megatron glue is missing:**
    - the explicit reject at `complex_kda.py:206-210`;
    - `fla_cp.full_sequence` / `cp_context` assume unpacked samples, and `fla_cu_seqlens` uses the local token count.
    - Work: a THD per-document-zigzag ↔ FLA stream relayout (one all_to_all, computed once per micro-batch) and a
      CP context built from the document `cu_seqlens`, ~2-3 days.
  - **Engram is the real gap:** it gathers the full sequence under CP and rejects packed + CP
    (`engram.py:652-698`). A proper split (token-id halo, global positions, a conv halo) is ~2-3 days; a
    THD-aware full-gather fallback is ~0.5 day.
  - **Softmax attention:** TE 2.12 THD + CP works with p2p (ours) and a2a.
  - **Per-token parts:** mHC and MoE need nothing.
  - **Document boundaries:** they are snapped to multiples of 2·cp, which leaks ≤ 2cp-1 tokens per boundary into
    CKDA. The unsnapped `cu_seqlens` can be carried separately (optional).
  - **Speed:** under CP, FLA falls back to the `auto` KDA kernels, so expect slower CKDA than at CP=1.
  - **Tests:** CP=2/4 THD tests for ComplexKDA and Engram, plus a hybrid CP-vs-CP1 loss parity test, ~2 days.
  - **Total ~1-1.5 weeks.**

- **2026-11-05, implementation (user: Engram + CKDA with Megatron CP; T1 / T2 with full implementations):**
  - **Packed CP, Megatron `d22a9020a`:**
    - `fla_cp.ThdStream` maps Megatron's per-document THD CP sharding to FLA's stream, once per micro-batch
      (thd_rank_indices == TE's `thd_get_partitioned_indices`), with the FLA CP context from the document
      boundaries.
    - Complex KDA: `_forward_cp_packed`.
    - Engram: `_forward_cp_packed`. Each rank computes its stream piece from a halo of
      `(kernel - 1) * dilation + max order - 1` tokens; lookups and compute are split.
    - Tests `tests/unit_tests/ssm/test_cp_packed.py` pass on MN5 (CP=2 vs CP=1: outputs, input and parameter
      gradients; a document spans the pieces).
    - Pre-existing failure: `test_engram.py::test_sign_hash_restarts_at_documents` fails identically on the
      unmodified engram.py (TF32 tolerance, 5.7e-5).
  - **Page-sparse attention, Megatron `f851ef602` + uncommitted integration:**
    - `experimental_attention_variant/page_sparse.py`, pure torch:
      - the selectors: window, page_mean, quest, oracle, token_topk, compress_mean, indexer
        (`PageIndexer` + `indexer_kl_loss`);
      - the exact gathered reference;
      - a FlexAttention backend for the page selectors (a block mask from each query block's page union, a
        per-token mask_mod), equal to the reference in fp32, forward and backward.
    - `page_sparse_attention.PageSparseCoreAttention` replaces TE's core attention when `page_sparse_selector` is
      set (THD per document, CP by an all-gather of the small GQA K / V, the indexer KL warm-up loss,
      `page_sparse_dense_forward`).
    - Config fields `page_sparse_*`. The autoexp mirror files still need regenerating (coordinate with the
      main-run session, which has uncommitted edits to them).
  - **T1 / T2 probe** (`long_attention_probe.py`):
    - HF chunked prefill with the cache; attention through page_sparse.
    - The per-mixer parity of chunked vs one-shot: attention 1-2 ulp, Engram bitwise, CKDA a few ulp (fused vs
      unfused projections).
    - The indexer warm-up on frozen v4.

- **2026-11-05, T1 results** (v4_2ph step 8000, dense attention, 4 held-out long_64k documents per length,
  dev-queue job 48593819; `docs/campaign_3b_hybrid_midtraining_results/t1_long_attention_v4_2ph_8000/`):
  - **Parity:** at 32k, chunked prefill with the cache gives NLL 0.47014 against 0.47007 for one forward.
  - **NLL by position bin (dense → log-n, base 64k):**

    | documents | 32-64k | 64-128k | 128-256k | 256-512k |
    |---|---|---|---|---|
    | 128k docs | 1.808 | 1.970 → **1.956** | | |
    | 256k docs | 0.140 | 0.138 → 0.131 | 0.145 → **0.122** | |
    | 512k docs | 1.427 | 1.433 → 1.432 | 1.441 → 1.435 | 1.425 → **1.414** |

  - **No collapse up to 512k** (8× the training length). NoPE attention + CKDA extrapolate. Log-n scaling (base 64k)
    helps by -0.005 to -0.02 beyond 64k and changes nothing below it.
    - Caveat: the bins are different documents per length, so compare within a row.
  - **Retrieval (10-way; 3-4 questions per task, noisy):**
    - passkey 1.0 at 64k and 128k;
    - 64-fact retrieval 0.25 at 64k and 128k (also in distribution);
    - variable tracking 0.0, with log-n 0.5 at 128k.
  - The 256k / 512k retrieval stopped because the natural filler is shorter than 256k. prepare_tasks now repeats
    it; rerun pending.
  - **CP test batches:**
    - Packed CP for CKDA / Engram passes.
    - Whole hybrid at CP=2 with TE's ring attention (THD + p2p): logits max 0.087-0.095, mean 0.008-0.013 of their
      spread vs CP=1 (bf16). The mean bound of 1 % failed on one rank, the other rank hung in the gradient
      all-reduce, and the batch was aborted.
    - The test now reduces its errors over the ranks and compares TE ring attention, an all-gather dense control
      and page-sparse attention; rerun pending.

- **2026-11-05, T2 results** (v4_2ph step 8000, no training except the indexer warm-up; pages of 64, window 512, 1
  sink page; 4 held-out documents; dev job 48598282; `docs/campaign_3b_hybrid_midtraining_results/t2_long_attention_v4_2ph_8000/`):
  - **NLL** (mean over all positions; at 128k, the 64-127k bin in brackets):

    | policy | keys per query | 64k | 128k (64-127k) |
    |---|---|---:|---:|
    | dense | all | 1.9190 | 1.8987 (1.970) |
    | window + sink | 640 | 2.0243 | 1.9190 (1.948) |
    | page_mean top-16 | 1.6k | 1.9142 | **1.8426** (1.878) |
    | page_mean top-32 | 2.7k | **1.9070** | 1.8428 (1.881) |
    | page_mean top-64 | 4.7k | 1.9060 | 1.8492 (1.890) |
    | quest top-32 | 2.7k | 1.9182 | 1.8492 (1.884) |
    | oracle top-32 (dense attention mass) | 2.7k | 1.9097 | 1.8714 (1.930) |
    | token top-2048 (dense mass) | 2.7k | 1.9115 | 1.8943 (1.965) |
    | compress_mean (4 tokens / entry) | 2.7k | 1.9954 | 1.9138 (1.955) |
    | learned indexer top-32 (48 docs of warm-up) | 2.7k | 1.9779 | 1.8967 (1.926) |

  - **Retrieval at 64k** (10-way, 3-4 questions each; noisy):

    | policy | passkey | 64-fact kvret | var tracking |
    |---|---|---|---|
    | dense | 1.0 | 0.25 | 0.0 |
    | window | 0 | 0 | 0 |
    | page_mean (top-16/32/64) | 1.0 | 0 | 0.25-0.5 |
    | quest | 1.0 | 0.25 | 0 |
    | oracle | 1.0 | **0.75** | 0.25 |
    | token top-k | 1.0 | **0.75** | 0.25 |
    | compress_mean | 1.0 | 0 | 0.25 |

  - **Training-free page selection is already loss-neutral at 64k** and **better than dense beyond the training
    length**: page_mean -0.056 at 128k, mostly in the 64-127k bin. That is what bounding the attended keys
    should do; log-n scaling gave only -0.007.
  - **Retrieval needs a better selector than pooled keys.** The dense-mass oracle reaches 0.75 on 64-fact retrieval
    where page_mean gets 0 and dense 0.25: concentrating on the right pages helps, and pooled keys miss them.
    That is exactly what a trained indexer must learn.
  - **The quick indexer warm-up is not there yet:** 48 docs × 4 steps per layer, KL 0.7-1.1 nats in the deep
    layers and 0.02 in the first. NLL +0.06 at 64k, while page_mean is at -0.012. It needs far more steps / data;
    DSA's warm-up was 2B tokens.
  - **compress_mean** (mean-pooled entries without training) hurts: +0.076 at 64k. CSA2's compressor is learned;
    untrained it is no proxy.
  - The oracle is not the ceiling beyond 64k: the dense attention's mass is itself length-miscalibrated.
  - The 128k retrieval and the indexer retrieval stopped on a bug (fixed); rerun as T2b at 128k / 256k.

- **2026-11-06, T2b retrieval at 128k / 256k** (10-way choices; 3 passkey + 4 kvret64 + 4 vt questions per cell, so
  each step of 0.25 is one question; dev job 48605264; `docs/campaign_3b_hybrid_midtraining_results/t2b_retrieval_v4_2ph_8000/`):

  | policy | 128k passkey / kvret64 / vt | 256k passkey / kvret64 / vt |
  |---|---|---|
  | dense | 1.0 / 0.25 / 0.0 | 1.0 / 0.0 / 0.0 |
  | dense + log-n | 1.0 / 0.25 / 0.5 | 1.0 / 0.0 / 0.5 |
  | page_mean top-32 | 1.0 / 0.0 / 0.25 | 1.0 / 0.25 / 0.25 |
  | quest top-32 | 1.0 / 0.25 / 0.25 | 1.0 / 0.25 / 0.0 |
  | oracle top-32 | 1.0 / **0.75** / 0.5 | 1.0 / **0.5** / 0.25 |
  | learned indexer (T2 warm-up) | 0.33 / 0.0 / 0.25 | 0.0 / 0.0 / 0.25 |

  - **Passkey** stays 1.0 to 256k for dense and every training-free selector.
  - **The oracle selection keeps the multi-key retrieval** (0.75 / 0.5 vs dense 0.25 / 0.0): the right pages
    exist within a 2.7k-key budget. Pooled keys and Quest miss them.
  - **The quick-warm-up indexer is worse than training-free**, even losing the passkey, so the T2 warm-up is
    useless as is.
  - **Next step for the selector:** a real indexer warm-up (far more tokens, the deep-layer KL down from
    0.7-1.1), or better training-free scores. Candidates: Quest's bound per head, then max over heads instead of
    summed; LSA-style clustering.
  - The sample is tiny; the s3 arms and any decision need ≥ 50 questions per cell.

- **2026-11-07, the trained variants implemented** (Megatron a61c9789f, superproject a4dc67d5; plan: implement →
  correctness → frozen-v4 signal where it applies → speed check at 64k → s3 training comparison → optimize the
  1-2 winners):
  - `experimental_attention_variant/sparse_variants.py`: exact pure-torch references, chunked and checkpointed (no
    [s, L] tensor at 64k), one selection per token for all heads like the page selectors.
    - **NSA** (`page_sparse_selector=nsa`): compression branch (blocks of `nsa_block`, stride `nsa_stride`,
      learned compressors initialised to the mean + an intra-block position term), selection branch (pages ranked
      by the compression attention's mass summed over heads), window branch, per-head sigmoid gates on the layer
      input. Gate bias init: the selection branch on, so the converted model starts as page selection.
    - **CSA2** (`csa2`): learned m:1 KV compression (V4.1's per-token weights, softmax within a group; zero init =
      the mean), lightning indexer whose keys come from the compressed main keys, top `csa2_topk_entries` entries
      + raw SWA (`page_sparse_window`) + sinks. KL warm-up to the dense mass per entry
      (`page_sparse_indexer_loss_coeff`, `page_sparse_dense_forward` for a dense-forward warm-up).
    - **LSA** (`lsa`): N-LSA flat search. Keys are normalised and pooled `lsa_pool`:1, then clustered per block of
      `lsa_block` pooled keys into `lsa_buckets` buckets by spherical k-means (a stand-in for the paper's Ward
      linkage). The top `page_sparse_topk` buckets by centroid cosine are attended. No parameters, so it can be
      tested zero-shot.
      - Limits: the partial block before the window is not selectable; buckets are capped at 4× the mean size.
    - **Hierarchical selection** (`page_sparse_hier_group` / `_hier_topk`, any page selector): groups of pages
      scored first (page_mean / quest / oracle score the coarse pages; indexer: max over each group's pages), pages
      chosen only within the top groups. This is the 1M-context selection cost cut.
  - `PageSparseCoreAttention` builds the variant, gathers CSA2's key-side compression weights under CP like the
    index keys, and attaches the CSA2 KL to the output (MoEAuxLossAutoScaler). Mirror files regenerated.
  - **Tests:**
    - Local, float64: 13 in `test_sparse_variants.py` and 7 in `test_page_sparse_attention.py`. They cover:
      - a full budget gives dense attention;
      - causality;
      - chunk invariance;
      - every parameter gets gradients;
      - CSA2 starts as mean compression;
      - LSA buckets partition the blocks;
      - hierarchical selection with all groups is flat, and hier_topk 1 keeps one group;
      - packed THD equals the per-document reference.
    - Still to run on MN5 (2 GPUs): CP=2 vs CP=1 including the parameter gradients, and the whole hybrid at CP=2
      per variant. The job is queued behind another session's acc_debug tests.
  - **Probe** (`long_attention_probe.py`) policies for the frozen-v4 signals:
    - `lsa:...`, zero-shot, with the bucket index grown incrementally per complete block;
    - `nsa[:branch=1]`, the selection branch alone: pages ranked by mean-compressed blocks' attention mass, training
      free (`branch=0` for the compression branch alone);
    - `csa2:...` with mean compression; its indexer is trained by `--train-csa2 N` or loaded (`--csa2`);
    - `<page selector>:...,hier_group=G,hier_topk=K`.

- **2026-11-07, T4 speed check** (one v4 attention layer, 16×256 query heads over 2 KV heads, one 64k document,
  bf16, fwd + bwd, H100; dev job 48690436; `docs/campaign_3b_hybrid_midtraining_results/t4_sparse_speed/`; the fwd
  column of that run includes compilation, so only fwd + bwd counts):

  | arm (~2.7k keys / query) | 16k | 64k | vs dense at 64k |
  |---|---:|---:|---:|
  | dense (SDPA) | 23 ms | 328 ms | 1.0× |
  | window + sink (flex) | 33 | 128 | 0.39× |
  | quest, per-token selection (flex) | 108 | 846 | 2.6× |
  | page_mean, per-token selection (flex) | 165 | 2735 | 8.3× |
  | page_mean + hierarchical (flex) | 166 | 2748 | 8.4× |
  | page_mean (gathered reference) | 1384 | 5744 | 17.5× |
  | csa2 incl. indexer loss (reference) | 986 | 6244 | 19× |
  | nsa (reference) | 1779 | 8331 | 25× |
  | lsa (reference) | 2093 | 8982 | 27× |

  - **The exact references are not trainable at 64k:** 5-8 s extra per attention layer and sequence.
  - **Per-token selection cannot beat dense by much at 64k, whatever the kernel.** With 16 query over 2 KV heads,
    each query gathers its own ~2.7k keys: about 180 GB of K / V reads per layer forward at 64k, roughly a dense
    flash pass. A block-sparse kernel (flex) serves a block of 64 queries the union of their pages. On these
    random inputs page_mean's union is close to the whole context (the per-token mask then makes it slower than
    dense), and Quest's is smaller.
  - **Hence block-wise selection** (Megatron 86e561ee9, `page_sparse_select_block`):
    - one selection per block of B queries, made by the block's first query and reused, which is V4.1's "Reuse"
      and matches decoding (select at every B-th token);
    - the union is then exactly the budget, so flex should cost about budget / context of dense.
  - T4b measures that; T3b measures its quality on frozen v4 against per-token selection (same documents and
    questions as T3). Whether real v4 queries select coherently enough per block for per-token selection to stay
    cheap is part of the same question.
  - The variants then follow the selection: NSA's selection and window branches are page selections (flex), and
    its compression branch is a short causal attention over entries. CSA2 and LSA need block-wise selection over
    entries / buckets for a fast path.

- **2026-11-07, CP tests on MN5 and the fast paths:**
  - **Dev job 48692092** (2 H100s):
    - The whole hybrid at CP=2 vs CP=1 passes for NSA, CSA2 (with its indexer loss) and LSA. Logits deviate by at
      most 0.06-0.07 of their spread, mean 0.004, as for the all-gathered dense control (0.09 / 0.004). Parameter
      gradients agree within the routed-expert noise.
    - All 46 single-GPU variant tests pass.
    - The float64 core-attention CP test failed for CSA2 only, on a test bug: it assumed every parameter has a
      gradient, but the indexer gets none without its loss. Fixed in Megatron 28c14cbcf; rerun pending.
  - **Flex paths** (Megatron 120cc41db, 6bf71f6c4), each equal to its reference forward and backward in the tests,
    including chunks that start mid-block:
    - **NSA:** compression branch as flex over the entries (causal entry mask), selection and window branches as
      flex page selections, importances from a no-grad pass.
    - **CSA2** (needs `select_block`): raw sinks + window and the selected entries as two flex calls merged
      exactly by their LSEs. The indexer KL runs on the selecting (anchor) queries only, select_block× cheaper.
    - **LSA** (needs `select_block`): keys permuted into bucket order, so each bucket is a contiguous span, plus
      the raw part, LSE-merged.
    - `kv_block` sets the block-mask granularity over entries / buckets. Below 64, the bf16 flex backward does
      not compile on the local 24 GB GPU; the H100 bench tries 16.
  - T4c (the fast arms at 16k / 64k on H100) and the CP-test rerun are queued in one dev job.

- **2026-11-07, T3b: block-wise vs per-token selection on frozen v4** (dev job 48692155; same 4 documents as T2,
  since T2's per-token oracle 1.9097 is reproduced exactly; 6 questions per retrieval task;
  `docs/campaign_3b_hybrid_midtraining_results/t3b_block_selection_v4_2ph_8000/`):

  | policy (2.7k keys / query) | 64k NLL | 128k NLL | 64k kvret64 | 128k kvret64 |
  |---|---:|---:|---:|---:|
  | dense (T2) | 1.9190 | 1.8987 | | |
  | page_mean, per token (T2) | 1.9070 | 1.8428 | | |
  | page_mean, block 64 | 1.9391 | 1.8607 | 0.00 | 0.00 |
  | quest, per token (T2) | 1.9182 | 1.8492 | | |
  | quest, block 64 | 1.9444 | 1.8605 | 0.17 | 0.17 |
  | page_mean hierarchical (16-page groups, top 8), block 64 | 1.9428 | 1.8607 | 0.00 | 0.00 |
  | oracle, per token | 1.9097 | 1.8714 | 0.67 | 0.83 |
  | oracle, block 64 | 1.9324 | **1.8541** | 0.33 | 0.33 |

  - **Untrained, block-wise selection by the block's first query costs +0.02-0.03 nats at 64k and +0.01-0.02 at
    128k.** It still beats dense by 0.04 at 128k, and the block-wise oracle beats the per-token one there.
  - **Hierarchical selection costs nothing at 128k** (1.8607 = flat). It can cut the scoring cost at 1M without a
    loss; its 64k number is +0.004.
  - **Block-wise selection halves the oracle's multi-key retrieval** (0.33 vs 0.67-0.83, one question = 0.17).
    This is structural: the deciding queries are the question tokens at the end of the context and the
    continuation, and in a block they attend pages chosen by the block's first query, written before the
    question. The causal prev_max score (T3c) has the same blind spot.
  - **Inference does not need that restriction.** Decoding is memory-bound either way, so every decoded token can
    select its own pages, and the prompt's final block can re-select per token (≤ 64 queries). So the realistic
    setup is block-wise selection for training and prefill, per-token for decoding and the prompt tail
    (`decode=token` in the probe). T3d measures retrieval that way with 16 questions per task at 64k and 128k.

- **2026-11-07, T4b: block-wise selection speed** (dev job 48695346, H100, 64k, fwd + bwd;
  `docs/campaign_3b_hybrid_midtraining_results/t4b_sparse_speed/`):

  | arm | attended blocks / dense | 64k ms | vs dense |
  |---|---:|---:|---:|
  | dense | 1 | 325 | 1.0× |
  | window only | 0.019 | 131 | 0.40× |
  | quest, per token | 0.30 | 849 | 2.6× |
  | page_mean, per token | 0.94 | 2751 | 8.5× |
  | quest, block 64 | 0.080 | 272 | 0.84× |
  | page_mean, block 64 | 0.080 | 295 | 0.91× |

  - Block-wise selection cuts the attended blocks to 8 % of dense attention's (from 30-94 %), but the time was
    still 0.84-0.91× dense. Even the window alone (2 % of the blocks) took 0.40×. The cost is overhead:
    - every block evaluated the per-token mask lookup;
    - the selector scored all 64k queries (~275 GFLOP fp32 per layer) and then kept only the anchors.
  - **Fixed** (Megatron ddf2de447):
    - pages that every query of a block attends entirely are passed to flex as full blocks without a mask. This is
      exact for any selector and covers nearly all selected pages under block-wise selection;
    - block-wise selection scores the anchors only.
    - Locally (32k, head dim 64): block-wise 0.34× dense, window 0.20×. T4e measures it on H100 with every arm in
      its own process.

- **2026-11-07, T3d: retrieval with block-wise prefill and per-token decode** (frozen v4; 16 questions per task,
  one question = 0.06; dev jobs 48701260 (64k) and 48695807 (128k), which hit its 2 h limit after 5 of 6 policies;
  `docs/campaign_3b_hybrid_midtraining_results/t3d_block_retrieval_v4_2ph_8000/`):

  | policy | 64k kvret64 | 64k vt | 128k kvret64 | 128k vt |
  |---|---:|---:|---:|---:|
  | dense | 0.69 | 0.06 | 0.50 | 0.06 |
  | page_mean, per token | 0.13 | 0.19 | 0.19 | 0.25 |
  | page_mean, block 64 + per-token decode | 0.13 | 0.25 | 0.19 | 0.31 |
  | page_mean, block 64 prev_max + per-token decode | 0.13 | 0.31 | 0.13 | 0.31 |
  | oracle, per token | **0.75** | 0.06 | **0.56** | 0.25 |
  | oracle, block 64 + per-token decode | 0.44 | 0.38 | (time limit) | |

  Passkey is 1.0 everywhere.
  - **With per-token decode, block-wise prefill costs a weak selector nothing:** page_mean scores the same, and
    better on variable tracking.
  - **The selector is the bottleneck.** Training-free page_mean keeps 0.13-0.19 of the multi-key retrieval; the
    dense-mass oracle keeps 0.56-0.75, as much as dense attention or more. The training comparison (step 5) has to
    show a trained selector closing this gap: CSA2's indexer, NSA's compression scores.
  - **The oracle loses retrieval under block-wise prefill** (0.44 vs 0.75). In this run only the prompt's final
    partial block selected per token. That block is often just a few tokens, so the start of the question sat in a
    block selected before the question. T3e re-selects the prompt's last 128 / 256 / 512 tokens instead (`tail=N`),
    which inference can afford.
  - The 128k job ran ~6× slower per question than T2b's dense retrieval (cause unknown; heavy system time with
    the pinned Engram tables). The probe now logs every question's time.

- **2026-11-07, T3: the variants without training on frozen v4** (dev job 48703229; per-token selection, ~2.7k
  keys per query; same documents as T2; 6 questions per retrieval task;
  `docs/campaign_3b_hybrid_midtraining_results/t3_sparse_variants_v4_2ph_8000/`):

  | policy | 64k NLL | 128k NLL | 64k kvret / vt | 128k kvret / vt |
  |---|---:|---:|---|---|
  | dense | 1.9190 | 1.8987 | 0.33 / 0.00 | 0.33 / 0.00 |
  | page_mean | 1.9070 | 1.8428 | 0.00 / 0.17 | 0.00 / 0.17 |
  | quest | 1.9182 | 1.8492 | 0.33 / 0.17 | 0.17 / 0.17 |
  | page_mean hierarchical (16-page groups, top 8) | 1.9203 | 1.8488 | 0.00 / 0.17 | 0.00 / 0.17 |
  | quest hierarchical | 1.9352 | 1.8641 | 0.17 / 0.17 | 0.17 / 0.00 |
  | LSA zero-shot (pool 4, 32 buckets per 2k tokens, top 32) | 1.9157 | 1.8690 | 0.33 / 0.33 | 0.17 / 0.17 |
  | **NSA selection branch** (pages by mean-compressed blocks' mass) | **1.9022** | **1.8412** | 0.00 / 0.33 | 0.17 / 0.17 |

  - **NSA's selection branch is the best training-free selector:** -0.017 vs dense at 64k, -0.058 at 128k, ahead
    of page_mean. Its compressed blocks are overlapping (32 tokens, stride 16), scored by softmax mass summed over
    heads. With trained compressors and gates it is the strongest candidate going into step 5.
  - **LSA zero-shot** beats dense at 64k but trails page_mean at 128k. Two likely costs: tokens between the last
    complete cluster block and the window cannot be selected, and the clustering is a stand-in (spherical k-means).
    Its retrieval at 6 questions is the best of the lot at 64k, too few to rank.
  - **Hierarchical selection** costs +0.013 / +0.006 (page_mean, 64k / 128k) and more for Quest. It is for the 1M
    scoring cost, not for quality.
  - Retrieval at 6 questions is noise: dense kvret64 at 64k is 0.33 here and 0.69 on T3d's 16 questions. Only
    T3d / T3e (16 per task) carry weight.

- **2026-11-07, T3c: block size and block scoring** (frozen v4, NLL; dev job 48705818; same documents):

  | block selection | 64k NLL | 128k NLL |
  |---|---:|---:|
  | page_mean per token (T3) | 1.9070 | 1.8428 |
  | page_mean block 64, first query (T3b) | 1.9391 | 1.8607 |
  | page_mean block 64, prev_max | 1.9438 | 1.8640 |
  | page_mean block 32, prev_max | 1.9340 | 1.8571 |
  | page_mean block 16, prev_max | 1.9243 | 1.8504 |
  | page_mean block 16, first query | 1.9234 | 1.8480 |
  | quest block 64, prev_max | 1.9467 | 1.8627 |
  | oracle block 64, first query (T3b) | 1.9324 | 1.8541 |
  | oracle block 64, prev_max | 1.9262 | 1.8458 |

  - **prev_max does not help the cheap selectors** (page_mean / Quest slightly worse); it helps the oracle a
    little.
  - **The block-wise cost shrinks with the block:** +0.032 / +0.018 at 64, +0.016 / +0.005 at 16 (64k / 128k),
    untrained.
  - With flex rows of 64 queries, block 16 attends up to 4 selections per row (≤ 4× the budget): blocks of 16-32
    are the likely compromise, to be priced by T4e. Training (step 5) may close the rest.

- **2026-11-07, T4e: the fast paths on H100** (dev job 48708742; every arm in its own process; the same job ran
  the 69 variant / page-sparse / CP tests, all passing; one layer, 64k, fwd + bwd;
  `docs/campaign_3b_hybrid_midtraining_results/t4e_sparse_speed/`):

  | arm (~2.7k keys / query, block 64) | 64k fwd | 64k fwd + bwd | vs dense |
  |---|---:|---:|---:|
  | dense | 56 | 321 | 1.0× |
  | window only | 8 | 91 | 0.28× |
  | quest | 17 | 141 | 0.44× |
  | page_mean | 19 | 151 | 0.47× |
  | page_mean hierarchical | 20 | 156 | 0.48× |
  | LSA (kv blocks 16) | 40 | 275 | 0.86× |
  | CSA2 + indexer KL (kv blocks 16) | 90 | 425 | 1.32× |
  | NSA | 287 | 537 | 1.67× |
  | page_mean / quest per token (reference) | 1240 / 341 | 2784 / 849 | 8.7× / 2.6× |

  - **Full blocks and anchor-only scoring** (ddf2de447) took block-wise page selection from 0.91× to 0.47× of
    dense. Forward is now 0.33× dense. The backward dominates (flex's backward is slower than flash's per block).
  - **Every variant is affordable for the s3 comparison:** 0.4-1.7× dense per attention layer. At s3 attention is 3
    of 24 layers, so that is a few % of the step either way.
  - **NSA's forward was mostly the no-grad pass for page importances over all queries.** Under block-wise selection
    only the anchors need it: now anchors only (Megatron 429e16c66).
  - **Kernel-time priorities after step 5 (for the winners):**
    - the flex backward;
    - CSA2's entry part;
    - a fused NSA compression and importance pass.

- **2026-11-07, T3e: the prompt tail** (frozen v4, 64k, 16 questions per task; dev job 48708991;
  `.../t3d_block_retrieval_v4_2ph_8000/retrieval_64k_tail_t3e.json`):
  - Oracle, block 64, re-selecting the prompt's last 128 / 256 / 512 tokens per token: kvret64 0.56 at every
    tail length. That compares with 0.44 when only the final partial block re-selects (T3d) and 0.75 for
    per-token selection throughout.
  - page_mean with tail 256: 0.13, as before.
  - **The tail recovers 2 of the 5 lost questions, and 128 tokens is enough.** The rest (0.56 vs 0.75) is not the
    question tokens: block-wise prefill changes what the later layers compute over the context. Training should
    have to absorb it; step 5 measures retrieval after training with block-wise selection.

- **2026-11-08, P2 / P3: expert offload on the 3090 Ti, and the speculative-decoding gate** (local 3090 Ti: 24 GB,
  PCIe Gen4 x16; Ryzen 5700X, DDR4; synthetic tensors of v4's shapes + the R0 routing traces of v4 step 8000;
  `scripts/korbi/campaign_midtraining/{offload_bench,spec_gate}.py`; results in
  `docs/campaign_3b_hybrid_midtraining_results/p2p3_offload/`):
  - **Measured:**
    - device copy 883 GB/s;
    - pinned host → GPU 18 GB/s for a single 4.9 MB copy, 24 GB/s for 10-50 expert-sized async copies;
    - copies hide 89-97 % behind compute on another stream;
    - one expert GLU FFN with bf16-resident weights 46 / 54 / 75 µs at 1 / 16 / 64 tokens. FP8-dequantized in
      torch it takes 155-183 µs (3.4×), so a fused W8A16 kernel is mandatory;
    - one layer's 32 KV pages (4 MB at head dim 256) take 0.21 ms from pinned host;
    - Engram rows take 6 µs per token;
    - host RAM 29 GB/s read; a CPU expert takes 0.46 ms in torch bf16 (a q8 kernel ≈ 0.16 ms [est.]).
  - **Routing:**
    - batch-1 unions of 5 / 8.5 / 15 / 25 experts per layer over 1 / 2 / 4 / 8 tokens;
    - an exact LRU over all 17,280 experts gives 36-68 misses per token with a 3000-expert cache (13.9 GB),
      12-26 with 6000 (int4 storage in the same memory);
    - batch 16 (16 sessions) thrashes: 1266-2394 misses per step at 3000;
    - pinning the globally most frequent experts is useless (147-192 misses per token): routing is near-uniform,
      the locality is per session.
  - **Decode [est.]:**
    - **batch 1:** ~45-48 tokens / s at 64k-10M. That is 4.3 ms GPU time but 21 ms expert PCIe per token, so
      PCIe-bound 5×. KV pages add 1.2 ms per token at ≥ 1M.
    - **batch 16:** ~22 tokens / s in total.
  - **The levers:**
    1. int4 expert storage: ~6000 cached experts, near the GPU bound, ~150-200 tokens / s at batch 1 [est.];
    2. a CPU path for missed experts (≈ PCIe locally, much more on a large-RAM DDR5 host);
    3. a fused W8A16 / W4A16 expert kernel;
    4. exact prefetch;
    5. session-aware caching at batch 16.
  - **P3 gate:**
    - Speculative decoding does not reduce expert bytes per accepted token: the accepted tokens route as in plain
      decoding, and rejected ones only add misses. So while decoding is PCIe-bound it gives ≤ 1.0×: batch 1
      1.00× optimistic and 0.22-0.95× pessimistic; batch 16 ≥ 1 only at α ≥ 0.8 with k ≥ 4.
    - **MTP / DFlash for the consumer target only after the miss rate falls below ~10-20 per token** (int4 /
      CPU path). Then the ~2.6 GB of resident weights read per step amortizes, ~1.5-2× at α 0.7-0.8, k = 4
      [est.]; re-run spec_gate.py then.
    - The gate does not apply to GPU-resident serving.

- **2026-11-09, expert-cache eviction with future routing knowledge** (is in-sequence expert prediction worth building?
  R0 routing traces; `scripts/korbi/campaign_midtraining/cache_policy_sim.py`;
  `docs/campaign_3b_hybrid_midtraining_results/p2p3_offload/cache_policy.{md,json}`):
  - **Policies,** one cache over all (layer, expert) pairs:
    - **LRU:** the baseline. It reproduces the P2 misses (e.g. code 35.4 vs 35.8 at 3,000 experts).
    - **OPT / Belady:** evicts the expert used farthest in the future. This is the bound for any predictor of
      future routing.
    - **lookahead n:** the next n tokens' routing is known exactly; experts needed within it are kept, the rest
      are evicted by LRU.
    - **lookahead 1 with recall r:** a predictor at R0 quality (next-token recall@5 ≤ 0.42).
  - **Decode tok/s** (mean over domains; misses simulated, the cost model as P3, with measured PCIe and device
    bandwidth and an estimated resident read and over-fetch):

    | setting | LRU | la1 | la4 | la8 | la16 | la64 | la256 | OPT | la1, recall 0.4 / 0.6 |
    |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
    | batch 1, FP8, 3,000 experts (13.6 GB) | 52.7 | 53.7 | 56.6 | 60.3 | 67.0 | 98.9 | 112.1 | 112.1 | 53.1 / 53.3 |
    | batch 1, FP8, 6,000 experts | 156.0 | 157.3 | 160.7 | 164.9 | 172.4 | 204.6 | 236.6 | 237.9 | 156.5 / 156.8 |
    | batch 1, int4, 6,000 experts (13.6 GB) | 260.0 | 260.6 | 262.3 | 264.4 | 268.3 | 279.3 | 279.3 | 279.3 | 260.3 / 260.4 |
    | batch 16 total, FP8, 3,000 | 30.3 | 33.7 | 33.9 | 33.9 | 33.9 | 33.9 | 33.9 | 33.9 | 31.9 / 32.6 |
    | batch 16 total, FP8, 6,000 | 62.7 | 73.2 | 100.7 | 126.7 | 132.6 | 132.6 | 132.6 | 132.6 | 66.4 / 68.5 |
    | batch 16 total, int4, 6,000 | 125.5 | 146.4 | 201.3 | 253.5 | 265.2 | 265.2 | 265.2 | 265.2 | 132.8 / 136.9 |

  - **Batch 1: OPT would halve the misses** (35 → 17 per token for code, 67 → 32 for web text at 3,000 experts),
    but nearly all of that gain lives at long reuse distances. Knowing the next 1-8 tokens exactly recovers 2-13 %
    of the gap, 16 tokens ~25 %, 64 tokens ~80 %, 256 tokens all of it. A next-token predictor at R0 quality gains
    ~1 %.
  - **With int4 storage (6,000 experts in 13.6 GB), batch 1 is already GPU-bound** at ~260 tok/s under LRU, 279
    with OPT. Eviction then hardly matters.
  - **Batch 16:** sessions thrash the shared cache over short horizons. Exact lookahead of 4-8 tokens recovers
    60-95 % of the gap (FP8 6,000: 63 → 101-127 tok/s; int4: 126 → 201-254). A realistic recall-0.4-0.6 next-token
    predictor gets only +6-9 %.
  - **Verdict:** don't build a short-horizon in-sequence expert predictor for eviction; its realistic gain is
    1-9 %.
    - At batch 1, the gap OPT shows comes from reuse tens to hundreds of tokens ahead. A frequency / reuse-aware
      policy (LFU-like, ARC) may capture part of it without any predictor. That is a cheap next simulation.
    - At batch 16 the lever is the batch itself (expert-aware session scheduling, or sharing expert loads across
      sessions), not prediction.
    - int4 storage remains the dominant lever.

- **2026-11-09, T3f: CSA2's selector distilled onto frozen v4** (dev job 48805408; mean compression of 4 tokens, the best
  512 entries + 512-token window + 1 sink page; the lightning indexer trained on 64 held-out 64k documents by KL to
  the dense mass per entry, the model frozen; same documents / questions as T3 / T3d;
  `docs/campaign_3b_hybrid_midtraining_results/t3f_csa2_warmup_v4_2ph_8000/`):
  - NLL 2.0148 at 64k vs dense 1.9190 / page_mean 1.9070 (+0.035 already in the 0-4k bin). Passkey 0.07 (dense
    and every page selector 1.0), kvret64 0.13, vt 0.19 (16 questions per task).
  - The indexer barely learns: KL 1.25-1.9 nats in the deep layers after 64 documents (1.4-1.85 after 8).
  - **CSA2 cannot be retrofitted onto frozen v4 by selector distillation alone.** The mean-compressed entries are
    out of distribution for the frozen model (as compress_mean in T2: +0.076), and averaging destroys exact tokens
    such as passkey digits. CSA2's compression has to be trained with the model: step 5's CSA2 arm at s3 tests
    that. For a v4 retrofit, the page selectors and NSA's selection branch remain the candidates.
- **2026-11-09, step 5 so far:**
  - All 6 smoke arms passed after three fixes (Megatron 1ef3e9071 / 5154668d6: flex compiled with dynamic shapes
    behind one wrapper with contiguous inputs and a per-call recompile limit; strict_fsdp_dtensor_load off for the
    new parameters).
  - Real s3 step times: dense 4.2 s; the sparse arms 6-12 s in the smokes, so 1.5-2.5× dense. The per-document
    flex loop is the first target: one call per layer over the packed batch.
  - The dense arm trained on the dev queue (job 48801588): validation 2.3038 at step 1250, 2.4299 at 1500 (different
    validation batches per step: compare arms at equal steps only).
  - The 9 sparse arms (+ lsa_fine) and the 7 MTP speed arms (t6_s3_mtp_speed: latent CKDA depths 3 / 8, loss
    stride 1 / 4 / 8, attached / detached) wait in the p264 pool for host003.

- **2026-11-09, expert cache: reuse-aware eviction and batch-16 session scheduling** (CPU simulation on the R0
  routing traces, same cost model as before: measured PCIe / device bandwidth, estimated resident read and prefetch
  over-fetch; `scripts/korbi/campaign_midtraining/cache_policy_sim.py --suite reuse|sched`,
  `docs/campaign_3b_hybrid_midtraining_results/p2p3_offload/cache_reuse.*`, `cache_sched.*`):
  - **Eviction from past reuse only** (no prediction): LFU with aging (half-life 64 steps) is the best single
    policy; a frequency-weighted LRU (last use + 16 log2 accesses) is close; ARC / LRU-2 are in between. The LRU
    baseline reproduces the earlier run.

    | decode tok/s (mean over domains) | LRU | ARC | LRU-2 | fw-LRU 16 | LFU h64 | OPT (bound) |
    |---|---:|---:|---:|---:|---:|---:|
    | batch 1, FP8, 3,000 experts | 52.7 | 54.9 | 55.8 | 56.5 | 59.4 | 112.1 |
    | batch 1, FP8, 6,000 experts | 156.0 | 159.8 | 159.1 | 164.6 | 167.8 | 237.9 |
    | batch 1, int4, 6,000 experts | 260.0 | 261.3 | 260.8 | 263.9 | 264.5 | 279.3 |
    | batch 16 total, FP8, 6,000 experts | 62.7 | 65.7 | 69.5 | 79.1 | 79.8 | 132.6 |
    | batch 16 total, int4, 6,000 experts | 125.5 | 131.3 | 139.0 | 158.1 | 159.7 | 265.2 |

    Batch 1: +6-13 % over LRU (more than the realistic next-token predictor's +1 %), still far from OPT; with int4
    the GPU bounds it anyway (+2 %). Batch 16: +27 % with LFU / frequency-weighted LRU at the 6,000-expert caches,
    the largest win so far -- the 16 sessions' shared popular experts stay cached where LRU churns them.
  - **Expert-aware session scheduling at batch 16 does not help** (16 of 32 queued sessions per step, picked by
    fewest new experts; LRU cache; everything else equal): per-step unions drop with the oracle choice (2,600-3,060
    -> 2,170-2,540 experts) but misses per token rise (e.g. code 6,000 experts: 32.4 plain batch, 35.0 with the
    previous-token proxy, 39.8 with the true next-token routing), so tok/s drops by 0-18 %. Interleaving 32
    sessions makes the cache hold 32 working sets instead of 16 -- locality is per session, and the plain batch
    keeps it.
  - **Verdict for the offload engine:** LFU-style eviction (aged frequency, or LRU + frequency bonus) instead of LRU
    -- free, +6-13 % at batch 1 and +27 % at batch 16 -- and keep sessions resident (no expert-aware interleaving).
    No sequence predictor (previous entry); int4 storage remains the largest lever.

- **2026-11-09, fused low-bit expert kernel and int4 error on real experts** (local RTX 3090 Ti; kernel
  `submodules/cute_kernels/lowbit_experts`, Triton; `docs/campaign_3b_hybrid_midtraining_results/p2p3_offload/expert_kernel.md`):
  - **The kernel:** one v4 expert as two launches (gate | up GEMM, then down with SwiGLU in its prologue).
    - Weights are dequantized in registers: FP8 with 1 x 128 block scales (the export layout, software E4M3 on
      sm_86), int8 per row, or int4 symmetric g64 / g128.
    - It matches the fp32 reference to 3-7e-3 (bf16 level), and grouped launches equal single ones bitwise.
  - **One expert per launch is latency-bound** (CUDA graph): 15-19 us at 1-16 tokens for every format.
    - That is 7-12x faster than plain-torch dequantization (122-196 us) and 1.4x faster than the export's grouped
      FP8 GEMM (24 us).
    - But it is far from the bandwidth bounds (5.4 / 5.2 / 2.8 us for fp8 / int8 / int4).
  - **A layer's experts in one launch** approach the bound: 48 experts reach 5.8 (fp8), 5.2 (int8) and 3.8
    (int4 g128) us per expert, i.e. 93 / 100 / 73 % of it.
    - At 5 experts (batch-1 top-5) it is 7.6 / 6.5 / 5.9 us per expert, so ~38 us (fp8) / ~29 us (int4) per
      resident MoE layer.
    - int4 g64 is ~1.6x slower than g128. A Marlin-style int4 layout would close the remaining int4 gap.
  - **int4 is not free on real v4 experts** (9 experts of layers 1 / 51 / 97, incl. each layer's largest-scale one;
    expert-output error on Gaussian inputs vs the FP8 weights):
    - int8 per channel: 1.6 % (3.0 % on the deep runaway expert, kurtosis 1130).
    - int4: 21 % (sym RTN g128), 17 % (clip search g128 or asym g128), down to 15 % (asym g64).
    - So int4 storage needs calibration with real activations and probably QAT: the s3 int4-QAT test is
      warranted. g128 is the format to aim for on speed.

- **2026-11-09 evening, training-speed tests on p264 host003** (s3 = ctxlen4n_s3 s64k from step 1000, 4 nodes per
  arm, concurrent; median ms/step past warm-up):
  - **T9, sparse attention on the production v4 shape at 64k** (hybrid_v4_hd256_test: Megatron-FSDP, EP 4, MoonEP,
    hd256 gated GQA, 2 nodes, 8 routed experts, 20 steps, block-wise selection b64, one packed flex call):
    - dense (TE) 12.8 s (noisy, 11.4-15.0), page_mean 13.1 s (+2 %), quest 13.2 s (+3 %), window 12.2 s (-5 %).
    - **No training-speed gain at 64k** on the production stack, even with 8 instead of 360 experts (which
      overstates attention's share). At 7:1 attention is too small a share at 64k; sparse attention is for the
      longer phases and for inference, not for the 64k switch.
  - **T10, routing locality (moe_router_stay_bonus, Megatron 17aabbc00 / b7788ddd1):** a selection-only bonus
    on the experts the previous token selects without it (parallel in training, the same rule at inference).
    - Step time: base 4183 ms; beta 0.1 / 0.3 / 1.0 (logits, QB): 4217 / 4223 / 4226 ms (**+0.8-1.0 %**); memory
      unchanged (0.704-0.706).
    - The stay_rate metric was not recorded on the QB path (its routing runs under no_grad; fixed b7788ddd1):
      rerun T10b for stay rates and the 100-step loss.
    - Router-only check (random router): the parallel rule raises the stay rate 0.185 -> 0.37 at a bonus of the
      size of the score gaps; a huge bonus only copies the predecessor's plain selection (one-token shift).
      The sequential form (hysteresis, on the previous FINAL selection) gets more locality per beta; R3 on frozen
      v4 compares both (`router_probe.py --stages r3`, `r3_router_stay_probe_mn5`).
  - **T6, latent MTP (CKDA depths) speed:** first launch failed on `recompute_num_layers must be 1 for MTP
    recompute` (s3 recomputes uniformly in 2-layer chunks; fixed 87269ace2).
    - Second launch: k3 stride 1 5380 ms (+29 % vs the T10 base 4183 ms), k3 stride 4 4787 ms (+14 %); memory
      0.70 -> 0.88.
    - All k8 arms OOM: the Liger fused head keeps a [vocab, h] output-weight gradient per call, so one call per
      depth held 8 of them (~3.8 GiB each). Fixed (5a244338f): one fused call over all depths. Rerun as T6b
      (all arms + base, concurrent).
    - Found on the way: Liger's backward scales by grad_output[0], i.e. by 0 if the first token is masked, which
      zeroes the whole call's gradient (fixed f5ff176ca). Our runs use eod_mask_loss false, so it should not have
      triggered.

- **2026-11-09, R3: routing locality on frozen v4** (`ambitious_v4_2ph_hd256_fp8_21000`, p264.0176, 1 node, ~40 min;
  `router_probe.py --stages r3`; 2 batches x 16 x 2k per domain, long_64k 1 x 64k; beta in selection-score units
  = sigmoid + expert bias; miss16 = share of assignments outside the last 16 tokens' experts, batch 1):

  | policy | ΔNLL (6 domains) | stay rate | miss16 |
  |---|---|---|---|
  | none | 0 | 0.27-0.34 | 0.26-0.38 |
  | parallel (training rule) beta 0.1 | +0.001-0.011 | 0.34-0.42 | 0.23-0.35 |
  | parallel beta 0.3 | +0.009-0.030 | 0.43-0.49 | 0.22-0.32 |
  | hysteresis (previous FINAL selection) beta 0.1 | +0.001-0.007 | 0.36-0.45 | 0.23-0.34 |
  | hysteresis beta 0.3 | +0.010-0.032 | 0.54-0.63 | 0.17-0.28 |
  | beta 1 | +0.6 to +3.8 | parallel 0.28-0.34 (shift), hysteresis 1.0 (frozen) | |

  - **Hysteresis dominates the parallel rule** at equal ΔNLL, and it is free at decode (sequential anyway).
  - **A post-hoc inference knob without training:** hysteresis beta 0.1 is within ~0.007 NLL (code / reasoning /
    long_64k ≤ 0.002); beta 0.3 cuts the 16-token-window misses by 25-35 % relative for +0.01-0.03.
  - Whether training with the bonus (T10b: parallel rule, QB logits, s3) lowers that cost is the open question;
    a training-side hysteresis would need a sequential router scan (chunked, cheap).

- **2026-11-09, T10b (stay bonus in training, s3, QB, 100 steps) and T6b (latent MTP speed, concurrent rerun):**
  - **T10b:** step time base 4186 ms; beta 0.1 / 0.3 / 1.0: 4236 / 4233 / 4236 ms (**+1.2 %**).

    | beta (QB logits) | stay rate | loss, steps 1051-1100 |
    |---|---:|---:|
    | 0 | 0.224 | 2.4136 |
    | 0.1 | 0.232 | 2.4137 |
    | 0.3 | 0.247 | 2.4136 |
    | 1.0 | 0.297 | 2.4145 |

    - The stay rate is the same at steps 1001-1010 and 1051-1100: in 100 steps the model does not move toward
      locality by itself; the bonus only buys what the routing rule forces. Loss cost ≤ +0.001 at beta 1.0.
    - The parallel rule at s3 gives less locality than hysteresis on v4 (R3). Next if wanted: training-side
      hysteresis (sequential, chunked router scan), and a longer run to see whether the cost or the stay rate
      moves.
  - **T6b** (all MTP arms + base in one launch, fused-loss fix 5a244338f): base 4171 ms; k3 stride 1 5375 ms
    (**+28.9 %**, ~+9.6 % per depth), k3 stride 4 4768 ms (**+14.3 %**, ~+4.8 % per depth); memory 0.70 ->
    0.88-0.90. The k8 arms still OOM in the depths' forward (inside the checkpoint): ~3.7 GiB per depth is not
    the fused head; allocator traces queued (t6m).

- **2026-11-09, step-5 scores (first 8 arms)** (s3 ctxlen4n s64k step 1000 + 500 steps per arm; eval on the SAME
  validation samples, 50 batches, `t5_s3_sparse_eval_mn5`; retrieval `t5_arm_probe_mn5`, HF export, 16 items, 10-way,
  so ±0.1 is noise; training ms/step from the arms' logs, dense 4165):

  | arm | val 64k | Δ | val 128k (2x) | Δ | passkey | kvret64 | train ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | pre-branch (step 1000) | 2.4523 | | 2.4283 | | | | |
  | dense | **2.3153** | 0 | **2.2955** | 0 | 1.00 | 0.31 | 4165 |
  | page_mean | 2.3382 | +0.023 | 2.3246 | +0.029 | 1.00 | 0.25 | 6689 |
  | quest | 2.3385 | +0.023 | 2.3268 | +0.031 | 1.00 | 0.06 | 6744 |
  | lsa | 2.3781 | +0.063 | 2.3633 | +0.068 | | | 9010 |
  | lsa_fine | 2.3803 | +0.065 | 2.3682 | +0.073 | | | 9064 |
  | page_mean_shared | 2.3784 | +0.063 | 2.3680 | +0.073 | | | 6123 |
  | window | 2.4335 | +0.118 | 2.4151 | +0.120 | 0.40 | 0.00 | 6031 |

  - Page selection (page_mean / quest) is the best sparse family so far: +0.023 at 64k, +0.03 at 128k, retrieval
    intact (passkey 1.0). Sharing one selection across layers (page_mean_shared) costs 3x more; LSA is at the
    shared level, the finer buckets do not help.
  - No arm extrapolates better than dense to 128k (every Δ grows by 0.005-0.01).
  - At s3 every sparse arm trained slower than dense (6.0-9.1 vs 4.2 s); on the v4 production shape (T9) page
    selection is +2-3 %. Pending: nsa, csa2, page_mean_pg, and the probes of lsa / lsa_fine / page_mean_shared.

- **2026-11-09, T6c: latent MTP speed with the plain-residual depths** (Megatron dc5c7ef2f; the depths had built
  their own LDM depth memory, ~5 GiB each outside autograd -- allocator snapshot of the k8 OOM: 34 GiB in the MTP
  depths' LDM vs 6.3 GiB for the whole decoder; all arms in one launch, 60 steps, median past warm-up):

  | arm | ms/step | vs base | per depth |
  |---|---:|---:|---:|
  | base | 4171 | | |
  | k3 stride 1 | 5274 | +26.5 % | +8.8 % |
  | k3 stride 4 | 4660 | +11.7 % | +3.9 % |
  | k8 stride 1 | 7083 | +69.8 % | +8.7 % |
  | k8 stride 4 | 5497 | +31.8 % | +4.0 % |
  | k8 stride 8 | 5222 | +25.2 % | +3.2 % |
  | k8 stride 4, detached heads | 5354 | +28.4 % | +3.5 % |

  - Memory no longer grows with the depths (0.65-0.68 vs 0.70 reported). k8 fits at 64k.
  - The remaining cost is the depth itself (CKDA layer fwd + bwd + recompute, ~4 % per depth at stride >= 4); the
    vocabulary head adds ~5 % per depth at stride 1. Detaching the heads saves only ~3 %.
  - The earlier T6b numbers (+29 / +14 % for k3) included the per-depth LDM.
  - Quality (500 steps): t8b (k3_s4, k8_s4 on the fixed code) queued; the old t8 k3_s4 ran with per-depth LDM.

- **2026-11-09, caveat: the s3 testbed runs LDM, the main run mHC-4.** ctxlen4n_s3 (hybrid_ctxlen_s3 ->
  hybrid_fp8ag_s3 -> hybrid_main_mn5) has `depth_memory: true` (CuTe LDM); v4_2ph_hd256 has `mhc: true,
  depth_memory: false`. So the T5-T8 / T10 step times are relative to an LDM base step, and the MTP 8-depth OOM
  (an LDM workspace per MTP depth) was an s3-only effect: under mHC-4 the depths' streams live in autograd and
  recompute frees them. The fix (dc5c7ef2f: plain residual inside MTP depths for LDM / mHC / AttnRes) applies to
  both. T9 used the production mHC-4 shape. Quality deltas (sparse attention, MTP, stay bonus, QAT) should carry
  over; production speed numbers should come from the v4 hd256 test shape.

- **2026-11-09, step-5 scores, remaining arms + INT4 QAT** (same evals / probes as above; s3 = LDM residual):

  | arm | val 64k | Δ | val 128k | Δ | passkey | kvret64 | train ms/step |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | page_mean_pg (one selection per KV group) | **2.3362** | **+0.021** | **2.3204** | **+0.025** | 1.00 | 0.38 | 8940 |
  | nsa | 2.3586 | +0.043 | 2.3463 | +0.051 | 1.00 | 0.00 | 10546 |
  | csa2 | 2.3830 | +0.068 | OOM (1 node) | | 1.00 | 0.19 | 9181 |
  | lsa (retrieval) | | | | | 1.00 | 0.25 | |
  | lsa_fine (retrieval) | | | | | 1.00 | 0.38 | |
  | page_mean_shared (retrieval) | | | | | **0.07** | **0.00** | |

  - **Ranking at 64k (Δ vs dense):** page_mean_pg +0.021 < page_mean / quest +0.023 < nsa +0.043 < lsa /
    page_mean_shared +0.063 < lsa_fine +0.065 < csa2 +0.068 < window +0.118. Page selection (per KV group or per
    head) is the family to take forward; the learned selectors (NSA, CSA2) and LSA do not pay off in 500 steps.
  - **One selection shared across layers (page_mean_shared) loses retrieval** (passkey 0.07 vs 1.00 for every
    per-layer selector): ruled out, beyond its +0.063 loss.
  - Cluster tests of the MTP / stay-bonus / Liger changes: 13 passed (mtp_router_tests_mn5, midt10g).
  - **INT4 QAT** (expert all-gather through INT4, straight-through, 500 steps; eval with the INT4 gather, 2 nodes,
    same samples): 2.3131 vs dense FP8 gather 2.3117 and dense INT4 PTQ 2.3140: QAT recovers ~40 % of the PTQ
    gap (+0.0023 -> +0.0014), at +0.4 % step time.

- **2026-11-09, T12: latent MTP on the production residual (mHC-4 inside every depth, Megatron a276a2cd0)**
  (v4 64k shape of hybrid_v4_hd256_test: Megatron-FSDP, EP 4, MoonEP, hd256, mHC-4, 2 nodes, 8 routed experts,
  fresh init; median of steps 8-30; memory = max of the logged "mem usages", and the allocator's max reserved at
  step 2):

  | arm | ms/step | vs base | per depth | mem | max reserved |
  |---|---:|---:|---:|---:|---:|
  | base | 9605 | | | 0.791 | 41.4 GiB |
  | k3 stride 1 | 11197 | +16.6 % | +5.5 % | 0.771 | 40.3 GiB |
  | k3 stride 4 | 10324 | +7.5 % | +2.5 % | 0.768 | 39.9 GiB |
  | k8 stride 4 | 11561 | +20.4 % | +2.5 % | 0.775 | 40.8 GiB |
  | k8 stride 8 | 11205 | +16.7 % | +2.1 % | 0.770 | 40.9 GiB |

  - **No memory overhead** (the MTP arms peak no higher than the base; the depths' streams are recomputed).
  - **~2.5 % per depth at stride >= 4** on the production shape (vs ~4 % on s3, whose base step is cheaper); with
    360 instead of 8 experts the relative cost would be lower still.
- **2026-11-09, T8b final (MTP quality, s3, 2000 steps, plain-residual depths):** validation at 3000: base 2.0338,
  k3 stride 4 2.0331 (-0.0007, noise), k8 stride 4 2.0376 (+0.004). Paired by eval step (base / k3 / k8):
  1500: 2.2381 / +0.005 / +0.009; 2000: 2.3157 / -0.003 / +0.002; 2500: 2.1243 / +0.0005 / +0.007.
  - **No main-loss gain from latent MTP in 2000 steps; 8 depths cost +0.004.** MTP would have to earn its
    7-20 % step time through drafting (speculative decoding), not through data efficiency at this scale.

- **2026-11-09, T13: parallel vs depth latent MTP, speed / memory** (mtp_parallel, Megatron 5d22d5598: one CKDA
  layer, output k = final_norm(t + P_k t), zero-init P_k; v4 64k mHC-4 test shape, 2 nodes, all arms in one launch,
  median of steps 8-30):

  | arm | ms/step | vs base | max reserved |
  |---|---:|---:|---:|
  | base | 9577 | | 41.0 GiB |
  | depth k3 stride 4 | 10356 | +8.1 % | 40.5 GiB |
  | depth k8 stride 4 | 11590 | +21.0 % | 40.6 GiB |
  | parallel k3 stride 4 | 10110 | +5.6 % | 40.0 GiB |
  | parallel k8 stride 4 | 10730 | +12.0 % | 41.2 GiB |
  | parallel k8 stride 8 | 10353 | +8.1 % | 41.2 GiB |

  - Parallel: ~+4.5 % for the trunk layer, then ~1.3 % per extra offset at stride 4 (the vocabulary head on a
    quarter of the positions); depth: ~2.5 % per depth. At 8 offsets parallel costs about half of depth.
  - No memory overhead in either form. Quality: T14 (parallel k3 / k8 on the t8 schedule) running.
- **2026-11-10, long-context retrieval probes (s3 step-5 arms at step 1500, trained at 64k; 2x / 4x the training
  length; 8 items per task, 10-way: differences under ~0.25 are noise; t5_arm_probe_mn5 aux.probe_tag=_long, on
  host002's buffer nodes):**

  | arm | 128k passkey / kvret64 / vt | 256k passkey / kvret64 / vt |
  |---|---|---|
  | dense | 1.00 / 0.25 / 0.25 | 1.00 / 0.25 / 0.62 |
  | page_mean_pg | 1.00 / 0.25 / 0.00 | 1.00 / 0.38 / 0.38 |
  | page_mean | 1.00 / 0.12 / 0.25 | 1.00 / 0.38 / 0.38 |
  | quest | 1.00 / 0.00 / 0.12 | 1.00 / 0.12 / 0.38 |
  | nsa | 1.00 / 0.12 / 0.00 | 1.00 / 0.00 / 0.12 |
  | csa2 | 1.00 / 0.12 / 0.12 | 1.00 / 0.00 / 0.12 |
  | lsa | 1.00 / 0.12 / 0.50 | 1.00 / 0.50 / 0.12 |

  - Every per-layer selector keeps passkey 1.00 up to 4x the training length; kvret / vt are at the noise level
    (8 items) -- no selector separates from dense or from each other here. A real separation needs more items
    (n >= 32) or harder tasks.

- **2026-11-10, R0 / R2 on v4 hd256 step 23000 + two-stage prefetch** (p264.0311, 1 node, 1 h;
  `docs/campaign_3b_hybrid_midtraining_results/r0r2_v4_2ph_hd256_23000/`; 2 batches x 32k tokens per domain, so
  ΔNLL about ±0.003 is noise; "early" = share of the router's assignments already covered by the first stage):
  - **R0:** next-layer prediction is a bit weaker than at step 8000: base_d1 R@10 0.89 (code; step 8000: 0.91-0.95),
    base_d2 R@10 0.82, base_d4 0.72; next-token (sel_prev) R@5 0.31; learned predictors again no better.
  - **R2, batch 1, re-route on miss (sub), six domains:**

    | policy | experts available | miss | ΔNLL | early (2 layers ahead) |
    |---|---:|---:|---|---:|
    | 1 layer ahead, top-10 | 10 | 6.2-8.0 % | +0.002-0.014 | -- (all 1 layer) |
    | 1 layer ahead, top-16 | 16 | 4.3-5.4 % | +0.002-0.012 | -- |
    | 2 ahead top-10 + 1 ahead top-5 | 10.3 | 7.5-10 % | +0.001-0.009 | 0.87-0.90 |
    | 2 ahead top-10 + 1 ahead top-10 | 12 | 4.8-6.5 % | +0.001-0.007 | 0.87-0.89 |
    | 2 ahead top-16 + 1 ahead top-5 | 16.2 | 5.2-7.1 % | +0.001-0.008 | 0.91-0.93 |
    | 2 ahead top-10 + 1 ahead top-5 + last 16 tokens' experts | 40-48 | 3.1-3.5 % | **+0.0003-0.0023** | 0.87-0.90 |

  - **Two-stage prefetch works:** ~88 % of the assignments are covered two layers ahead, and topping up one layer
    ahead (+2 experts) brings the misses below the one-layer-only top-10 (4.8-6.5 % vs 6.2-8.0 %). With the
    16-token recency cache the cost is within noise. The top-up adds few experts: the two predictions overlap
    mostly (top-5 one layer ahead adds 0.3 experts to top-10 two ahead).
  - Recommended engine policy: two layers ahead top-10 (~90 % of the bytes with two layers of lead), one layer
    ahead top-5-10 top-up, recency cache of the last 16 tokens, re-route on miss.

- **2026-11-10, T14: parallel vs depth latent MTP, quality** (s3, t8 schedule, 2000 steps, loss stride 4;
  validation gap to no MTP at 1500 / 2000 / 2500 / 3000):

  | arm | 1500 | 2000 | 2500 | 3000 |
  |---|---:|---:|---:|---:|
  | depth k3 (t8b) | +0.005 | -0.003 | +0.0005 | -0.0007 |
  | parallel k3 | +0.009 | -0.003 | -0.0007 | +0.0002 |
  | depth k8 (t8b) | +0.009 | +0.002 | +0.007 | +0.004 |
  | parallel k8 | +0.006 | +0.002 | +0.006 | +0.002 |

  - **Parallel = depth in quality** (both flat at 3 offsets, both slightly worse at 8), at about half the cost at
    8 offsets (T13: +12 % vs +21 %). As the latent form carries no future-token information, this was expected:
    parallel replaces depth as the latent MTP form. Neither improves the main loss at this scale.
- **2026-11-10, T11 interim (2000-step selectors):** page_mean_pg final at 3000: 2.0512 vs dense 2.0338, a constant
  gap (+0.018 / +0.017 / +0.014 / +0.017). At 2000: NSA +0.027 (from +0.039: closing), LSA +0.052, CSA2 +0.054,
  CSA2 with indexer warm-up +0.054 (warm-up no help so far). The indexer KL of both CSA2 arms plateaus at
  0.35-0.38.

- **2026-11-10, T11 final: are the learned selectors treated fairly?** (s3, 2000 steps from the dense step 1000;
  validation gap to dense (t8 base) at 1500 / 2000 / 2500 / 3000; dense at 3000: 2.0338)

  | arm | 1500 | 2000 | 2500 | 3000 | indexer KL at the end |
  |---|---:|---:|---:|---:|---:|
  | page_mean_pg | +0.018 | +0.017 | +0.014 | **+0.017** | -- |
  | NSA | +0.039 | +0.027 | +0.032 | **+0.027** | -- |
  | LSA (parameter-free) | +0.055 | +0.052 | +0.053 | **+0.047** | -- |
  | CSA2 | +0.059 | +0.054 | +0.062 | **+0.055** | 0.26-0.36 |
  | CSA2, 200-step indexer warm-up | +0.061 | +0.054 | +0.060 | **+0.052** | 0.33-0.43 |

  - **Four times the training changes the order of nothing.** NSA narrows from +0.039 to +0.027 and then stays;
    LSA / CSA2 move by ~0.005; page_mean_pg keeps a constant +0.017.
  - **The indexer warm-up (DeepSeek's recipe) is within noise** for CSA2 (+0.052 vs +0.055); its indexer learns
    (KL 1.4 -> ~0.35) but plateaus. CSA2 attends compressed entries (4 tokens averaged), which costs information
    at an equal budget -- its price for 4x less KV.
  - **T15 interim (300 sparse steps after a 200-step warm-up), at 1500:** a learned DeepSeek-V3.2-style page
    indexer over raw pages +0.017 (= page_mean_pg at the same granularity / budget; indexer KL 0.14); D-LSA
    (LSA in a learned latent space) +0.059 (= LSA, despite KL 0.18). So learned selection over raw pages is not
    worse; the gap of NSA / CSA2 / LSA comes from their designs (compression, block/bucket granularity), not from
    learned vs parameter-free selection. Final T15 at 3000: D-LSA ~07:45, indexer ~11:00.
  - **T15 D-LSA final:** 2.0820 at 3000 = +0.048 (parameter-free LSA +0.047); gaps +0.059 / +0.052 / +0.054 /
    +0.048 track LSA's exactly. The learned latent space lowers the selector's KL (0.18 vs CSA2's ~0.35) but not
    the loss: LSA's bucket granularity, not its key space, sets its gap.
  - **T15 learned page indexer final:** 2.0528 at 3000 = +0.019 (page_mean_pg +0.017); gaps +0.017 / +0.016 /
    +0.015 / +0.019 track page_mean_pg's within noise (indexer KL 0.14). A learned DeepSeek-V3.2-style indexer
    over raw pages is as good as the parameter-free page mean -- but not better, and its KL target (dense
    attention for the selecting queries every step) made the sparse stage ~2.6x slower than page_mean_pg
    (15.5 vs 5.9 s / step at s3).
  - **Selector decision (all at 2000 steps, gap to dense at step 3000):** page_mean_pg +0.017, learned page
    indexer +0.019, NSA +0.027, D-LSA +0.048, LSA +0.047, CSA2 +0.052-0.055, (step 5: window +0.118). Page
    selection over raw 64-token pages is the method; page_mean_pg (parameter-free, per KV group) is the default,
    a learned page indexer the alternative if selection cost at 1M+ calls for a small learned index.

- **2026-11-18, plan: why does the naive page selection beat NSA / CSA2 / LSA? (user: be suspicious of the
  implementation or the setup; there is time and compute)**
  - **Already established.** The ranking reproduces across seeds (gap to dense within seed, steps 1250 / 1500:
    page_mean +0.020 / +0.022 and +0.024 / +0.018, NSA +0.039 / +0.034 and +0.035 / +0.043, CSA2 +0.067 / +0.059 and
    +0.070 / +0.072; seed noise on a gap ~±0.005), so it is systematic, not noise. The recipe matches
    DeepSeek-V4's (V4 §4.2.2: dense for the first 1T tokens, CSA/HCA introduced at 64K after a short indexer
    warm-up, sparse for the rest; V4.1's CSA2 is trained from scratch at 64K). The literature does not
    contradict us: NSA compares only against training-free Quest / H2O / InfLLM; MoBA (= our page_mean, Kimi
    production) only against full attention; InfLLM-v2 (parameter-free mean-pooled blocks, KV shared with
    dense, group-summed scores ~ our page_mean_pg) beats trained NSA in the dense -> sparse switch (RULER 32k
    82.6 vs 59.9, LongBench 42.5 vs 37.1).
  - **Phase A -- implementation audit and diagnostics** (days, < 100 GPU-h, mostly inference on the t11 / t15
    checkpoints):
    1. numerical parity against the public reference code with identical weights / inputs (scores, top-k,
       compressed entries, outputs, gradients): DSA / CSA (DeepSeek V3.2 / V4 inference code), NSA (fla-org
       native-sparse-attention), LSA (Prefrontal-AI), page selection (MoBA, InfLLM-v2); one table of bugs vs
       deliberate differences;
    2. degenerate-case tests for every method (budget >= context, or compression 1: exactly dense attention);
    3. oracle swap on the trained checkpoints: each method's selector replaced by the exact top-k by attention
       mass at its own granularity (CSA entries, NSA blocks, LSA buckets) -- oracle ~ own: the granularity /
       compression costs the loss; oracle ~ page_mean: the selector is weak;
    4. selection quality per layer (dense attention mass captured) and usage stats (NSA gate values, init
       (-3, +3, -3); LSA bucket truncation; whether CSA's compression weights left the mean);
    5. position-binned loss on long documents (the gaps must sit at long positions, not short ones).
  - **Phase B -- hidden hyperparameters** (s3, 2000-step arms paired with dense / page_mean_pg, ~100 GPU-h each,
    ~12-15 arms): CSA indexer capacity (ours 4 x 64, V4 64 x 128), indexer lr x 10 and a 1000-step warm-up (V3.2),
    detached indexer input, m = 2 vs 4, window 128 vs 512, V4's overlapping compressor + HCA; NSA neutral gate
    init, top-16 vs 32, separate per-branch KV (paper) vs shared; LSA hierarchical search, member cap.
  - **Phase C -- setup confounds and an external anchor** (~1-2k GPU-h): two hypotheses specific to our models,
    (1) NoPE: entries that average tokens (CSA, NSA compression, HCA) lose order inside the entry, raw-page
    selection does not; (2) the 7:1 hybrid: CKDA already supplies compressed / local context, so the attention
    layers' job is exact retrieval, which compression gives up. From-scratch matrix (~0.5-1B, 8k -> 32k, ~30B
    tokens): dense / page_mean / NSA / CSA+HCA x {pure transformer, RoPE} / {7:1 hybrid, NoPE}. Anchor: the
    published claims (NSA >= dense natively; InfLLM-v2 > NSA in conversion) must reproduce in the pure / RoPE
    cell, or our implementation is suspect.
  - **Decision rule:** switch away from page_mean_pg only if a tuned, faithful method beats it by > 0.01 (2x the
    seed noise) at an equal token budget. KV size is not a criterion (user 2026-11-18: the hybrid with shared KV
    already keeps the KV cache small).

- **2026-11-18, Phase A results: the "fancy" methods each had a concrete flaw in our setup**
  - **Reference parity** (three audits against the public code, identical weights / inputs; scripts in the
    session scratchpad, findings here):
    - *page_mean* picks exactly MoBA's blocks (outputs 5e-7 apart). It lacks InfLLM-v2's overlapping max-pooled
      block scores (mainly retrieval: a match straddling a page boundary can fall out of the top 32).
    - *NSA* matches fla-org's naive reference to float precision and degenerates to dense exactly. Setup flaw:
      the matrix optimizer (muown) trains NSA's new matrices; its zero-initialised gate rows jump to a fixed norm
      after one step, its mean-initialised compressor rotates by a fixed angle per step.
    - *CSA2* matches DeepSeek's V4 / V4.1 math to float64. Design flaw: an entry's logit is the mean of its m
      tokens' logits (no + log m) and averaged keys have ~0.49x the members' RMS, so the softmax gives entries
      ~32 % of the dense mass on their region; a NoPE retrofit has no parameter that can fix this (V4 trains
      with a post-compression norm and a learnable sink). Smaller: the indexer KL was not detached from the
      residual stream; indexer 4 x 64 vs 64 x 128.
    - *LSA* bucket scoring matches the reference. Bug: buckets were selectable only once their whole 2048-token
      cluster block ended before the window, so ~1000 tokens before the window (976 on average at 64k) were
      unreachable for 93-96 % of queries (the reference: cluster block = window). Also 8x coarser buckets than
      the paper, a variable budget, k-means instead of Ward.
  - **Diagnostics on the trained 2000-step arms at 3000** (`phaseA_selector_diag_mn5`; HF probe, 64k NLL on 8
    long documents; gap = own selector vs the same model with dense attention; captured = dense attention mass
    the selection covers, window + sink included):

    | arm | gap, own | gap, oracle at its granularity | gap, positions 0-4k | captured own / oracle |
    |---|---:|---:|---:|---:|
    | page_mean_pg | +0.063 | +0.056 | +0.004 | 0.41 / 0.50 |
    | learned page indexer | +0.064 | +0.063 | +0.004 | 0.42 / 0.49 |
    | NSA | +0.123 | +0.105 | +0.050 | 0.28 / 0.46 |
    | CSA2 | +0.081 | +0.078 | +0.010 | 0.52 / 0.60 |
    | LSA / D-LSA | +0.101 / +0.102 | +0.095 / +0.097 | +0.027 / +0.030 | 0.48 / 0.56 |

    - *NSA:* the worst selection (0.28 captured) and a loss even at short positions, where page selection loses
      nothing. Its trained compressor is orthogonal to the mean pooling it started from (cos(ck, init) 0.00-0.10;
      cv -0.21 / -0.65) and its zero-init gate rows have norms 0.36-1.38: the optimizer flaw, measured.
    - *CSA2:* the selection is the best (0.52 captured) yet the loss is the second worst, and the oracle barely
      helps (+0.003): the selector is not the problem, the entries' representation / weighting is.
    - *LSA:* the oracle (restricted to the same reachable buckets) helps little; the loss at short positions
      (+0.027) is the unreachable tokens just before the window.
    - *Page selectors:* the oracle gains only 0.007 -- at a 2048-token budget the granularity, not the selector,
      sets their gap.
  - **Fixes in Megatron** (with tests; 65 sparse-variant + attention tests pass): `page_sparse_selector_adam`,
    CSA2 `page_sparse_csa2_entry_bias` / `_entry_rms` (flex + reference; m identical tokens + log m == dense
    exactly) and a detached indexer input, LSA `page_sparse_lsa_visibility: block` (flex + reference + D-LSA
    loss), selector `page_maxpool` (InfLLM-v2 scores). Phase B (`t16_s3_sparse_fixed_mn5`: nsa_adam, csa2_fix,
    lsa_fix, page_maxpool_pg) and the zero-training checks (`phaseA_fix_probe_mn5`) are queued on the hosts'
    buffer nodes.
  - **Zero-training checks on the trained arms** (`phaseA_fix_probe_mn5`, same probe; gap to the same model with
    dense attention): CSA2 as trained +0.081, + log 4 entry bias +0.100 (worse), RMS-rescaled entry keys +0.081
    (no change); CSA2 with warm-up +0.088 -> +0.110 with the bias; LSA +0.101 -> +0.096 with visibility=block
    (partial: trained with a 2048-token cluster span). The trained CSA2 has adapted to its entry weighting: its
    compression weights became peaked (row norms up to 3.7 from zero init), so an entry is close to one picked
    token -- the RMS rescale changes nothing because the norm already matches. CSA2 learned to undo the
    averaging; whether + log m from the start helps is t16 csa2_fix's question, not answerable at inference.
  - **Two s3 blockers fixed before Phase B could train (2026-11-18):**
    - *Data:* the s3 mix (`flag_decon_v2_agenttok_without_ot_datamix_mn5.txt`) broke on 2026-11-16, when
      training-data-collection moved its files into `megatron-lm/openeurollm-256k/`: 100 of the 125 links in
      `data/flag-decon-v2-agenttok` dangle. t16 uses the v4b / main-run mix (`datamix_v8ml_opt81_8k64k_stage2_mn5.txt`,
      531 prefixes, all present, same tokenizer); the main run's mix is unaffected. t16 has its own dense and
      page_mean_pg references (validation comes from the mix).
    - *Code:* Megatron 1f7bcd072 made `_mhc_read` call every stream mixer with `eager=`; only the mHC mixer took
      it, so every LDM model (the s3 testbed) failed at its first forward. Fixed in 8a2cec93b (LDM / IAT / routed
      / AttnRes mixers accept it; test).
    - t16 (6 arms, snapshot phaseB3) trains: page_maxpool_pg at ~6 s / step.
  - **Speed at main-run scale, t17 (`t17_v4b_sparse_speed128_mn5`, 2026-11-18, p264 host007).** The v4b shape
    (84B-A2.9B-E80B, mHC-4, head dim 256, V layers, Megatron-FSDP, EP 4, full recompute, document masking), fresh
    init, 128 nodes, 30 steps; median of steps 8-30. Data: v8ml-valid/long_64k (documents >= 64k); tokens per step
    equal across contexts (512 x 64k = 128 x 256k); 256k uses CP 4 inside a node. Before the runs: every variant on
    the flex path equals one rank at CP 2 / 4 (Megatron a3ff571d7), with one exception: a select block that
    straddles a CP chunk boundary took the chunk's first query as anchor (causal, but not the one-rank selection).
    Fixed in Megatron b6b6f8e40 (2026-11-19): such a chunk gets the block's earlier queries from the owning ranks
    (one all-reduce, detached, outputs dropped), so every selector makes the one-rank selection; CP 2 / 4 tests
    with straddling chunks pass locally and on H100 (757ade0ad: 5e-3 for TF32), and fail without the gather.
    Unrelated, pre-existing: test_hybrid_cp_packed[page_sparse] (no block selection) misses on one expert's
    gradient (0.17 vs 0.15, deterministic).

    | arm | 64k, CP 1 | 256k, CP 4 | memory (256k) |
    |---|---:|---:|---:|
    | dense (TE) | 18.5 s (3,544 tok/s/GPU) | 34.1 s (1,924) | 0.89 |
    | page_mean_pg | **16.7 s (-10 %)** | **29.0 s (-15 %)** | 0.82 |
    | page_maxpool_pg | 20.4 s (+10 %; steps alternate 17.7 / 20.4) | 34.9 s (+2 %) | |
    | lsa_fix | 23.1 s (+25 %) | not run | |
    | nsa_adam | 109 s (x 5.9) | not run | |
    | csa2_fix | OOM at step 3 (50 s / step) | not run | |

    - Dense pays 15.6 s per step for 64k -> 256k at equal tokens; page_mean_pg removes a third of it at 256k, and
      long_64k documents are mostly < 256k, so single 256k+ documents would widen the gap.
    - page_maxpool's max-pooled window scores (4P + 1 per query block) cost more than the attention they save.
    - LSA / NSA / CSA2 run the per-document variant path (separate flex calls, no packed kernel): their numbers
      measure that implementation, not the methods. A winner on quality needs a packed path before its speed counts.
    - 256k arms of the per-document variants were cancelled (expected OOM, user 2026-11-18); 512k / 1M (CP 8 / 16,
      inter-node) only for dense vs page_mean_pg, later and on a fresh allocation.
    - Host: host007 shrunk 259 -> 28 nodes afterwards (frozen + empty, slow-GPU nodes excluded first,
      `pool_ctl shrink --apply`); t16 continues there (page_maxpool_pg resumed from its step-2000 save).

  - **t16 results (Phase B, 2026-11-19): validation loss minus dense at the same step** (s3 testbed, 64k, sparse from
    step 1000; every arm sees the same validation batches at a step, so only the paired difference counts):

    | arm | 1500 | 2000 | 2500 | 3000 |
    |---|---:|---:|---:|---:|
    | dense (absolute) | 2.1432 | 2.2352 | 1.9091 | 1.9203 |
    | page_maxpool_pg | +0.017 | +0.005 | +0.019 | **+0.015** |
    | page_mean_pg | +0.022 | +0.010 | +0.023 | **+0.019** |
    | lsa_fix | +0.035 | +0.020 | +0.034 | **+0.028** |
    | nsa_adam | +0.031 | +0.022 | +0.041 | **+0.033** |
    | csa2_fix | +0.065 | +0.046 | +0.061 | **+0.048** |

    - The order is the same at every point: page selectors < LSA < NSA < CSA2. The audit fixes narrow LSA's and
      NSA's gap but do not change the ranking, and CSA2 with + log m stays the worst: the "naive" page selection
      is not an artifact of broken baselines.
    - With t17's speed: page_mean_pg is faster than dense (-10 % at 64k, -15 % at 256k) at +0.004 against
      page_maxpool, which is slower than dense. **Recommendation: page_mean_pg (per-group page means, = MoBA) for
      the sparse transition.** Open: quality at > 64k (t16 trains at 64k; documents beyond the ~2.6k budget only).
    - Resume bookkeeping: page_maxpool_pg's 2500 point is the first pass (its first resume re-trained samples
      16000-32000, the base pins diag_consumed_train_samples on every load); its 3000 point and nsa_adam's (8 h pool
      limit at 2881) come from resumes with the checkpoint's own step and data position, verified in the log.

  - **Sparse attention in the HF model, parity with Megatron (2026-11-19).** oellm_ambitious/sparse_attention.py
    runs Megatron's own page_sparse.py / sparse_variants.py (copied into exports; config.sparse_attention = the run's
    page_sparse_* arguments; the trained selector weights exported). Block-wise selection stays exact under chunked
    prefill and decode (the block's earlier queries come from the cache, the CP rule); the selector reads the
    attention layer's pre-norm input as in Megatron (the old probe passed the normalized one: its Phase A NSA / CSA2 /
    indexer numbers may be slightly off). Megatron fix found on the way: CSA2's indexer scores tie exactly (relu = 0)
    and torch.topk broke ties by sequence length -- now by entry index (77f864787). Parity on 32 samples of
    v8ml-valid/long_64k at 64k (HF paired_valid_check vs Megatron fixed validation, step 3000):

    | arm | HF | Megatron | vs dense (HF) |
    |---|---:|---:|---:|
    | dense | 2.57768 | 2.57775 | -- |
    | page_maxpool_pg | 2.64153 | 2.64181 | +0.064 |
    | page_mean_pg | 2.64872 | 2.64878 | +0.071 |
    | lsa_fix | 2.67537 | 2.67537 | +0.098 |
    | nsa_adam | 2.69661 | 2.69670 | +0.119 |
    | csa2_fix | 2.71070 | 2.71073 | +0.133 |

    All within 3e-4 (bf16). On documents that are long throughout the gaps are 3-5x t16's mix validation gaps, same
    order. Long-context evals (per-position NLL, multi-document QA far / mid / near at 8k-64k) run on these exports.

  - **Long-context evals of the t16 arms with their sparse attention active (2026-11-19; HF exports at step 3000,
    one node per arm and task).** "block" = the training's selection (64 queries share their block's first query's
    selection); "token" = the prompt's last 128 queries and every decode token select for themselves
    (OELLM_SPARSE_SELECT=token, inference only: selection carries no gradient).
    - *Per-position NLL*, 8 held-out documents at 64k (block): gap to dense grows with position, ~0.01 at 0-4k,
      +0.12 (page_maxpool_pg) / +0.14 (page_mean_pg) / +0.16 (lsa) / +0.19 (nsa) / +0.22 (csa2) at 32-64k.
    - *Synthetic retrieval* (retrieval_gen.py, exact match, 30 per cell; variable tracking ~0 even dense, dropped):

      | task | dense | page_mean_pg tok | page_maxpool_pg blk / tok | lsa blk / tok | nsa blk / tok | csa2 blk / tok |
      |---|---:|---:|---:|---:|---:|---:|
      | passkey 8k-64k | 1.00 | 1.00 | 0.00-0.10 / 1.00 | 0.00-0.47 / 1.00 | 0.40-1.00 / 0.93-1.00 | 0.00 / 0.93-0.97 |
      | multi-key 8k-64k | 0.80-0.93 | 0.47-0.63 | 0.07-0.17 / 0.60-0.80 | 0.10-0.17 / 0.57-0.80 | 0.10-0.33 / 0.13-0.33 | 0.00-0.17 / 0.20-0.43 |

    - *Multi-document QA* (multidoc_qa.py: SQuAD passage far / mid / near among other passages, 3 worked examples,
      60 per cell, F1; mean over 8k / 32k / 64k x 3 depths; "only" = the gold passage alone):

      | arm | block | token | 64k far / mid / near (token) | only |
      |---|---:|---:|---|---:|
      | dense | 0.333 | -- | 0.33 / 0.22 / 0.30 | 0.36-0.44 |
      | page_mean_pg | 0.126 | 0.308 | 0.22 / 0.15 / 0.31 | 0.42-0.43 |
      | page_maxpool_pg | 0.115 | 0.300 | 0.18 / 0.15 / 0.33 | 0.38-0.49 |
      | lsa_fix | 0.109 | 0.289 | 0.16 / 0.14 / 0.30 | 0.44-0.48 |
      | csa2_fix | 0.110 | 0.215 | 0.16 / 0.14 / 0.19 | 0.31-0.40 |
      | nsa_adam | 0.107 | 0.122 | 0.07 / 0.03 / 0.07 | 0.39-0.50 |

    - Block-wise selection in generation lets the question / answer tokens read the pages their block's first query
      chose (often filler): it cost most of the retrieval and QA. With per-token selection the page selectors and LSA
      are within noise of dense on QA at 8k-32k and find every passkey; multi-key retrieval favours page_maxpool /
      LSA (content-sharper scores) over page_mean. NSA barely uses its selection in QA; CSA2 recovers partly.
    - Remaining gap: far / mid passages at 64k (page_mean 0.22 / 0.15 vs dense 0.33 / 0.22), multi-key retrieval
      (-0.2 to -0.4), and the long-document NLL beyond 32k. Not measured yet: > 64k, aggregation / summarization /
      multi-hop tasks, 1M decode cost (KV memory, indexer time), longer adaptation, a non-hybrid control.
    - Working recommendation: page_mean_pg (fastest, lowest loss of the fast ones, QA 0.308 vs dense 0.333) trained
      block-wise, served with per-token selection at the prompt's end and in decode; open before the switch:
      quality at 128k-256k and the 1M single-GPU decode cost vs a compressing method (CSA2).

  - **Decode cost at 128k-1M on one consumer GPU (2026-11-19, RTX 3090 Ti 24 GB; decode_cost_bench.py).** One
    attention layer with v4b's shapes (16 query heads, 2 KV heads x 256), batch 1, decode caches as a server keeps
    them (page means / compressed entries), budget as trained (top 32 pages + sink + window 512; CSA2 m = 4, top 512
    entries, indexer 32 x 128). ms per step / GPU memory of the layer:

    | method | 128k | 256k | 512k | 1M | GPU MB at 1M | host -> GPU per step |
    |---|---:|---:|---:|---:|---:|---:|
    | dense | 0.37 | 0.67 | 1.28 | 2.53 | 2048 | -- |
    | page_mean (KV on GPU) | 0.23 | 0.23 | 0.23 | 0.33 | 2064 | -- |
    | page_mean, KV in host RAM (pages gathered on the host, PCIe) | 0.60 | 0.59 | 0.69 | 0.66 | 17 | 4 MB |
    | page_mean hierarchical (groups of 16, top 8) | 0.44 | 0.61 | 0.50 | 0.54 | 2065 | -- |
    | csa2, compressed KV + window only | 0.22 | 0.23 | 0.34 | 0.51 | 577 | -- |

    - v4b per token at 1M (6 KV layers, 12 attending layers incl. the V layers): dense ~30 ms / 12.3 GB KV;
      page_mean ~4 ms / 12.3 GB; page_mean + host KV ~8 ms / ~0.1 GB GPU (12 GB host, 48 MB PCIe per token);
      csa2 ~6 ms / 3.5 GB.
    - Page scoring is cheap (0.2 ms per layer at 1M), so hierarchical / sublinear selection (LSA) gains nothing at
      these sizes. CSA2's advantage is memory (4x), not speed: its indexer over L/4 entries (0.47 ms at 1M with
      32 x 128 heads) costs more than page_mean's whole step. Page selection + host KV gives ~100x less GPU memory at
      4x dense's speed (unoptimized: synchronous host gather) -- the §3.2 plan holds.

  - **Beyond the training length: 128k / 256k (2026-11-19; s3 testbed trained at 64k; sparse arms with per-token
    selection; chunked prefill + cached decode, long_generate.py).**
    - *NLL by position* (8 documents >= 128k resp. >= 256k): dense keeps improving with position up to 256k
      (32-64k 1.762 -> 128-256k 1.674); the sparse arms follow with a nearly constant offset -- at 128-256k
      page_maxpool_pg +0.083, page_mean_pg +0.103, lsa +0.155, nsa +0.187, csa2 +0.210 (at 64-128k on the 128k set:
      +0.11 / +0.12 / ...). No blow-up past the training length.
    - *Multi-document QA* (F1, 30 per cell, +-0.07): 128k dense 0.202 / page_maxpool 0.198 / page_mean 0.193 /
      lsa 0.190 / csa2 0.148 / nsa 0.091; 256k dense 0.184 / page_maxpool 0.199 / page_mean 0.190 / lsa 0.176 /
      csa2 0.146 / nsa 0.068. Far-back passages: 128k dense 0.18, page_maxpool 0.10, page_mean 0.06, lsa 0.12;
      256k dense 0.18, page_maxpool 0.23, page_mean 0.13, lsa 0.14.
    - *Retrieval* (21 per cell, +-0.1): multi-key 128k / 256k: dense 0.76 / 0.67, page_maxpool 0.24 / 0.67,
      page_mean 0.29 / 0.19, lsa 0.43 / 0.52, csa2 0.24 / 0.19, nsa 0.10 / 0.10; passkey 128k / 256k: dense,
      page_maxpool, lsa 1.00 / 1.00; page_mean 0.71 / 0.86; csa2 0.81 / 0.90; nsa 1.00 / 0.57.
    - *Budget at inference* (OELLM_SPARSE_TOPK, no retraining): page_mean with 64 / 128 pages does not recover
      (multi-key 0.33-0.38 / 0.29-0.33, passkey 0.71-0.90, QA far 0.07): mean-pooled page keys dilute a single fact,
      so its page is not in the top 128 either. LSA with 128 buckets: multi-key 0.62 / 0.57 (dense 0.76 / 0.67),
      passkey 1.00. QA does not improve with the budget in any arm.
    - Revised reading: page_mean_pg suffices up to 64k, but at long context its scoring (the page mean) is the
      bottleneck for targeted retrieval; page_maxpool_pg (max over half-page windows) and LSA (content buckets) keep a
      perfect passkey and dense-level QA at 256k. Candidates for the 1M switch: page_maxpool_pg / LSA. Open: retrieval
      with more samples (60 per cell), page_maxpool's decode cost, its training speed at long context.

  - **Training cost of the attention layer (2026-11-19; attn_train_bench.py, one H100, v4b shapes, one document per
    step, forward + backward of Megatron's PageSparseCoreAttention flex paths vs dense flash attention):**

    | arm | 64k | 128k | 256k | peak GB at 256k |
    |---|---:|---:|---:|---:|
    | dense | 310 ms | 1242 | 4923 | 24 |
    | page_mean_pg | 185 (0.60x) | 419 (0.34x) | 1232 (0.25x) | 34 |
    | page_maxpool_pg | 232 (0.75x) | 519 (0.42x) | 1438 (0.29x) | 34 |
    | lsa_fix | 548 (1.77x) | 1148 (0.92x) | 2371 (0.48x) | 45 |
    | csa2_fix (indexer 32 x 128) | 901 | 2971 | OOM | -- |
    | csa2_small (4 x 64) | 881 | 2883 | 8017 | 46 |
    | nsa | 378 | 999 | OOM | -- |

    The page selectors are the fast training paths (a quarter of dense's attention cost at 256k); LSA crosses dense
    only at ~128k (per-document clustering and flex calls); CSA2 / NSA are slower than dense and run out of memory at
    256k on these code paths. In the full model the gain is diluted (128 nodes, 256k: page_mean -15 % per step).
  - **Decode bench extended (RTX 3090 Ti, one layer, 1M):** page_mean 0.24 ms, LSA 0.25 (bucket centroids, bucket-
    contiguous KV: the same structure), CSA2 0.49 (small indexer 0.30, 545 MB), page_maxpool 0.54 (scores 4x the
    windows), dense 2.51. Host-offload variants of page_maxpool / LSA measured 2.3 ms at 512k-1M against 0.6 ms for
    page_mean_host with the same gather code -- a benchmark artifact, not resolved; budget ~0.6 ms + the scoring.
  - **CSA2 decision (2026-11-19, user):** not adopted. Its 4x KV saving is available more cheaply: host offload of a
    page method (~100x less GPU memory, no extra quality cost) and FP8 KV (2x); CSA2 is the worst or second-worst arm
    in every quality eval and slower than dense in training.
  - **Retrieval at 128k / 256k with 60 per cell (retr_long60, 2026-11-19; token-mode selection for the sparse arms,
    dense without):**

    | arm | multi-key 128k | multi-key 256k | passkey 128k | passkey 256k |
    |---|---:|---:|---:|---:|
    | dense | 0.63 | 0.87 | 1.00 | 1.00 |
    | page_maxpool_pg | 0.42 | 0.67 | 1.00 | 1.00 |
    | lsa_fix | 0.37 | 0.43 | 1.00 | 1.00 |
    | csa2_fix | 0.17 | 0.28 | 0.95 | 0.87 |

    (n = 60, standard error ~0.06.) page_maxpool_pg >= LSA at both lengths, clearly at 256k; with its smaller loss gap
    (+0.015 vs +0.028 at 64k) and equal QA, **page_maxpool_pg is the recommended selector** for the long-context
    switch (token-mode selection at inference, host-RAM + FP8 KV for decode). LSA remains the fastest decode scorer
    (0.25 vs 0.54 ms per layer at 1M) if page_maxpool's scoring cost matters.

  - **t18: the open questions as experiments (2026-11-19 / 20; configs `t18_*_mn5.yaml`, `t19_*`).** Training on the s3
    testbed (4 nodes per arm), all on the v8ml mix:
    - adaptation to step 7000 (`t18_s3_sparse_adapt`, from the step-1000 branch point, same data per arm): dense,
      page_maxpool_pg, page_mean_pg, csa2_fix, a learned page indexer (PageIndexer, KL to the dense page mass) and
      D-LSA -- does a selector with a learning signal catch up? Long arms cross the pool's 8 h limit through exit saves
      and `--branch-resume-from-save` (Megatron ee6a124ae: a restart resumes the arm's own save, not the branch point);
    - ablations paired with t16 (`t18_s3_sparse_ablate`, step 1000 -> 3000): page_maxpool with select_block 16, layer 0
      dense (`page_sparse_dense_layers`, Megatron 4934630c1 + the HF model), top 64, 32-token pages x 64, window 1024;
      page_mean with top 64 / select_block 16;
    - 256k continuation (`t18_s3_sparse_256k`, CP 4, 500 steps from t16's step 3000): dense, page_maxpool_pg,
      page_mean_pg;
    - from scratch, hybrid ratio (`t18_s3_scratch_ratio`, 3000 steps): 7:1 vs 3:1 attention (6 instead of 3 attention
      layers), dense / page_maxpool_pg / page_mean_pg -- can cheap attention afford more attention layers?
    - v4b-scale speed rerun after the selection speedups below (`t19_v4b_sparse_speed_c136`, 128 nodes, 64k / 256k).
    Evals (`t18_eval_pack*`: one worker per GPU, items claimed from a list): training-free sparse attention (the dense
    export with a sparse selector, `t18_trainfree_exports_mn5.sh`), NLL at 512k / 1M, retrieval at 512k / 1M, variable
    tracking at 128k / 256k, the whole-model e2e prefill / decode bench, and realistic tasks (`long_realistic_eval.py`:
    LongBench v1, NarrativeQA's longest, InfiniteBench en.mc / en.qa / code.debug at 64k / 128k / 256k).
    Host history: host007 (p264) reached its 3-day wall time 2026-11-20 01:27 mid-run (arms saved at 1396-2497, they
    resume); everything moved to c136 host005 (unparked 11-20 00:4x, its pool's session records rebuilt -- they were
    zeroed when its monitor died 11-19 19:47), expected start 11-20 ~20:00.
  - **t18 first results (eval pack 1, t16 step-3000 exports):**
    - NLL at 512k (8 held-out documents >= 512k): dense 0.937, page_maxpool_pg 0.979, page_mean_pg 0.988, lsa_fix
      1.019. Dense keeps improving with position (0.92 at 256-512k: NoPE extrapolates); the sparse gap grows with
      position (+0.027 at 32-64k, ~+0.05 beyond 128k) -- no extrapolation advantage for sparse attention. 1M: only 3
      documents (NLL ~2 beyond 64k: unusual text), same order.
    - Training-free vs trained (NLL, 64k / 256k): page_maxpool 2.662 / 1.801 vs 2.641 / 1.783 (dense 2.551 / 1.708),
      page_mean 2.670 / 1.817 vs 2.654 / 1.800, LSA 2.695 / 1.871 vs 2.680 / 1.846: training removes only ~0.015-0.025
      of a ~0.11 NLL gap; the ranking is the same. Retrieval needs it for LSA (passkey 128k / 256k training-free 0.68 /
      0.65, trained 1.00 / 1.00); training-free page_mean keeps passkey 0.88 / 0.98.
    - Retrieval at 512k: dense multi-key 0.67 / passkey 1.00, lsa_fix 0.50 / 1.00. Variable tracking (4 hops) is ~0
      for every arm incl. dense from 4k up: beyond this 3B base model, uninformative.
  - **Speed work (2026-11-20, every change equivalence-tested):**
    - page_maxpool's window means from quarter-page sums instead of a cumsum over the keys (torch's outer-dim scan was
      72 % of its selection): selection 48.9 -> 13.5 ms per layer at 64k = page_mean's; fwd + bwd 609 -> 574 ms
      (3090 Ti, single-call path). Megatron 65f660518 (test vs the cumsum formulation, float64).
    - Page top-k over the select_block anchors' rows only, block lists sorted per KV group (70c67fa1f); the packed
      output split instead of sliced per span (each slice backpropagated a full-size zero tensor), the scoring of
      short documents that select every page anyway skipped (exact while blocks never straddle pages) (8e5ce2470);
      the same split for the core attention's per-document q / k / v (df9939a5a). Packed path, 3090 Ti d128: 64k
      one document 252 -> 247 ms, 64 x 1k documents 229 -> 92 ms.
    - LSA flex: buckets padded to whole kv blocks (3ffa24690), one flex call over [raw keys | bucket-ordered keys]
      with one exact mask (5953d34ea), index_select gather (586aa139c). One layer fwd + bwd on H100 (v4b shapes):
      64k 548 -> 408 ms, 128k 1148 -> 835, 256k 2371 -> 1723 ms, peak memory halved (45 -> 22 GB at 256k); still
      above dense at 64k (308 ms).
    - Pitfalls found on the way: flex's eager fallback evaluates mask_mod alone (masks must be exact without the
      block lists), two mask_mod closures at one call site crashed dynamo's recompile check into that fallback, and
      inductor's decode kernel (< 128 queries) fails on the dynamic tiles (flex_kernel_options now forces the main
      kernel).
    - Flex kernel options (`flex_tune_bench.py`, H100 on host008's spare node, every candidate checked against the
      default's outputs / gradients first): at head dim 256, 8 warps / 2 stages make the packed page path's fwd + bwd
      1.5-1.6x faster, bit-identical -- 64k 176 -> 111 ms, 4 x 16k 133 -> 83 ms, 256k 900 -> 597 ms (dense flash at
      64k: 308 ms, so one sparse layer is now ~1/3 of dense). At head dim 128 (s3) no option wins consistently (8 warps
      +11 %): `flex_kernel_options` sets them only at head dim >= 192 (Megatron 1b986409e). CP tests after all of the
      above (host008): page-sparse CP 4 / 2 90 + 90 passed; whole model 6 / 7, the known expert-gradient case
      (1.705e-01, unchanged) the only miss.

- **2026-12-13, Q1: int4 storage of the experts and the Engram tables on v4b 105000** (user: test int4 now, to decide
  on QAT; on the MN5 login node's four H100s because ehpc533's ACC budget is used up (103 %); `quant_probe_login.py`
  as a chain of < 300 s-CPU processes around CUDA-IPC owners; results in
  `docs/campaign_3b_hybrid_midtraining_results/q1_int4_v4b_105000/`):
  - **Setup:**
    - export `ambitious_v4b_fork_bg_fp8_105000`;
    - every arm is stored exactly in the export's FP8 container (int4 levels are E4M3 integers, groups of 128 = the
      FP8 scale blocks), so the forward is the export's own FP8 grouped GEMM;
    - Engram reference = the FP8 table (one scale per row), compact: only the ~11.8M of 623M rows per table the
      batches hash to;
    - evaluation: 4 batches per domain from the tail (16 x 2k; long_64k 1 x 64k), paired by token;
    - calibration: 1 batch of 16 x 2k per short domain from the head (164k tokens, ~2.3k per expert).
  - **Validation NLL change vs FP8 (mean over the six domains; multilingual in brackets):**

    | arm | experts GB | mean ΔNLL |
    |---|---:|---:|
    | FP8 (ref) | 84.1 | 0 |
    | int4 sym g128 RTN (kernel format) | 43.3 | +0.0089 (+0.0196) |
    | int4 asym g128 RTN + clip search | 43.6 | **+0.0055** (+0.0124) |
    | GPTQ sym g128 | 43.3 | +0.0115 (+0.0262) |
    | GPTQ asym g128 | 43.6 | +0.0081 (+0.0190) |
    | GPTQ asym + MoE layers 0-2 and the 1 % most damaged experts at FP8 | 46.6 | +0.0080 |
    | Engram int4 asym per row (experts FP8) | Engram 85 -> 45 | **+0.0009** (math +0.0029) |
    | Engram int4 sym per row | Engram 85 -> 42 | +0.0012 |
    | GPTQ asym keep + Engram int4 asym | 46.6 + 45 | +0.0090 |

  - **Readings:**
    - Expert int4 is not free on v4b: the best arm (+0.0055) is at the 0.005 bar; multilingual pays twice the mean.
      The s3 PTQ cost (+0.0023, 24 MoE layers) understated it.
    - GPTQ is worse than RTN here: calibration overfit (a 2048 x 2048 Hessian per expert from ~2.3k tokens at 1 %
      damping) and no clip search in GPTQ. Not a verdict on calibrated quantization yet.
    - Depth decides: per layer group (GPTQ asym on that group only) 0-2 +0.0001, 0-7 +0.0005, 8-15 +0.0009, 16-23
      +0.0014, 24-31 +0.0017, 32-39 +0.0016, 40-47 +0.0017; the groups add up to the whole (+0.0079 vs +0.0081). The
      first three layers cost nothing; keeping them (and a damage-ranked 1 %) at FP8 does not help.
    - Engram int4 (per row, scale + zero) is nearly free: 40 GB less host memory / NVMe for +0.0009.
  - **Next:** GPTQ with 10x damping, clip search and ~4x the calibration tokens; keep / sensitivity on the RTN asym
    clip base; then the QAT decision (int4 fake-quant in BF16 at the end of the main run, recovers ~40 % at s3).

- **2026-12-16, Q1b: calibrated int4 done properly** (same export and evaluation batches as Q1, reproduced to 4
  digits; one node of e264 host003's buffer as pool run mn5-pool-e264.0491, 77 min;
  `config/experiments/korbi/campaign_3b_hybrid_midtraining/q1b_int4_quant_probe_pool_mn5.yaml`, results in
  `docs/campaign_3b_hybrid_midtraining_results/q1b_int4_v4b_105000/`). Calibration 4 x 16 x 2k per short domain
  (655k tokens, ~9k per expert):

  | arm (experts int4 asym g128, 43.6 GB) | mean ΔNLL | multilingual |
  |---|---:|---:|
  | RTN + clip search (Q1's best) | +0.0055 | +0.0124 |
  | GPTQ, 1 % damping (4x data only) | +0.0051 | +0.0119 |
  | GPTQ, 10 % damping | +0.0048 | +0.0116 |
  | **GPTQ, 10 % damping + clip search** | **+0.0041** | +0.0097 |
  | that + the 5 % most damaged experts per layer at FP8 (45.7 GB) | +0.0039 | +0.0096 |
  | that + Engram int4 asym per row (45 GB instead of 85) | +0.0049 | +0.0099 (math +0.0066) |

  - Q1's GPTQ loss was calibration overfit: 4x the tokens alone takes it below RTN; damping and clip search add the
    rest. Calibrated int4 is ~25 % cheaper than the best RTN and below the 0.005 bar.
  - Per 8-layer group (GPTQ best on that group only): +0.0003 / +0.0005 / +0.0008 / +0.0007 / +0.0009 / +0.0009 for
    layers 0-7 ... 40-47 -- additive again (sum +0.0041). The deepest 16 layers at FP8 would save ~0.0018 for +13.5 GB
    of experts (57 GB); FP8 for the 5 % most damaged experts saves only 0.0002 for +2.1 GB.
  - Engram int4 adds +0.0009 on top (also additive), mostly math (+0.003).
  - **Decision input:** post-training int4 of everything (experts GPTQ-calibrated, Engram per row) costs ~+0.005,
    multilingual ~+0.01. QAT at the end of the main run is the remaining lever (recovered ~40 % at s3); a depth-mixed
    layout (deepest layers at FP8) is the cheap PTQ alternative.
  - The run needed no Slurm budget (pool buffer node); its GPTQ results (`gptq/gptq_asym128_clip_d0.1_<layer>.pt`,
    packed int4 + scales + zeros) are a ready int4 expert checkpoint for the offload-engine kernel work.

## References

- Soft-MTP: https://arxiv.org/abs/2610.38331 (code: github.com/JaydenTeoh/Soft-MTP)
- DFlash: https://arxiv.org/abs/2602.06036 (github.com/z-lab/dflash); DSpark: https://arxiv.org/abs/2607.05147
- DeepSeek-V4.1 report: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/resolve/main/DeepSeek_V41_Tech_Report.pdf
- LSA: https://arxiv.org/abs/2610.42147 (github.com/Prefrontal-AI/latent-sparse-attention)
- NSA: https://arxiv.org/abs/2502.11089; TreeWY (GDN speculative verification): https://arxiv.org/abs/2608.20961
