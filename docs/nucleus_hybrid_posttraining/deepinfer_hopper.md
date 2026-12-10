# DeepInfer on Hopper (MN5 H100, JUPITER GH200) for the DeepSeek-V4.1-Flash teacher

Written 2026-12-10. The user asked: "For the teacher env, could we adapt DeepInfer for MN5 / Jupiter?"
Background on the teacher, its licence and the serving plan: [`teacher_traces.md`](teacher_traces.md) §1.3-1.5
and [`teacher_serving.md`](teacher_serving.md).

## Answer

**No. Do not port DeepInfer. Serve DeepSeek-V4.1-Flash with vLLM and DSpark.**

- **No upstream support.** DeepInfer upstream runs only on SM100 (Blackwell), SM120 and Ascend. The DeepSeek
  maintainers declined the most complete Hopper PR (#92: "we won't be merging it — you can maintain the code
  yourself").
- **Never tested on our hardware.** No Hopper PR has been run on an H100 64 GB, on a GH200, or across nodes.
  On MN5 the model needs at least 2 nodes, so expert parallelism would have to cross InfiniBand, and DeepEP
  on MN5 has not worked so far.
- **Little to gain on Hopper.** DeepInfer's speed comes from SM100-only kernels (Mega MoE FP8xFP4, FlashMLA SM100,
  `mega_gate` / `mega_mhc`) and from wide expert parallelism (EP64) inside one NVL72 domain. A Hopper port
  replaces those kernels with the same kind of kernels vLLM already uses. The routed experts are the clearest
  case: both use the same library, Humming W4A8.
- **vLLM is close to the H100's limit.** On a real-weight slice on one MN5 H100, vLLM 0.35 decodes at
  **77-83 % of HBM peak bandwidth** for batches of 32 or more. No engine can be more than ~1.2x faster at the
  kernel level on this GPU.
- **The big algorithmic win is already in vLLM.** That is DSpark speculative decoding with DeepSeek's own
  3-stage draft head (DeepInfer's "DSpark and confidence-scheduled verification"). vLLM has it as
  `--speculative-config '{"method":"dspark",...}'`, with adaptive verification.
- **What to do:** use DSpark in the teacher server and tune the vLLM layout (§5).
  - Measured on slices: ~1.3-1.75x per generated token at ≥ 32 requests per replica, at acceptance length 3.51.
  - Catch: vLLM refuses DSpark together with pipeline parallelism. On 2 MN5 nodes the choice is therefore TP4 x
    PP2 without DSpark, or DP8 x EP8 with DSpark and the expert all-to-all over InfiniBand. A/B both in the first
    job.
  - On 1 JUPITER node (TP4) the conflict does not arise.

## 1. What DeepInfer is, and why it is fast on B200

Source: github.com/deepseek-ai/DeepInfer at `f894829c` (2026-12-10), README,
`doc/inference_deployment_qa.md`, and the Hopper PRs.

- DeepSeek's production engine, Apache-2.0. It serves one model, DeepSeek-V4.1-Flash (default checkpoint 1017;
  the same HF weights we have). It was originally built on vLLM.
- **Offline API only.** There is no HTTP server, no KV-cache system, no prefill/decode disaggregation and no DP
  load balancer in the release. OpenAI-compatible servers exist only as open PRs (#147, #306).
- **Build:** from source with CUDA ≥ 13.2, torch 2.13+cu132, GCC ≥ 13 and Python 3.12. It vendors DeepEP V2,
  DeepGEMM, FlashMLA, DeepSelect, TileKernels, TileLang and flash-attn-4.
- **Where the speed comes from:**

  | ingredient | what it does | on Hopper |
  |---|---|---|
  | Mega MoE (DeepGEMM `fp8_fp4` grouped GEMM, `tcgen05` / TMEM / UMMA block-scaled MMA) | routed experts directly in FP4 | **SM100 only**: Hopper has no FP4 tensor cores |
  | FlashMLA `2e5429f` (V4.1 KV formats) | sparse MLA, prefill and decode | SM100 only; FlashMLA dropped its Hopper kernels before the V4.1 formats existed |
  | DeepGEMM `fp8_fp4` MQA logits | sparse indexer | SM100 only |
  | `mega_gate`, `mega_mhc` | fused router, fused mHC | SM100 only |
  | DeepSelect top-k (`sm_100a` cluster kernel) | indexer top-k | builds for sm_90a with a patch |
  | DeepEP V2 `EPBuffer` (NVLink + NCCL GIN) | EP dispatch / combine | runs on Hopper; needs NVLink inside the node and GPU-initiated RDMA across nodes |
  | DeepEP `BucketBuffer` | context-parallel all-gather | needs NVLink multicast (NVSwitch / NVLS); MN5 has no NVSwitch |
  | Engram through DeepEP `EngramBuffer` | one-sided RDMA reads of the host-memory Engram shard | needs NCCL GIN with `ncclGinOptFlagsWarpGet` (NCCL ≥ 2.32.3) |
  | **Wide EP: decode at EP64-128 in one scale-up domain (NVL72)** | each GPU holds 6-7 experts per layer, so expert bytes per step are tiny | not available: MN5 / JUPITER have 4 GPUs per NVLink domain, InfiniBand between nodes |
  | DSpark (3-stage block drafter, 5 tokens) + confidence-scheduled verification | ~3.25-4.4 accepted tokens per step | algorithmic: **also in vLLM** |
  | asynchronous scheduling, batch-invariant mode, structured output | engine features | vLLM has async scheduling and structured output |

- **Published numbers:**
  - SM100 decode (DeepInfer's own plot): EP64 x DP64, nextn 3 at 75 % acceptance (τ = 3.25), 128k context.
    About 27.6k tok/s/GPU at 256 requests per GPU (108 tok/s per user), 18k at 64 requests per GPU, 2.8k at 8.
  - Prefill: plotted on 4 GPUs; a third party measured ~88k tok/s per B200.
  - These numbers rest on SM100 kernels and an NVL72 scale-up domain, neither of which we have.

## 2. The community Hopper PRs (state on 2026-12-10)

| PR | what | validated on | state |
|---|---|---|---|
| **#92** (DarkraiHL, +9159 / −72, 56 files, head `e205d42`) | full SM90 path. FlashMLA `ba89a34` plus a 522-line patch for the V4.1 KV formats; block-[32,32] FP8 Gluon GEMM; Triton/Gluon indexer; **Humming W4A8** routed experts (MXFP4 stays resident); DeepSelect sm_90a; NCCL all-gather in place of `BucketBuffer` | 8x and 4x **H20-3e (141 GB)**, single node, offline; GSM8K 0.941 | open, merge conflicts with main. **Maintainer: "we won't be merging it"**; the author has not updated it since 11-16 |
| #148 (+985) | SM90 FP4/FP8 GEMM, sparse MLA, indexer | 8x H20, eager EP8; Engram validation "in progress" | open, stale since 11-03 |
| #180 / #235 (+4.5k / +18k) | SM90 via TileLang / FlagGems Triton, requantizing to FP8 at load; Engram over all-to-all in place of GIN | 8x H20-3e, "answers correct", one token differs from the reference | open; #235 ships a 46.5 GB image |
| #91 / #101 / #88 | MXFP4 → FP8 offline conversion; bf16 TFLOPS table | — | open |
| #200 / #246 | Engram by UVA from `/dev/shm` / over NVLink (no GIN) | single node | open; **needed** wherever GIN is not available |
| #147 / #306 | OpenAI-compatible server | — | open |

**Field reports on #92:**
- **H200:** humming 0.1.12 has a misaligned-access bug; it is fixed in 0.1.13.
- **8x H20 96 GB:** it runs only with humming, and only with PR #200 (UVA Engram) when GIN is unavailable. Stock
  #92 without GIN reads a NULL `ncclWindow` in `engram_fetch_impl`. At EP8 the weights take 52 GiB per GPU
  (experts 34.5 GiB, the rest 17 GiB).
- **4x H100 NVL (94 GB), DP4 / EP4:** serves through LiteLLM. It uses the NCCL expert backend, not DeepEP, and
  no performance numbers were published.
- **A Hopper-first fork** (kabishou11/deepinfer-hopper): "no live H200/H100 tok/s yet".

**#92 numbers on H20-3e** (DSpark on, 4.2-4.4 tokens accepted per step, 1024 in / 512 out):

| GPUs | total output tok/s at 1 / 32 / 64 concurrent | per GPU at 64 concurrent |
|---|---|---|
| 8 | 158 / 2912 / 4259 | 532 tok/s/GPU |
| 4 | 209 / 2285 / 2959 | 740 tok/s/GPU |

- No vLLM or SGLang comparison was ever posted, although the PR promised one.
- The H20-3e has 4.8 TB/s of HBM but only 148 dense BF16 TFLOPS.
- MN5's H100 64 GB has 1.63 TB/s of HBM2e (inference_speed.md §B).

## 3. Our hardware against DeepInfer's assumptions

| | MN5 (alogin2 / acc nodes) | JUPITER |
|---|---|---|
| GPU | 4x H100 SXM 64 GB (HBM2e, 1.63 TB/s), NVLink without NVSwitch | 4x GH200 96 GB (HBM3, ~4 TB/s), NVLink; Grace host memory over C2C |
| CUDA 13.2 | **yes**: driver 595.91.07 (CUDA 13.2), modules `cuda/13.2` and `cuda/13.3`; the training image has nvcc 13.4, gcc-13 13.3, torch 2.14 (NV 26.09) and NCCL 2.31.2 | not checked (JUPITER in maintenance; no `jupiter` session without TOTP) |
| DeepInfer build gaps | NCCL 2.31.2 < 2.32.3 (pip `nvidia-nccl-cu13==2.32.3` instead); no `libdw` headers in the image (DeepGEMM / DeepEP need `libdw-dev`); no internet (every git submodule and wheel downloaded on the workstation); 300 s CPU limit per process on the login node (a long nvcc translation unit can be killed) | aarch64: every wheel built from source |
| GPU-initiated RDMA | NCCL device-API GIN (GDAKI through the HPC-X SPCX plugin) **works**: 21-28 GB/s, measured 10-29. DOCA / IBGDA paths do not (HybridEP and DeepEP V1 failed). DeepEP V2 on GIN: **untested** | unknown |
| NVLink multicast (BucketBuffer, NVLS) | no | no NVSwitch on a 4-GPU GH200 node either |
| weights that must sit on GPUs (no Engram) | 307 GB → **≥ 2 nodes** | 1 node (tight) |

**Memory per GPU** (non-Engram weights 307.2 GB):
- routed experts ≈ 289 GB (40 × 384 × 18.8 MB, MXFP4 + UE8M0 scales);
- dense / attention ≈ 7 GB;
- DSpark stages ≈ 7.2 GB;
- embedding, head and vision ≈ 4.3 GB.

| layout | per GPU | fits |
|---|---|---|
| vLLM TP4 x PP2, 2 MN5 nodes | ≈ 38 GB | yes, with ~20 GB for KV, activations and graphs |
| DP8 x EP8, 2 MN5 nodes (vLLM or DeepInfer) | experts 36 GB + ~17 GB of replicated non-expert weights ≈ 53 GB | tight; the H20 96 GB report peaked at 54.6 GiB with 8192 batched tokens |
| 1 MN5 node | 256 GB < 307 GB | **no**. It would need ~60 GB of experts in host memory, read over PCIe on every step |
| DeepInfer DP4 x EP4 (humming), 1 JUPITER node | ≈ 86 GiB | yes, ~8 GiB left (#92 doc: 69 GiB experts at EP4) |
| vLLM TP4, 1 JUPITER node | ≈ 77 GB | yes, ~17 GB left (the vLLM H200 recipe runs TP4 at 81.2 GiB resident) |

**Engram** (2 × 101.5 GB FP8 tables, layers 1 and 14) stays in host memory:
- vLLM: `--engram-config '{"cpu_offload":true}'`, UVA.
- DeepInfer: RDMA through GIN, or PR #200 for UVA.

## 4. Measurements: vLLM on a real-weight slice, one MN5 H100

**Tools** (`scripts/teacher/deepinfer/`):
- `make_dsv41_slice.py` writes an N-layer slice of the 1017 checkpoint. It keeps all 384 MXFP4 experts per
  layer, the real embedding / head / norm, the three DSpark stages and the vision tower, and remaps the
  cross-layer topology (KV sources, index sources, candidate source, DSpark target layers). Engram is dropped:
  its two shards are incomplete on MN5 (§6).
- `bench_dsv41_slice.py` measures decode time per step: B random 1024-token prompts, generated to 8 and to 72
  tokens, and the difference between the two runs.
- `run_slice_bench.sh` launches either step detached in the training image, with the teacher env and the GPU
  flock.

**Slices** (on `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/dsv41/`):

| slice | original layers | layer types |
|---|---|---|
| `slice6` | 0, 2, 3, 20, 21, 24 | sliding window; ratio-2 KV and index source with one consumer; ratio-1 KV, index and candidate source; a consumer; a candidate-filtered index source |
| `slice4` | 0, 2, 20, 21 | |
| `slice3` | 0, 2, 20 | |

**Settings:**
- vLLM 0.35.0 (`setup_vllm_teacher.sh`), TP1, CUDA graphs, `max_num_batched_tokens` 8192.
- The backends vLLM picked on H100:
  - **HummingIndexedExperts [w=float4e2m1, a=float8_e4m3fn]** for the routed experts (the W4A8 kernel library
    that DeepInfer #92 also defaults to);
  - HummingMxfp8Linear for the dense layers;
  - `FLASHMLA_SPARSE_DSV41` with the `fp8_ds_mla` KV cache.

**Routing:**
- On a slice the generated tokens are garbage, and *natural* routing collapses onto a few experts. That
  underestimates MoE traffic.
- `VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random` routes every token to 6 uniformly random experts. That
  is the realistic case for a large, diverse batch, given the model's aux-free load balancing. **Use the
  uniform rows for planning.**

### 4.1 Decode without speculation (6-layer slice + head; tok/s on one GPU)

| B (requests) | 1 | 8 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| step, natural routing (ms) | 2.98 | 3.80 | 4.03 | 7.49 | 10.57 |
| **step, uniform routing (ms)** | **3.06** | **6.09** | **15.48** | **21.91** | **29.46** |
| uniform: bytes read per step (GB, model) | 3.0 | 7.4 | 19.3 | 29.7 | 39.8 |
| **uniform: achieved HBM bandwidth** | 0.98 TB/s (60 %) | 1.21 TB/s (74 %) | 1.25 TB/s (77 %) | **1.36 TB/s (83 %)** | **1.35 TB/s (83 %)** |
| uniform: tok/s | 327 | 1314 | 2067 | 2922 | 4345 |
| our fork (v0.32), uniform: step (ms) | 3.29 | 6.72 | 14.23 | 21.53 | 28.13 |

**How the bytes are modelled:**
- distinct experts touched per layer = 384 · (1 − e^(−6B/384)), at 18.8 MB each;
- plus 0.17 GB per layer of dense weights;
- plus 1.32 GB for the BF16 head.
- The peak is 1.63 TB/s.

**Reading the table:**
- **vLLM is HBM-bound on H100 at 77-83 % of peak** for B ≥ 32. A different engine can save at most the
  remaining 17-23 % at the kernel level, which is ≤ 1.2x. At B = 1 (60 %), launch latency matters, and a CUDA-graph
  / fused-kernel engine could gain more there. Teacher generation runs at large batch, so that case does not
  matter for us.
- **Our fork vs 0.35:** our fork (v0.32) is within ±10 % of vLLM 0.35 on the same slice. Both use Humming for the
  experts. Prefill on the slice: 0.35 at 94k tok/s, the fork at 89k (B = 128).

### 4.2 DSpark speculative decoding (5 drafts, synthetic acceptance length 3.51)

**Method:**
- The DSpark head was trained against all 40 layers, so its real acceptance on a slice is meaningless.
- We fix the mean accepted length with vLLM's `rejection_sample_method: synthetic` and
  `synthetic_acceptance_length: 3.51`. That is InferenceX's "golden AL" for V4.1-Flash, with thinking on.
- **The benchmark therefore measures what a verify step (6 tokens per request) and the drafter cost.**

| B | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| uniform routing: tok/s without spec → with DSpark | 327 → 475 (**1.45x**) | 1314 → 986 (0.75x) | 2067 → 2809 (**1.36x**) | 2922 → 4505 (**1.54x**) |
| natural routing (collapsed; slice artifact) | 336 → 608 (1.81x) | 2106 → 2651 (1.26x) | 7943 → 7555 (0.95x) | 8540 → 8444 (0.99x) |

**Repeat with longer windows** (256 measured tokens per request, uniform routing; step = engine step in ms):

| | B = 8 | B = 32 |
|---|---|---|
| slice4, no spec / DSpark | 4.60 / 18.20 | 9.64 / 29.88 |
| slice6, no spec / DSpark | 5.86 / 24.20 | 14.33 / 40.35 |

**Extrapolated to 40 layers** (uniform routing). Method:
- Fit step = c + L · b(B) separately for each batch size, over the 4- and 6-layer slices (and the 3-layer slice
  without speculation).
- Then evaluate at L = 40.
- The result is for one GPU that holds every expert. In a real layout the experts are sharded, but the share of
  experts a step touches depends on the tokens per step in the whole replica, so the shape carries over with
  B = requests per replica.

| requests per replica | 1 | 8 | 32 | 64 |
|---|---|---|---|---|
| no spec: step (ms) | 14.4 | 27.3 | 93.9 | 143 |
| DSpark at acceptance length 3.51: step (ms) | 28.4 | 126 | 219 | 288 |
| **DSpark speedup per generated token** | **1.78x** | 0.76x | **1.51x** | **1.75x** |

**Why speculation loses around 8 requests and wins elsewhere:**
- **At B = 1** the dense weights and the head dominate: 6 extra verify tokens are nearly free.
- **At B ≈ 8** the verify step (48 tokens, 288 expert slots) reads ~6x more expert weights than a plain step
  (45 of 384 experts per layer). DSpark then loses unless verification is trimmed. vLLM's
  `enable_adaptive_verification` (the recipe default on NVIDIA) verifies only high-confidence slots within a
  profiled compute budget, which is aimed at exactly this case. It is not measured here: synthetic acceptance
  cannot be combined with it.
- **At B ≥ 32** a plain step already touches most experts, so verification is cheap. The gain then holds until
  the verify step turns compute-bound: ~1,000 requests per 8 H100 at 6 tokens each, by the FLOP/byte
  crossover.
- **Teacher generation runs at 32-256 requests per replica**, so expect **~1.5-1.75x** at acceptance length 3.51.

**Parallel layouts on the login GPUs** (slice6, uniform routing, 128 measured tokens):

| layout | B | no spec: tok/s | DSpark: tok/s | speedup |
|---|---|---|---|---|
| TP2 + EP2 (2 GPUs) | 8 | 2273 | 1777 | 0.78x |
| | 32 | 3735 | 4886 | 1.31x |
| | 64 | 5168 | 7562 | 1.46x |
| PP2 (2 GPUs) | | | refused: "DeepseekV41ForCausalLM does not support dspark with pipeline parallelism" | |
| TP2 x PP2 (4 GPUs) | | | did not start: a worker died while loading, with another agent's job on GPU 2; superseded by the PP2 result | |

**Acceptance:**
- Acceptance length 3.51 is InferenceX's "golden" value with thinking on. DeepInfer #92 saw 4.2-4.4 on random
  prompts.
- Our teachers sample at temperature 1.0 (the 1017 card; `config/posttrain/traces/teachers.yaml`), which costs
  acceptance. DSpark with `draft_sample_method: probabilistic` + `rejection_sample_method: block` stays exact
  (lossless) at any temperature.
- **Measure the real acceptance length in the first full-model job**; vLLM logs the spec-decode metrics.

**Caveats:**
- Single-GPU slices, synthetic acceptance, random prompts of 1024 tokens.
- Communication costs of TP / PP / EP are not in these numbers.
- The B = 8-32 rows of the short runs were noisy. The table above uses the 256-token repeat for those batch
  sizes.

## 5. What to do instead: the vLLM teacher on Hopper

### 5.1 Expected gain of a DeepInfer port over vLLM on Hopper

| source of DeepInfer's speed on B200 | does it carry over to H100 / GH200? |
|---|---|
| FP4 Mega MoE, FlashMLA SM100, mega gate / mHC | no; #92 replaces them with Humming W4A8 (**the same library vLLM uses**), patched old FlashMLA Hopper kernels (vLLM ships its own V4.1-format Hopper sparse MLA) and Gluon FP8 GEMMs |
| decode at EP64-128 inside an NVL72 domain | no: 4 GPUs per NVLink domain. Wide EP across MN5's InfiniBand needs DeepEP V2 over NCCL GIN, untested on MN5. #92 was only ever run on one node |
| DSpark + confidence-scheduled verification | already in vLLM (`method: dspark`, `enable_adaptive_verification`) |
| async scheduling, CUDA graphs | in vLLM |
| headroom left on the H100 HBM roofline (§4.1) | ≤ 1.2x at batch ≥ 32 |

- **Expected gain:** 0-20 % for decode at teacher batch sizes, if a port worked at all. The two cases where it
  could be larger:
  - single-request latency (B = 1), where vLLM reaches 60 % of bandwidth;
  - a cross-node EP layout, if DeepEP V2's GIN path beat vLLM's NCCL all-to-all on MN5.
- **Cost:**
  - a 9-18k-line unmerged patch series against a fast-moving main (#92 has conflicts since the 11-28
    performance update), which we would maintain ourselves;
  - an offline build of 6 vendored CUDA projects plus TileLang / flash-attn-4 / humming without internet (no
    libdw in the image, NCCL 2.32.3 by pip);
  - plus PR #200 (Engram without GIN) and PR #147 (HTTP server), both unmerged;
  - the 2-node DP8 x EP8 layout is unproven, and on 64 GB GPUs it is memory-tight.
- **Conclusion:** not worth it. The only setting where trying would make sense is a single JUPITER node
  (4x GH200 96 GB, DP4 x EP4 like the 4x H100 NVL report), and vLLM TP4 fits on that node too.

### 5.2 vLLM settings for the DeepSeek teacher (MN5)

1. **DSpark speculative decoding (largest lever, ~1.5-1.75x at 32-256 requests per replica, §4.2):**
   `--speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'`
   - These are the vLLM recipe's NVIDIA defaults, lossless at temperature 1.0.
   - The checkpoint's `mtp.*` weights are the drafter: 3 stages, 128 experts, 7.2 GB. Nothing else to download.
   - Check `num_speculative_tokens` 3 against 5 once the real acceptance at our sampling settings is known.
2. **Engine: the vLLM 0.35.0 teacher env** (`setup_vllm_teacher.sh`, already offline on MN5) for DeepSeek too.
   - It carries the Hopper-specific DS-V4.1 paths: Humming W4A8 experts and Hopper sparse-MLA / indexer kernels.
     At TP > 1 it also runs the dense MXFP8 layers as BF16 + an FP8 GEMV for small decode batches.
   - On TP1 our fork measured the same (±10 %, §4.1), but it lacks those TP > 1 paths and was not tested with
     DSpark.
   - `teacher_job_mn5.sh` takes the env via `VLLM_SETUP=scripts/korbi/vllm/setup_vllm_teacher.sh`. The python
     variable is then `$TEACHER_PY`, not `$INFER_PY`; the job script needs that one-line switch, which belongs to
     the traces track.
3. **Layout: DSpark rules out pipeline parallelism.** vLLM 0.35 refuses the combination: "DeepseekV41ForCausalLM
   does not support dspark with pipeline parallelism" (tested on 2 login GPUs, slice6, PP2). On 2 MN5 nodes that
   leaves:
   - **(a) TP4 x PP2 without DSpark.** All per-layer communication stays on NVLink; only the pipeline hand-off
     crosses InfiniBand. ~38 GB per GPU.
   - **(b) DP8 x EP8 (or TP4 x DP2 with EP8) with DSpark.**
     - Two expert all-to-alls per MoE layer (80 per step) cross InfiniBand. With 6 verify tokens per request
       that is ~10-20 MB per GPU per layer.
     - vLLM's default NCCL backend (`allgather_reducescatter`) works on MN5. DeepEP V1 and HybridEP inter-node
       do not (no IBGDA; memory `mn5-ep-backends`).
     - **vLLM 0.35 has a `deepep_v2` all-to-all backend.** That is DeepInfer's EP library, which runs over NCCL
       GIN, and GIN does work on MN5. It is the one piece of DeepInfer's stack worth trying here, and it plugs
       into vLLM: it needs `deep_ep` V2 built offline and NCCL ≥ 2.32.3 (the env has 2.30.7). Untested.
     - ~53 GB per GPU.
   - **(c) TP8 over 2 nodes.** 80 all-reduces per step over InfiniBand, six times larger with DSpark verify
     batches. Likely the worst of the three.
   - The **first full-model job should A/B (a) against (b)**. (b) wins only if the InfiniBand all-to-all costs
     less than DSpark saves (~1.5x).
   - **One JUPITER node avoids the problem entirely:** TP4 + DSpark on one NVLink domain.
4. **Fixed settings:**
   - `--engram-config '{"cpu_offload":true}'` (the 203 GB of tables in pinned host memory; node 0 holds both
     Engram layers under PP2, and it has 503 GB of RAM);
   - `--max-num-batched-tokens 8192`. The indexer allocates a `[batched tokens, max_model_len]` logits buffer:
     1 GiB at 64k, 16 GiB at 1M;
   - `VLLM_USE_V2_MODEL_RUNNER=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`;
   - `--language-model-only` (skips the vision tower).
   - The KV cache is already FP8/FP4 (`fp8_ds_mla`, ~890 B per token of global KV). `--kv-cache-dtype fp8` is
     harmless, but KV is not a capacity lever here.
5. **Prefix caching on when sampling n > 1 per prompt** (vLLM default).
   - It helps when generating several traces per item.
   - The prefix-caching problem in vllm_server.sh (90d5eb95) concerns our hybrid model's CKDA / Engram state,
     not DeepSeek.
6. **Batch:** `--max-num-seqs 256` per replica. Decode stays bandwidth-bound well past that (§4.2).
7. **JUPITER, once back:** 1 node, vLLM TP4. Use the arm64 image `vllm/vllm-openai:v0.35.0`, the same flags and
   DSpark.
   - GH200's C2C link makes the Engram UVA reads (and, if needed, expert offload) much cheaper than PCIe.
   - Check `ssh -o BatchMode=yes jupiter true` first.

### 5.3 Full-model commands (prepared, not run: need 2 compute nodes)

```bash
# inside the training image on each of 2 nodes; HEAD = first node's hostname, from a synced snapshot root
source scripts/korbi/vllm/setup_vllm_teacher.sh
M=/gpfs/projects/ehpc533/users/korbip/models/DeepSeek-V4.1-Flash-1017      # Engram shards 47/48 must be complete (§6)
R=$SLURM_NODEID
COMMON="--served-model-name teacher --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice --language-model-only --engram-config {\"cpu_offload\":true} \
  --max-model-len 65536 --max-num-batched-tokens 8192 --max-num-seqs 256 --port 8400"
export VLLM_USE_V2_MODEL_RUNNER=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True VLLM_ENGINE_READY_TIMEOUT_S=3600

# (a) TP4 x PP2, no speculation (DSpark is refused with PP)
H=$( [ "$R" = 0 ] || echo --headless )
$TEACHER_PY -m vllm.entrypoints.cli.main serve $M $COMMON \
  --tensor-parallel-size 4 --pipeline-parallel-size 2 --nnodes 2 --node-rank $R --master-addr $HEAD $H

# (b) DP8 x EP8 + DSpark (one API server on node 0, headless DP ranks on node 1)
P="--data-parallel-size 8 --data-parallel-size-local 4 --data-parallel-address $HEAD --data-parallel-rpc-port 13345"
[ "$R" -gt 0 ] && P="$P --data-parallel-start-rank 4 --headless"
$TEACHER_PY -m vllm.entrypoints.cli.main serve $M $COMMON $P --enable-expert-parallel \
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'
#   optional, after building deep_ep V2 + nvidia-nccl-cu13>=2.32.3 into the teacher env: --all2all-backend deepep_v2
```

**Slice reproduction** (alogin2, from the snapshot `autoexp_deepinfer`):

```bash
D=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/dsv41
bash scripts/teacher/deepinfer/run_slice_bench.sh slice $D/slice6.log $D/slice6                       # ~3 min, 56 GB
BENCH_ENV=VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random \
  bash scripts/teacher/deepinfer/run_slice_bench.sh bench $D/b.log 3 $D/slice6 --lm-only --batches 1,8,32,64,128
#   + --dspark 5 --synthetic-al 3.51 --max-num-seqs 64 --mem 0.95   (speculative);  --tp 2 --pp 2 on GPUs 0,1,2,3
```

### 5.4 If DeepInfer is revisited

Revisit it if Blackwell nodes appear (there it is the fastest engine by a wide margin), or if a Hopper path is
merged upstream. The bring-up order for JUPITER (1 node, DP4 x EP4) would be:
1. main + #92 + #200 (UVA Engram) + #147 (server), humming ≥ 0.1.13;
2. `EP_DISABLE_GIN=1 NCCL_NVLS_ENABLE=0 DEEPINFER_ENGRAM_UVA_FETCH=1 DEEPINFER_SM90_MOE_BACKEND=humming`;
3. a slice A/B against vLLM with `make_dsv41_slice.py` (DeepInfer reads the same HF layout; `DEEPINFER_HF_MODEL_DIR`
   pointed at the slice).

No fork exists on our GitHub (we cannot create repos), so nothing was vendored as a submodule.

## 6. Model transfer state on MN5

- `/gpfs/projects/ehpc533/users/korbip/models/DeepSeek-V4.1-Flash-1017`, checked 12-10 against the safetensors
  headers:
  - all files except two are complete: 46 of 48 shards, the index, configs, tokenizer, `inference/` and
    `encoding/`;
  - **`model-00047` and `model-00048` are truncated**: 17.06 / 101.54 GB and 17.25 / 101.54 GB.
- Those two shards hold exactly the two **Engram tables** (`layers.{1,14}.engram.*`, `[384M, 256]` FP8 plus
  scales).
- The rsync `--partial` interrupt left them under their final names. **Do not load the model before they are
  completed**: the loader would fail, or read garbage, at offsets past the end of the file.
- Resume the transfer as in teacher_traces.md §1.5 once JUPITER is back. The 46 non-Engram shards (307.2 GB) are
  usable for slices today.
