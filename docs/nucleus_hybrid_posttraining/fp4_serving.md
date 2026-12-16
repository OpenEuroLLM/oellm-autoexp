# FP4 (NVFP4 / MXFP4) experts: serving on H100 with up-cast GEMMs, and QAT in the same format

Written 2026-12-16. User: "The 138 k tok/s decoding baseline was on B100, so it's infeasible for us, but we
should think about serving the model in FP4 / NVFP4, while up-casting for the matmuls - to lower the memory
overhead and be quantization aware already." Related: [`int4_qat.md`](int4_qat.md) (Q4 gaps of the 84B per tensor
group, llama.cpp QAT), [`inference_speed.md`](inference_speed.md) / [`decode_baseline.md`](decode_baseline.md)
(memory budget, the fp8 w8a16 MoE path), [`deepinfer_hopper.md`](deepinfer_hopper.md) (Humming W4A8 MXFP4 on H100).

## 0. Summary

- **Format: NVFP4 with least-squares block scales (`nvfp4m`), routed experts only.** On the real 84B (same eval as
  int4_qat.md): **+0.0036 ± 0.0007 nats** (0.36 %), vs +0.0028 for llama.cpp Q4_K_M, +0.0050 MXFP4 (best quantizer),
  +0.0069 MXFP4 OCP, +0.0074 INT4 sym-g128. Shared experts at FP4 add +0.0013, the dense layers +0.0066 on their
  own: keep them bf16 (as int4_qat.md found for Q4). Our NVFP4 uses a power-of-two per-matrix global scale, so
  every up-cast weight is a bf16 number and every kernel (ours, Marlin, Blackwell native) and the QAT fake quant
  agree bit for bit.
- **Serving implemented and measured:** `OELLM_MOE_FP4=nvfp4m` (vllm fork): packed FP4 experts quantized at load /
  RL refit (in place, CUDA-graph safe, refit tests pass), Triton W4A16 MoE kernel. 84B DP4 x EP4: expert weights
  23.7 -> **15.4 GiB / GPU**, KV 25.1 -> 33.4 GiB, **max 16k concurrency 105 -> 140 per GPU**; the served NLL
  matches the eval (+0.0037). **The whole 84B runs on a single H100** (47.4 GiB, 35 x 16k sequences, 101.6 tok/s
  at C = 1). Decode throughput is **not** better than fp8 yet (-3 .. -16 % end to end): the bit-exact Triton
  up-cast is ALU-bound (~750 GB/s); a Marlin-class kernel is the open item for a speed win.
- **QAT aligned:** `--qat-format nvfp4m` (Megatron) == the serving quantizer bit for bit (39 unit tests pass,
  including a one-pass Triton fake-quant kernel, 10.9 ms per 84B expert bucket). Recommendation (§3.1): enable
  QAT only if FP4 is the deployment / rollout format, over the last ~10 % of the anneal and **through RL when the
  rollouts are served in FP4** (the trainer then evaluates exactly the rollout policy); otherwise keep it off
  (int4_qat.md: QAT gains ≲ 0.001 nats on the shipped Q4 model).

## 1. Format choice

### 1.1 The candidates

| format | element | block scale | tensor scale | bits / weight | Hopper kernels (fork v0.32 / upstream 0.35) | Blackwell |
|---|---|---|---|---|---|---|
| NVFP4 | E2M1 | E4M3 per 16 | fp32 per matrix | 4.5 | Marlin W4A16 (`marlin_utils_fp4`, `fused_marlin_moe`), **ours: Triton W4A16 `fp4_moe_kernel`** | native (tcgen05 block-scaled MMA, W4A4 / W4A16) |
| MXFP4 | E2M1 | E8M0 per 32 | - | 4.25 | Marlin W4A16, Humming W4A8 (0.35; DeepSeek-V4.1 experts), ours | native |
| INT4 Q4_K-like | 4-bit int | 6-bit scale + min per 32 (fp16 super-block) | - | 4.5 | none in vLLM for this layout (llama.cpp only) | none |
| INT4 sym-g128 (W4A16) | int4 | fp16/fp32 per 128 | - | 4.25 | Marlin / Machete / `fused_moe` wna16 | - |

H100 has no FP4 tensor cores: every option is weight-only (up-cast to bf16 / fp8 before the MMA). What FP4 buys on
Hopper is **memory** (half of FP8's expert bytes) and **bandwidth** at decode (the MoE GEMM is weight-bandwidth
bound, `decode_baseline.md` §1.1), and on Blackwell the same bytes run natively.

### 1.2 Our quantizer (one definition, two code bases)

`megatron/core/quantization/int4_fake_quant.py` (`fp4_rows`, QAT) and
`vllm/model_executor/layers/quantization/utils/oellm_fp4.py` (serving) run the same torch operations:

- **E2M1 rounding:** nearest, ties to even, saturating at 6 (thresholds 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5 with
  `>` / `>=` alternating), on `|x| / S` in fp32 (IEEE division).
- **NVFP4 global scale: a power of two per expert matrix**, `g = 2^ceil(log2(amax / (6 * 448)))`, instead of the
  usual `amax / 2688`. Then `e2m1 * e4m3 * g` has at most 6 significant bits: **every up-cast weight is exactly a
  bf16 number**. Any correct kernel (ours in fp32, Marlin in bf16, Blackwell native, the global applied to the GEMM
  output or to the weights) therefore uses identical weights, and the QAT fake quantization equals the served
  weights bit for bit. Cost: the largest block scale of a matrix lands in [224, 448] instead of 448 (one E4M3
  binade of range, nothing of precision).
- Block scale `s8 = e4m3(amax_block / 6 / g)` (RNE); **`nvfp4m`** instead takes, per block, the E4M3 code among
  `s8 - 6 ... s8 + 2` with the least squared error (first on ties; the error is summed sequentially over the 16
  elements so the choice is the same on every device / torch version).
- MXFP4: `mxfp4` = OCP (`2^(floor(log2 amax) - 2)`, values above 6x saturate), `mxfp4u` = rounded up (no
  saturation), `mxfp4m` = least squares over the exponent -1 / 0 / +1.
- The storage is standard: packed E2M1 pairs (even K element in the low nibble), E4M3 / E8M0 scale bytes, the fp32
  global per expert matrix (gate|up stack and down stack separately, like Megatron's per-expert `linear_fc1` /
  `linear_fc2`).

Synthetic weights (Gaussian / Laplace, relative RMS error): nvfp4 9.5 / 9.3 %, **nvfp4m 8.6 / 8.6 %**, mxfp4 11.4 /
12.6 %, mxfp4m 11.2 / 12.2 %, mxfp4u 11.9 / 13.2 %; for reference Q4_K 7.1 / 8.4 %, Q4_0 8.6 / 10.7 %, asym32 7.8 /
9.2 %, sym128 11.7 / 16.1 %.

### 1.3 Accuracy on the real 84B (measured 2026-12-16)

`q4_eval_84b.py` exactly as in `int4_qat.md` §2 (export `ambitious_v4b_fork_bg_fp8_105000`, the same 61,410 held-out
tokens of 5 domains, full depth, layer-streamed on one H100, paired per-sequence ΔNLL vs the base, ± standard
error over 30 sequences), new FP4 variants next to the earlier Q4_K_M / Q8_0 ones (which reproduce to the 4th
digit). Pool run `fp4_a2` (priority 1, excluded node), `posttrain_gpu_tests/fp4/a2/q4eval/report.json`.

| variant | bits | ΔNLL (± se) | KL(base‖v) | top-1 = base | Δ code | Δ math | Δ multiling. | Δ reasoning | Δ web_en | MoE layer rel. err |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| experts Q8_0 | 8.5 | +0.0002 ± 0.0001 | 0.0008 | 98.8 % | | | | | | 0.8 % |
| experts Q4_K_M (llama.cpp) | ~4.6 | +0.0028 ± 0.0005 | 0.0038 | 97.1 % | +0.0021 | +0.0023 | +0.0037 | +0.0020 | +0.0042 | 6.9 % |
| experts **NVFP4, least-squares scales (`nvfp4m`)** | 4.5 | **+0.0036 ± 0.0007** | 0.0059 | 96.6 % | +0.0025 | +0.0039 | +0.0049 | +0.0028 | +0.0039 | 9.4 % |
| experts NVFP4, amax scales (`nvfp4`) | 4.5 | +0.0040 ± 0.0005 | 0.0069 | 96.3 % | +0.0026 | +0.0029 | +0.0063 | +0.0031 | +0.0050 | 10.3 % |
| experts MXFP4, least squares (`mxfp4m`) | 4.25 | +0.0050 ± 0.0008 | 0.0095 | 95.7 % | +0.0017 | +0.0086 | +0.0047 | +0.0053 | +0.0049 | 12.3 % |
| experts MXFP4, scale rounded up (`mxfp4u`) | 4.25 | +0.0059 ± 0.0007 | 0.0098 | 95.7 % | +0.0031 | +0.0079 | +0.0067 | +0.0060 | +0.0060 | 12.8 % |
| experts MXFP4, OCP (`mxfp4`) | 4.25 | +0.0069 ± 0.0011 | 0.0118 | 95.4 % | +0.0016 | +0.0098 | +0.0085 | +0.0059 | +0.0087 | 13.3 % |
| experts + shared experts `nvfp4m` | 4.5 | +0.0049 ± 0.0009 | 0.0073 | 96.1 % | +0.0025 | +0.0056 | +0.0076 | +0.0033 | +0.0055 | 10.6 % |
| dense only `nvfp4m` (shared, attention, V, CKDA) | 4.5 | +0.0066 ± 0.0010 | 0.0097 | 95.8 % | +0.0037 | +0.0054 | +0.0070 | +0.0062 | +0.0108 | attn 17.9 %, CKDA 10.5 % |
| (int4_qat.md) experts sym-g128 INT4 | 4.25 | +0.0074 ± 0.0011 | 0.0102 | 95.7 % | | | | | | 13.3 % |

The served model agrees: vLLM with `OELLM_MOE_FP4=nvfp4m` scores the same 61,410 tokens at NLL **1.00130** vs
**0.99742** for the fp8 w8a16 server (+0.0039; the eval's +0.0036 ± 0.0007), so the serving path computes the
quantized model the fake-quant eval describes (§2.3).

Reading:
- **NVFP4 with least-squares block scales is the format:** +0.0036 nats (0.36 %), 1.3x the gap of llama.cpp's
  Q4_K_M (+0.0028) at the same 4.5 bits, half the gap of MXFP4 OCP and of the existing sym-g128 W4A16 layout.
  The scale search is worth 10 % of the gap (+0.0040 -> +0.0036) and costs nothing at serving time.
- **MXFP4 is clearly worse** (+0.0050 at best, +0.0069 for the OCP rounding most tools produce; math +0.009): the
  32-element E8M0 (power-of-two) scale wastes up to half a bit. Its only advantages (Humming W4A8 on Hopper,
  0.25 bit less) do not pay for that on this model.
- **Routed experts only.** Shared experts at FP4 add +0.0013 for 0.55 GiB per GPU; attention / CKDA at FP4 cost more
  than all 81.5 B expert weights together (+0.0066; attention 18 % layer error), for 2 GiB. As int4_qat.md found for
  Q4: keep the dense part bf16 (or FP8 later).
- Caveats as in int4_qat.md: base-model text (no chat / reasoning traces), one checkpoint (105k, pre-anneal),
  ΔNLL not benchmark accuracy.

## 2. Serving: `OELLM_MOE_FP4` in the vLLM fork

**Switch:** `OELLM_MOE_FP4=nvfp4|nvfp4m|mxfp4|mxfp4u|mxfp4m` in the server env (overrides the fp8 w8a16 path;
`fp4_pool.py serve` arms). Files: `vllm/model_executor/layers/quantization/utils/oellm_fp4.py` (quantizer,
storage, kernel), `fused_moe/fused_moe.py` (dispatch), `fused_moe/oracle/unquantized.py` (keep the placeholders),
`models/oellm_ambitious.py` (`OellmMoE._init_fp4 / _load_fp4 / _check_fp4`).

- **Storage:** per MoE layer and rank, `Fp4Weights` for gate|up and down: `q` [E_local, N, K/2] uint8, `s` [E_local, N,
  K/block] uint8, `g` [E_local] fp32, registered as non-persistent buffers. The FusedMoE parameters
  `w13_weight` / `w2_weight` become **zero-stride placeholders** of their logical bf16 shape (K elements of storage);
  `fused_moe._FP4_W4A16` maps a placeholder's data_ptr to its packed stack. So every shape computation, the tile
  config lookup (`E=90,N=768` / `E=360,N=768` files, as for bf16 / w8a16), EP expert maps, the activation
  (SwiGLU clamp + post-activation bound) and CUDA-graph capture are those of the existing Triton path; only
  `invoke_fused_moe_triton_kernel` branches to `fp4_moe_kernel` for a registered B. `OellmMoE._check_fp4` refuses to
  run if a MoE backend rebound the parameters (the first 84B attempt showed why: the unquantized oracle's
  `.contiguous()` materialized the bf16 size, OOM on the 84B and *silently zero experts* on the tiny model; fixed
  in the oracle, vllm `ec87db47f9`, check `05347de7ad`).
- **Kernel (`fp4_moe_kernel`):** the fused-MoE Triton kernel's structure (sorted token blocks, EP `-1` blocks write
  zeros, routed-weight multiply, naive block assignment). Per K tile it loads BLOCK_K/2 packed bytes x BLOCK_N and
  the BLOCK_K/block scale rows, broadcasts the scales, up-casts both nibbles exactly (E2M1 -> fp16 bits -> fp32,
  times the E4M3 scale built from its bits and the power-of-two global; for MXFP4 the E8M0 byte is the fp32
  exponent) to bf16, splits the A tile into even / odd K (`tl.split`), and runs two bf16 `tl.dot`s. No division,
  no lookup table, no fp8 instructions (runs on Ampere too: the unit tests ran on the workstation's 3090 Ti).
- **Load:** `load_stacked` -> `_load_fp4`: an fp8 export's E4M3 bytes + 1x128 scales of this rank's experts are
  moved to the GPU and dequantized there exactly as Megatron's FP8 gather does (`_Fp8Experts`), a bf16 export is
  taken as is; 8 experts at a time are quantized (`quantize_experts`) and written into the packed stacks. The bf16
  stacks never exist beyond those 8 experts, so the profiled weight memory is the FP4 one.
- **RL refit:** the same `_load_fp4` with `refit=True` writes into the same buffers with `index_copy_` (pointers
  unchanged, so the captured CUDA graphs stay valid; `finish_refit`'s pointer check covers the placeholders). The
  trainer keeps pushing bf16 or fp8 experts (`rl_vllm_expert_dtype`); the server re-quantizes. Because the
  quantizer is Megatron's, a QAT trainer's forward (fake quant of the same bf16 values) equals the rollout
  policy's experts bit for bit. Caveat: FP4 re-quantization is not idempotent (re-quantizing already
  fake-quantized weights can move a block scale), so the trainer must push the *unquantized* weights: true for
  Megatron-FSDP sharded expert buckets (fake quant only in the gathered copy), not for an unsharded bucket (expert
  DP 1), where QAT quantizes the compute weights in place.

### 2.1 Memory per GPU (84B, from the export's shapes)

Routed experts per GPU under DP4 x EP4 (90 experts x 48 layers x 4.72 M weights = 20.4 G weights):

| experts | bytes / weight | per GPU | KV budget at 0.85 util (inference_speed.md §A.1) | 16k sequences / GPU (238 MiB each) | 8k mean (142 MiB) |
|---|---:|---:|---:|---:|---:|
| bf16 | 2 | 37.97 GiB | 7.8 GiB | 33 | 56 |
| fp8 w8a16 (E4M3 + 1x128 fp32) | 1.031 | 19.58 GiB | 26.1 GiB | 112 | 188 |
| **nvfp4** (E2M1 + E4M3/16 + fp32/matrix) | 0.5625 | **10.68 GiB** | **35.0 GiB** | **150** | **252** |
| mxfp4 (E2M1 + E8M0/32) | 0.531 | 10.08 GiB | 35.6 GiB | 153 | 256 |

**One GPU holds the whole 84B with FP4 experts:** 360 experts x 48 layers at NVFP4 = 42.7 GiB + 4.67 GiB replicated
weights = 47.4 GiB (the Engram tables stay in host memory, UVA). At `--gpu-memory-utilization 0.92` of a 64 GB H100
that leaves ~8 GiB for KV / state + activations (~30 sequences of 16k). With fp8 experts (78 GiB) this is impossible.
Measured in §2.3 (`single_nvfp4m` arm).

### 2.2 Kernel (fp4_moe_bench.py, one H100 in a pool step, 84B shapes, CUDA graphs of 20 calls)

`fused_experts_impl` (both GEMMs + activation), µs per MoE layer, synthetic weights at the trained scale; FP4 =
tuned tiles (now the default heuristic `OELLM_FP4_TILE=auto`: BLOCK_N 64, 4 warps, 8 at M <= 4):

| M (tokens into the MoE) | E=90 bf16 | E=90 fp8 w8a16 | E=90 nvfp4 | E=90 mxfp4 | E=360 fp8 | E=360 nvfp4 | E=360 mxfp4 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 22 | 24 | 33 | 28 | 20 | 30 | 23 |
| 16 | 154 | 92 | 92 | 78 | 263 | 243 | 199 |
| 64 | 366 | 209 | 198 | 167 | 679 | 576 | 488 |
| 256 | 566 | 319 | 288 | 246 | 1185 | 982 | 832 |
| 1024 | 641 | 381 | 385 | 324 | 1309 | 1224 | 991 |
| 2048 | 740 | 448 | 629 | 503 | 1384 | 2140 | 1633 |

- **The up-cast makes the kernel ALU-bound:** FP4 reads 0.55x of fp8's bytes but reaches only ~750 GB/s effective
  (fp8: ~1300-1450 GB/s). Net it is 0.85-0.95x of the fp8 time for nvfp4 and 0.7-0.85x for mxfp4 (one scale per
  32, no global) at 16 <= M <= 1024, slower at M = 1 (+40 %) and at prefill-size M = 2048 (+40-55 %). Bit-exact
  dequant plus two dots per K tile in Triton is the limit; a Marlin-style kernel (lop3 nibble -> bf16 tricks,
  `fused_marlin_moe` already supports NVFP4 / MXFP4 W4A16 on sm90) is the way to the ~1.7x bandwidth win. Not done.
- Max relative error vs a bf16 GEMM on the same up-cast weights: <= 5e-3 (bf16 output rounding).

### 2.3 The 84B served (DP4 x EP4 on one node, `vllm_server.sh` defaults, 16k max length, 0.85 memory)

Pool runs `fp4_serve2` / `fp4_serve5` (one excluded node each), bench_client (completions, 256 new tokens, T=1,
unseeded), prompt logprobs of the 61,410 eval tokens:

| arm | weights / GPU (vLLM "model loading took") | KV cache / GPU | max concurrency at 16k / GPU | C=1 tok/s | C=64 agg | C=256 agg | C=1024 agg | served NLL (Δ vs fp8) | top-1 = fp8 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| fp8 w8a16 (baseline) | 23.67 GiB | 25.14 GiB | 105 | 93.1 | 2,630 | 6,913 | 6,912 | 0.99764 | 100 % |
| **nvfp4m** (tuned tiles) | **15.40 GiB** | **33.41 GiB** | **140** | 89.9 | 2,113 | 5,798 | 6,740 | 1.00131 (+0.0037 ± 0.0007) | 96.5 % |
| nvfp4m (bf16 tiles, serve2) | 15.40 GiB | 33.41 GiB | 140 | 88.6 | 2,140 | 5,332 | 6,233 | 1.00130 | |
| mxfp4m | 14.80 GiB | 34.05 GiB | 143 | 92.4 | 2,568 | 5,531 | 6,897 | 1.00262 (+0.0050) | |
| **single H100, nvfp4m, all 360 experts** (0.93 memory, max 256 seqs) | **47.38 GiB** | 8.31 GiB | 35 | **101.6** | 1,474 | - | - | 1.00138 | |

(Δ for mxfp4m from its own NLL minus the fp8 arm's; `compare.json` of serve2 for nvfp4m: |Δlogp| 0.050 per token.)

- **Memory: as predicted.** FP4 experts save 8.3 GiB per GPU; the KV / state budget grows 25.1 -> 33.4 GiB, max
  concurrent 16k sequences 105 -> 140 per GPU (+33 %).
- **The whole 84B serves from one H100** (47.4 GiB weights, Engram in host memory): 35 sequences of 16k, and the
  fastest single-request decode measured so far (101.6 tok/s: no all-to-all / DP sync). A 4-GPU node can run 4
  independent single-GPU replicas instead of one DP4 x EP4 server (no EP traffic; per-replica 35 x 16k).
- **Throughput: not faster than fp8 yet.** At C <= 1024 the end-to-end decode is within -16 % .. -3 % of fp8 (the MoE
  kernel is 0.85-0.95x of fp8 in isolation, but the other parts of the step dominate and the prefill of each level
  is slower at M >= 2048). The win is capacity (+33 % sequences / KV) and the single-GPU deployment, not speed,
  until a faster W4A16 kernel exists.
- **Quality: served = evaluated.** The served FP4 model's NLL on the eval tokens is +0.0037 (nvfp4m) / +0.0050
  (mxfp4m) over the fp8 server, the same as the fake-quant evaluation (+0.0036 / +0.0050).
- Correctness / refit (pool runs `fp4_c3`, `fp4_refit4`, `run_gpu_tests.sh refit` with
  `REFIT_SERVER_ENV=OELLM_MOE_FP4=nvfp4m`, tiny random exports, CUDA graphs): **all 6 refit checks pass** for bf16
  and fp8 exports, DP1 with graphs, DP2 + EP eager, NCCL and disk pushes: refitted server == a fresh FP4 server on
  the perturbed weights (max |Δlogprob| 0.0000, greedy identical). The first attempt found the fp8-refit
  index-device bug (vllm `773be0d9e6`).

## 3. QAT in the same format

- **Formats** `--qat-format nvfp4|nvfp4m|mxfp4|mxfp4u|mxfp4m` (free-form flag, no argument change), targets as
  before (`--qat-targets experts`), `--qat-start-iter`. Megatron commits `99671da8f` (torch reference + plan
  coalescing) and `7e8ee470e` (Triton kernel).
- **Exactness:** `tests/unit/quant/test_fp4_quant.py` (39 tests, workstation 3090 Ti + CPU, 2026-12-16: **39
  passed**): Megatron `fake_quant` == vLLM `quantize_experts` -> `dequantize_experts` bit for bit (values, scale
  bytes, packed codes; CPU and CUDA; zero block, constant block, outlier, Laplace matrix); CPU == GPU; every up-cast
  value is bf16-exact and the NVFP4 global is a power of two; RNE ties; the QAT Triton kernel == torch reference
  bit for bit (bf16 and fp32 buffers); `fp4_moe_kernel` == a bf16 GEMM over the reference up-cast weights (max rel.
  error < 1e-2 from bf16 output rounding; tile shapes 16x64x128, 64x64x64, 16x64x32, partial K tiles, EP `-1`
  blocks).
- **Speed:** `fake_quant_` on CUDA runs a one-pass Triton kernel (`_fp4_fq_kernel`: one program per 128 blocks,
  E4M3 rounding from the fp32 bits, `div_rn`, the sequential SSE of the search, `enable_fp_fusion=False`), and the
  FSDP QAT plan now fake-quantizes adjacent same-shape targets (a bucket's 90 experts) as one `[n, R, K]` view
  instead of one call per expert. Cost on the 84B bucket: measured on H100 (one EP4 bucket, 90 experts, w13 + w2, incl. a clone): nvfp4 8.3 ms,
  **nvfp4m 10.9 ms**, mxfp4 7.6 ms (llama.cpp Q4_K CUDA kernel: 8.0 ms). The 84B main layout gathers the experts 96
  times per step: ~1.0 s per step for nvfp4m on the all-gather stream (≤ 5-7 % of a 15-20 s 64k step if not hidden).
- **RL implication:** with FP4 rollouts, the trainer's |log pi_train - log pi_rollout| is the FP4-vs-bf16 policy
  gap unless the trainer runs QAT with the same format, in which case only kernel accumulation order remains.
  **Not measured yet:** the tiny-model comparison (`fp4_pool.py rl`: bf16 server / FP4 server + bf16 trainer / FP4
  server + `--qat-format nvfp4m` trainer, `mean_abs_logprob_diff` per collection) failed twice on infrastructure
  (CUDA_DEVICE_MAX_CONNECTIONS=1 from the pool step, fixed; then the guard exited on a non-excluded node) and is
  re-enqueued as `fp4_rl7`. Expected size from the 84B: |Δlogp| between fp8 and FP4 policies is 0.050 per token
  (served, §2.3), KL ≈ 0.006 nats/token, i.e. about the size of typical IS-clip budgets; with QAT in the trainer
  the weights are identical, so only the GEMM accumulation-order noise (bf16 vs bf16 servers: ~1e-3) remains.

### 3.1 When to enable it

- The QAT gain itself is small (int4_qat.md: halves the model's own 4-bit gap but costs a similar bf16 loss;
  ≲ 0.001 nats net on the 84B). The reason to run FP4 QAT is **policy consistency**, not quality:
  - **Rollouts served in FP4 (for the 33 % capacity or single-GPU servers):** run the trainer with
    `--qat-format nvfp4m --qat-targets experts` from the start of RL. The trainer's logprobs are then those of the
    rollout policy (same expert weights bit for bit); the remaining ratio noise is the existing kernel noise.
    Without QAT the FP4 rollout policy differs by |Δlogp| ≈ 0.05 / token from the bf16 trainer (84B, §2.3).
  - **Release / inference in FP4:** add the last ~10 % of the anneal with QAT (paired fork, decide on the FP4 NLL of
    the export, as int4_qat.md §5).
  - **Rollouts in fp8 / bf16:** keep QAT off.
- Push unquantized weights (the default): the server re-quantizes with the same quantizer; FP4 quantization is not
  idempotent, so never push the trainer's fake-quantized compute weights (relevant only for unsharded expert
  buckets, expert DP 1).
- Megatron-FSDP only (the fake quant runs after the parameter gather); cost ~1 s per 84B 64k step for nvfp4m
  (≤ 5-7 %, partly overlapped).

## 4. How to run

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_fp4b     # snapshot (sync_to_marenostrum.sh fp4b)
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 -C $S/config \
  --config-name experiments/korbi/posttrain/fp4_serving_mn5 aux.snapshot=$S aux.tag=a2 \
  aux.phases=tests\,kernel\,q4eval aux.extra=--tune --yes
#   aux.tag=c2 aux.phases=refit\,rl          tiny-model refit + RL mismatch (bf16 / FP4 rollouts / FP4 + QAT)
#   aux.tag=serve2 aux.phases=serve aux.arms=nvfp4m\,single_nvfp4m\,fp8 aux.time=04:00:00
# serve FP4 yourself: OELLM_MOE_FP4=nvfp4m bash scripts/posttrain/rl/vllm_server.sh <export> <port>
# QAT: --qat-format nvfp4m --qat-targets experts [--qat-start-iter N]
```

Priority 1, one node, excluded nodes only (`synthgen_run.py --wrap` guard: a misplaced step exits rc 0; yields to a
waiting main run). Results: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/fp4/<tag>/` (`summary.json`,
per phase dirs). Local tests: `python -m pytest -p no:cacheprovider -o addopts= tests/unit/quant/test_fp4_quant.py`.

## 5. Open items / decisions

1. **Faster W4A16 kernel** (the speed win): Marlin's sm90 FP4 MoE (`fused_marlin_moe`, `prepare_moe_fp4_layer_for_marlin`)
   with our custom activation (SwiGLU clamp + post-activation bound between the GEMMs). Our NVFP4 weights are
   Marlin-compatible as they are (power-of-two global). Or the Humming W4A8 MXFP4 path (vLLM 0.35) if MXFP4's +0.0014
   extra is acceptable. Target: the ~1.7x bandwidth headroom of §2.2.
2. **RL mismatch measurement on the tiny model** (`fp4_rl7` enqueued; `fp4_pool.py --phases rl`).
3. **Decision:** serve RL rollouts in FP4? (+33 % sequences per GPU, or 4 single-GPU replicas per node; costs
   +0.0037 nats of policy quality and needs QAT in the trainer for consistency). Not needed at the current RL batch
   (inference_speed.md: memory does not bind at 16 sequences per GPU).
4. Single-GPU serving at scale (4 replicas per node, Engram tables shared in host memory: 2 x 74 GiB per node, not per
   replica, via the UVA /dev/shm staging) not tested; C > 64 on one GPU not measured.
5. Blackwell: the same NVFP4 bytes (E2M1 + E4M3/16 + fp32 global) are the native format; W4A4 would also quantize
   activations (different numerics, not covered by this QAT).
6. Chat / reasoning data and the post-anneal checkpoint for the accuracy table (base text only so far); eval tasks
   (only NLL / logprob agreement measured).
