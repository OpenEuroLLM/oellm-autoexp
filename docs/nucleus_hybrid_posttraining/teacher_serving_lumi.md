# Teacher serving on LUMI-G (MI250X): DeepSeek V4.1 Flash + Mistral 5 Flash

Written 2026-12-18. Request: data generation with DS-V4.1-Flash and Mistral 5 Flash on LUMI.
Markers: **[V]** = run or measured on LUMI; **[est.]** = estimate.

## 1. Hardware and what it implies

- **Node:** one LUMI-G node has 4 × MI250X, i.e. 8 GCDs (gfx90a) with 64 GB HBM each (512 GB in total), and 512 GB of host RAM.
- **Driver:** amdgpu 6.10.5. ROCm 7.2 userspace works on it [V]: bf16 GEMM 113 TF/s per GCD.
- **No FP8 or FP4 hardware:** every FP8/MXFP4 weight or cache has to be upcast in software or in-kernel.
  - Neither model ships a gfx90a path upstream. DeepSeek's AMD path targets gfx950 with aiter.
  - Mistral's fork has an NVIDIA path only.
  - aiter, FlashMLA, DeepGEMM, flashinfer and CuTe are all unavailable on gfx90a.
- **Layout:** one server per node at TP8, so the fleet scales with the number of nodes (one OpenAI endpoint per node).

| model | weights on LUMI | per GCD (TP8) | notes |
|---|---|---|---|
| Mistral 5 Flash Preview (`NemoChonk-Flash-422B-A24B-Preview`) | 241 GiB | 34.1 GiB weights [V], 7.3 GiB KV → 545k tokens (bf16 KV, eager) [V] | MXFP4 experts stay packed (Triton W4A16) |
| DeepSeek V4.1 Flash 1214 | 476 GiB | experts ~36 GB + dense (bf16 after load dequant) [est.] | 203 GB Engram pinned in host RAM (`cpu_offload`) |

## 2. Where things are

`B=/scratch/project_465002530/poppelko_serve` (OpenEuroLLM project; scratch is ~99 % full, shared).

| path | what |
|---|---|
| `$B/models/DeepSeek-V4.1-Flash-1214` | HF `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa…` (+ `.manifest.json` with HF sha256) |
| `$B/models/NemoChonk-Flash-422B-A24B-Preview` | hard links of `../poppelko_models/<name>` (the MN5-transfer staging copy), so its cleanup does not delete them |
| `$B/sif/rocm-dev-7.2.4.sif` | `docker://rocm/dev-ubuntu-24.04:7.2.4-complete` (hipcc, rocm libs, amdsmi) |
| `$B/env/vllm_m5` | uv venv, py3.12: torch 2.14.0+rocm7.2, triton-rocm 3.8.0, torchvision 0.29.1+rocm7.2, vLLM deps; **no tilelang, no amd-quark** |
| `$B/src/vllm-m5` | editable vLLM build (gfx90a only), from the local clone below |
| `$B/sif/{env_vllm_m5,python,src_vllm_m5}.sqfs` | squashfs copies mounted over the real paths by `serve_lumi.sh` (Python imports from Lustre took ~15 min per job [V]) |

Scripts (copies in `scripts/korbi/lumi/`):

| script | does |
|---|---|
| `setup_env.sh` | builds the venv on a login node, which has internet |
| `build_vllm.sh` | runs the editable build inside the SIF (~8 min on dev-g, 48 cores [V]) |
| `mk_sqfs.sh` | builds the squashfs images; rerun it after source edits, or serve with `SQFS=0` |
| `gpu_test.sh` | single-GCD import and kernel tests |
| `serve_lumi.sh {ds41\|m5f}` | one TP8 server per node; `SMOKE=1` runs `smoke_client.py` |
| `prof_summary.py`, `prof_decode.py`, `ar_bench.py` | profiling and the all-reduce microbenchmark |

## 3. Code: one vLLM build for both models

- **Base:** Mistral's fork `github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8d`, a squashed vLLM ~0.35. It already contains upstream `deepseek_v41`, so a single build serves both models.
- **Patches:** local clone `~/Work/Research/Projects/vllm-m5-rocm`, branch `lumi-gfx90a`. **Not pushed yet.**

| change | why |
|---|---|
| sparse-attention indexer op registered and dispatched on gfx90a (`_aiter_ops.py`, `sparse_attn_indexer.py`) | both models' DSA indexers raised `RuntimeError` on non-gfx950 ROCm |
| Triton paged indexer logits for gfx90a: bf16 dot, NORMAL + 16×16 SHUFFLE layouts (`rocm_aiter_mla_sparse.py`) | replaces the torch reference (per-request Python loop with `.item()`, not graph-capturable); test `tests/rocm_gfx90a/test_paged_mqa_logits_gfx90a.py` passes [V] (max err ~1e-5, top-k equal) |
| DeepSeek sparse MLA decode: gfx90a takes the split-K path (bf16 upcast + fused inverse RoPE) | the single-pass fallback ignored `inv_rope_positions` while the caller treated rows as rotated, giving wrong attention output on any non-gfx942/950 GPU |
| Engram lookup: software FP8 on gfx90a | it reports capability 9.0, which passed the `>= 8.9` hardware-FP8 check |
| `mistral_bf16_mxfp4_mxfp8_routed_experts` in ROCm's supported quantizations | the config check refused Mistral 5 |
| `TRITON_UNFUSED` (OAI `triton_kernels` W4A16) added to ROCm's MXFP4 priority list; it supports `CLAMPED_RELU2_NO_MUL` and non-gated activations | no MXFP4 MoE backend accepted Mistral's activation on ROCm |
| opt-in custom all-reduce on gfx90a (`VLLM_ROCM_GFX90A_CUSTOM_AR=1`) | RCCL all-reduce dominates decode (§5); under test |

Launch flags (in `serve_lumi.sh`):
- **Both models:** `VLLM_ROCM_USE_AITER=0`, `--safetensors-load-strategy prefetch` (vLLM skips prefetch when the checkpoint exceeds 90 % of free RAM, and mmap page faults on Lustre are very slow), `--no-enable-prefix-caching`, HIP graphs on (default `FULL_AND_PIECEWISE`).
- **Mistral:** `--kv-cache-dtype bfloat16`, `--limit-mm-per-prompt '{"image":0}'`.
- **DeepSeek:**
  - `--kv-cache-dtype fp8` (fp8_ds_mla; the only layout its sparse MLA supports).
  - `--engram-config '{"cpu_offload":true}'`.
  - `--enable-expert-parallel`: at TP8 every rank slices every expert out of the whole 475 GiB checkpoint, about 50 GB per rank in 2 h [V].

## 4. Results (2026-12-18)

**Mistral 5 Flash, 1 node, TP8 [V]**
- **Correctness:** answers are correct (Canberra, 37·43 = 1591, iterative Fibonacci, German translation, 3 h 35 min). The reasoning has Mistral's terse style.
- **Start time:** weights load in 466 s. HIP graph capture takes 88 s.

| mode | concurrency | decode tok/s per node |
|---|---|---|
| eager | 1 / 8 / 32 / 64 | 5.2 / 36 / 135 / 246 |
| HIP graphs | 1 | 24.5 |
| HIP graphs | ~100 (steady state) | ~1,020 |
| HIP graphs | 128 (steady state, 600-token generations) | **1,250–1,330** |

**DeepSeek V4.1 Flash:** the model constructs on gfx90a [V]. The first two runs stalled in weight loading (mmap and TP slicing, above). The EP run is pending; see §6.

## 5. Profile and what is next for speed

Mistral, decode, rank 0 (`prof_summary.py`):
- **RCCL all-reduce:** 130 per decode step, averaging 0.5–0.7 ms each including skew wait. That is 43–68 % of GPU time.
- **MXFP4 MoE** (`_matmul_NNT_bf16xbf16xmxfp4`): ~31 ms per step at batch ~90, about 870 GB/s of expert reads, which is reasonable.
- **CPU gaps:** at batch ~90 under the profiler the GPU was idle most of the window. The GDP (FLA) and indexer ops are graph split points in piecewise mode.

Next, in order:
1. **Custom all-reduce on gfx90a** (`ar_bench.py`: RCCL vs CustomAllreduce latency on 8 GCDs).
2. **Batch / KV:** batch 256 and an fp8 KV for Mistral (KV is replicated per rank because MQA has 1 KV head).
3. **DeepSeek EP run:** correctness, then throughput.
4. **MTP / DSpark speculative decoding** once 1–3 are done.
5. **MoE tiles for gfx90a** (`triton_kernels` opt flags; only gfx942 has pinned tiles).

## 6. Open items
- Push the `lumi-gfx90a` branch (e.g. to the OpenEuroLLM vllm fork) so `$B/src` has a provenance.
- DeepSeek on LUMI: first full load with EP, correctness, throughput.
- Wire the LUMI endpoints into `synthgen` (`teacher_mix`; one base URL per node). This needs a job array of `serve_lumi.sh` plus a generator job on LUMI that can reach the nodes.
- GPU budget: project_465002530 had 1.50M of 1.75M GPU-h used on 2026-12-18 (85.7 %), shared by OpenEuroLLM.
