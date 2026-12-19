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

## 4. Results (2026-12-18/19)

**Mistral 5 Flash, 1 node, TP8 [V]**
- **Correctness:** answers are correct (Canberra, 37·43 = 1591, iterative Fibonacci, German translation, 3 h 35 min). The reasoning has Mistral's terse style.
- **Start time:** weights load in ~230 s with the squashfs env and warm caches (466 s cold). Engine init takes ~4 min (Inductor + graph capture).

| config | c=1 | c=32 | c=128 end to end | c=128 steady (engine log) |
|---|---|---|---|---|
| eager | 5.2 | – | – | – |
| HIP graphs (FULL_AND_PIECEWISE), default MoE tiles | 26.0 | 414 | 930 | 1,344 |
| + MTP3 (mode 0, FULL_DECODE_ONLY) | 31.7 | 344 | – (c=64: 417) | – |
| + gfx90a MoE tiles (16×64×256 up to 4096 rows) | **34.3** | **451** | **977** | **1,433–1,446** |

- **MTP3:** mean acceptance length 1.77 (draft acceptance 25 %) on random-temperature stories. It helps only at concurrency 1 and loses at batch ≥ 32, so it stays off for bulk generation. It may be worth revisiting for low-concurrency agentic sessions.
- **API server:** the Mistral detokenizer (tekken, slow incremental path) saturates one core at ~1.4k tok/s. That throttles request intake (~3 new requests/s) and streaming. `serve_lumi.sh` now passes `--api-server-count 4` for Mistral [not yet measured].
- **CPU vs GPU:** at c=128 the engine core waits on the GPU 84 % of the time (py-spy), so the engine is GPU-bound in steady state.

**DeepSeek V4.1 Flash 1214, 1 node, TP8 + EP [V]**
- **Load time:** 305–340 s with `--enable-expert-parallel` + `VLLM_SAFETENSORS_PREFETCH_WINDOW=2`. Without them: 1,815 s (EP only), and TP-sliced experts over mmap did not finish in 2 h.
- **Memory:** 37.1 GiB weights per GCD. With `--max-num-batched-tokens 1024 --max-num-seqs 64 --gpu-memory-utilization 0.95`: 19.5 GiB KV per GCD = 5.86M tokens (compressed CSA2 cache).
- **Correctness:** correct answers (Canberra, 1591, Fibonacci with docstring, German translation, 3 h 35 min) with normal DeepSeek reasoning.
- **Throughput (decode-heavy bench, 768 output tokens, no thinking):**

| config | c=1 | c=16 | c=64 | c=128 |
|---|---|---|---|---|
| HIP graphs, torch mHC fallback | 12.5 | 162 | 420 | 610 |
| + fused Triton mHC pre (`mhc_pre_delayed_triton`) | **22.3** | **273** | **587** | **792** |

  - **Profile before the mHC kernel** (c=64, per step, GPU busy 72 %): MXFP4 MoE 40 ms, RCCL 19 ms, ~3,400 tiny torch elementwise/reduce kernels ≈ 42 ms (the mHC Sinkhorn reference, 80 calls/step), hipBLASLt GEMMs ~23 ms, sparse MLA decode 10.5 ms.
  - **Kernel check:** the fused kernel matches the torch reference (gates to 2e-7, layer input to 1 bf16 ulp) at 0.18 vs 1.06 ms per call.
- **Batch scaling (engine steady-state decode, `--max-num-seqs` = running requests, 1024 batched tokens):** 128 → ~790 tok/s, 256 → **~1,050 tok/s**, 512 → **~1,230 tok/s** per node. KV capacity (5.9M tokens) is not the limit. Per request: 6.2 / 4.1 / 2.4 tok/s.
- **Realistic thinking soak** (64 concurrent, `reasoning_effort` 60, 12 math / code / essay prompts, 15 min, `soak.py`): 503 completions, 0 errors, 474 tok/s average including the drain. Median reasoning 1.5k characters, median answer 2.1k; 2 of 503 hit the 8k cap. About **1,600 such samples per node-hour** at 64 concurrency, more at 256–512.
- **DSpark (5 drafts): blocked by host RAM.** Each worker grows from ~27 GB to ~62 GB RSS once the drafter is loaded (8 × 62 ≈ 500 GB of the node's 503 GB). Graph capture then hits a host OOM (reproduced twice). Not caused by the draft layers' Engram: they get no Engram layout. Open.
- **OOM at larger prefill chunks:** `--max-num-batched-tokens 4096` OOMs in the warmup profile run. ~22 GB per GCD appears outside PyTorch's allocator at the first MoE layer of the profile forward. It is **not RCCL**: two communicators plus an all-gather cost 0.85 GiB, measured with `rccl_mem.py`. The cause is open. Prefill chunks of 1024 are fine for data generation.

## 5. Profile and what is next for speed

Mistral, decode, rank 0 (`prof_summary.py`):
- **RCCL all-reduce:** 130 per step, 0.5–0.7 ms each in the server, including skew wait. In isolation RCCL needs 50–140 µs for 8 KiB–1 MiB (`ar_bench.py`), so most of that is rank skew, not RCCL. vLLM's custom all-reduce faults on gfx90a (memory access fault in IPC buffers); left off.
- **MXFP4 MoE:** about 1/3 of GPU time per step (≈870 GB/s of expert reads). Pinned decode tiles fixed part of it (+7 % steady state).
- **Graph modes:** FULL decode graphs are used (25 sizes captured); piecewise graphs cover mixed batches.

Kernels added for gfx90a (all in the `lumi-gfx90a` branch, tests under `tests/rocm_gfx90a/`):

| kernel | result |
|---|---|
| paged indexer logits (decode, NORMAL + SHUFFLE layouts) | matches torch to ~1e-5, graph-safe |
| prefill indexer logits (bf16 dot, per-head accumulation, causal window skip) | 4–11× faster than torch, no [H, M, N] intermediate |
| torch prefill fallback | head-chunked |

Next, in order:
1. DSpark host-memory growth (+35 GB per worker), then DSpark at low/mid batch (1.4–1.5× on H100 in deepinfer_hopper.md).
2. Mistral `--api-server-count 4` + batch 256 (the API server saturated one core at ~1.4k tok/s).
3. DeepSeek's remaining per-step costs after the mHC fix: MoE ~40 ms, RCCL ~19 ms, hipBLASLt GEMMs ~23 ms (some fp32) at c=64.
4. The 22 GB non-PyTorch allocation at large prefill chunks (DeepSeek, `--max-num-batched-tokens 4096`).

**Recommended data-generation settings (one server per node):**
- **DeepSeek:** `HOLD=0 SQFS=1 UTIL=0.95 MAXBT=1024 MAXSEQS=256` (or 512 for pure throughput) with `VLLM_SAFETENSORS_PREFETCH_WINDOW=2`; ~1.0–1.2k tok/s per node.
- **Mistral:** `SQFS=1 MAXSEQS=128` (default MoE tiles now tuned); ~1.4k tok/s per node.
- Startup to first request is about 10–15 min, including weight load and warmup.

**Operational notes**
- `serve_lumi.sh HOLD=1` keeps the allocation. Write extra args to `$B/ctl/<jobid>.args` (and env to `.env`), then `touch $B/ctl/<jobid>.restart`; the server process group is killed and restarted with them.
- dev-g allows only one job per user, so iterate inside a HOLD job.
- `sbatch --export` splits on commas: pass lists as `1:16:64`.

## 6. Open items
- Push the `lumi-gfx90a` branch (e.g. to the OpenEuroLLM vllm fork) so `$B/src` has a provenance.
- DeepSeek on LUMI: first full load with EP, correctness, throughput.
- Wire the LUMI endpoints into `synthgen` (`teacher_mix`; one base URL per node). This needs a job array of `serve_lumi.sh` plus a generator job on LUMI that can reach the nodes.
- GPU budget: project_465002530 had 1.50M of 1.75M GPU-h used on 2026-12-18 (85.7 %), shared by OpenEuroLLM.

## 7. LUMI generation fleet (from 2026-12-19)

Scope (generation coordinator, session oellm-autoexp-hybrid-01; user decision 2026-12-19):
- DS-V4.1-Flash generation of tasks **not** owned by MN5 wave 1. Mistral 5 Flash is dropped (licence).
- Every generator class that can run here is smoke-tested on LUMI with a separate `out_smoke/` root, and validity / kept-rate are compared with the MN5 probes.
- Budget: **up to 40k GPU-h** on project_465002530.

**Pieces:**

| piece | where |
|---|---|
| repo snapshot (oellm_autoexp, scripts, config; `SYNC_STAMP`) | `$B/repo` |
| generator venv (no torch; compoconf, hydra-fast 0.1.2, httpx, openai, fasttext-predict, transformers) | `$B/env/gen` |
| item pools (`_items_cool2t`, without `_work`) | `$B/data/_items_cool2t` (rsync from MN5 via transfer1.bsc.es) |
| IF dependencies (lid.176, nltk, pylibs) | `$B/deps/posttrain_ifdeps` |
| outputs: production / smoke | `$B/out/<plan stem>/<task>/shards/S<k>/` / `$B/out_smoke/...` |
| launcher | `scripts/korbi/lumi/synthgen_lumi.sh` |
| ownership | `config/posttrain/synthgen/placement.yaml` |

**Launcher:**
- One LUMI-G node per array element.
- The element starts `serve_lumi.sh ds41` in the background, waits for `/v1/models`, then runs `synthgen_run.py --plan <LUMI copy> --part S<k> --tasks … --url http://localhost:8400 --no-guard`. Segments run until the allocation end minus 10 min; outputs are append-only and resumable.
- The LUMI copy of the plan rewrites only `_vars.items` and `out_root`.
- `MODE=prod` refuses any task × part that `placement.yaml` does not place on lumi.
- Runners: `synth` only. `synth_container` / `tool` need the MN5 training image (code execution in bwrap), so prob_code / prob_tool / the tool families are not placed here yet.

**Placement rule:**
- A task × shard is generated at exactly one site.
- Production on LUMI only for tasks placed in `placement.yaml`; currently `prob_math` (all shards).
- Tasks MN5 wave 1 owns are smoke-tested only (`MODE=smoke`, `out_smoke/`, never merged).

**Sync to MN5:** finished shard outputs go to the plan's MN5 `out_root` (`/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth_cool2t_v1/<task>/shards/S<k>/`). [to build: periodic rsync from LUMI through the BSC movers]

### 7.1 GPU-h ledger (cap 40,000)
Counted as allocated MI250 GCDs × elapsed, from `sacct` (8 per node-hour). This is an upper bound: LUMI may bill a full node at fewer GPU-h. Totals:

| date | item | GCD-h | cumulative |
|---|---|---|---|
| 2026-12-18/19 | bring-up + optimisation (build, smoke, profiles, benches; all jobs since 12-18) | 169 | 169 |
