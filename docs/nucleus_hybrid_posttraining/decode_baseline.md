# Decode baseline (84B ambitious, vLLM fork) and the "unseeded T=1 is slower" question

Written 2026-12-11. Scope:
- the user's tuned decode settings, made the serving defaults;
- a re-measurement on the MN5 login node's 4 H100;
- the sampling-speed question from [`prefix_caching.md`](prefix_caching.md).

Related: [`inference_speed.md`](inference_speed.md) (capacity, offload, speculative decoding) and
[`drafter.md`](drafter.md) (MTP / DFlash drafters).

## 1. What is in the defaults now

These are the user's settings. The UVA Engram path, the Triton decode / mHC / fusion kernels, the w8a16 MoE path and
the NaN-safe router were already in vllm `3ea38e4faf` and FLA `complex-kda@8ebf36f0d68a`.

| setting | where | note |
|---|---|---|
| `OELLM_MOE_FP8=w8a16`, `OELLM_MOE_FP8_DIRECT=1` | `scripts/posttrain/rl/vllm_server.sh` (new), `scripts/posttrain/evals/serve_vllm.sh` (already) | Confirmed to be "the w8a16 MoE path": the routed experts stay E4M3 on the GPU and the fused-MoE Triton kernel dequantizes each tile (`_FP8_W8A16` table in `fused_moe.py`). It dequantizes to exactly the bf16 weights of the default load path. It is a no-op for a bf16 export (`expert_weight_dtype != fp8`). An fp8 export already needs fp8 refits (`rl_vllm_expert_dtype fp8`); `_refit_fp8` writes them in place. |
| `OELLM_ENGRAM_TABLES=uva` | both (already) | |
| `OELLM_DECODE_GRAPHS=0` | both | The model's own decode graphs are off; vLLM's graphs replace them. |
| `--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":1024}'` | both | `RL_VLLM_COMPILATION` / `VLLM_COMPILATION` override it (`none` drops it in serve_vllm.sh). |
| `--max-num-seqs 1024` | both | `RL_VLLM_MAX_NUM_SEQS` / `VLLM_MAX_NUM_SEQS` override it. |
| tuned fused-MoE tile configs | vllm `17d3ae2295` | See §1.1. |

- **FLA:** `flash-linear-attention` is at `8776566`, which contains `8ebf36f0d68a` (`git merge-base --is-ancestor`).
  The MN5 runtime takes FLA from the snapshot (`$PWD/flash-linear-attention` in `setup_vllm_uv.sh`), so it is the
  same commit.
- **The LLM class** (lm-eval / FLAG evals): `OELLM_VLLM_CUDAGRAPH=full_decode` still gives FULL_DECODE_ONLY with
  vLLM's default capture sizes, and those callers set their own `max_num_seqs`. Unchanged.

### 1.1 Which tile config file the w8a16 path reads

`try_get_optimal_moe_config` builds the file name from the **local** expert stack `w2.size()` and dtype `None`.
The w8a16 path keys on the weight dtype and has no dtype string. The result is
`E=<local experts>,N=768,device_name=NVIDIA_H100.json`.

- **DP4 x EP4 (RL server, eval server):** E = 90. The 84B server log confirms this: "Using configuration from
  .../E=90,N=768,device_name=NVIDIA_H100.json".
- **One GPU holding all 360 experts** (the 18-layer slice, or a layout without EP): E = 360. No file existed for this
  case, so vLLM fell back to its default config.

`scripts/posttrain/infer/moe_tile_bench.py` times the kernel at the 84B shapes on alogin2: fp8 experts with 1x128
scales, top 5, h = 2048. Each point is CUDA graphs of 20 calls, median of 5.

| M (tokens into the MoE) | E=360: vLLM default | E=360: best | E=360 tile used (M16 N128 K128) | E=90 old file | E=90 new |
|---:|---:|---:|---:|---:|---:|
| 16 | 273 us | 264 us | 264 us | 93 us | 93 us |
| 128 | 1446 us | 1013 us | 1019 us | 274 us | 274 us |
| 256 | 1622 us | 1175 us | 1179 us | 340 us | **329 us** |
| 1024 | 1927 us | 1301 us | 1310 us | 381 us | 381 us |
| 2048 | 2012 us | 1384 us | 1384 us | — | — |

- **E=360:** the new file uses BLOCK_SIZE_M = 16, N = 128, K = 128 (8 warps, 3 stages) from M = 24 up; that is the
  user's tile. It is within 1 % of the best candidate at every M and 1.38-1.48x faster than the default at
  M ≥ 128. On the slice, decode at 128 requests went from 10.38 ms/step (inference_speed.md §F.4) to
  **8.56 ms/step** (§3 below, same prompts): −18 %. This matches the user's +21.6 % at C = 256.
- **E=90:** the existing file was already within 0-3 % of the best candidate. Bucket 256 now uses the same tile (+3 %).
  At EP4 the kernel is weight-bandwidth-bound: about 70 % of peak at M = 1024.

## 2. The 84B on the login node (alogin2, 4 H100 64 GB, no Slurm)

`scripts/posttrain/infer/login_decode_84b.sh <export> <out> 1,256,1024 256` runs one `vllm_server.sh` server
(DP4 x EP4, the defaults above) and `bench_client.py`. The client sends C streaming requests at once, with ~200-400
token chat prompts, 256 new tokens each, temperature 1, ignore_eos, logprobs 0 and no seed. The export is
`ambitious_v4b_fork_bg_fp8_105000`: 232 GB in 107 shards, of which 2 x 79.8 GB are Engram tables.

**Working inside the 300 s CPU limit per process:**
- An engine worker that stages an 80 GB Engram table into /dev/shm and also does the page-cache prefetch reaches
  ~290 s CPU before the first request. In the first attempt DP2 hit 293 s.
- `stage_uva_tables.py` now stages the tables in processes of their own. `vllm_server.sh` keeps them with
  `OELLM_ENGRAM_UVA_KEEP=1`.
- After that, every worker was at ~103 s CPU when ready and ~120 s after the three levels.
- Timings: engine up 320 s after the server start, plus 95 s of table staging.
- The capture list is 25 sizes up to 1024. C = 1 / 256 / 1024 give 1 / 64 / 256 rows per DP rank, all of which are
  in the list.
- Prefix caching is off for the benchmark (the bench prompts repeat).
- The tables are removed afterwards: 160 GB of a shared login node.

| run | C = 1 per-request decode | C = 256 aggregate (per request) | C = 1024 aggregate (per request) |
|---|---:|---:|---:|
| **user (reported)** | **138.8 tok/s** | — (+21.6 % from the tile) | **14,284 tok/s** |
| d84_2: vllm_server.sh defaults | 91.0 | 5,794 (25.9) | 6,447 (6.9) |
| d84_3: + serve_vllm.sh's switches (`OELLM_DECODE_KERNELS_OFF=mhc_split,mhc_coeffs`, `OELLM_CKDA_SPLIT=1`) | 87.7 | 5,722 (25.7) | 6,484 (6.9) |
| d84_1: seeded requests (per-request generators), C = 1 only | 90.9 | — | — |
| d84_tp4: one engine, TP4 x EP4 (`RL_VLLM_DP=1`, `--tensor-parallel-size 4 --enable-expert-parallel`) | 107.9 | 4,959 (23.8) | 5,466 (7.0) |

"Aggregate" is all generated tokens over the wall time of the level, prefill included. "Per request" is tokens
after the first over the time after the first token.

**The measured numbers are 0.65x (C = 1) and 0.45x (C = 1024) of the user's** with DP4 x EP4. TP4 x EP4 is better at
C = 1 (108 tok/s: attention / CKDA / head split over 4 GPUs) and worse at high concurrency (one scheduler for 1024
requests; ttft 9 s at C = 1024). What was ruled out:
- the serve_vllm.sh model switches (d84_3);
- the layout (d84_tp4 does not reach the user's numbers either);
- seeding (d84_1 vs d84_2);
- host load: the login node was at load 7 on 160 cores;
- CPU throttling of the engine processes: none were killed, and the workers ended at ~120 s CPU;
- the tile config: the E=90 file was in use.

At C = 1024 the decode step is ~145 ms for 256 rows per GPU. The bandwidth model of inference_speed.md §A.2 predicts
about 60-70 ms: experts 20 GB, CKDA state 2 x 11 GB, replicated weights 4 GB. That is what the user's 14,284 tok/s
implies (72 ms per step).

The gap is therefore in this setup, not in the settings:
- the user's E = 360 tile file only matters for a layout where one GPU holds all experts;
- the user's measurement layout, tool and prompt lengths are not known here;
- login-node vs compute-node GPUs are not compared.

**Open (decision / next run):** run the same `login_decode_84b.sh` (or `bench_rollout_84b.sh`) on a compute node. That
separates the node from the settings (see §4). DP4 x EP4 stays the RL default: it is better from C = 256 on.

## 3. Unseeded temperature-1 decode is not slower: the earlier 11.0 vs 6.8 ms was identical samples

The setup is the slice (18 real layers, all 360 fp8 experts on one GPU) with `profile_decode.py --mode timing`:
B = 128 requests, 1024-token random prompts, 128 decode steps, temperature 1 with logprobs (as RL samples), CUDA
graphs. All arms ran in one engine, back to back.

| prompts | unseeded (RL) | one seed for all requests | seed i per request |
|---|---:|---:|---:|
| 128 distinct | **8.56 ms/step** | 8.62 | 8.77 |
| 16 prompts x 8 (GRPO groups) | **8.74** | **7.20** | 8.85 |

**Root cause: not the sampler.** With one shared seed, the 8 copies of a GRPO prompt sample *the same tokens*. Every
step then has only 16 distinct tokens instead of 128, so the MoE touches far fewer experts and the Engram layers
fewer rows. That is what made the "seeded" arm fast in `prefix_ckpt_check.py`: GRPO rounds of n samples per prompt,
all with `seed=0`. With distinct prompts, or with a different seed per request, seeded and unseeded cost the same.

The sampler path at RL's settings:
- top_p = 1.0 / top_k = -1 means no top-k/top-p, so `TopKTopPSampler` takes `forward_native`: softmax plus an
  exponential race (`random_sample`).
- FlashInfer is not used: it is only used with top-k/top-p and without generators.
- Logprobs are a log_softmax over the 262k vocabulary.
- Per-request generators add one small kernel per seeded request: +2.5 % at 128 requests.

**There is nothing to fix in the sampler.** Comparisons must not use one shared seed for a GRPO group; use unseeded
or per-request seeds. RL rollouts are unseeded, i.e. the 8.56-8.74 ms rows.

## 4. Open items

1. **The 2x gap to the user's numbers** (§2). Both layouts were measured on the login node. One compute-node run of
   `login_decode_84b.sh` would settle whether it is the node. That needs an `acc_interactive` / `acc_debug`
   submission, which was not made: there was no authorization in this task. If the user's numbers came from a
   different tool, prompt length or layout, their command line would settle it at once.
2. `max_cudagraph_capture_size 1024` captures 83 sizes per rank, about 3x the CPU time of the 25-size list
   `login_decode_84b.sh` uses (~10 s here). That is harmless on a compute node and a CPU-time risk on a login node.
