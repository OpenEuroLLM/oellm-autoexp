# Teacher speed on MN5: what blocks it, measured (2026-12-14)

Companion to [`teacher_serving.md`](teacher_serving.md) and [`deepinfer_hopper.md`](deepinfer_hopper.md). Everything
below was measured on the buffer nodes of `mn5_pool_e264` (main run 256 nodes + 8 buffer). The goal was the first
full-model speed numbers for all four teachers and then a heavy optimisation pass; the numbers are **not yet in
hand**, and this note records exactly what failed so the next attempt starts from facts.

## 1. Hardware and model constraints, measured

| constraint | measurement | consequence |
|---|---|---|
| node host memory | 503 GiB total, `CommitLimit` 255 GiB, 72 GiB already committed, `overcommit_memory=0` | ~183 GiB of commit headroom per node |
| Engram tables | 2 layers, `23.60 GiB per rank per layer` = **47.2 GiB per rank** | with 4 ranks per node that is **~189 GB per node** |
| Engram sharding | the 0.35 engine shards over the node-local DP group only and replicates across nodes | adding nodes does **not** reduce the per-node footprint |
| DP12 on 3 nodes | still `23.60 GiB per rank`, 23 offload lines | same 189 GB/node → `oom_kill` (14:38) |
| fork `embedding_across_dp` | shards over TP x all DP ranks (~24 GiB per rank) | ~96 GB/node on 2 nodes, but the GPU side is then tight |
| DS on 2 nodes, fork | `expandable_segments: memory mapping failed with OOM on device 2` (14:32) | 37 GB FP4 experts + 10.5 GB dense leaves no room |
| PP over NCCL | MiniMax TP4xPP2 loaded all 48 shards, then **no output for 23 min**; env reports `PP copy engines are not usable: no IMEX channel` | TP x PP hangs on MN5; DP x EP is the only multi-node layout |
| DP store | `c10::DistNetworkError` in the TCPStore on both DeepSeek (12:46) and MiniMax (15:0x, with the head's resolved IP too) | DP engine groups across nodes are not stable in the 0.35 env |
| GLM DP16 on 4 nodes | `torch.OutOfMemoryError: tried to allocate 1.77 GiB` at load | 704 GB needs ≥ 5-6 nodes (≥ 20-24 GPUs) |
| run lifetime | several bench runs were `Terminated` after ~25 min (15:14), no preempt/cancel in the pool's request log | a cold DeepSeek load (~17 min) + init (~5 min) barely fits |

## 2. What did work

- **DeepSeek-V4.1-Flash served twice**: `server up after 700 s` (0.35 engine, DP8, 12:45) and
  `server up after 1831 s` (fork, DP8, 14:43), with `Memory after warmup: 9.22 GiB free, 1.63 GiB kept for
  activations` at `--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096`. The Engram fix
  (`dp_shared_memory: false`) and the KV fix both hold.
- **MiniMax loaded** (48 shards in 2:24) and started its engines.
- All four teacher checkpoints are on MN5 and verified (DS 510.3 GB, MiniMax 236 GB, GLM 704 GB, Kimi 1.50 TB).

## 3. Fixes that came out of this (committed)

| commit | fix |
|---|---|
| `931d9a90` | `dp_shared_memory: false` (node-local Engram sharding instead of one shared pinned buffer) |
| `7844cd71` | `--gpu-memory-utilization 0.95 --max-num-batched-tokens 4096` (KV cache got nothing) |
| `63c9f6f4` | `--no-numa-bind` (0.35 NUMA assert inside the uv venv) |
| `0ad1ce3a`, `dacf533a` | interpreter named inside the container script, not passed as argv |
| `674cbe8d` | four bash scripts → `pool_teacher.py` (serve / bench / generate), argv-only |
| `1f7038e0` | bench client runs in the container (transformers) |
| `2b9c8d06` | an override replaces a flag instead of duplicating it |
| `55ca7bea` | DP rendezvous uses the head's resolved IP |

## 4. Next attempts, in order

1. **DeepSeek, fork, DP8 on 2 nodes, warmed page cache.** It served once; the only reason the bench did not run
   was the missing `transformers` in the host python, which is fixed. Warm both nodes first (`cat` the shards) so
   the load fits the ~25 min window.
2. **MiniMax on DP4 x EP inside ONE node** (4 GPUs, 236 GB → 59 GB/GPU): no cross-node store at all. It may fail
   on KV room; if so, `--max-model-len 8192` for the benchmark only.
3. **GLM on 8 nodes (DP32)**: 22 GB of weights per GPU; the buffer must be otherwise idle.
4. **Kimi on 8 nodes (DP32)**: 48.7 GB per GPU; longest load (1.56 TB).
5. Only then the optimisation sweep: `SPEC=dspark5` vs none on the working DeepSeek layout, then
   `--max-num-seqs`, `--max-num-batched-tokens`, prefix caching.
