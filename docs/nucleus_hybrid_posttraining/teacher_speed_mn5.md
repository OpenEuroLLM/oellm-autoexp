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

## 2026-12-15: measurement path fixed, first honest numbers in flight

Four defects kept the full-model numbers at zero; all are fixed:

1. **Bench client sent a `BatchEncoding`** (transformers 5 returns `return_dict` by default) → `TypeError` before
   the first request. Fixed in `bench_client.render()`.
2. **Wrong model name.** The server is started with `--served-model-name teacher`, and the client sent
   `"model": "policy"`; every request was answered `404 Not Found` and the level reported `0 tok/s, ttft 0.01 s`.
   The client now reads the name from `/v1/models`.
3. **Wrong endpoint.** The data generator speaks `/v1/chat/completions` (token-in-token-out); the bench used
   `/v1/completions`. The client now defaults to chat with `return_token_ids`.
4. **`--spec` / `--extra-args` were lost**: `backend.env` was declared in the Bash backend but never applied, so
   the first "speculative" arm was an exact duplicate of the baseline. `BashBackend.build_launch_command()` now
   exports `env` before the command (double-quoted: the sbatch template wraps the command in `bash -c '...'`).

Node state that matters: killed teacher runs leave `VLLM::Worker` processes pinning ~180 GB each. On 2026-12-15
the two nodes carried `Committed_AS 285 GB` against `CommitLimit 268 GB`; `pkill -9 -f VLLM::Worker` brought
`Committed_AS` down to 71 GB, and only then did the load succeed.

Start-up measured with the weights warm in the page cache: **1301 s** (cold: 2321 s) — 14 min of shard loading
(20.5 s/shard cold, 5.6 s/shard warm) plus the Engram host offload and graph capture.

Arms running (both on the four nodes reserved for data generation, `USE_EXCLUDED_NODES=1`):

| arm | flags | levels |
|---|---|---|
| baseline | the measured serve block | 8, 32, 64, 192 |
| spec | `SPEC=dspark5`, `--enable-prefix-caching --max-num-seqs 512` | 8, 32, 64, 192 |

Transfer: the JUPITER→MN5 route is the BSC data movers (`transfer1-4.bsc.es`). A 16-stream rsync reached
~5 MB/s and stalled on the last 101.5 GB shard; `hpctransfer.py` (present on both clusters) with
`--jobs 16 --split-size 4G` splits that shard into 42 parts over the four movers. Note the DTN refuses new
connections from JUPITER for a few minutes after a large burst of them.

### First full-model numbers (2026-12-15, DSv41-1017, DP8 x EP, 2 nodes / 8 H100, chat API, 512 tokens)

| concurrency | aggregate tok/s | per-request decode tok/s | TTFT |
|---:|---:|---:|---:|
| 8 | 392 | 49.9 | 0.20 s |
| 32 | 1,204 | 38.8 | 0.44 s |
| 64 | 2,102 | 33.6 | 0.36 s |
| 192 | **4,896** | 26.4 | 0.65 s |

- **612 tok/s per GPU** at C=192, still rising (the curve had not saturated), i.e. the server is not
  request-starved at the generator's concurrency.
- The measured serve block is unchanged: no speculative decoding, `--max-num-batched-tokens 4096`,
  `--gpu-memory-utilization 0.95`, Engram on host RAM.
- DSpark + prefix caching + `--max-num-seqs 512` does **not fit**: "No available memory for the cache blocks"
  (the 7.2 GB drafter plus 512 sequences of KV do not fit in the ~15 GB left per GPU). The re-run uses
  `--max-num-seqs 256` and drops prefix caching.
- Planning consequence for generation: 4,896 tok/s aggregate ≈ **17.6 M tokens/hour** per 2-node server;
  the earlier 5,000 tok/s estimate for two buffer nodes is confirmed.

### DSpark pays off (2026-12-15, DSv41-1017, same layout, 512 tokens)

| concurrency | baseline agg | **DSpark agg** | baseline dec/req | **DSpark dec/req** | accepted len |
|---:|---:|---:|---:|---:|---:|
| 8 | 392 | 307 | 49.9 | 42.4 | 3.75 |
| 32 | 1,204 | **1,503** | 38.8 | **66.3** | 3.35 |
| 64 | 2,102 | **2,911** | 33.6 | **64.5** | 3.13 |
| 192 | 4,896 | **6,304** | 26.4 | **49.4** | 3.30 |

- **+29 % aggregate, +87 % per-request decode at C=192**; the acceptance length (3.1-3.8) matches the 3.51 of
  the slice measurement, so the drafter generalises to the full model.
- Below C=8 speculation loses (draft overhead on an idle server), so keep concurrency high.
- Memory budget that fits (the earlier arms died on KV): `--gpu-memory-utilization 0.96
  --max-num-batched-tokens 2048 --max-num-seqs 128` with the 7.2 GB drafter. 0.98 fails ("free memory 61.13 GiB
  < 62.02 requested"), 512 sequences leave 0.08 GiB of KV.
- Recommended generation setting: **`SPEC=dspark5` with that budget, generator concurrency 128-192** →
  ≈ 6.3 M tokens/hour per 2-node server at C=192 (was 17.6 M/h baseline... measured 4,896 tok/s = 17.6 M/h; with
  DSpark 6,304 tok/s = **22.7 M tokens/hour**).

### DeepSeek-V4.1-Flash-1214 complete on MN5 (2026-12-15)

- 48/48 safetensors, shard 47 verified against HF's LFS object (`sha256 d2f2b00b…c7bf`, size 101,535,150,936).
- The earlier `hpctransfer` split parts were **not** slices of the file at their nominal offsets (part00000's
  head hash did not match offset 0), so they were discarded; the file was moved as 24 verified 4 GiB chunks and
  reassembled, and the whole-file sha256 matches.
- rsync to the BSC data movers is unusable for this: their login shell prints Lmod errors on stdout, which
  corrupts the rsync protocol ("0 bytes received"). A plain stdin pipe (`ssh host "cat > file"`) is immune and
  reaches ~530 MB/s aggregate with 16 streams.

### Start-up: measured phases and the knobs that change them (2026-12-15)

| phase | time | note |
|---|---|---|
| shard walk, cold cache, default loader | **12:07** | single stream, 19.9 s/shard (~126 MB/s) |
| shard walk, cold cache, multi-thread loader | **0:05-0:32** | `--model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 16}'` |
| Engram 203 GB -> pinned `/dev/shm` | ~100 s | measured 2.1 GB/s with `dd`; single writer per node |
| CUDA graphs (piecewise 53 + FULL 53 + replay 4 + dspark 49) | ~35 s | 15 s + 15 s + ~1 s + ~1 s |
| expert weights 296 GB FP4 | **~550 s** | the dominant cost: I/O bound, workers in `D` state at ~0.5 GB/s per node |
| `--warm-cache` (16 parallel `dd` streams first) | -130 s | 940 s -> 810 s total |

The floor is the read: 510 GB at the node's achievable bandwidth. Two knobs now exist for it:

- `VLLM_SAFETENSORS_PREFETCH_THREADS` / `VLLM_SAFETENSORS_PREFETCH_BLOCK_MB` (fork `1f37f41c`): the loader's only
  parallel reader was hard-coded to 8 threads x 16 MB; the DeepSeek serve blocks set **32 x 64 MB**.
- `pool_teacher.py --warm-cache`: 16 `dd` streams inside the container before the engine starts.

### Two DP-rendezvous failure modes (both hit on 2026-12-15)

```
OSError: [Errno 99] Cannot assign requested address
    the head hostname resolved to an address that node does not own (multi-homed as07r5b20)
    -> bind test; fall back to an address the node owns

DistStoreError: Timed out after 1801 s waiting for clients. 4/8 clients joined.
    the fallback picked an address the peer does not route to
    -> the DNS-resolved address stays the first choice and is only replaced when it cannot be bound
```

Both are covered by `tests/unit/traces/test_pool_teacher.py` (22 tests).

### Interface-check dependency bundle

The generation pipeline needs `nltk` (official instruction checkers) plus `emoji`, `langdetect`, `syllapy`,
`fasttext` and `nltk_data` in `posttrain_ifdeps/pylibs`. `nltk` was missing (every IF sample dropped with
`exception:ImportError`), and `regex` must be the **cp312** wheel: the cp311 build fails in the container's
Python 3.12 with `ImportError: cannot import name '_regex' … circular import`.

## Real-workload replay: serving DS-V4.1-Flash for the fleet's actual mix (2026-12-19)

The numbers above are synthetic: 12 short prompts, 512 output tokens, `ignore_eos`. The wave-1 fleet
([`synthgen_mn5.md`](synthgen_mn5.md) §8) sends something else: multi-turn chats, tool loops that re-send a growing
history every turn, long reasoning, user-simulator / writer / judge / designer calls. This section characterises that
workload from the probe records, names the serving knobs that matter for it, and sets up the A/B that measures them on
the first generation host.

### Workload per task group [V, from probe records]

`scripts/posttrain/traces/workload_trace.py profile` rebuilds every teacher request of 527 probe records (DS-V4.1-Flash,
the wave-1 tasks):
- the assistant turns are cut from the recorded conversations;
- the user-simulator and prompt-writer prompts are rebuilt with the real templates;
- designer and judge calls become count-matched fillers;
- the recorded resamples are repeated, so the completion tokens match the records' `usage` (ratio 0.8-1.03 per task
  and role, except bridge_spec 0.59: its dropped records carry no messages).

Prompts are rendered with the fork's own encoder (`vllm/tokenizers/deepseek_v41_encoding.py`) and the 1214
`tokenizer.json`. Prefix-cache hits are simulated with chained 64-token block hashes; prompt plus reply are cached
after each request, and the cache is infinite per DP engine.

| task (group) | requests / session | assistant turns p50 | prompt tok mean / p90 | output tok mean / p90 | prompt : output |
|---|---:|---:|---:|---:|---:|
| chat (g1) | 8.0 | 4 | 1,089 / 2,477 | 716 / 2,513 | 1.52 |
| bridge_spec (g1) | 2.9 | 1 | 222 / 427 | 1,607 / 5,293 | 0.14 |
| nothink_spec / if_spec (g1) | 2.0 / 1.9 | 1 | ~175 / ~400 | ~390 / ~950 | 0.45 |
| safety_edgy (g1) | 3.0 | 1 | 509 / 1,505 | 861 / 2,411 | 0.59 |
| pushback (g1) | 7.3 (resamples) | 5 | 197 / 281 | 2,923 / 4,018 | 0.07 |
| mtif_spec (g2) | 3.4 | 2 | 408 / 1,068 | 873 / 2,560 | 0.47 |
| sess_data (g2) | 15.9 | 14 | 7,223 / 16,202 | 628 / 1,207 | **11.5** |
| sess_repo (g2) | 13.4 | 15 | 11,582 / 22,817 | 1,482 / 2,198 | **7.8** |
| sess_web (g2) | 8.1 | 5 | 6,700 / 18,286 | 358 / 768 | **18.7** |
| sess_api / sess_recovery (g2) | 14.8 / 8.1 | 10 / 3 | 1,720 / 2,566 | 504 / 1,242 | 3.4 / 2.1 |

**g1 is decode-bound** (0.28 prompt tokens per output token). **g2 is prefill-heavy** (6.85 prompt tokens per output
token): the tool sessions re-send 7-12k tokens of history on every one of their ~15 turns. The fleet estimate in
synthgen_mn5.md §8.4 assumed a prefill factor of 1.2 for every server, so g2's real throughput is below that estimate
until this prefill is cached.

### Prefix sharing and where it can be cached

Share of all prompt tokens that a prefix cache could serve. Block 64; block 256 is within 0.01-0.1.

| group | routing | hit (all) | within session | across items of a task | across tasks | computed prefill per output token |
|---|---|---:|---:|---:|---:|---:|
| g1 | least-loaded DP8 (**wave 1**) | 0.10 | 0.10 | 0 | 0 | 0.25 |
| g1 | session affinity DP8 | 0.40 | 0.40 | 0 | 0 | 0.17 |
| g2 | least-loaded DP8 (**wave 1**) | 0.49 | 0.42 | 0.04 | 0.04 | **3.47** |
| g2 | session affinity DP8 | 0.88 | 0.84 | 0.01 | 0.02 | **0.86** |
| g2 | one cache (upper bound) | 0.88 | 0.80 | 0.04 | 0.03 | 0.84 |

- **Within-session reuse is the only sizeable kind.** Prefixes shared across items are small:
  - writer templates have ~15 tokens before the persona, below one block;
  - the user simulator's system prompt is item-specific after ~25 tokens;
  - only sess_data shares its system prompt and tool schemas across items, 11 % of its prompt tokens.
- **Reasoning is dropped from history.** DeepSeek's template drops earlier reasoning in thinking chats without tools
  (`_drop_thinking_messages`). A new chat turn therefore hits only up to the previous assistant turn. Tool sessions
  keep their reasoning (`drop_thinking` is off when tools are present), so the whole history hits.
- **DP routing is load-only, so most of the reuse is lost today.** A fork read-through ([V]):
  - The one API server fronts 8 DP engines (`DPLBAsyncMPClient`, `vllm/v1/engine/core_client.py:1642-1697`).
  - It sends every request to the engine with the lowest `waiting + running` score. Nothing considers prefix, session
    or `user`.
  - The engines' prefix caches are separate. A turn reaches the engine that holds its history only by chance; the
    simulation gives 49 % of g2's prompt tokens instead of 88 %.
  - The front end honours **`X-data-parallel-rank`** on `/v1/chat/completions`
    (`entrypoints/openai/chat_completion/serving.py:327`, read in `generate/base/serving.py:220-232`, validated
    against the DP size). Megatron's RL client uses the same header (`megatron/rl/inference/vllm_remote.py`): a
    blake2b hash of the key picks the slot, with a least-loaded fallback above a slack of 16.
- **Prefix caching is already on in wave 1.** `enable_prefix_caching` defaults to the model's
  `is_prefix_caching_supported`, which is True for DSv4.1 (`engine/arg_utils.py:3021`). Nothing turns it off for this
  model on CUDA. The sliding-window KV stays out of the cache, and its last window is recomputed after a hit
  (`cache.swa_bounded_replay`, needs `VLLM_USE_V2_MODEL_RUNNER=1`, which is set). The 12-15 note above ("dropped prefix
  caching") only removed the explicit flag.
- **FP8 KV is not an arm.** `--kv-cache-dtype fp8` is already in the serve args, and the fork rewrites both `auto` and
  `fp8` into the model's packed `fp8_ds_mla` layout on Hopper (584 B per token, `models/deepseek_v41/attention.py:150-171`).
- `--max-num-seqs` and `--max-num-batched-tokens` apply **per DP engine**. The fleet's 384 client slots are ~48 per
  engine, far below `--max-num-seqs 128`, so the binding limits are KV room and the per-step token budget, not the
  sequence cap.

### The change: DP session affinity in our client (opt-in)

- **`OpenAIClient`.** When `$OELLM_DP_AFFINITY_RANKS` > 1 (or `dp_ranks=`), `oellm_autoexp/traces/client.py` sends
  `X-data-parallel-rank` on every chat request:
  - the rank is `blake2b(key) % 8`;
  - the key is the first system message plus the first non-system message, which stays the same for every turn of one
    conversation;
  - it falls back to this client's least-loaded rank when the preferred rank has 16 more requests in flight.
  - The pi proxy (`pi_harness.py`) routes the same way.
  - It is off by default; never set it for a server without DP.
- **Serve profiles.** `teachers.yaml` `serve.profiles` carries `args`, `env` and `client_env`. They are applied by
  `pool_teacher.py --profile` and `synthgen_run.py --serve-profile`. A profile's args replace the DSpark-budget
  defaults; explicit `--extra-args` replace the profile's.
  - **`gen2`**: affinity for every client (`OELLM_DP_AFFINITY_RANKS=8`), `--enable-prefix-caching` pinned on,
    `--enable-prompt-tokens-details` (records' usage gets `cached_tokens`, so a fleet's hit rate is visible per record),
    and the wave-1 budget unchanged.
  - **`gen2_mnbt4096`**: `gen2` plus `--max-num-batched-tokens 4096`.
- Tests: `tests/unit/traces/test_serve_opt.py`.

### The A/B (enqueued 2026-12-19; runs at the start of the next e264 host)

Pool runs `mn5-pool-e264.0656` (`gen2`) and `mn5-pool-e264.0654` (`gen2_mnbt4096`), enqueued 05:59 from
`autoexp_srvopt1` (SYNC_STAMP `edc7e3ce`). Enqueue log: `$R/monitor_logs/srvopt1_replay_enqueue.log`.

`config/experiments/korbi/posttrain/teacher_bench_ds41flash_replay_mn5.yaml`:
- two 2-node runs, `yield_only` on healthy nodes, priority 6 (placed before the fleet's 5), ≤ 2 h, snapshot
  `autoexp_srvopt1`;
- the server is exactly the fleet's: fork, DP8 x EP, DSpark 5, Engram across DP, warm cache;
- `bench_client.py --replay replay_v1.jsonl` (`scripts/posttrain/infer/replay_bench.py`) replays the recorded
  sessions as the fleet runs them: 384 slots split over the tasks by the wave-1 weights, the requests of a session in
  order, `max_tokens` = the recorded reply and `ignore_eos`, so every arm does identical work;
- each arm runs 90 s of warm-up, then 330 s measured from the server's `/metrics` counters summed over the 8 engines.

| run | server | client arms |
|---|---|---|
| `gen2` | profile gen2, `--max-num-batched-tokens 2048` (= the wave-1 server + explicit flags) | g2: `lb` (= wave 1), `aff`, `off` (unique `cache_salt` per request = no reuse); g1: `lb`, `aff`; `aff@768` for g2 and g1 |
| `gen2_mnbt4096` | profile gen2_mnbt4096 | g2 / g1 `aff`, `aff@768`; g2 `lb` |

Per arm the run records:
- output, prompt and computed-prefill tok/s;
- prefix hit rate;
- DSpark mean acceptance and acceptance per position, which gives the k = 3 / 5 / 7 decision on long reasoning without
  a reload;
- KV usage, running / waiting requests, preemptions and TTFT;
- output tok/s per task.

Results go to `/gpfs/scratch/ehpc533/hybrid_nucleus/traces/serve_opt/<srv>/replay_<srv>.bench.json`.

Expected [est.], to be replaced by the measurement:
- **g2**: affinity cuts computed prefill from 3.5 to 0.9 tokens per output token. At 4-8k prefill tok/s per H100
  against the measured ~790 decode tok/s per H100, that is **+20-40 % g2 output tok/s**.
- **g1**: ≤ +3 %.
- **Fleet**: +10-20 % with the same nodes.
- `@768` helps only if KV room allows; the C = 192 curve was still rising.
- `mnbt4096` helps only where prefill still dominates, i.e. the `lb` arm.

**Before / after** (fill in from the bench json):

| group | wave 1 (`lb`, mnbt 2048) | gen2 (`aff`) | gen2 `aff@768` | gen2_mnbt4096 `aff` | prefill-off reference (`off`) |
|---|---|---|---|---|---|
| g1 output tok/s | pending | pending | pending | pending | - |
| g2 output tok/s | pending | pending | pending | pending | pending |

Not covered by the trace: levels / longctx / identity (g1, 5.5 of 77.6 weight) and tool_env / tool_fc_* / tool_pi (g2,
10.2 of 89.9; the session families are their closest stand-in). The replay has no tool latency between turns, so LRU
eviction pressure on a session's history is somewhat lower than in the fleet.

How to rebuild the trace (workstation; the tokenizer files come from `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa`):

```bash
python scripts/posttrain/traces/workload_trace.py profile --tokenizer <dir with tokenizer.json> --out profile.json
python scripts/posttrain/traces/workload_trace.py export  --tokenizer <dir> --out replay_v1.jsonl   # 527 sessions, 9.5 MB
# MN5 copy: /gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_bench/replay_v1.jsonl
```

JUPITER was not used. The DS serve env is the x86 fork venv (`setup_vllm_uv.sh`) with no aarch64 build for the GH200
nodes, the login needs a TOTP window, and the existing testbed hosts belong to the recall-surgery work. The first MN5
generation host gives the same hardware as the fleet.
