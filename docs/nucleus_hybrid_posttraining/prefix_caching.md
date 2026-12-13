# Prefix caching for oellm_ambitious (CKDA + Engram)

Status 2026-12-10. The vLLM fork's prefix caching for the 84B ambitious model: what it checkpoints, whether a hit
is exact, what it saves on the RL request patterns, and the defaults. Tools: `scripts/posttrain/infer/prefix_ckpt_check.py`
and the regression wrapper `scripts/posttrain/infer/login_pcache_check.sh`.

## Summary

| Question | Answer |
|---|---|
| Does a hit restore the right state? | **Yes.** On the tiny export, a resend served from the cache is **bit-identical** to the cold run (fp32), with and without `ngram_gpu` speculative decoding. A continuation that resumes from a decode-time checkpoint matches the original decode to the decode-vs-prefill kernel floor. Two negative controls are detected (1.4-1.5 nats, greedy flips): zeroing the cached CKDA states, or the Engram n-gram history and conv window. On the 84B slice the resend is bit-identical in bf16. |
| What is checkpointed? | The full recurrent state of every CKDA and Engram layer, at block-aligned positions only. The block is **544 tokens on the 84B** (80 on the tiny), set by vLLM's page alignment. Default retention keeps the prompt's last block boundary and shared-prefix junctions. `--prefix-cache-retention-interval None` also keeps every block boundary passed during decode. |
| What is lost per hit? | The tokens after the last checkpoint are recomputed, about 272 on average (0-543). With default retention a multi-turn request also recomputes the previous turn's whole output, because no decode-time state is kept. |
| Natural-boundary checkpoints (prompt end, turn end)? | **Not implemented.** They would save at most ~2 % of rollout time in agentic multi-turn RL over dense retention (§3), and nothing measurable for GRPO. That is below the 3-5 % bar. |
| Defaults | RL server (`vllm_server.sh`): **on**, with dense retention (`RL_VLLM_PREFIX_CACHING=0` turns it off). Evals: vLLM's default (on). |
| The real lever | **Routing affinity.** The RL client sends each request to the least-loaded server, and each server balances it over 4 DP engines. A multi-turn episode's next turn therefore reaches its cache with probability 1/(4 x servers). Pinning an episode to one (server, DP rank) is a client change (§4). |

## 1. What vLLM 0.32 checkpoints for this model

Prefix caching on means `mamba_cache_mode="align"`, which is vLLM's default for hybrid models. Qwen3-Next / Qwen3.5
GDN use the same machinery. It works as follows:

- **Recurrent states live in blocks.** Each KV-cache group's block holds one full state per layer.
  - CKDA: the q/k/v conv window and the 16 x 128 x 128 fp32 recurrent state.
  - Engram: the conv window and the int64 n-gram token history.
- **The block size comes from page alignment.** One block is one attention page of 544 tokens, the size that matches
  a CKDA state page. A state can be cached only at multiples of 544. Prefill chunks are cut at those boundaries
  (the "align" split).
- **Restore on a hit.** The cached block is copied into the request's running block, with
  `gated_delta_net_state_copy_func` for the conv and temporal states of both layer kinds. Attention and kvshare
  use normal paged KV.
- **Stateless parts.** mHC and LDM are per token. The export's page-sparse attention is not implemented in the port
  (it attends densely), so there is no selection metadata to cache.
- **Which states are kept** (`prefix_cache_retention_interval`):
  - `0`, the default: the replay boundary (the last block boundary at or below prompt length − 1), plus junctions.
    A junction is the deepest attention hit beyond the Mamba hit: when request B shares a prefix with an earlier
    request A, B's prefill stops there and caches the state, and later requests reuse it (Marconi-style). The first
    sibling of a new shared prefix pays; the rest reuse it.
  - `None` (dense): every block boundary, including the ones passed during decode. This is what lets turn k+1
    reuse turn k's generated tokens.
  - `N`: one kept state per N tokens.
- **Memory.** Kept states are ordinary cached blocks. Once their request has moved past them they sit in the shared
  evictable pool and are evicted LRU, together with attention blocks. Nothing is reserved. A running request holds
  2 state blocks, plus k with speculative decoding.
- **Finer prompt tails (`--prefix-match-unit 16`).** vLLM can also cut the prompt's last chunk at a 16-token boundary
  and checkpoint it there, so siblings recompute ≤ 16 tokens instead of ≤ 543. It is worth < 0.1 % for GRPO
  (§3) and was not enabled.
- **Comparison with SGLang.** SGLang's MambaRadixCache keeps a state per radix node, including at request end
  (`cache_finished_req`). vLLM keeps no exact end-of-request state. That is the "natural boundary" gap discussed in
  §3.

## 2. Exactness (alogin2 H100, 2026-12-10)

`login_pcache_check.sh` uses the tiny "mix" export: attention, kvshare, CKDA, Engram, MoE with dense routing. It runs
in fp32 with IEEE Triton dots, eager. Two test details:
- **CKDA decay ~0** (dt_bias −8). The random init forgets within a few tokens, which would hide a stale state.
- **Single requests** ("solo"), so the batch composition cannot change the numerics.

| config | resend vs cold (2 prompts, 701 / 1334 tokens) | continuation from the newest checkpoint vs the original decode logprob |
|---|---|---|
| default | **0.0** (bit-identical), 640 / 1280 tokens from cache | 0.010 / 0.021 (from the prompt checkpoint) |
| dense | **0.0** | 0.018 / 0.014 (960 / 1600 from cache: **decode-time** checkpoints) |
| default + ngram_gpu k=3 | **0.0** | 0.008 / 0.021 |
| dense + ngram_gpu k=3 | **0.0** | 0.001 / 0.0 |
| control: cached CKDA states zeroed | 1.5 / 1.4 nats, greedy flips | token flips |
| control: cached Engram history + conv zeroed | 1.4 / 1.4 nats, greedy flips | token flips |

Notes on the table:
- **Continuation column.** The continuation re-prefills < 1 block with the chunk kernel. The original token was
  produced by the recurrent decode kernel. The difference is that kernel floor; a lost state gives a flip.
- **Batched scenarios are reported, not judged.** These are GRPO groups and 6-turn episodes, run against a no-cache
  reference with every config fed the reference's prompts.
  - On this deliberately chaotic random model, a different chunk split alone gives up to 0.2 nats and greedy forks.
    That is not a usable exactness signal.
  - The previous fp32 numbers in `inference_speed.md` §G.2 (2.6e-2) are the same effect.
- **84B 18-layer real-weight slice (bf16):**
  - The resend is bit-identical, with 544 / 1088 tokens from cache.
  - Continuations: 4e-4 and 8e-2 (bf16 decode-vs-prefill floor).
  - Speculative decoding + prefix caching is now tested on the tiny model (eager), which closes the code part of
    `inference_speed.md` open item 5.

The only cost of turning caching on is **float-level nondeterminism**. The align split changes where prefill chunks
end, so rollouts differ from a no-cache server by chunk-split rounding. That is bf16 noise without bias, and RL's
importance correction absorbs it.

## 3. What is left on the table

Measured on the 84B slice: 18 real-weight layers, one H100, CUDA graphs, `--max-num-batched-tokens 8192`. Prefill
tokens per batch of requests:

| scenario | prompt tokens | recomputed, default | recomputed, dense | ideal¹ |
|---|---:|---:|---:|---:|
| GRPO: 4 prompts (1.0-4.1k) x 8 samples, sent together | 81,568 | 20,640 | 20,640 | 10,221 |
| GRPO resend of the same 32 requests | 81,568 | 11,936 | 11,936 | 32 |
| multi-turn: 16 episodes, turn 2 of 8 | 45,886 | 13,790 | 11,070 | 5,205 |
| multi-turn: turn 8 of 8 (history ≈ 5.8k) | 92,118 | 13,782 | 12,150 | 5,126 |

¹ Ideal: reuse of the longest prefix shared with any earlier request, i.e. exact checkpoints at every prompt end
and turn end.

- **Episode setup:** a shared 1.5k system prompt plus a task, 256 generated tokens per turn, tool results of 50-600
  tokens.
- **Turn wall time:** 1.85 s with the cache vs 2.63 s without at turn 8 (−30 %).
- **The gap to ideal is the block alignment:** about 272 tokens per resumed request.
- **Dense retention helps only when decode crosses a 544 boundary** within a turn. With 256-token turns that is
  about half of the turns. For longer agentic turns it gets the whole previous output back.

**Decode overhead of align mode** (slice, 128 requests, 512 tokens, the same GPU, alternating runs):
- Unseeded temperature-1 sampling with logprobs, as RL uses it: **+1 %** (11.0 vs 11.1 ms/step).
- Seeded sampling: +13 % (6.8 vs 7.7 ms/step). The scheduler's cache bookkeeping costs about 0.9 ms of CPU per
  step, and it is exposed only when the GPU step is that short.
- On the full 84B a step is 28-50 ms at 16-64 requests/GPU, so this is hidden.
- (Side observation: on the slice the unseeded steps were slower than the seeded ones, 11.0 vs 6.8 ms/step.
  Resolved in [`decode_baseline.md`](decode_baseline.md) §3: with one shared seed the n samples of a GRPO group are
  identical tokens, so the MoE / Engram touch fewer rows. With distinct samples, seeded and unseeded cost the same.)

**Extrapolation to the full 84B RL setting** (16 sequences/GPU):
- Decode costs ~28 ms/step / 16 = 1.75 ms of GPU time per token.
- Prefill costs ≈ 0.065 ms per token (the slice's 93k tok/s divided by 6 for the depth).
- So recomputing a token costs ~3.7 % of generating one.

| pattern | prefill share of rollout time, no cache | default | dense | ideal (exact turn-end checkpoints) |
|---|---:|---:|---:|---:|
| GRPO single turn (prompt 2k, output 12k, n = 8) | 0.6 % | 0.1 % | 0.1 % | 0.08 % |
| agentic multi-turn (10 turns, 500 generated + 500 tool tokens per turn, start 3k) | **36 %** | 8.6 % | 5.4 % | 3.6 % |

- **Natural-boundary checkpoints** would gain dense → ideal, **≈ 1.9 % of multi-turn rollout time**, and nothing for
  GRPO. **Not implemented.**
- **If a future workload needs them** (many short turns with long tool results), the cheapest design within vLLM is:
  - a fine `--prefix-match-unit`;
  - an extra kept state per request at its last 16-boundary;
  - its memory cost: 46 MiB per sequence on the 84B, i.e. 0.7 GiB at 16 requests/GPU, against an 8-9 GiB KV
    budget.
- **Default → dense is worth ~3.5 % for multi-turn at no cost**, so it is the RL server setting.

## 4. Defaults and per-environment notes

- **`scripts/posttrain/rl/vllm_server.sh`:**
  - Prefix caching is **on**, with `--prefix-cache-retention-interval None` (dense).
  - `RL_VLLM_PREFIX_CACHING=0` turns it off. `RL_VLLM_PREFIX_RETENTION=<N|None>` sets the retention.
- **Single-turn GRPO environments (math, code):**
  - Neutral: under 1 % either way.
  - The 8 samples of a group are separate requests and are spread over engines, so siblings rarely share.
- **Multi-turn tool environments (sandbox, web, agents):** the gain needs **the next turn on the same engine**.
  - `megatron/rl/inference/vllm_remote.py` (`_pick`: least-loaded server) should pin an episode, or a GRPO group,
    to one server and one DP rank.
  - The DP rank is pinned with the `X-data-parallel-rank` request header, which vLLM honours.
  - Without this, almost every turn misses.
- **The previous output must be resent token-identically.**
  - The client already sends token ids rendered by the trainer's chat template.
  - If the template rewrites earlier assistant turns (e.g. strips `<think>` blocks), the shared prefix ends at the
    previous prompt.
- **Evals:** keep vLLM's default (on). Loglikelihood rows request prompt logprobs, which bypass cache reads, so they
  are unaffected. Generative rows differ from a no-cache run only by chunk-split rounding (`inference_speed.md`
  §G.2).

## 5. Regression test

From a synced snapshot root on alogin2 (one GPU, about 8 minutes):

```
bash scripts/posttrain/infer/login_pcache_check.sh /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/infer/<dir> 2
grep "^PCACHE" <dir>/pcache.log        # last line PCACHE PASS
```

The savings run on a real export:

```
prefix_ckpt_check.py check --model <export> --configs default,dense --dtype bfloat16 --eager 0 --exact 0 \
  --solo 0 --tol 100 --grpo-lens 1000,2000,3000,4000 --gen 512 --system-len 1500 --episodes 16 --turns 8 \
  --turn-gen 256 --tool-max 600
```

## Routing for cache hits (2026-12-11)

The cache only helps if a request reaches the engine that holds its prefix. `VLLMRemote`
(`megatron/rl/inference/vllm_remote.py`, Megatron 2d6b726d1) now routes each request to a fixed
(server, data-parallel rank) slot:
- **Key:** `request.affinity_key` if set; otherwise a hash of the prompt token ids.
  - All samples of a GRPO group share the prompt, so they share the slot.
  - The episode runner (`oellm_autoexp/rl/episode.py`) sets one key per tool episode, so all its turns
    share a slot.
  - The segments of one completion share the slot too.
- **Rank:** the slot's DP rank is sent as `X-data-parallel-rank`.
- **Fallback:** if the preferred slot has more than `affinity_slack` (16) requests above the least-loaded
  slot, the request goes to the least-loaded slot.
- **Knobs:** `--no-rl-vllm-prefix-affinity` (env `OELLM_RL_VLLM_AFFINITY=0`) turns it off.
  `--rl-vllm-dp-ranks` (env `OELLM_RL_VLLM_DP_RANKS`) overrides the number of DP engines per server; the default
  is the smallest worker count of the `--rl-vllm-endpoints` entries, since TP is 1.
- **Test:** `tests/unit/rl_vllm/test_vllm_rollouts.py::test_vllm_remote_prefix_affinity`.
