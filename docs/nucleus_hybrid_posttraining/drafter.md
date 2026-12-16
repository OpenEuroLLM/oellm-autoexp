# Speculative-decoding drafter for the 84B ambitious hybrid: MTP in the anneal, DFlash post hoc

Written 2026-12-11. The user wants a drafter ("Yes, we should definitely get a drafter (DFlash / MTP / ...)").
Before RL there is one training phase: the anneal, with the masked SFT data mixed in.

**Part II (2026-12-16, current): a DSpark drafter for the 84B, trained before RL** -- design, pipeline, results:
[§II](#part-ii-a-dspark-drafter-for-the-84b-trained-before-rl). Part I (2026-12-11) below is the MTP / DFlash
groundwork on the tiny model.

This doc covers both candidates end to end on a tiny model of the 84B's architecture:
- **MTP:** an MTP head trained jointly with the model, through Megatron, the HF export and the vLLM drafter;
- **DFlash:** a block-diffusion drafter trained post hoc on the model's own outputs.

The verify side, CKDA / Engram state rollback for 1 + k tokens, was built earlier (inference_speed.md §C-D). Decode
speed itself is in [`decode_baseline.md`](decode_baseline.md).

## Recommendation in short

| | MTP (1 depth, attention + MoE) | DFlash (post hoc) |
|---|---|---|
| trained | in the anneal, jointly; also in RL if its loss stays on | after the anneal, on the model's own generations |
| extra cost | ~+12-17 % anneal step FLOPs per depth (§1.3); ~+8-10 % with `mtp_loss_stride 2` | data generation + feature extraction + drafter training, a few hundred GPU-h (§2.3) |
| drafts per pass | 1 per depth (k = 2 reuses depth 0) | k (block of k + 1) in one parallel pass |
| tiny model, greedy (fp32) | k=1: **1.83**, k=2: **2.53** | k=4: **4.19** |
| tiny model, T = 1 | k=1: 1.26, k=2: 1.32 | k=4: 1.28 |
| RL refit | can track the policy (the MTP loss also runs in RL) once `mtp.*` is pushed to the drafter (open) | stale after the policy moves; retrain or accept lower acceptance |

(The numbers are mean accepted length per verify step, bonus token included.)

**Recommendation: both, in this order.**
1. **Put 1 MTP depth (`/*E`) into the anneal now.** It is the only drafter that can come out of the single training
   phase for free, and the only one that can keep up with the policy in RL. Settings:
   `mtp_loss_scaling_factor 0.1-0.3`, `mtp_loss_stride 2`, not detached.
2. **Train DFlash post hoc on the anneal checkpoint for evaluation / serving (T ≤ 0.6).** There its multi-token
   blocks pay off: on the tiny model k = 4 accepts 4.2 tokens per step greedy, against 2.5 for MTP k = 2.
   - For RL at T = 1 the gain is small with either drafter: each extra position is accepted with probability
     Σ min(p, q), which collapses on a high-entropy target. On the tiny model (loss 5.6 nats) the first draft was
     accepted 22-26 % of the time.
   - On the 84B (~1-2 nats on reasoning text) acceptance at T = 1 will be much higher, but it stays below T = 0.
   - Measure on the 84B before investing in DFlash for RL.

---

## 1. MTP in Megatron for the hybrid

### 1.1 What exists, and how it fits the 84B's layer kinds

- **Megatron HybridModel MTP.** `megatron/core/transformer/multi_token_prediction.py` and `hybrid_model.py` already
  support it.
  - The unified pattern `"<main>/<depth>/<depth>"` gives one MTP depth per `/` part. A depth is a nested
    `HybridStack` (`MultiTokenPredictionLayer`, `pre_process=True`, `post_layer_norm=False`).
  - Depth d computes `final_layernorm(stack(eh_proj(cat(enorm(emb(x_{i+1+d})), hnorm(h_i)))))`.
  - `h_i` is the decoder's output after its final norm. The shared output head gives the logits.
  - The loss is `mtp_loss_scaling_factor x mean over depths`. It uses the rolled `loss_mask`, so on masked chat
    documents the MTP loss is assistant-only, like the main loss.
  - Packed documents roll with `packed_seq_params` (no cross-document targets).
  - RL forwards derive the MTP labels from `input_ids` (`process_mtp_loss`).
- **Which layer kinds a depth can have:**
  - **Attention + MoE (`*E`): use this.** A depth is stateless, so vLLM can serve it as a drafter. vLLM's proposer
    gives a drafter KV-cache layers but no mamba state, so CKDA / KronLSTM depths are not servable.
    `export_ambitious.mtp_pattern` refuses them.
  - **Engram: no.** The nested stack is called without `input_ids`, so an Engram layer in a depth has no n-grams.
  - **V layers (kvshare): no.** They read a source attention layer's KV, which a depth does not have.
- **mHC.** The nested stack widens the embedding projection into 4 copies (`expand_streams`) and collapses with the
  mean (`collapse_streams`). The vLLM drafter (`oellm_ambitious_mtp.py`) does the same. The depth's own mHC
  coefficients export like a decoder layer's.
- **Page-sparse attention / XSA / gates** inside the depth's attention: the depth is built from the main model's
  config, so these are the main model's settings. The vLLM port attends densely, as for the main model.
- **Fork extras, not used here:** `mtp_latent`, `mtp_parallel`, `mtp_detach_heads`, `mtp_use_repeated_layer`.
  `mtp_loss_stride k` computes the MTP loss (and, with the Liger fused CE, the vocabulary head) on every k-th
  position only.

### 1.2 Export and vLLM

- **`oellm_autoexp/hf_export/export_ambitious.py`** (commit `6c07c57d`):
  - `mtp_pattern()` parses `<main>/<depth>...`. The main pattern gives `block_types`; the depth kinds give
    `mtp_block_types`.
  - `convert_mtp()` maps:
    - `mtp.layers.<d>.{enorm,hnorm,eh_proj,final_layernorm}.weight` 1:1;
    - `mtp.layers.<d>.mtp_model_layer.layers.<j>.*` through `convert_layer` (as decoder layer n + d·nb + j) to
      `mtp.layers.<d>.blocks.<j>.<the main model's HF names>`.
  - `config.json` gets `mtp_num_layers` / `mtp_block_types`.
- **vLLM** (already in the fork): `oellm_ambitious` + `mtp_num_layers` maps to `OellmAmbitiousMTP`. The embedding and
  head are shared with the target, and the target's `load_weights` skips `mtp.*`.
  - Serve with `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`.
  - k = 2 reuses depth 0 for the second draft. That second draft was accepted 69 % of the time greedy on the tiny
    model (vs 83 % for the first).

### 1.3 Cost in the 84B anneal (estimate from the export's config)

- **One `*E` depth, active parameters ≈ 65 M:**
  - attention (16 x 256 q + gate, 2 KV heads, o): 27 M;
  - MoE (shared + 5 of 360 routed experts at 768, router): 29 M;
  - `eh_proj`: 8.4 M.
- **Forward per token:**
  - the depth itself: 0.13 GFLOP, plus attention scores ≈ 0.13 GFLOP at 16k context;
  - the shared 262k x 2048 head: **1.07 GFLOP**.
- **The main model:**
  - ≈ 3.1 B active parameters (42 CKDA, 6 + 6 attention / V, 48 MoE, head): 6.2 GFLOP;
  - plus ≈ 1.6 GFLOP of attention scores at 16k.
- **Overhead:** about **+17 % FLOPs per depth**. With `mtp_loss_stride 2` the head runs on half the positions:
  ≈ +10 %. With stride 4: ≈ +7 %.
- **Wall time.** The head GEMM is efficient and the extra MoE layer adds 1/48 of the EP all-to-all, so expect
  **+12-17 % step time per depth (stride 1), ~+8-10 % (stride 2)**. Measure on the anneal config: open item 1.
- **Memory.** The 262k logits per depth need the fused CE path (`--cross-entropy-loss-fusion` / Liger), as the main
  head does.

**Anneal config to use:**
- `hybrid_layer_pattern: "<main pattern>/*E"`;
- `mtp_loss_scaling_factor: 0.1` (0.3 if the anneal is short; DeepSeek-V3 used 0.3 then 0.1);
- `mtp_loss_stride: 2`;
- `mtp_detach_heads: false`, so the trunk also learns from the MTP signal, as in DeepSeek-V3. If the anneal is
  judged too risky for that, `true` keeps the trunk's gradients untouched and still trains the head.
- 2 depths only if k = 2 at high acceptance matters more than another ~10 % of anneal compute.

### 1.4 Test on the tiny model

`scripts/posttrain/drafter/mtp_tiny.sh <work> train|export|serve`, on alogin2 inside the training image, one GPU,
per-GPU flocks. `login_image.sh` sets up the env.
- **Model.** The tiny model of `gpu_tests/tiny_ambitious_args.sh` has every 84B layer kind: attention with gates /
  XSA / page-sparse, CKDA, MoE with pab, Engram with per-stream gates, V layers, mHC-4 and Megatron-FSDP. Changes
  for this test:
  - pattern `*ENLELVE*ELNELVE/*E`;
  - EP 1;
  - Adam instead of muown (faster steps for a minutes-long test).
- **Data.** One real-text dclm shard of `flag-decon-v2-agenttok` with the 256k agent tokenizer: seq 1024,
  batch 8 x 1024, lr 3e-3.
- **Training.** 3 segments of 4 min (the 300 s CPU limit), 685 steps: **lm loss 5.65, mtp_1 loss 5.66**. The first
  step costs 95 s (kernel JIT); then 0.59 s/step.
- **Export.** 329 tensors, `mtp_num_layers 1`, `mtp_block_types ['attention', 'moe']`.
- **vLLM.** 48 unseen real-text prompts (64 tokens: the shard's last documents), 128 new tokens, 16 at a time, the
  serving switches of vllm_server.sh:

| run | mean accepted length, greedy (per position) | at T = 1 | greedy identical to no spec |
|---|---|---|---|
| mtp k=1, bf16 + CUDA graphs | 1.85 (0.85) | 1.26 | 47/48 |
| mtp k=2, bf16 + CUDA graphs | 2.57 (0.85, 0.72) | 1.33 | 45/48 |
| mtp k=1, fp32 eager | **1.83** (0.83) | 1.26 | **48/48** |
| mtp k=2, fp32 eager | **2.53** (0.83, 0.69) | 1.32 | **48/48** |

- **Divergences.** The bf16 ones are batch noise: the no-spec bf16 run's decode vs its own prefill re-scoring
  already differs by up to 0.20 nats. In fp32 every prompt is identical.
- **Logprobs.** The returned logprobs equal prefill re-scoring to 3e-4 mean in fp32, with and without MTP.

---

## 2. DFlash (and EAGLE-3): post-hoc drafters

### 2.1 What vLLM 0.32 (our fork) expects

The source is a code survey of `qwen3_dflash.py`, `v1/spec_decode/dflash.py` and `config/speculative.py`.

- **Checkpoint.**
  - Config: `architectures ["DFlashDraftModel"]`, `model_type qwen3`,
    `dflash_config {mask_token_id, target_layer_ids}`, `target_hidden_size`.
  - Weights (no `model.` prefix): `fc` [h, n·h], `hidden_norm`, Qwen3 decoder layers (q/k norms), `norm`.
  - The embedding and head are the target's (shared, not shipped). A trained mask vector ships as
    `mask_embedding.pt`.
- **Inference.**
  - The target's aux hidden states at `target_layer_ids` are the residual stream entering layer j + 1, i.e. the
    output of layer j; under mHC, the streams' mean. `OellmAmbitiousForCausalLM` already implements `SupportsEagle3`.
  - They are concatenated and passed through `fc`. Every drafter layer then turns
    `hidden_norm(fc(...))` of every context token into K/V with its own k/v projection (k_norm, RoPE).
  - The query block is `[bonus token, mask x k]` at positions a..a+k. It attends to the context (positions < a) and
    bidirectionally within the block.
  - Mask slot i predicts token a + i. All k drafts come from one pass.
- **Hybrid target.** No blocker. It needs a non-causal-capable attention backend for the drafter (FLASH_ATTN on
  H100), PP = 1, and the target's own spec-decode support (CKDA / Engram rollback: done; KronLSTM still refuses).

### 2.2 The pipeline (`scripts/posttrain/drafter/dflash_train.py`)

1. **`gen`.** The target generates continuations of real-text prompts in vLLM: half greedy, half T = 1.
2. **`feats`.** One eager prefill per sequence in an in-process vLLM engine. `OellmAmbitiousModel.forward` is wrapped
   to set `aux_hidden_state_layers` and keep the aux tensors. These are exactly the tensors the drafter sees at
   inference, from the same kernels.
3. **`train`.** A PyTorch re-implementation of vLLM's DFlash forward (context K/V path, block attention mask,
   neox RoPE):
   - random anchors in the continuation; loss on the k mask slots against the target's next k tokens, weighted
     exp(−(i−1)/γ);
   - frozen target embedding and head;
   - writes `model.safetensors`, `config.json` and `mask_embedding.pt`.
   - Checks: a synthetic local test (the drafter learns a deterministic k-step map to 100 % top-1 when the features
     carry the token, and memorizes but does not generalize when they are noise), then the tiny end to end below.
4. **Serve.** `spec_decode_check.py run --spec dflash --draft-model <out> --k 4`.

**Tiny test** (`mtp_tiny.sh <work> dflash`, the same tiny export as §1.4 as the target):
- 3000 unseen prompts, 565k tokens (gen 18 s, features 70 s);
- `target_layer_ids [1, 7, 13]`, a 2-layer drafter (h 256, 4 heads, 2 KV heads), block k = 4, 4000 steps in 3.5 min.

| run | mean accepted length, greedy (per position) | at T = 1 | greedy identical |
|---|---|---|---|
| dflash k=4, bf16 + CUDA graphs (target) | 4.12 (0.90, 0.80, 0.73, 0.69) | 1.30 | 46/48 (bf16 noise, as §1.4) |
| dflash k=4, fp32 eager | **4.19** (0.93, 0.82, 0.74, 0.70) | 1.28 | **48/48** |

Caveats on this comparison:
- The tiny target is weak and repetitive at greedy (loss 5.6). DFlash trained on the target's *own* greedy loops,
  whereas MTP saw only the data. So 4.2 vs 2.5 overstates DFlash's lead on the 84B.
- The teacher-forced validation estimate of the trainer (1.23) is computed on held-out T = 1 samples and is not
  comparable to the greedy serving number.

### 2.3 Cost for the 84B

- **Data.** 100k-300k generations of 1-2k tokens, i.e. 100-500 M tokens. At the measured 6.4k tok/s per login-node
  server (decode_baseline.md §2), up to ~14k tok/s on a compute node, that is roughly 2-20 node-hours per 100 M
  tokens.
- **Features.**
  - 3 layers x 2048 x bf16 = 12 KB per token, i.e. 1.2 TB per 100 M tokens. **Do not store them for the 84B.**
  - Instead, compute them in the drafter's training job: the 84B forward in vLLM (`extract_hidden_states`) or a
    Megatron forward next to the drafter; prefill is ~10x cheaper per token than decode.
  - Or keep only short windows around sampled anchors.
- **Drafter.** About 5 layers at h = 2048 (≈ 0.3 B parameters), k = 7-8. The head runs on every mask slot
  (k x 1.07 GFLOP per anchor). A few hundred GPU-h for ~100 M tokens.
- **EAGLE-3** (`llama_eagle3`, fc of 3 aux layers + one decoder layer, causal, chained) is the fallback with the
  same data. It needs training-time-test unrolling for good k > 1 acceptance. DFlash drafts k tokens in one pass,
  which suits our expensive 262k head.

### 2.4 In RL

- **Refit.** `refit_weights` updates the target only. MTP can follow the policy if the RL forward keeps its loss on
  (Megatron computes it from `input_ids`) **and** the refit pushes `mtp.*` to the drafter (open item 2). A DFlash
  drafter is frozen: as the policy drifts, acceptance falls.
- **Correctness is unaffected either way.** Verification is exact. The returned logprobs are the target's
  (rejection sampler), checked to prefill re-scoring in §1.4.
- **Temperature 1** is where drafters gain least (§Recommendation). `ngram_gpu` remains the zero-cost option for
  copy-heavy tool / SWE turns (inference_speed.md §C.3).

## 3. Files and commits

| commit | what |
|---|---|
| `6c07c57d` | export_ambitious: MTP depths -> vLLM drafter names, `mtp_num_layers` / `mtp_block_types` |
| `df4526ae` | spec_decode_check.py: `--prompts-file`, `--draft-model`, per-temperature `SPEC_ACCEPT` lines |
| `813f4824` | `scripts/posttrain/drafter/{mtp_tiny.sh,login_image.sh}`: tiny MTP train / export / serve on a login GPU |
| `e6240508` | `scripts/posttrain/drafter/dflash_train.py` + the `dflash` stage of mtp_tiny.sh |

Logs: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/drafter/{mtp2,mtp2fp}` (bf16 / fp32 runs, the
export, the DFlash drafter and data).

## 4. Open items / decisions

1. **The anneal config with MTP on the production layout.**
   - The tiny test ran Megatron-FSDP at world size 1, EP 1. A depth's parameters at scale (FSDP units, EP 64-256,
     MoonEP dispatcher, recompute) are untested, and so is the measured step-time overhead.
   - Next: a short multi-node run of the anneal config with `"<pattern>/*E"`, `mtp_loss_stride 2`.
   - **Decision for the user:** MTP weight (0.1 vs 0.3), detach or not, 1 vs 2 depths.
2. **RL refit of `mtp.*`.** Route the MTP tensors through `refit_weights` to the drafter model, if MTP keeps training
   in RL. The RL trainer is another agent's track (megatron/rl).
3. **The 84B's acceptance at T = 1 and T = 0.6.** Measure MTP after the anneal. DFlash would need the data run of
   §2.3, i.e. compute.
4. **A reduced draft vocabulary** (d2t, 32k) for both drafters. It cuts the head cost per draft by about 8x
   (inference_speed.md §C.2) and makes k = 3 MTP worthwhile. Not implemented in `oellm_ambitious_mtp.py`.
   DFlash supports `d2t` natively.

---

# Part II: a DSpark drafter for the 84B, trained before RL

Written 2026-12-16. User: "We probably want to train also a DSpark/DFlash like speculative decoding sampler before
we do RL/RL-like training."

## II.1 What the candidates are (read from the code)

| | DeepSeek DSpark (V4.1-Flash, `mtp.*` of the checkpoint) | DFlash (z-lab; vLLM `qwen3_dflash`) | EAGLE-3 |
|---|---|---|---|
| drafts per pass | block 5: [last token, noise x 4], all 5 positions predict | block 1 + k: [bonus, mask x k], k predict | 1 (chained k passes) |
| target input | `main_proj(cat(inputs of layers 37, 38, 39))` (the last 3 of 40), mHC stream mean | fc(cat(aux of ~5 spread layers)) | fc(3 aux layers) |
| context | sliding window of 128 projected target states, own K / V per stage | every verified token, own K / V per layer | causal over its own states |
| body | 3 full V4.1 blocks (MoE 128 experts top-3, mHC 4), 7.2 GB | ~5 dense Qwen3 layers | 1 layer |
| intra-block dependency | **Markov head**: rank-256 bigram bias `w2(w1[previous draft token])`, sampled left to right | none (positions sampled independently) | autoregressive |
| verification aid | **confidence head** (fp32 linear on [hidden; Markov embedding]) -> adaptive verification | -- | -- |
| measured | AL 3.1-3.8 on V4.1-Flash; +29 % aggregate, +87 % per request at C = 192 on 2 MN5 nodes (teacher_speed_mn5.md) | tiny: AL 4.19 greedy, 1.28 at T = 1 (Part I) | -- |

- vLLM (0.35 and **our fork**, `vllm/model_executor/models/qwen3_dspark.py`, V2 model runner
  `v1/worker/gpu/spec_decode/dspark/`) has a **generic DSpark drafter for any target**: `Qwen3DSparkModel` = the DFlash
  Qwen3 backbone + Markov head + confidence head, anchor-first layout (N queries = N drafts), optional reduced draft
  vocabulary (`d2t`), optional sliding window (`dflash_config.use_swa`). Our 84B already runs on the V2 runner
  ("Using V2 Model Runner" in every 84B server log) and exposes the aux hidden states (`SupportsEagle3`), and its
  CKDA / Engram state rollback for 1 + k verify tokens exists (inference_speed.md §D). So a drafter in this format
  needs **no new vLLM model code**.

## II.2 Decision: a DSpark-format drafter (DFlash backbone + Markov + confidence head), ~0.48 B

| choice | value | why |
|---|---|---|
| format | `Qwen3DSparkModel` checkpoint, `method: dspark` | one parallel pass for all drafts (our 262k head is the expensive part of a pass); the Markov head restores the intra-block dependency whose absence makes DFlash's acceptance collapse along the block at T > 0; the confidence head drives adaptive verification at high batch; served by the fork as is |
| target features | aux (residual stream after layer j, mHC: stream mean) of blocks **[1, 26, 52, 78, 103]** of 104 | DFlash-style spread over depth; 103 is the last block, its output is the final pre-norm hidden state, which also gives the target's own distribution for the soft labels |
| drafter state | **attention-only** (no CKDA / Engram) | vLLM's proposer gives drafters KV caches only (no mamba state); the target's hidden states already carry the long-range state; Engram n-grams sit in the target features |
| attention | 16 heads x 128, 4 KV heads, **sliding window 2048** over the projected context, non-causal within the block | drafter KV 5 layers x 4 x 128 x 2 x bf16 = 10 KB / token, capped at 2048 tokens (20 MB / sequence) instead of growing with the 16-64k rollouts (the target's attention KV is 12 KB / token) |
| depth / width | 5 layers, h 2048 (= target, shared embedding), MLP 6144 | DFlash's 5-layer recipe; 241 M in the body |
| draft length | block **7** (7 drafts per pass), trained with random block lengths 3..7 | serve k = 7 at T <= 0.6, k = 3-4 at T = 1 (RL) with the same weights |
| vocabulary | **64k draft vocabulary** (most frequent ids of the target's generations + ids 0..112), `d2t` | head 0.27 instead of 1.07 GFLOP per draft position; own 64k x 2048 head (134 M, initialised from the target's rows) |
| Markov head | rank 256 (as DeepSeek): w1 262k x 256 (input = any target token), w2 64k x 256, w2 zero-init | |
| total | **~0.48 B parameters**, ~1 GB bf16 replicated per GPU | |
| loss | cross-entropy against the target's **own distribution at T = 1** (soft labels from the final hidden state, restricted to the draft vocabulary), position weight exp(-i / 4); confidence head: BCE against the per-position acceptance sum_v min(p_v, q_v) | soft labels make q -> p, which maximises sum min(p, q) at every temperature (both are sharpened the same way); no sampling noise in the labels |
| sampling at T > 0 | `draft_sample_method: probabilistic` | the rejection test then uses q; greedy drafts are accepted with p(draft) only |

## II.3 Pipeline (pool runs, typed configs)

All GPU work is pool runs on the main host's **excluded** nodes at `pool_priority 1` (below evals and synthgen), with
synthgen_run.py's placement guard and yield (the driver imports them). Code: `scripts/posttrain/drafter/`;
config: `config/posttrain/drafter/dspark_v1.yaml` (sections arch / loss / train / data / target / gen / serve /
eval); pool configs `config/experiments/korbi/posttrain/drafter_{gen,train,eval,tiny}_mn5.yaml`; snapshot
`autoexp_drafter2`.

1. **gen** (`drafter_run.py --stage gen`, N nodes): per node one target server (`vllm_server.sh` defaults: w8a16
   experts, FULL_DECODE_ONLY graphs, DP4 x EP4) and `drafter_gen.py` on its shard of the prompt mix: chat / IF /
   multilingual (items_v0 nothink / bridge / mtif, nemo_if), math (deepscaler, numina), code (taco), tool use (the RL
   tool_envs prompts), rendered with the export's chat template, half at T = 0.6 / top-p 0.95, half at T = 1. **Token
   ids only** (~8 bytes / token): `<work>/gen/<tag>_r<rank>.jsonl`. 1 % of the prompts (id hash) are held out for
   the acceptance measurement.
2. **train** (`--stage train`, 1 node): the target as an `extract_hidden_states` server (DP4 x EP4 at 55 % of each
   GPU, no chunked prefill, no prefix cache) writes the aux states of each training sequence (one prefill, ~10x
   cheaper per token than generating it) to `/dev/shm`; `torchrun dspark_train.py` (4 ranks on the same GPUs, 8
   requests in flight per rank) reads and deletes each file. **No feature dump** (the 1.2 TB / 100 M tokens of Part I
   never exist). Resumable (`train_state.pt` + data cursor), checkpoints `dspark_latest/` (servable).
3. **eval** (`--stage eval`, 1 node): arm `dspark7_prob` (the target + drafter, k = 7, probabilistic drafts) and
   arm `none`: acceptance on the held-out prompts at T = 0.6 and 1.0 (`drafter_gen.py --measure`, the server's
   spec-decode counters) and speed at C = 1 / 32 / 128 (`bench_client.py`).
4. **tiny** (1 node): the same train + serve path on the tiny export of Part I, plus the hot-swap check below.

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_drafter2
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $S/config --config-name experiments/korbi/posttrain/drafter_gen_mn5 --yes        # then _train_, _eval_
```

## II.4 Serving and RL integration

- **Serving:** `--speculative-config '{"method":"dspark","model":"<.../dspark_latest>","num_speculative_tokens":7,
  "draft_sample_method":"probabilistic"}'` (the path must contain "dspark").
- **RL rollout servers:** `vllm_server.sh` takes `RL_VLLM_SPEC_DSPARK=<drafter dir>` (+ `RL_VLLM_SPEC_K`, default 4,
  `RL_VLLM_SPEC_DRAFT_SAMPLE`, default probabilistic); `rl_ambitious_mn5.yaml` `aux.spec_dspark` / `aux.spec_dspark_k`.
- **Refit:** the policy push never carries drafter tensors (the drafter is not part of the Megatron model). The fork's
  oellm weight-transfer router now routes `dspark.<name>` tensors to the drafter (in-place `load_weights`, then the
  fused context-KV buffers rebuilt in their storage, pointer check), so a **re-trained drafter is hot-swapped** into
  live servers in one drafter-only session: `push_drafter.py push --url ... --drafter <dir> --sync-dir <shared>`
  (oellm_disk). Verification stays exact either way; a stale drafter only lowers acceptance.

## II.5 Results

### Tiny model, end to end (pool runs e264.0499 / 0504 / 0508, 2026-12-16, excluded node as07r5b09)

Target: the tiny export of Part I (16 layers, h 256, every 84B layer kind). Drafter: `dspark_tiny.yaml` (2 layers,
h 256, block 4, Markov rank 64, SWA 64 so the window binds, 32k draft vocabulary + `d2t`; 29 M parameters).
Data: Part I's 3000 generations (373k tokens), hidden states online from the `extract_hidden_states` server.

- **Trainer:** 4000 steps in 12 min on one H100 (the feature server on another): 40-45k sequence tokens / s, 59 ms
  per feature request, 0 failed requests. Held-out teacher-forced estimate at step 4000: per-position acceptance
  0.96 / 0.96 / 0.95 / 0.94, AL estimate 4.59.
- **vLLM, `method: dspark`, k = 4, probabilistic drafts, bf16 + CUDA graphs** (`spec_decode_check.py`, 48 unseen
  prompts, 128 tokens):

| drafter (same target) | AL greedy (per position) | AL at T = 1 (per position) |
|---|---|---|
| DFlash k = 4 (Part I, hard labels, greedy drafts) | 4.12 (0.90, 0.80, 0.73, 0.69) | 1.30 (0.22, 0.05, 0.02, 0.01) |
| MTP k = 2 (Part I) | 2.57 | 1.33 |
| **DSpark k = 4 (this)** | **4.26** (0.94, 0.84, 0.76, 0.71) | **3.44** (0.86, 0.69, 0.52, 0.37) |

  The T = 1 gain comes from the soft labels (the drafter learns the target's distribution, not its argmax) and the
  probabilistic drafts (accepted with min(1, p / q) instead of p(argmax)). Greedy output: 44/48 identical to no
  speculation; the no-spec run's own decode vs prefill re-scoring already differs by up to 0.20 nats (bf16 batch
  noise, as in Part I), so this is not a drafter effect.
- **Hot swap (push_drafter.py, oellm_disk):** server A started with a perturbed drafter (noise 0.5 x std) and server B
  with the trained one; 16 prompts x 64 greedy tokens, one at a time:

| server | drafts | accepted | AL | per position | outputs |
|---|---|---|---|---|---|
| A, perturbed drafter | 383 | 652 | 2.70 | 0.57, 0.43, 0.36, 0.34 | a6ca92a601c2 |
| A after the push (0.1 s) | **245** | **792** | **4.233** | 0.914, 0.861, 0.751, 0.706 | a6ca92a601c2 |
| B, fresh with the trained drafter | 245 | 792 | 4.233 | 0.914, 0.861, 0.751, 0.706 | a6ca92a601c2 |

  The pushed drafter proposes exactly what a fresh server's does (identical counters), and the outputs never change
  (exact verification). First attempt failed: the reduced-vocabulary loader needs `lm_head` in the same
  `load_weights` call, so the router now collects `dspark.*` tensors and loads them at `finish_weight_update`, then
  copies the rebuilt fused context-KV buffers back into the graph-captured storage (vllm `a7bdb80c57`).

### 84B (target `ambitious_v4b_fork_bg_fp8_115000`, the newest `.downstream_ready` export; base model, no anneal)

**Data (pool run e264.0505, 1 excluded node, 13:16-15:24):** 39,037 generations, **24.2 M generated tokens**
(7.2 M prompt tokens), ~3.1k generated tok/s on one DP4 x EP4 server including the 5-min start (bounded by the
long-tail requests at 256 in flight). Sources: nothink 42 %, bridge 16 %, code 11 %, math 16 %, IF 6 %, mtif 5 %,
tool prompts 4 %; mean answer 435 (chat) to 1,360 (math) tokens, 10 % hit max_tokens 2048. Stored as token ids
(`/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/drafter/gen/gen_v1_r0.jsonl`, ~180 MB).

**Training (pool run e264.0513, 1 excluded node, 13:54-15:53, 12,000 steps):** started while generation was still
appending (it re-reads the files at every epoch: 11k -> 38k sequences over 5 epochs). 480 M parameters; the 64k
draft vocabulary covers 99.1 % of generated tokens. Throughput **11.3k sequence tokens / s** with the feature
server and 4 trainer ranks on the same 4 GPUs (2.4 s per feature request at 8 in flight per rank, 0 failed
requests; the queue stayed full, i.e. the trainer, not the target prefill, was the bottleneck). Teacher-forced
per-position acceptance sum min(p, q) on the training batches (mean over 800-step windows):

| steps | soft CE | AL estimate | acceptance per position (1..7) |
|---|---|---|---|
| 0-800 | 5.72 | 1.20 | 0.17 0.11 0.09 0.08 0.07 0.07 0.07 |
| 2400-3200 | 3.66 | 1.69 | 0.44 0.34 0.28 0.24 0.21 0.20 0.18 |
| 4800-5600 | 2.70 | 2.04 | 0.57 0.45 0.38 0.32 0.27 0.24 0.23 |
| step 12000 (last batch) | 1.65 | 2.56 | 0.74 0.60 0.51 0.44 0.41 0.35 0.27 |

(This run held out nothing: its validation hash coincided with drafter_gen's held-out prompt set, fixed in
`d7f443a1`. The serving measurement below uses the held-out prompts, which no generation ever saw.)

**Serving measurement (pool run e264.0523, `drafter_eval_mn5`):** enqueued 2026-12-16 16:00 at priority 1; still
PENDING at 17:00 (all 13 excluded nodes busy with higher-priority runs). Arms: k = 7 and k = 4 probabilistic, k = 7
with adaptive verification, and no speculation; acceptance on 320 held-out prompts at T = 0.6 / 1.0, speed at
C = 1 / 32 / 128. Results land in `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/drafter/eval/dspark_v1/`
(`summary.json`, `*_accept.json`, `*_bench_T*.json`).

## II.6 Plan before RL, cost, and MTP

- **GPU-h so far (pool runs on excluded nodes, 4 GPUs each):** tiny 0.4 node-h (3 runs), 84B generation 2.1
  node-h, 84B training 2.0 node-h, failed starts ~0.1 node-h: **~4.6 node-h = ~18 GPU-h.**
- **Retrain on the annealed model before RL** (the drafter must match the policy that RL starts from; the base
  model's answers are not chat answers): regenerate with the anneal checkpoint (same prompt mix, ~25-50 M tokens:
  1 node x 2-4 h per 25 M tokens at the measured 3.1k tok/s; more nodes = more shards), then train from the v1
  drafter (warm start: same architecture / features; 12-24k steps, 2-4 node-h). **~10-20 node-h (40-80 GPU-h)**,
  i.e. under 1 % of the anneal. The generation cost dominates and scales with nodes.
- **Longer training helps:** acceptance was still rising at step 12,000 (last batch 0.74 / 0.60 / 0.51 ...), the
  trainer is the bottleneck (not the target prefill) and every sequence was seen ~3 times. Next: 2 nodes (one
  trainer each, an all-reduce over both), 30k steps, and fresh generations rather than more epochs.
- **During RL:** keep the drafter frozen and track acceptance (the server's spec-decode counters per step); re-train
  it on recent rollouts every N policy steps and hot-swap it (`push_drafter.py`, verified on the tiny model) when
  acceptance has dropped by more than ~15 %. The rollouts themselves are the training data (token ids), so a
  re-train costs only the trainer's prefill and steps.
- **MTP in the anneal:** no longer needed for speculative decoding. The post-hoc DSpark drafter drafts 7 tokens per
  pass, is cheap to (re)train, and can be swapped live; an MTP head would add ~8-17 % to every anneal step. Keep
  MTP only if it is wanted as a training signal for the trunk (DeepSeek-V3 style), which is a separate decision.

## II.7 Open items

1. **The 84B serving measurement** (II.5): acceptance at T = 0.6 / 1 and the speedup at C = 1 / 32 / 128 are not
   measured yet (the eval run waits for an excluded node). Decide k (7 vs 4) and adaptive verification from it.
2. The drafter's sliding window (2048) is exercised in vLLM only on the tiny model (window 64). The tiny run matched
   the trainer's teacher-forced estimate (AL 4.26 served vs 4.59 estimated), but window semantics at 2048 on the
   84B are covered only by the same code path.
3. Not tested: the dspark drafter with DP > 1 on the tiny model (the 84B eval runs DP4 x EP4), the drafter refit
   through `oellm_nccl` (only `oellm_disk`), and `RL_VLLM_SPEC_DSPARK` inside a real RL run (only rendered).
4. The generation throughput (3.1k tok/s per node) is half of the decode baseline; more in flight or two servers
   per node would help the next tranche.
