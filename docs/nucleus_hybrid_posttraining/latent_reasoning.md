# Latent reasoning: small-scale prototypes (RiM, Coconut, CoT, no-CoT)

Written 2026-12-10. Code: `oellm_autoexp/latent/`, tests `tests/unit/latent/`, MN5 scripts
`scripts/posttrain/latent/`. Runs: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/latent/runs/<name>` (data, model in `../data`,
`../models/Llama-3.2-1B`).

**What was built.**

| file | role |
|---|---|
| `oellm_autoexp/latent/data.py` | GSM8K-Aug / GSM-Hard loading, shared token pieces, answer parsing |
| `oellm_autoexp/latent/layout.py` | SFT / RiM / Coconut sequences, λ / α schedules, block-causal mask |
| `oellm_autoexp/latent/model.py` | frozen HF LM + own LoRA + trainable new-token table, packed weighted loss |
| `oellm_autoexp/latent/coconut.py` | continuous-thought passes with one KV cache |
| `oellm_autoexp/latent/atf.py`, `atf_train.py` | ATF-lite: step VAE, flow / MSE next-latent head, stop head |
| `oellm_autoexp/latent/train.py` | trainer (torchrun DP, phases, resumable, time budget, final eval) |
| `oellm_autoexp/latent/evaluate.py`, `decode.py` | greedy eval, per-block accuracy, batch-1 latency |
| `scripts/posttrain/latent/` | `submit.sh` + `job.sh` (plans in `plans/`), `login_smoke.sh`, `local_segments.sh`, `collect.py` |

**How to run.**
- MN5, from a synced snapshot root:
  `bash scripts/posttrain/latent/submit.sh scripts/posttrain/latent/plans/<plan>.plan`. A plan line is
  `<gpus> <run name> <train.py args>`, or `@atf_train` as the first argument.
  - Unfinished runs resume when the same plan is submitted again.
  - The table: `python scripts/posttrain/latent/collect.py <runs dir>`.
- Tests: `python -m pytest tests/unit/latent` (CPU, tiny random Llama; 22 tests). They cover:
  - the packed RiM pass == separate passes;
  - mask leakage;
  - λ / α schedules;
  - frozen parameters;
  - padding invariance;
  - train / resume / eval end to end for all five methods.

## 2. Results

Llama-3.2-1B base, the full GSM8K-Aug train set, global batch 128, LoRA r128 on q/v (13.6 M trainable),
LR 2e-4, **3 epochs for every method** (RiM: 2 epochs stage 1 + 1 epoch stage 2). Greedy decoding;
GSM8K test 1,319, GSM-Hard 1,319.

**Latency.** Batch 1, 100 GSM8K test prompts, HF eager decoding with a KV cache, one H100 (alogin3).
- **TTFT** = time to the first generated token.
- **t-answer** = time until the first answer token. For CoT it is interpolated from the token count up to
  `\boxed{`.
- **Latency** = end to end.

Python-level HF decoding makes every decode step ~15 ms, so the absolute numbers are inflated against a
served model. The *ratios* are what transfers.

| method | GSM8K | GSM-Hard | generated tokens | TTFT ms | t-answer ms | latency ms | train |
|---|---|---|---|---|---|---|---|
| no-CoT | 20.5 | 6.3 | 2.3 | 32.7 | 32.7 | 70.5 | 0.8 GPU-h H100 |
| CoT | **51.5** | **15.3** | 34.8 | 28.3 | 348.0 | 370.1 | 2.8 h RTX 3090 Ti (≈1 GPU-h H100) |
| RiM 2+1 epochs | 19.6 | 7.8 | 2.3 | 33.0 | 33.0 | 61.9 | 1.2 GPU-h |
| RiM stage 2 only, 3 epochs | 18.1 | 6.5 | 2.3 | 27.0 | 27.0 | 54.7 | 1.4 GPU-h |
| **RiM 6+2 epochs** (paper schedule) | **23.4** | 7.7 | 2.3 | 35.8 | 35.8 | 64.4 | 2.9 GPU-h |
| Coconut (from CoT; 3 x 1/3 + 1 epoch) | 19.0 | 7.9 | 2.3 | 128.8 | 128.8 | 145.2 | 1.3 GPU-h |
| ATF-lite (flow head) | 10.5 | 2.6 | 3.75 latent steps | – | – | 129.0 | 1.1 GPU-h |

Per-block / per-thought accuracy on GSM8K (answer read after k blocks or n thoughts):

| run | k or n = 1..8 (RiM) / n = 0, 2, 4, 6, 12 (Coconut) | any block |
|---|---|---|
| RiM 2+1 | 20.5 19.0 19.6 19.6 19.8 19.7 19.6 19.6 | 24.0 |
| RiM 6+2 | 23.5 24.3 24.2 24.0 24.6 23.7 24.3 23.4 | 29.8 |
| Coconut | 17.7 18.4 18.8 19.0 18.2 | – |

**Reading.**
- **CoT wins clearly at this budget.**
  - Its 51.5 % is in line with the paper's 49.1 % for the same model and data.
  - The answer costs ~35 generated tokens, ~15x the no-CoT answer latency.
- **RiM at 3 epochs did not beat no-CoT.**
  - 19.6 % vs 20.5 % on GSM8K; 7.8 % vs 6.3 % on GSM-Hard.
  - Its per-block accuracy is flat over K = 1..8 (GSM8K 20.5, 19.0, 19.6, ..., 19.6). The memory blocks carry
    no usable computation yet: the answer comes from the question, as in no-CoT. The "any block" oracle is
    24.0 %.
  - Stage 2 alone (no grounding) is slightly worse (18.1 %). Stage 1 helps a little, as in the paper's
    ablation, but not enough.
  - The paper reports 42.1 % with 6 + 2 epochs and a per-method LR search. Our 2 + 1 epochs at one LR are far
    from that. With the paper's 6 + 2 epochs RiM reaches **23.4 %** (+2.9 over no-CoT), any-block 29.8 %. The
    per-block curve is still flat, though: the gain comes from the longer training of a better readout, not from
    computation that grows with K. Paper: 42.1 %. Open: an LR search (the paper searched [1e-5, 1e-3]
    per method; a 1e-3 / 5e-4 arm runs on the workstation) and K, M.
- **TTFT.** RiM's single prefill with 32 extra tokens costs nothing measurable: 33.0 ms vs 32.7 ms for
  no-CoT. This is the method's selling point, confirmed.
- **ATF-lite** (step VAE, dz 64 x 2 registers per step, rectified-flow head, 1 AE epoch + 3 reasoner epochs):
  10.5 % / 2.6 %, on 3.75 latent steps per problem. It is below no-CoT, but it does *reason in latents*.
  - Decoding its generated latents with the AE decoder gives readable step chains. For Janet's ducks:
    `<<16-3=13>>`, `<<4-4=0>>`, `<<16*2=32>>`, `<<32*2=64>>` → answer 64 (gold 18). For the robe question:
    `<<2/2=1>>`, `<<2+2=4>>` → 4 (gold 3).
  - The chains are plausible but arithmetically wrong, and the answer follows the latent chain.
  - The latent predictor is the bottleneck (flow loss 0.40 on unit-variance latents at the end). The VAE is
    not: reconstruction CE 0.008.
  - The paper's ingredients we skipped would address exactly this: bigger chunks, CFG, RL on the latents, a
    larger model.
- **Coconut** (from the CoT run): 19.0 % / 7.9 %. Accuracy barely depends on the number of
  thoughts (17.7 % with 0, 19.0 % with 6, 18.2 % with 12), so the thoughts carry little. The paper (36.9 %)
  trains 3 epochs per stage after 6 CoT epochs, against our 1/3 epoch per stage. TTFT is 4x RiM's, because
  every thought is a sequential decode step.

**GPU-hours used.** 
- MN5: 4 acc_interactive jobs x 2 H100 (71 + 86 + 101 + 79 min) = 11.3 GPU-h, plus ~0.5 GPU-h of login-GPU
  smoke tests.
- Workstation RTX 3090 Ti: CoT (~3.5 h) and the RiM LR 1e-3 arm (in progress).
- Far below the 150 GPU-h budget.
- acc_interactive allows **2 GPUs** per job (QOS cpu=80 = 2 x 20 cores x 2 threads), runs **one job at a time**
  per user, and alogin3 is the only node.


## 1. Methods

| method | training sequence | inference | paper |
|---|---|---|---|
| **no-CoT** | question → `The final answer is \boxed{a}` | forced prefix, decode the answer | — |
| **CoT** | question → steps (`<<600*30/100=180>>`, one per line) → answer | free greedy decoding | — |
| **Coconut** | question `<bot>` [k·c continuous thoughts] `<eot>` remaining steps → answer, stages k = 1..3 then thoughts only; init from the CoT run | 6 thoughts (hidden state fed back), then forced prefix | arXiv 2412.06769 |
| **RiM** | question + memory blocks `<b><m><m></b>`; readouts trained in one packed pass | question + K = 8 blocks + forced prefix in **one prefill** | arXiv 2605.30343 |

**RiM as implemented** (the paper leaves some details open; these are our choices):
- **Tokens.** Three new tokens `<b>`, `<m>`, `</b>` (M = 2). Their embeddings live in a separate trainable
  table. Every existing embedding, the LM head and all base weights are frozen. LoRA rank 128 (alpha 128) on
  `q_proj` / `v_proj`; the same LoRA for every method.
- **Packed layout.** `[question][block 1]...[block T][readout 0][readout 1]...`. Readout t attends to the
  question and blocks ≤ t and causally to itself, never to another readout. Its position ids continue right
  after block t. The packed pass is therefore exactly one separate forward pass per readout; a unit test
  checks this against a real HF Llama.
- **Stage 1** (T = number of reasoning steps, ≤ 13 blocks). Readout 0 (after the question) predicts step 1,
  readout t (after block t) predicts step t+1, and readout T predicts the final answer.
  - Step j has weight λ_j(p) = clip(j − p·T, 0, 1), with p the stage-1 progress. All steps start at 1 and all
    reach 0 at the end of stage 1, earlier steps first.
  - The answer readout keeps weight 1.
  - Readouts at weight 0 are dropped from the sequence.
- **Stage 2** (K = 8 fixed blocks). After every block a readout predicts the answer, with weight
  α_k = k / Σk. AdamW and the LR schedule restart; the LR is halved and the LoRA dropout raised from 0.05 to 0.1.
- **Loss.** Weighted CE normalised by the total label weight of the global batch, so gradient accumulation
  and data parallelism give the exact weighted mean.

**Coconut as implemented.**
- c = 2 thoughts per step, max stage 3, and `pad_latent_to_max` (every sample of stage k gets k·c thoughts).
- A final stage uses 6 thoughts and no language steps.
- A thought is the last final-norm hidden state fed back as the next input embedding, with backprop through
  all passes.
- One KV cache across the passes; the head is left-padded so the thoughts align across the batch.

**Shared setup.**
- Llama-3.2-1B (base), bf16.
- GSM8K-Aug (`whynlp/gsm8k-aug`: 385,620 train / 500 validation / 1,319 test = GSM8K test) and GSM-Hard
  (`reasoning-machines/gsm-hard`, 1,319).
- Global batch 128, AdamW (wd 0.01 on LoRA), 4 % warmup, cosine to 10 %, grad clip 1.0, LR 2e-4.
- Greedy decoding. Exact numeric match after `\boxed{`.
- Latency: batch 1 on one H100, HF eager decoding with a KV cache.

## 4. Path to the 84B hybrid

### 4.0 Where it enters: the single anneal phase, then RL

There is no separate SFT stage: chat data is mixed into the anneal under loss masks, then RL follows.
Latent methods must therefore be expressible as *masked anneal documents* and as *RL rollouts*.

**RiM in the anneal.**
- *Documents.* A RiM document is a chat document whose assistant turn starts with K memory blocks:
  `<user>question</user><assistant><b><m><m></b> x K The final answer is \boxed{a}</assistant>`.
- *Loss mask.* The question, the block tokens and the forced prefix are masked. The loss sits on the answer
  tokens after the last block. Stage 1 adds the step readouts after earlier blocks, with weights λ_t; stage 2
  adds the answer after every block, with weights α_k.
- *Readouts via duplicate prefixes (§4.1 option 1).* Each readout becomes its own `cu_seqlens` segment
  `question + blocks ≤ t + readout t`. The masked prefix tokens of all segments then carry zero loss weight,
  and only the readout tokens carry λ_t / α_k.
  - This needs per-token loss *weights*, not only a 0/1 mask, in the SFT dataset path (`sft_dataset.py`
    builds a 0/1 mask today): a small extension.
  - Without it, use stage 2 only with α = uniform. Our ablation: stage 2 only costs 1.5 points against
    2 + 1 epochs.
- *Curriculum.* RiM's two stages map onto the anneal as a time-varying mix: RiM-stage-1 documents early in
  the anneal (λ annealed by the anneal progress, i.e. by document index), stage-2 documents late. The
  optimizer reset of the paper has no equivalent in one phase; the anneal's own LR decay replaces the stage-2
  LR drop.
- *Amount.* At our scale RiM needs ~6-8 epochs over 386k problems (~250M masked tokens, ~25M supervised)
  to show a gain. That is a small share of a 500B-token anneal, but the data must be repeated: the
  GSM8K-Aug-style step data is narrow. Rendered math/code reasoning traces (steps → readouts) are the scalable
  source.
- *Risk.* Plain CoT documents in the same anneal teach the same problems better (51.5 % vs 23.4 % here).
  RiM documents are an *additional* fast-answer mode, signalled by the memory tokens, and must not replace
  CoT documents.

**RL.**
- *RiM.* RiM needs no special RL support: the prompt contains the blocks, the policy samples the answer,
  and GRPO trains the blocks through the answer log-probs. A cheap first experiment: start from the annealed
  model and give a fraction of RL prompts the K-block prefix, with a reward on the boxed answer. This needs
  only the three token ids; no anneal change.
- *Coconut / ATF.* Both need continuous inputs during rollouts (a custom vLLM step) and have no
  likelihood-based policy gradient for the latent part. Not compatible with the single-phase plan without
  substantial engineering.

### 4.1 RiM: the cheap one

RiM adds only three tokens and a mask; inference is a normal prefill. What it needs:

**Tokens.** Three reserved or unused vocabulary ids become `<b>`, `<m>`, `</b>`, so neither the embedding nor
the tokenizer needs resizing. Train their rows with everything else (anneal LR). Our fork has no LoRA. The paper freezes the old embeddings; in Megatron that is a gradient mask on the embedding
rows (or a separate small embedding table as in `model.LatentLM`).

**Training layout.** The constraint "readout t sees blocks ≤ t but never another readout" is the hard part.

- *Attention layers* (1 in 8): express it as a mask. Either flex-attention with exactly `layout.block_mask`
  (main stream causal, readouts limited to their block, no readout-readout edges), or varlen attention with a
  prefix: readout t = query segment whose KV is `main[:end of block t] + own tokens`.
- *CKDA layers* (7 in 8): a recurrent linear-attention layer. Its state after block t already summarises
  everything before it, so no mask can say "skip readout t-1's tokens" inside one recurrent scan. Three options,
  cheapest to build first:
  1. **Duplicate prefixes (works today, no kernel work).** Every readout becomes its own document
     `question + blocks ≤ t + readout t` in the existing `cu_seqlens` packing. This is mathematically what
     the packed mask computes (the unit test `test_packed_rim_equals_separate_passes` checks exactly this
     equivalence). Gradients from all K readouts still reach the shared blocks, because the block tokens'
     embeddings are shared parameters. What changes is that each copy of a block gets its own activations;
     the summed gradient is the same.
     - Cost: K copies of a short prefix. GSM8K-like: question ~60-120 tokens + 8 x 4 block tokens, so
       ~8 x 150 = 1.2k tokens per sample instead of ~300. Negligible against 64k packed rows.
     - Long prompts (agentic, long-context) make the duplication expensive; then use 2.
  2. **State forking (tree packing).** Run the main stream once and keep the CKDA state, the short-conv
     tail and the attention KV at every block end. Each readout is then a short segment started from that
     state (`initial_state` = S_t, conv cache = the last `k-1` main tokens).
     - The chunked KDA kernels already compute chunk-boundary states. Aligning block ends to chunk
       boundaries (pad blocks to multiples of 64, or choose M accordingly) makes S_t free.
     - The backward needs `dh0` of the readout segments flowing back into the main scan. FLA's KDA kernels
       have `initial_state` + `dh0`; the cuDNN sm90 backend must be checked.
     - The same primitive gives prefix-shared GRPO rollouts (one prompt, G completions), so it is worth
       building once.
  3. **Sequential readouts.** Run the main stream with cached state, then each readout as a separate small
     forward pass (like decoding). Simple, but K+1 passes per sample; only for debugging.
- *Engram* hashes the token n-grams. Inside memory blocks the n-grams are always `<b><m>`, `<m><m>`,
  `<m></b>`, `</b><b>`, so every block gets the same table lookups: a constant per position type, harmless but
  wasted. Readout tokens in a duplicated or forked segment must hash with their *virtual* left context (the
  block-end tokens), not with the previous readout. With duplication (option 1) this is automatic. We
  recommend gating Engram off on the three special ids (one hash bucket mapped to a zero row) and checking
  both ways in the first ablation.
- *mHC / LDM residual streams* act per token: no change. *MoE*: the special tokens route like any token. The
  memory tokens may collapse onto a few experts. That is acceptable (global aux loss, no sequence aux loss),
  but log their routing entropy.
- *Sparse attention selection (page_maxpool)*: irrelevant at these lengths. For long prompts the blocks sit at
  the end, inside the local window.

**Inference / vLLM.** Nothing new. The prompt is `chat prefix + question + K blocks + "The final answer is
\boxed{"` (or, in the chat format, the blocks open the assistant turn). It is a plain prefill, and prefix
caching and CUDA graphs are unaffected. TTFT grows by the prefill of K·(M+2) extra tokens (32 at K = 8, M = 2). The memory
tokens only need ids in the tokenizer. Our measurement at 1B: [RiM TTFT](#2-results) ≈ no-CoT TTFT.

**RL.** The policy samples only the answer after the fixed blocks, so standard GRPO on the answer tokens
works unchanged. The blocks are prompt tokens, and their computation is deterministic and differentiable, so
the policy gradient trains them through the answer logprobs. vLLM rollouts need nothing new. The weakness is
exploration: on GSM8K the only stochastic tokens are a handful of answer digits. The paper's pass@8 is 10-20
points above greedy, so there is diversity, but on long reasoning tasks RiM caps the reasoning budget at K
blocks. RiM is therefore a fast-answer mode next to normal CoT, not a replacement.

### 4.2 Coconut

- **Training.** n+1 sequential passes with the hidden state fed back. A recurrent CKDA state makes this
  cheap per pass (O(1) state), but Megatron's pipeline / FSDP step assumes one forward per micro-batch.
  Doable with a custom forward loop at small n.
- **Inference.** The output hidden state becomes the next input embedding. vLLM has prompt embeddings
  but no hidden-state feedback during decode, so this needs a custom model-runner step.
- **Cost.** Our 1B numbers show the latency cost: each thought is a full decode step.

### 4.3 ATF

- **Training.** A separate chunk VAE (ATF: 512-token chunks → registers), a flow head (24 ODE steps x CFG = 48
  head evaluations per latent), a stop classifier, joint CE + flow loss. All of these are new Megatron modules.
  Inputs mix token embeddings with projected latents (an `inputs_embeds` path that the hybrid builder does not
  have yet).
- **vLLM.** Continuous outputs are fed back as inputs: a custom decode loop with the flow head on the GPU. It
  is not supported by the sampler.
- **RL.** Continuous actions. ATF uses group-relative latent and text advantages; the flow log-likelihood is
  intractable, so it is not a drop-in for our GRPO code.
- **Verdict.** The most expressive of the three, and by far the most engineering. Only worth it if a
  small-scale ATF-lite clearly beats RiM; see §2.

### 4.4 Recommendation

1. **RiM as an RL-time prompt format first.** Three reserved token ids, then K-block prompts in GRPO on
   math with an answer-only reward. It costs one config and shows whether the 84B model uses the blocks:
   compare accuracy per K, as in the table above.
2. **If that helps, add RiM documents to the anneal.**
   - The documents are masked chat documents with duplicate-prefix readouts.
   - This needs per-token loss weights in the SFT dataset path.
   - The amount is small. Keep the CoT documents.
3. If prompts get long, build CKDA state forking (§4.1 option 2). It also speeds up GRPO's shared prompts.
4. Coconut and ATF stay research items. At 1B they did not beat no-CoT within our budget (19.0 % and 10.5 %).

## 5. Open items

- **RiM's gap to the paper** (23.4 % vs 42.1 %).
  - Not done: an LR search (a 1e-3 / 5e-4 arm runs on the workstation, results pending) and K / M choices.
  - The flat per-block curve says the blocks do not yet compute.
- **Coconut was trained far shorter than the paper** (1/3 epoch per stage vs 3).
- **ATF-lite has no CFG, no RL and only step-sized chunks.** Its latent predictor is the bottleneck.
- **Single seed, greedy only, no pass@k.**
- **The latency comes from HF eager decoding,** so the absolute numbers are inflated. Ratios hold.
- **Job 49947248** (latent_l1b_e3, 4 GPUs) is pending forever with QOSMaxCpuPerJobLimit (acc_interactive
  caps a job at 2 GPUs). It was not cancelled (AGENTS.md). DONE markers in its four run dirs make it a no-op
  if it ever starts. Cancel it at your discretion.
