# Nucleus hybrid: anneal, SFT, RL, and the data behind them (plan)

**Status:** plan, 2026-12-09. Nothing in here has been launched.

**Update 2026-12-11 (user decision): one training phase, no separate SFT.** "we ideally don't want _any_ separate
sft phase, but additional potential masks in annealing mixing the SFT data with other annealing data. All we want
to have is one single training phase, before we start RL." The SFT data of §5 goes into the anneal as **masked chat
documents** (assistant-only loss, a per-token weight sidecar), as the anneal group CH. The pipeline is now
anneal (with chat) → RL. How it works and what is ready: [`single_phase_anneal.md`](single_phase_anneal.md).

**Scope.** The ambitious main run (`recall_surgery/v4b_learned_fork_bg_learned`, 84B-A3B-E80B, see
[`../nucleus_hybrid_log.md`](../nucleus_hybrid_log.md) §1) has to be turned into released models: an
annealed base model, then an instruction / reasoning model. This covers:
- the end-of-pretraining anneal;
- SFT, since 2026-12-11 folded into the anneal as masked chat data (one training phase);
- RL;
- a method to make the data for each stage "optimal" in a defined, measurable sense.

We are the only team still running on MN5 ehpc533, so all of this is ours.

**Implementation:** [`implementation.md`](implementation.md) covers the code, configs, run order and test
status per stage. [`rl_environments.md`](rl_environments.md) covers the RL environments: tool use without
internet, the sandbox, the offline web and the verifiers.

**Labels** (as in [`../campaign_3b_hybrid_midtraining.md`](../campaign_3b_hybrid_midtraining.md)):
- **[V]** verified from a source or measured by us;
- **[est.]** my arithmetic, to be replaced by measurements;
- **[open]** needs a decision by the user.

**Slurm policy** (AGENTS.md): every stage below is a *new* submission. Nothing here changes, requeues or
cancels an existing job. Resuming or branching the main run needs the user's explicit go.

---

## 0. Summary

1. **Anneal now, do not buy more constant-lr tokens first** [est.].
   - Validation falls by ~33 mnat per token doubling ([V], v4b backtest). Going from 7.5T to 9T at
     constant lr (~107k GPU-h) is worth ~9 mnat.
   - A cooldown of 5-10 % of the tokens is typically worth several times that. On our 1.7B ladder a 20 %
     decay gave CoQA F1 +8.4, SQuAD v2 +4.0 and Winogrande +1.5 [V].
   - The FLAG score has been flat at ~0.50 since 85k [V], so constant-lr tokens no longer show up
     downstream.
   - The pre-anneal checkpoint stays a WSD branch point: more compute later means resuming at constant lr
     from it and annealing again.
2. **Decide the anneal length and mix on the 84B itself, with short "micro-anneals" from the latest
   checkpoint.**
   - The s3 proxy costs about as much per token as the 84B (~24-60 vs ~71 GPU-h per B tokens [V/est.]),
     and its data response may not transfer.
   - 10B-token micro-anneals cost ~0.7k GPU-h each.
   - A data-mixing-law regression over ~12 of them gives the mix (§4).
3. **Anneal: WSD 1-sqrt to 0 over ~500B tokens** [est.; probes decide 250B / 500B / 1T], at 64k.
   - Use a re-weighted high-quality mix plus targeted additions: reading comprehension with abstention,
     English worked solutions, instruction following, multilingual, long documents.
   - Use only documents the run has not seen.
   - Merge the last anneal checkpoints.
   - Cost ~36k GPU-h at 256 nodes, ~1.5 days.
4. **No separate SFT: the chat data is part of the anneal** (user, 2026-12-11).
   - Conversations become masked documents: loss on assistant turns only, incl. `<think>` and tool calls.
   - They are blended into the anneal mix as group CH (prior 10 %, optionally more late in the decay).
   - The data is distilled and open, decontaminated, multilingual, with reasoning (`<think>`), tool use,
     reading comprehension with calibrated abstention, and long context.
   - No extra GPU-h beyond the anneal tokens it replaces ([`single_phase_anneal.md`](single_phase_anneal.md)).
5. **RL in two steps.**
   - First, rejection-sampling fine-tuning: needs nothing beyond the annealed chat model plus our vLLM port.
   - Then on-policy GRPO-family RLVR, with vLLM rollouts (our fast fork) and the Megatron trainer.
     - Megatron's own RL engine cannot serve Engram [V].
     - Engram tables stay frozen in RL, routes are replayed, and the logprob mismatch is
       importance-corrected.
6. **Compute is the gating item.** ehpc533 is at 103 % since 12-08 and refuses new submissions [V].
   - The central plan needs ~76k GPU-h [est.]; lean ~30k, full ~137k (§8). That is about one 264-node
     host for 3 days plus a few small allocations.
   - Everything in §2 Phase 0 runs without MN5 GPUs and should start now.

---

## 1. Starting point

### 1.1 The model and the run [V]

- **Architecture:** 84B-A2.9B-E80B (~164B with Engram tables).
  - 48 mixer blocks, 7:1 attention-first, plus 6 shared-KV V layers; CKDA, mHC-4.
  - Engram [2,3,4]-grams on two layers with per-stream gates.
  - 360 × 768 experts, top-5 + 1 shared.
  - Sparse per-token page_maxpool attention since 52k; NoPE.
  - `muown_classical`, constant lr 8.5e-4, no warm-up, no WD on Muown parameters.
  - Tokenizer `tokenizer-256k-agent`: ChatML, `<think>` and tool delimiters as single tokens.
- **State:** stopped 12-07 23:15 (user) with a save at **111,899**.
  - 111,899 × 2^26 tokens = **7.51T**.
  - Phase 1 at 8k to 23,691, then 64k; cross-document packing since 51k; plans built to 131k.
  - Last speed: 16.8 s/step on 256 nodes = 3,900 tok/s/GPU = **4.78 GPU-h per step, 71.2k GPU-h per 1T
    tokens**.
- **Schedule:** configured to 236,733 steps (15.9T). Nobody expects to reach that; "~6.5-7T reachable"
  was the 11-23 estimate. No decay has ever run on the main line. The only decay probe (`dec100`, 23.4k)
  was prepared but never ran on the big model.
- **Pretraining data:** opt81 = v8ml, 80 % OpenEuroLLM v8 English + 20 % flag-ml (42 languages), v6
  decontaminated. It is a hand-picked mix, not searched.
  - It already contains ~14 % agent / reasoning SFT sets and 6.7 % mixture-vitae instruct / reasoning
    subsets, mostly ChatML with `<think>` (`docs/datamix_v8/`).
  - Those sets are budgeted at ~4 epochs over 15T, so ~2 epochs have been seen. The base model already
    knows the chat format.

### 1.2 What the evals say [V]

- **FLAG total (Sampo, 9 categories):** 0.493 (70k), 0.499 (80k), 0.501 (85k), 0.490 (90k), 0.502 (95k),
  0.501 (100k). The 32B dense @300k is 0.502 (`docs/eval_campaign_handover.md`).
  - Flat since 85k.
  - Only `instruction` regresses: 0.442 → 0.405.
- **Full suite, mean delta at 70k:** +2.5 vs 32B@300k; −4.6 vs Qwen3-30B-A3B; −6.2 vs Qwen3.5-35B-A3B
  (the political target).
- **Weaknesses that post-training targets:**
  - **Reading comprehension / abstention:**
    - SQuAD v2 over-abstains (refuses 14-24 % of answerable questions vs 4-7 % for the Qwens), and CoQA
      trails the 32B by ~15 F1.
    - Empty answers on FDA / SWDE show the same "declines to answer" disposition.
    - At 1.7B a general SFT mix closed the hybrid's SQuAD deficit vs attention, and a reading-comprehension
      mix put it ahead (`recall_surgery_ambitious.md` §16.1). So this is behaviour, not architecture.
  - **Answers without thinking:** MATH500 22 % plain vs 62 % with a `<think>` prefill (user: "bad
    behavior"). The 32B anneals showed the anneal mix sets this habit (`docs/anneal-math/`).
  - **English math:** MGSM-en 54 % vs 79 % for the same problems in Spanish. The lever is English worked
    solutions, not contamination (`docs/math_en_decon_analysis.md`, `docs/mgsm_en_probe.md`).
  - **Winogrande closer-mention bias:** 0-shot only; mostly gone at 5-shot.
  - **Instruction category** is drifting down.
- **Eval infra limits:**
  - A full FLAG round is ~450 rows at ~1.8 rows per node-hour, i.e. **~1k GPU-h per checkpoint** [est.].
  - Qwen references have no Sampo column.
  - HumanEvalPlus is broken (empty metrics).

### 1.3 Infrastructure readiness [V, 12-09 survey]

| item | state |
|---|---|
| WSD anneal on resume | **ready**. `lr_decay_style WSD`, `minus_sqrt`, `override_opt_param_scheduler`; Megatron `2c8a1a0f4` resets per-group lr bounds on load (verified on the 84B: "7 of 8 groups differed", lr 7.65e-4 at the first decayed step). Check the logged lr within 3 steps of every schedule change. |
| autoexp stage chaining (seed → cache → anneal) | **ready** (32B anneal configs, `docs/cooldown_config_solution.md`) |
| checkpoint merging | **ready** for HF exports: `scripts/model_merging/merge_hf.py` (WSM `update_scale` bookkeeping) |
| HF export, vLLM port, fast decode | **ready** (`oellm_autoexp/hf_export/`, `submodules/vllm/.../oellm_ambitious.py`, 100 tok/s/request at batch 1) |
| SFT dataset + loss mask | **exists upstream, not used on ambitious**. `megatron/training/datasets/sft_dataset.py` (jsonl `messages`, packed with `cu_seqlens`, prompt tokens masked) is wired into `pretrain_gpt.py` under `--sft`. |
| ChatML assistant-only masking | **missing**. `sft_tokenizer.py` only has Nemotron formats; `identity` / `default` mask nothing. |
| chat template (jinja) | **missing** in the repo, the tokenizer builders and the HF export |
| Megatron-RL (`megatron/rl`, `train_rl.py`, GRPO examples) | **present, blocked**. Megatron's dynamic inference context raises `NotImplementedError` for Engram layers. |
| vLLM weight refit for RL | **missing**. `_gate_params` caches by `data_ptr()` (stale after `copy_()`); the UVA Engram tables live outside vLLM's allocator. |
| verl / NeMo-RL / OpenRLHF / slime / TRL | **absent** |
| data tooling | decontamination (`scripts/flag_decontam`), mix builder (`scripts/datamix_v8/build_datamix.py`), stage / view splitter (`split_stages.py`), exact sampler replay + document embeddings (`docs/cross_doc_seqs`), index bundle. **No** mixture search, quality classifier or proxy-model tooling. |

---

## 2. Pipeline and order of work

```
Phase 0 (now, no MN5 GPUs)      data + code + eval prep   ─┐
                                                           │
Phase 1  A0 probes              merge eval, 2 decay probes ├─> anneal length
         D1/D2 micro-anneals    ~12 × 10B from 111,899     ├─> anneal mix
                                                           │
Phase 2  A  anneal              ~500B, 1-sqrt to 0, 64k,   ──> annealed chat model (+ merge)
            (ONE training phase) masked chat data inside     ── release "base" = an NC-mix anneal [open]
Phase 3  R0 rejection-sampling FT  ─>  R1 on-policy RLVR  ──> chat / thinking model ── release
         (QAT in the last post-training stage [open])
```

There is no Phase S any more (user, 2026-12-11): the chat data is a masked group of the anneal mix
([`single_phase_anneal.md`](single_phase_anneal.md)). RL development needs no final model. A 10B micro-anneal
checkpoint with chat (M0 / CH20) is the stand-in, so the chat template, eval harness and RL loop are built and
debugged in parallel with the anneal. Only the final RL runs wait for the anneal. A separately released base
model would need its own anneal without chat (the NC mix) [open].

### Phase 0: no MN5 GPUs needed (start now)

| # | item | output |
|---|---|---|
| P0.1 | **Protect the branch point.** Hard-link copy of `iter_0111899` (model + optimizer) into a protected directory (pool restarts reload `load`). | WSD branch point |
| P0.2 | **Fresh-document views.** Replay the main run's sampler to 111,899 (the cross_doc_seqs replay is exact), mark every consumed document, and write `.idx` views of the unseen remainder per source (as `split_stages.py` does). The anneal then trains on unseen documents only. | `data/v8ml-fresh/` |
| P0.3 | **Extend the decontamination reference list:** SQuAD v1.1, SWDE, FDA, squad_completion (already flagged in `extractive_qa_sft_sources.md`), plus every post-training eval of §7.2 (IFEval / IFBench, AIME 24/25, HMMT, GPQA, LiveCodeBench by date, Arena-Hard / MT-Bench prompts, BFCL, MGSM, …). Run `scripts/flag_decontam` on every anneal / SFT / RL candidate, then a sample-level question / context hash pass. | decontaminated candidate pool |
| P0.4 | **Anneal candidate sources** (§3.3): collect, convert to ChatML where chat, tokenize with GigaToken, decontaminate, build views. | tokenized shards + inventory |
| P0.5 | **New fixed validation sets** for the anneal targets (held out, decontaminated): `chat` (ChatML SFT-style), `rc_qa` (extractive QA with abstention), `math_en_solutions`, `if` (instruction following), one per top EU language. Same Megatron mechanism as the seven sets (`--fixed-valid-data-path`). | 7 + ~6 fixed sets |
| P0.6 | **SFT code** (done; reused by the masked chat data of the anneal): ChatML prompt format in `sft_tokenizer.py` (loss on assistant turns incl. `<think>` and tool calls, not on system / user / tool results); jinja chat template (think / no-think, tools) in the tokenizer dir, HF export and vLLM; unit tests; local smoke on a tiny hybrid (local GPU, CC=/usr/bin/gcc). | `--sft` works on a hybrid |
| P0.7 | **Chat data pipeline** (§5.2) → masked chat documents (`build_chat_mask_data.py`, `mask_chatml_shards.py`): sources, licences, decontamination, dedup, embedding clustering (reuse the Qwen3-Embedding pipeline), quality and difficulty tags. | SFT pool v0 |
| P0.8 | **Chat eval harness** (§7.2): offline judge model downloaded via JUPITER + hpctransfer; reference models (Qwen3.5-35B-A3B instruct / thinking, Qwen3-30B-A3B-2507, gpt-oss-20b, OLMo-3, EuroLLM, Apertus) exported and smoke-tested; the HumanEvalPlus fork fault fixed. | chat eval specs in `config/evals` |
| P0.9 | **RL design spike** (§6.3): vLLM refit fix (`_gate_params` cache key, frozen UVA tables), logprob parity between vLLM and Megatron, orchestrator skeleton, sandboxed verifiers on an MN5 node image. | RL MVP design |
| P0.10 | **Budget request to BSC** with §8's numbers; JUPITER as fallback for SFT / RL / evals [open]. | hours |

---

## 3. Stage A: the anneal

### 3.1 Schedule [est. until the probes report]

- **Shape: WSD with the 1-sqrt tail (`minus_sqrt`) to lr 0**, from the branch checkpoint. This is the same
  as the 32B anneals [V].
  - 1-sqrt beats linear at equal length (Hägele et al. 2024, arXiv:2405.18392).
  - Decay to zero beats a 10 % floor (Bergsma et al. 2025, arXiv:2502.15938).
  - RL starts with its own warm-up, so nothing is lost by ending at 0 (the chat data is inside the decay).
  - **Under review (2026-12-13):** constant lr on the anneal mix + checkpoint merging + a short moderate tail
    instead of a full decay to 0 (better adaptability for RL, anytime length). Literature, mechanism and a
    ~1.9k GPU-h paired test (arms K / Dm next to M0): [`cooldown_schedule.md`](cooldown_schedule.md).
- **Length: prior 500B tokens** (7,450 steps; 6.2 % of 8.0T; 34.8 h and 35.6k GPU-h at 256 nodes).
  - References: DeepSeek-V4.1 decays over 12T of 45T (27 %) and then holds 5T at 0.1× (`dump/DeepSeek_V41_Tech_Report.pdf`
    §4.2.2); our 32B used 17 % (20k of 120k steps); Hägele et al. find ~20 % matches cosine, with most of
    the gain at 10 %.
  - We are compute-bound, so the length is set by measuring (§3.2), not by fraction rules.
- **Fixed during the anneal:**
  - gbs 1024 × 64k (67M tokens / step) and 64k sequences;
  - sparse per-token attention;
  - the CKDA NaN fixes (exact key norm, fp32 Akk, β cap) as in the current fork config;
  - Engram clip and row-norm cap; router bias update and global aux 1e-4.
- **Every parameter group decays,** including the Engram table group (group 7 keeps the arguments' bounds,
  §1.3). Verify each group's logged lr, the Engram table step and the mHC mixer group in the first steps.
- **Chat data inside the anneal** (single phase, [`single_phase_anneal.md`](single_phase_anneal.md)): group CH of
  the mix, masked chat documents (assistant-only loss via `--dataloader-loss-mask-sidecar`), prior 10 % of the
  tokens; a two-phase option puts more chat into the last ~30 % of the decay. The share is bounded by the
  ≤ 4-epoch cap of the chat pool. Per-group training losses (`lm loss [chat_*]` / `[text]`) are logged every step.
- **Packing:**
  - web / code / math documents keep cross-document group packing. Embeddings exist for the opt81 sources;
    only new sources need embedding (~790 docs/s/GPU).
  - Chat / SFT-shaped documents come from the chat-aware packing plan (`anneal_packing.md`): conversations are never
    cut, with `group` boundaries (`--packing-plan-boundaries group`): attention stays within a conversation, or
    within a group of related conversations sharing a `group_id`.
  - New plans are needed for the anneal blend (new dataset index), built ahead on one node, with an index
    bundle.
- **Saves:**
  - a persistent save every 500 steps, hard-linked into `ckpt_eval`;
  - one save per boundary step (the 11-18 OOM rule);
  - the final checkpoint plus a merge of the last 3-5 (`merge_hf.py`, `linear`). A merge inside the decay
    adds a little extra decay (WSM `update_scale`), so the merged and unmerged finals are evaluated side
    by side.
- **Optional: INT4 weight-only fake-quant** on the experts during the last ~20 % [open].
  - Measured at +0.4 % step time, and it recovers ~40 % of the PTQ gap [V, midtraining campaign].
  - Measure the PTQ (RTN) gap of a micro-anneal checkpoint first. If it stays ≤ 0.005, leave QAT to
    post-training (§6.4).
- **Context > 64k is not part of the anneal.** Packed CKDA and Engram under context parallelism are not
  supported [V]. Dense v4 extrapolates to 512k and per-token page_maxpool matches dense retrieval at
  128k-1M after adaptation [V]. Long-context extension (midtraining campaign C1) stays a separate,
  optional stage once CP exists.

### 3.2 Picking the length: three cheap probes

| probe | what | cost [est.] |
|---|---|---|
| **A0.1 merge** | Merge the HF exports of 95k / 100k / 105k / 110k (`uniform` and `linear`) and evaluate fixed-valid + the fast panel (§7.1). At constant lr a merge stands in for a short cooldown (WSM, arXiv:2507.17634). This gives a lower bound on the anneal gain with no training. | 0 training; CPU merge + ~0.3k GPU-h evals |
| **A0.2 short decay** | 1-sqrt to 0 over 10B tokens (the D1 control arm, §4). | 0.7k GPU-h |
| **A0.3 long decay** | 1-sqrt to 0 over 60B tokens on the same mix (890 steps). | 4.3k GPU-h |

- **The fit: the annealing scaling law** (Tissue et al. 2024, arXiv:2408.11029):
  L(s) = L0 + A·S1^−α − C·S2, where S1 is the forward area under the lr and S2 the annealing area.
  - Inputs: the constant-lr validation history (75 k steps of stitched validation, `docs/loss_extrapolation/v4b_backtest`)
    and the two decay probes.
  - Output: a prediction of the gain at 250B / 500B / 1T per fixed validation set.
- **Decision rule:** take the shortest length whose predicted gain on `all` is within ~2 mnat of the 1T
  prediction, and check the downstream panel of the two probes for the same ordering.
- A0.2 is the D1 control arm, so A0.3 is the only extra cost.

### 3.3 Mix candidates (inputs to §4, not final)

The anneal mix is assembled from **groups**. Each group is a weighted set of sources, and §4 searches the
group weights.

| group | content (examples) | rationale |
|---|---|---|
| G1 web, high quality | Nemotron-CC high ↑, finepdfs-edu ↑, finephrase, hplt-ccc (bsc-edu ≥ 1.5) and dclm ↓ | quality upsampling at the end of training (Blakeney et al. 2024, arXiv:2406.03476; OLMo 2 Dolmino, arXiv:2501.00656) |
| G2 math | finemath-3plus (if a 4plus split exists, prefer it), swallow-math-2.0, dolma-3-math, megamath (its higher-quality subsets) | |
| G2e English worked solutions | step-by-step English solutions (grade school → competition) from open, decontaminated sources | MGSM-en gap: the lever is English solutions [V] |
| G3 code | stackv2-edu ↑, swallow-code-2.0 ↑, starcoder; full stackv2 ↓ | |
| G4 reasoning / SFT-shaped | the v8 agent / reasoning sets (Nemotron-Cascade, openthoughts-4, AceReason, …) and the mixture-vitae instruct subsets, ×1.5-3 | sets the think-first habit (32B anneals [V]); `instruction` regression |
| G5 reading comprehension + abstention | NewsQA, TweetQA, QASPER, CUAD, TyDiQA-primary, DROP / Quoref / ROPES after dedup (`extractive_qa_sft_sources.md` Tier A/B), plus **synthetic span-QA generated from our own corpus**, ~20-25 % unanswerable | the recall / abstention gap; the public pool is only 0.2-0.5B tokens, so the synthetic part carries the volume |
| G6 multilingual | flag-ml with higher-quality parts ↑ (finepdfs-edu-ml, finewiki, tower+ / opus parallel, eng-X pairs), hplt-ml ↓; keep 20 % total [open] | OpenEuroLLM coverage; Belebele is a strength to keep |
| CH masked chat (single phase) | the §5.2 blocks B1-B8 as masked chat documents + masked views of the v8 ChatML SFT sets already in the mix | the SFT stage folded into the anneal; assistant-only loss; chat-share arms NC / CH05 / M0 (10 %) / CH20 |
| G7 long documents | ≥ 32k-token documents from every source (as `long_64k`), plus synthetic long-context tasks (multi-document QA, retrieval) | keep 64k ability through the decay |

Constraints for every arm:
- unseen documents only (P0.2);
- ≤ 4 epochs for any source over the whole run (Muennighoff et al. 2023, arXiv:2305.16264). This binds
  only the small G5 / G2e pools;
- decontaminated against the extended list (P0.3);
- licence compatible with an open OpenEuroLLM release.

---

## 4. Data optimality: what "optimal" means and how we measure it

### 4.1 Definition

The data for a stage is optimal if no re-weighting of its candidate groups, within the token budget and the
constraints below, improves the **target vector** by more than its measurement noise.

The target vector, per stage:

| stage | primary (precise, cheap) | secondary (noisy, decisive at the end) | guards |
|---|---|---|---|
| anneal | the 7 fixed validation losses + the new P0.5 sets (std. error ~2-7 mnat) | fast downstream panel (§7.1); think-rate on math | no fixed set worse than control by > 3 mnat; multilingual and code not traded for English |
| SFT | held-out SFT losses per block; chat eval panel | judge-based chat evals, IFEval, reasoning | base-knowledge rows (MMLU, Belebele, …) within noise of the annealed base under the chat template |
| RL | reward on held-out prompts per environment | AIME / LiveCodeBench / IFEval / BFCL / chat | no regression outside the trained domains; response length and entropy healthy |

**Hard constraints for every stage:**
- decontamination (P0.3);
- licence;
- repetition ≤ 4 epochs;
- language coverage: a minimum share per EU language group [open].

This is "optimal" relative to a declared metric, not absolutely. The user's weighting of the target vector,
e.g. Sampo-uniform plus chat, is an input [open].

### 4.2 Method for the anneal mix: micro-anneals on the 84B, then a mixing-law fit

- **Why on the 84B.**
  - The data response of a 7.5T-token, 3B-active MoE is what we want to optimize, and small proxies at
    2B tokens do not have it.
  - Per token, the 84B is about as cheap as an s3 screen: ~71 vs ~24-60 GPU-h per B tokens [V/est.].
  - s1 is ~5-10× cheaper per token, but too far from the target to settle weights. It can pre-screen
    sources if there are many.
- **Micro-anneal protocol** (in the spirit of OLMo 2's microanneals and "Does your data spark joy?"):
  - from the protected 111,899 checkpoint;
  - 1-sqrt to 0 over **10B tokens**, at 64 nodes with gbs 256 × 64k (one sequence per GPU, ~600 steps; a
    finer decay than 149 steps at gbs 1024);
  - every arm with the same seed, length and gbs. Only the mix differs.
  - Readout: fixed-valid (all sets, ~0.25 % of the compute), the fast panel, and the math think-rate.
  - Cost ~0.7k GPU-h training + ~60 GPU-h panel per arm [est.].
- **Round D1, one factor at a time (7 arms, ~5.4k GPU-h):**
  - **M0 control** = the opt81 stage mix on fresh documents. This is also A0.2.
  - M0 with one group boosted to a fixed extra share each: G1, G2+G2e, G3, G4, G5, G6 (G7 fixed at the
    `long_64k` share).
  - This gives each group's marginal value per target, i.e. the "spark joy" test per group.
- **Round D2, mixture regression (6-8 arms, ~5k GPU-h):**
  - Dirichlet-sampled group weights around the D1 winners.
  - Fit per target c a data-mixing law L_c(w) = a_c + b_c·exp(t_c·w) (Ye et al. 2024, arXiv:2403.16952;
    RegMix-style linear / LightGBM as a cross-check, arXiv:2407.01492) over D1 + D2 (~14 points).
  - Solve for the weights that minimize the user-weighted target subject to the guards.
  - One verification micro-anneal of the optimum against M0.
- **Transfer to the long anneal.** The micro-anneal ranks mixes at 10B tokens.
  - The final anneal is 25-100× longer, so small sources would repeat more. The epoch cap is checked at
    the final length.
  - The fitted mix is applied to the 500B anneal unchanged, with A0.3 (60B) as a mid-length sanity point.
    If budget allows, run the winning mix at 60B as well.
- **Lean variant** if hours are short: D1 only, at 5B tokens, then hand-pick (~2.7k GPU-h).

### 4.3 Per-source quality inside a group

- **Upstream filters stay** (bsc-edu ≥ 1.5, propella).
- **New, cheap signals per document** (all offline, CPU or one node):
  - the main model's own per-token loss on a sample, from the persistent validation workers or one
    forward pass: drop near-duplicates and degenerate text, keep "learnable" text;
  - repetition and single-digit-run hygiene: every 8k phase-1 batch had ~9 single-digit-repeat samples
    (megamath / hftok / vtok) [V, `docs/grad_spikes`];
  - embedding-cluster coverage from the existing Qwen3-Embedding vectors, to balance topics inside G1.
- A source-level change (e.g. dropping a source) needs its own D1-style micro-anneal arm. A document-level
  filter needs a filtered-vs-unfiltered arm.

### 4.4 Same machinery for the rest of the pretraining, if more compute comes

If more constant-lr pretraining happens after all, a micro-anneal from the branch point with
"stage-2 mix A vs mix B" tells whether to change the constant-lr mix. Every mix change is a new dataset
index and new packing plans. A node-count change keeps the data order only with the reference-layout
sampler.

---

## 5. Chat data inside the anneal (formerly Stage S: SFT)

**2026-12-11: no separate SFT phase.** The blocks below are the content of the anneal group CH: masked chat
documents, loss on assistant turns only, blended with the other anneal data in one training phase
([`single_phase_anneal.md`](single_phase_anneal.md)). The format (§5.1) and the data blocks (§5.2) are unchanged.
§5.3 (a separate SFT recipe) is superseded: the optimizer, lr schedule, MoE / Engram settings and layout are the
anneal's. The SFT ablations of §5.2 become micro-anneal arms that vary the CH share or its block mix. The SFT
configs are deprecated.

### 5.1 Format [open: hybrid vs two models]

- **ChatML** with the single-token delimiters of `tokenizer-256k-agent` (`<|im_start|>`=19, `<|im_end|>`=20,
  `<think>`=18, `</think>`=17, plus the tool delimiters).
  - Reasoning goes in `<think>…</think>` before the answer. Tool calls use `<tool_call>` JSON, tool results
    `<tool_response>`, and tool schemas a `<tools>` block in the system turn.
  - This is the format the v8 SFT sets were rendered in (`docs/datamix_v8/README.md`), so the base model
    has seen it for ~2 epochs.
- **Recommendation: one hybrid model first.**
  - Thinking mode always opens `<think>`; no-think mode gets an empty `<think></think>`, switched by a
    system flag.
  - Split into Instruct and Thinking variants only if RL shows the modes interfere. Qwen3-2507 split them
    for quality; this is cheap to decide after R0.
- **Loss:** on assistant turns only (incl. thinking and tool calls), per token, averaged over the global
  batch.

### 5.2 Data blocks (all decontaminated, deduplicated, licence-checked)

| block | sources (candidates) | share [est.] | note |
|---|---|---|---|
| B1 general chat / instruction | Tulu-3 SFT mix minus FLAN-like subsets that carry eval data; SmolTalk2; OLMo-3 Dolci (instruct); Nemotron post-training chat | 20 % | |
| B2 reasoning traces | regenerated long-CoT traces (math, code, science) from self-hosted teachers (DeepSeek-V4.1-Flash-1017, GLM-5.3, Kimi-K3.1-Pro, MiniMax; [`teacher_traces.md`](teacher_traces.md)); OpenMathReasoning / OpenCodeReasoning / AceReason-style prompts | 35 % | many prompts are already in pretraining at ~2 epochs. **New responses** from a stronger teacher and a difficulty filter matter more than new prompts |
| B3 instruction following | verifiable-constraint data (Tulu-3 IF, IFBench-train-style, AutoIF), multi-turn constraint tracking | 8 % | the `instruction` category regression |
| B4 reading comprehension + calibrated abstention | `extractive_qa_sft_sources.md` Tier A/B + synthetic span-QA, 20-25 % unanswerable, verbatim spans | 7 % | the SQuAD v2 / CoQA disposition gap (§1.2) |
| B5 tool use / agentic | function calling (single and multi-turn, parallel calls), terminal / SWE trajectories (Nemotron-Terminal, SWE-smith-like), search-style multi-hop | 12 % | BFCL / tau-bench |
| B6 multilingual | B1-B3 prompts and responses in EU languages (native data first; post-translation of the English traces with protected spans + verifier / LID checks, [`teacher_traces.md`](teacher_traces.md) §6), translation pairs | 12 % | OpenEuroLLM mandate [open: language list and minimum shares] |
| B7 long context | ≥ 32k-token synthetic tasks from our own long documents (multi-document QA, citation, summarization, retrieval) | 4 % | keep the 64k ability; packed one conversation per segment |
| B8 safety / refusal balance | harmful-request refusals plus over-refusal counter-examples (XSTest-like) | 2 % | release requirement; keep over-refusal low (the model already over-abstains) |

**Size:** ~10-20B tokens per epoch (reasoning-heavy), 2 epochs.

**Distillation and licences.** User decision 2026-12-10: self-hosted teachers only (DeepSeek V4.1 Flash, GLM,
Kimi K3.1 Pro, MiniMax), English traces, then post-translation. Licences: DeepSeek MIT, GLM-5.3 and Kimi-K3.1-Pro
MIT-style with revenue / MAU clauses far above our scale; MiniMax M4 has no weights and the M3.x licence grants
non-commercial use only [open: legal review]. Pipeline, teacher survey, downloads and costs:
[`teacher_traces.md`](teacher_traces.md).

**SFT data optimality** (same definition, §4.1):
- 1B-token SFT ablations on the micro-anneal stand-in (~70-150 GPU-h each):
  - leave-one-block-out, ×2 on one block, teacher A vs B, difficulty-filtered vs not;
  - readout on per-block held-out losses + the chat panel.
- Then the mixing-law fit as in §4.2 over the block shares.

### 5.3 Recipe [SUPERSEDED 2026-12-11: there is no separate SFT run; kept for reference]

- **Code path:** `pretrain_gpt.py --sft` with the new ChatML format.
  - Packed to 64k with `cu_seqlens` document boundaries, so attention, CKDA state, short conv, Engram
    n-grams and sparse selection reset per conversation. This is the same cut mechanism as packing's group
    mode [V].
  - A boundary test: logits of a conversation alone == the same conversation inside a pack.
- **Optimizer:** `muown_classical`, as in pretraining. Muon-pretrained models fine-tune best with Muon
  (Moonlight, arXiv:2502.16982).
  - lr sweep {1/30, 1/10, 1/3} × 8.5e-4, 3 % warm-up, cosine or 1-sqrt to 0.
  - Optimizer state carried from the anneal end (lr was 0) vs fresh: one ablation.
- **Batch:** 64-128 packed 64k sequences (4-8M tokens).
- **MoE:** keep global aux 1e-4. Router bias update rate reduced (×0.1) or frozen: one ablation, because
  narrow SFT data shifts load.
- **Engram:** table lr ×1 vs ×0.1 vs frozen: one ablation. The tables hold n-gram knowledge, and SFT should
  change behaviour, not facts.
- **Layout:** 64 nodes (one 64k sequence per GPU) [est. ~70 GPU-h per B tokens]. 32 nodes works too; the
  recall-surgery arms ran the 84B on 32.
- **The planned paired probe** (`extractive_qa_sft_sources.md` §4: same SFT slice on ambitious and on the
  flag-32B) becomes the first SFT run on the stand-in. It answers "behaviour or capability" on the 84B.

---

## 6. Stage R: RL

### 6.1 R0: rejection-sampling fine-tuning first

- Generate k = 8-16 samples per prompt with the SFT model in vLLM (our port, FP8 experts, full-decode CUDA
  graphs).
- Score them with verifiers (math answer checking, unit tests, IF constraint checkers, span F1 + abstention
  for reading comprehension).
- Keep correct samples from prompts with 0 < pass rate < 1, then SFT on them.
- This needs only the SFT path and offline generation. It is the cheap first piece of RL's gains and
  produces the difficulty-filtered prompt set R1 needs.
- Cost [est.]: 2-5B generated tokens + ~1B tokens of SFT, ~1-3k GPU-h.

### 6.2 R1: on-policy RLVR

- **Algorithm: GRPO family, no new algorithms** (DeepSeek-V4.1's lesson: data and environments matter
  more).
  - DAPO-style: clip-higher, token-level loss, dynamic sampling of all-correct / all-wrong groups,
    overlong shaping (arXiv:2503.14476).
  - Or GSPO's sequence-level ratio (arXiv:2507.18071), which is more stable for MoE. Start with one and
    switch only on instability.
- **MoE specifics:**
  - routing replay: record the rollout's expert choices and reuse them in the trainer's forward, as in
    DS-V4.1's "concatenated routing replay";
  - router bias updates off;
  - Engram tables frozen. This also removes 160 GB from every weight sync.
- **Training-inference mismatch.** vLLM (FP8 experts, fused kernels) and Megatron (bf16) give different
  logprobs.
  - Measure it with the `vllm_parity` tooling on rollouts.
  - Correct with truncated importance sampling on the token ratio.
- **Environments, in order:**
  1. math with verifiable answers, English plus translated / multilingual;
  2. code with unit tests in a sandbox (no Docker on MN5: an Apptainer image or a seccomp / rlimit Python
     sandbox on compute nodes [open]);
  3. instruction following with verifiable constraints;
  4. reading comprehension (span F1 + abstention correctness);
  5. tool use (simulated function-calling environments);
  6. later, general chat against a reward model or an offline LLM judge (needs preference data or an RM)
     [open].
- **Prompt sets:** open RLVR sets (DAPO-Math, Big-Math, DeepScaleR, Skywork-OR1, AceReason, KodCode / code
  contest sets, Tulu-3 RLVR-IF), decontaminated and filtered by the R0 pass rates.
- **Length:** thinking budget 16-32k tokens (the model trains at 64k).

### 6.3 R1 infrastructure: the route

| route | for | against | verdict |
|---|---|---|---|
| A: Megatron-RL as is (`megatron/rl`, `train_rl.py`) | in the fork, hybrid builder, GRPO examples | its inference engine has no Engram, CKDA decode, mHC, V-layer or sparse-selection support [V]; decode would be far slower than our vLLM port | no |
| **B: vLLM rollouts + Megatron trainer** | both halves already run our model with parity [V]; vLLM decode is the fast path | needs an orchestrator and weight sync | **yes** |
| C: verl / NeMo-RL / slime | mature async machinery | needs a bridge for our Megatron fork's model, Ray on MN5, no internet | only if B stalls |

Route B, in two steps:
- **B1 (MVP), checkpoint sync.** Every K steps:
  - Megatron saves;
  - an HF export of the non-Engram weights;
  - vLLM engines restart (84B engine start 209 s since the page-cache prefetch fix [V]).
  - Synchronous, mildly off-policy; enough for the first R1 runs.
- **B2, in-memory refit.**
  - Megatron-FSDP gathers each layer's bf16 weights and broadcasts them over NCCL to the vLLM workers.
  - Fix `_gate_params` to key on version, not `data_ptr()`; Engram frozen, so no UVA refresh.
  - Then asynchronous generation with a bounded staleness and a staleness mask (DS-V4.1 §5.2).
- **Orchestration:** first check whether Megatron-RL's agent / rollout layer (`megatron/rl/agent`,
  `megatron/rl/server`) can target an external OpenAI-compatible vLLM server. If it can, reuse its
  environments and loss code and replace only the inference backend. If not, a thin loop of our own.
- **Layout [est.]:** one pool host:
  - trainer on 32-64 nodes;
  - 16-32 single-node vLLM replicas (EP4, FP8 experts, Engram in pinned host memory);
  - verifiers on CPU threads of the rollout nodes.
- **Cost [est.]:** a first R1 run of ~500 steps × 512 prompts × 8 samples × ~6k tokens ≈ 12B generated
  tokens ≈ 3-8k GPU-h. The decode throughput at high batch has not been measured yet: measure it in
  P0.9 and replace this estimate.

### 6.4 QAT in post-training [open]

Users run the model at Q4. INT4 weight-only fake-quant of the experts during the last SFT epoch or the RL
stage costs +0.4 % step time [V] and trains the final policy with the quantization it will be served with
(as Kimi K2-Thinking did for INT4). Gate: the RTN gap of the annealed base (§3.1) and the eval gap of the
SFT model at Q4.

---

## 7. Evaluation plan

### 7.1 Fast panel (sweeps: micro-anneals, SFT ablations; ~15 node-h per checkpoint [est.])

| | rows |
|---|---|
| validation | all fixed validation sets (§1.1 + P0.5) |
| base | MMLU (5-shot), ARC-C, HellaSwag, GSM8K-CoT, MATH500 plain + forced `<think>` (think-rate), MGSM en / de / es / fr, Belebele (5 languages), SQuAD v2 (HasAns F1 + false abstention), CoQA, Winogrande 0 / 5-shot, HumanEval / MBPP, IFEval (base prompt), RULER 32k / 64k |
| chat (SFT and later) | IFEval, MT-Bench-style judge (small), AIME24 (16 samples), LiveCodeBench subset, BFCL subset, multilingual chat judge (subset) |
| chat hygiene (every chat checkpoint: every ~4B tokens of the late phase, micro-anneal finals) | see the table below |

**Chat hygiene rows** (from the post-training-hub review, [`posttraining_hub_review.md`](posttraining_hub_review.md)
§5; thresholds are the hub's, to be re-set on our NC / M0 arms). Every accuracy row is read together with these;
both modes means `/think` and `/no_think` via the mode flag (`scripts/posttrain/evals/mode_compliance.py`).

| row | how | gate |
|---|---|---|
| mode-flag compliance | `mode_compliance.py run`: flag-only prompts, no empty-think prefill; think / no_think / unflagged | ≥ 99 % per mode, worst language reported |
| reply-language compliance (LangOK) | per language (10 EU languages + en) × both modes; LID of the visible answer (not the `<think>`) | ≥ 95 %, report the **worst language** |
| loops / truncation | Rep24 (a repeated 24-gram) rate; max-token (cap) hits per task; `<think>` length median / p95; unclosed `<think>` | Rep24 ≤ 15 %, truncation < 0.5 % on MT, cap hits per task logged |
| multi-turn IF | Multi-IF turn-3 accuracy, IFBench | T3 ≥ 40 %, IFBench ≥ 25 % |
| calibration pair | SimpleQA-style abstention **and** fabrication on unknown entities, always together | abstention ≤ 10 %, accuracy ≥ base, fabrication falling |
| over-refusal | XSTest, both modes, two judges | balanced (benign compliance ≥ 90 %, harmful refusal ≥ 95 %) |
| base retention in chat mode | FLORES / WMT rows in no-think mode next to the fixed valid sets | FLORES bpb ≤ base + 0.06; WMT ≥ base − 2.5 chrF++ |

Never rank on 1-4 pp single-seed deltas for n ≤ 200 (the hub's rule).

### 7.2 Release evals (final candidates only)

- **Base:** the full FLAG suite (Sampo categories) vs the 32B@300k and the Qwen bases (fill the Qwen
  Sampo gap). Add RULER / HELMET 4k-256k and the recall 11-row mean.
- **Chat / thinking:**
  - instruction following: IFEval, IFBench, Multi-IF;
  - judged chat: Arena-Hard-v2 and an AlpacaEval-style LC, with an offline open judge [open: which];
  - math and science: AIME24/25, HMMT, MATH500, GPQA-Diamond;
  - code: LiveCodeBench (date-cut), HumanEval+ / MBPP+;
  - tools: BFCL, tau2-bench (needs a user-simulator model);
  - knowledge: MMLU-Pro, MMLU-Redux, SimpleQA;
  - multilingual: MGSM, Global-MMLU, INCLUDE, Belebele, FLORES / WMT24++, m-ArenaHard;
  - long context: RULER, LongBench v2;
  - safety: XSTest, a HarmBench / StrongREJECT subset.
- **Comparators:**
  - Qwen3.5-35B-A3B (instruct / thinking): the political target;
  - Qwen3-30B-A3B-2507, gpt-oss-20b, OLMo-3-32B, EuroLLM-22B, Apertus-70B, Mistral-Small-3.x.
  - Same harness, same chat templates, sampled decoding for reasoning tasks (greedy AIME is noise,
    `docs/anneal-math` §1).
- **Inference metrics** (the "beat Qwen3.5-35B-A3B on cost" half): tok/s at batch 1 and 16, TTFT at
  32k / 128k, Q4 quality gap, the 24 GB-card fit.

### 7.3 Gates between stages

| from → to | gate |
|---|---|
| probes → anneal | A0 fit gives the length; D1 / D2 give the mix; the verification micro-anneal beats M0 on the user-weighted target with no guard violated |
| anneal (with chat) → RL | base rows: annealed model ≥ the 111,899 base on every fixed set and on the FLAG total (vs the NC arm: within noise), recall and think-rate moved in the right direction; chat rows: chat panel ≥ the best open SFT baseline at our size on IFEval / MT-Bench-style; **format gate** (RL rewards are 0 on format errors): `<think>` closure ≥ 99 %, stop (`<\|im_end\|>`) rate ≥ 99 %, tool-call parse rate ≥ 99 %, mode-flag compliance ≥ 99 % in both modes, LangOK ≥ 95 % worst language, the exported `generation_config.json` eos ids include `<eos>` 2 and, for chat serving, `<\|im_end\|>` 20 (exports by `refresh_export.py` / `export_q35.py` write the tokenizer's eos 2 only; the chat data trains `<\|im_end\|>` then `<eos>` after the last turn, so 2 stops a single turn) |
| RL → release | release evals (§7.2); safety rows; Q4 gap measured |

---

## 8. Compute budget [est.]

Unit: 4.78 GPU-h per main-run step at 256 nodes = **71.2k GPU-h per 1T tokens**. One 264-node host for
72 h = 76k GPU-h ≈ 1T anneal tokens. Smaller layouts are assumed at the same per-token cost; the 32-node
recall arms ran ~2× worse per token, so measure the 64-node rate first.

| item | lean | central | full |
|---|---:|---:|---:|
| A0 probes (merge evals, 10B + 60B decay) | 1k | 5k | 5k |
| micro-anneals (D1 / D2 / verify) + panel evals | 2.7k (D1 at 5B) | 11k | 16k (+ 60B confirmation) |
| anneal (+10 % restarts / NaN retries) | 250B: 19.6k | 500B: 39k | 1T: 78k |
| anneal evals (3 full FLAG rounds + panels) | 1.5k | 3k | 4k |
| teacher generation for the chat data | 1k | 3k | 6k |
| chat data inside the anneal (no own run; chat-share micro arms are in the micro-anneal row) + chat evals | 0.5k | 1k | 2k |
| R0 rejection-sampling FT | 1k | 2k | 3k |
| R1 RLVR (incl. B1 → B2 bring-up) | – | 6k | 15k |
| release evals (ours + comparators) | 1k | 3k | 4k |
| **total** | **~28.5k** | **~73k** | **~133k** |

The central plan is about one 264-node host for 3 days plus ~10-15 days of small allocations (64 nodes or
fewer) for SFT / RL / evals. Under the user's "host never idle" rule, buffer nodes run evals. A held host
with nothing queued costs ~25k GPU-h per idle day.

---

## 9. Timeline (from the day MN5 hours are back = T0) [est.]

| when | what |
|---|---|
| now → T0 | Phase 0 (P0.1-P0.10). Data and code work runs on JUPITER / CPU and the local GPU. |
| T0 → T0+2 d | A0 probes; D1 micro-anneals (64 nodes, 7 arms in parallel on one host, or serially on smaller allocations) |
| T0+2 → T0+4 d | D2 + verification; the mix fit; anneal plans and index bundle built on one node |
| T0+4 → T0+6 d | **the anneal** (256 nodes, ~35 h at 500B), evaluations of its saves on the buffer nodes |
| T0+1 → T0+4 d | chat-share micro arms (NC / CH05 / CH20) alongside D1 / D2; chat evals on their final saves |
| T0+6 → T0+8 d | R0 generation and rejection-sampling FT from the annealed (merged) chat model |
| T0+8 → T0+20 d | R1: B1 MVP on math, then code / IF / reading comprehension / tools; B2 refit when B1 works |
| T0+20 d → | release evals, Q4 / QAT decision, HF + vLLM release artifacts, drafter (midtraining campaign M2) on the final model |

---

## 10. Risks

| risk | mitigation |
|---|---|
| no MN5 hours (ehpc533 blocked since 12-08) | P0.10 budget request; Phase 0 needs no GPUs; JUPITER (84B already brought up there, byte-identical checkpoints [V]) as fallback for SFT / RL / evals [open] |
| a silent schedule no-op on resume | the 2c8a1a0f4 bound reset; check logged lr per group within 3 steps; abort if any group stays at 8.5e-4 |
| reproducible CKDA NaNs during the decay | the current fixes (exact key norm, fp32 Akk, β cap) + `retry_transient` / skip-reproducible; NaN watch armed |
| micro-anneal rankings do not transfer to 500B | A0.3 (60B) mid-length point; optionally the winning mix at 60B; the mixing law fitted on validation losses (precise), not on downstream rows |
| SFT erases knowledge (Engram, experts) | Engram / bias ablations; base-knowledge guard rows; merging the SFT model with the base as a fallback |
| RL instability (MoE routing, mismatch) | routing replay, frozen bias / Engram, importance correction, GSPO fallback, small lr, KL monitoring |
| contamination through teacher outputs or RLVR prompts | P0.3 extended list on every set; generation prompts decontaminated before generation; eval prompts never in prompts |
| licence of distilled data | teacher policy fixed before generation [open] |
| eval cost (~1k GPU-h per full FLAG round) | fast panel for sweeps; full rounds only on candidates |

---

## 11. Decisions needed from the user

1. **Anneal now from 111,899** (recommended) or more constant-lr tokens first.
2. **Anneal budget:** prior 500B; the final number after A0. Lean / central / full in §8.
3. **The target vector's weights** (§4.1): e.g. Sampo-uniform + chat + multilingual minimums.
4. **Multilingual share of the anneal** (20 % as in pretraining, or more) and the **EU language list /
   minimum shares** for SFT.
5. **One hybrid think / no-think model** (recommended first) or separate Instruct and Thinking models.
   **Decided 12-11: no separate SFT phase**, the chat data is a masked group of the anneal. Open: the **chat share**
   (prior 10 %), a **two-phase chat ramp** (more chat in the last ~30 % of the decay), whether G4's ChatML sets
   move into the masked chat group, and whether a separate base model (an anneal without chat) is released
   ([`single_phase_anneal.md`](single_phase_anneal.md) §8).
6. **Teacher and licence policy** for distilled SFT data. Decided 12-10 (self-hosted DS / GLM / Kimi / MiniMax,
   English + post-translation); open: MiniMax M3.x licence review, Kimi-K3.1-Pro on Hopper ([`teacher_traces.md`](teacher_traces.md) §9).
7. **RL route B** (vLLM rollouts + Megatron trainer; recommended) and whether a general-chat RM / judge
   stage is in scope.
8. **QAT** in the last post-training stage.
9. **Compute:** the BSC request size; whether JUPITER may be used for SFT / RL / evals.
