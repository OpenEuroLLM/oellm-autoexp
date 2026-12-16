# One training phase: chat data inside the anneal (masked chat documents)

**User decision, 2026-12-11:** "we ideally don't want _any_ separate sft phase, but additional potential masks in
annealing mixing the SFT data with other annealing data. All we want to have is one single training phase,
before we start RL."

The pipeline is therefore **anneal (with chat data, assistant-only loss) → RL**. The SFT blocks of README §5.2 become
a group of the anneal mix (`CH`) whose documents carry a per-token loss mask. The `sft_ambitious*` configs are
deprecated. Their code (Megatron `--sft`, the ChatML renderer, `build_sft_jsonl.py`) stays: the renderer and the
normalization are reused by the new tools.

Contents: [1 Data format](#1-data-format-tokens--a-loss-weight-sidecar) ·
[2 Megatron](#2-megatron-what-the-flags-do) · [3 Tools](#3-tools-making-masked-chat-data) ·
[4 Configs](#4-configs) · [5 Schedule](#5-schedule-chat-share-thinking-traces-format) ·
[6 Tests](#6-tests-and-results) · [7 Launch readiness](#7-launch-readiness-what-exists-what-is-missing-the-commands) ·
[8 Open items](#8-open-items-and-decisions)

---

## 1. Data format: tokens + a loss-weight sidecar

A masked chat dataset is a normal Megatron indexed dataset plus a sidecar:

| file | content |
|---|---|
| `<prefix>.bin` / `.idx` | int32 tokens, one document per conversation, exactly like the pretraining chat shards: ChatML rendering + `<eos>`, **no stored `<bos>`** (the anneal runs with `--dataloader-add-bos`, which puts it back at load time) |
| `<prefix>.lossmask` | one uint8 per token, in the same order as the `.bin`: a weight **level** |
| `<prefix>.lossmask.json` | `{"format": "oellm-lossmask-v1", "num_tokens", "num_docs", "weights": [0.0, 1.0], "bos_stored": false, "drop_continued": true, …provenance}` |

- **Levels and weights.** Level `k` maps to `weights[k]` (at most 256 levels). The default is a 0/1 mask. Graded
  weights need no format change: down-weighted spans, a reasoning weight (`--think-weight` in the tool = level 2),
  or RiM-style curricula (see "per-token weights" below).
- **Alignment.** The weight of token *j* is the weight of *predicting* token *j*, so it masks the label at position
  *j − 1*. The BOS added by the loader weighs 0.
- **What gets loss 1.** The rule is Megatron's SFT ChatML rule (`sft_tokenizer.py`, token-identical to the HF chat
  template `chat_template_oellm.jinja`):
  - every assistant turn's content, including its `<think>…</think>` block (the empty `<think>\n\n</think>\n\n` of
    no-think turns too), its `<tool_call>` blocks and its closing `<|im_end|>`;
  - the final `<eos>` after the last assistant turn (the stop signal, as the RL single-turn eod rule);
  - **not** system turns (incl. the `<tools>` block), user turns, tool results, the `<|im_start|>assistant\n`
    headers or the `\n` between turns.
- **`drop_continued`** (default true). The anneal packs documents into 64k samples, so the conversation that
  straddles a sample boundary is cut. The tail part of the next sample would train assistant tokens without their
  prompt. It weighs 0: a chat turn is never trained without its beginning in the same sequence.
- **Why a sidecar and not new token ids or a second .bin/.idx.** Every tool that reads token datasets keeps working
  unchanged: blends, the shared dataset cache, index bundles, packing-plan extraction, fresh-document views,
  decontamination scans, `build_datamix.py` / `build_anneal_mix.py` (they glob `*.idx`; the sidecar ends in neither
  `.bin` nor `.idx`, so it is never mistaken for a dataset). The dataset cache key (document / sample / shuffle
  indices) does not depend on the sidecar.
- **Views.** A view (an `.idx` with a subset of documents, `.bin` hard-linked) keeps the original byte offsets, so
  the sidecar is linked next to it. `fresh_doc_views.py` now links `.lossmask` / `.lossmask.json` along with the
  `.bin`. The size check is against the whole `.bin`, not the documents the view lists.

## 2. Megatron: what the flags do

Megatron `dc8e26260` + `f32546316` (`oellm/v0.19-hybrid`):

| piece | file |
|---|---|
| sidecar reader / writer (numpy only) | `megatron/core/datasets/loss_mask_sidecar.py` |
| `GPTDatasetConfig.loss_mask_sidecar`, `GPTDataset._sample_weights` / `_get_document_weights` (BOS, continued parts), `_sample_from_text(token_weights=…)` | `megatron/core/datasets/gpt_dataset.py` |
| packing-plan sequences: per-segment weights (plain segments 1, continued masked segments 0) | `megatron/core/datasets/packing_plan.py` (`plan_weights`) |
| `--dataloader-loss-mask-sidecar`, `--log-loss-groups NAME=REGEX …` | `megatron/training/arguments.py` |
| per-group training loss | `megatron/training/loss_groups.py`, `pretrain_hybrid.py` |
| loss_func token count = tokens with a nonzero weight | `pretrain_hybrid.py` |
| config plumbing for the GPT entry point (no groups there) | `pretrain_gpt.py` |

- **`--dataloader-loss-mask-sidecar`**: every dataset of the blend (and every fixed validation set) that has a
  sidecar gets `loss_mask *= weights`. Datasets without one are untouched (one `stat` per dataset at build time;
  the decay probes, which read only the main run's stream, switch it off).
- **Loss normalization: `--loss-token-floor 1` (the anneal default since 2026-12-13,
  [`anneal_hub_actions.md`](anneal_hub_actions.md) §1).** A micro-batch's summed loss is divided by
  max(its loss tokens, ⌈F × its label positions⌉). A micro-batch is one 64k sequence from **one** blend dataset
  (the BlendedDataset draws whole samples).
  - F = 1: every loss token weighs 1 / 65,536, a token mean with a constant denominator. **A dataset's gradient
    share = its blend weight × its per-sample loss fraction** (measured: B1 0.62, B2 0.84, B5 0.77, B6 0.73;
    `chat_shard_check.py`). Text samples are unchanged.
  - F = 0 (the main run's mean, still used by the decay probes): each micro-batch is averaged over its own loss
    tokens, so the blend weight is the gradient share and a token's weight is 1 / (loss tokens of its sample).
    A short answer after a long prompt (B4 / B7) then weighs ~10³× a text token (measured on a synthetic B7:
    2,205× on average over its loss tokens, up to 21,845×).
  - Masked tokens count in neither the numerator nor the denominator. The `lm loss` report keeps the true token
    count. The MoE aux / z-loss scaling is untouched (unlike `--calculate-per-token-loss`, which would rescale
    the aux loss by ~1 / tokens). A micro-batch with no loss token contributes 0.
- **Graded weights.** `num_tokens` counts tokens with weight ≠ 0 (identical for 0/1 masks). A weight of 0.25 then
  really gives that token a quarter of a token's share; with a sum-of-weights denominator a uniformly down-weighted
  sample would be renormalized back up. The reported `lm loss` of such a sample is the weighted sum / count.
- **`--log-loss-groups chat_new=/chat_sft/ chat_v8=-masked/ text=.`** logs `lm loss [NAME]` every step (TensorBoard /
  W&B like `lm loss`). A group is the set of blend datasets whose path matches (first match wins). The sample's
  `dataset_id` is pushed at read time and popped in `forward_step` (also through the packed-doc-attention
  prefetch). Training mode only: validation has its own per-set losses. Needs TP 1, which all our layouts use. A
  group with no sample in a step logs NaN (a gap in the curves). A packing-plan sequence counts for the dataset of
  its first segment.
- **Compatibility:**
  - document masking / cu_seqlens: unchanged, every conversation is its own segment;
  - BOS: the sidecar asserts `bos_stored` is false when `--dataloader-add-bos` is on (no double BOS);
  - packing plans: masked segments get their weights; group / doc boundaries as before (README §3.1: chat uses
    `doc` boundaries);
  - index bundle and shared cache: keys unchanged, so a bundle built for a blend stays valid;
  - resume and data order: the weights are a pure function of (dataset, document, offset), so a resume or a node
    count change with the reference-layout sampler gives identical masks;
  - CP > 1: the weights travel inside `loss_mask`, so the CP split handles them; the group report needs TP 1.

**Per-token weights (coordinator request).** Implemented as levels + a per-dataset table. A step-dependent
curriculum (RiM-style annealed step weights) can be added two ways, neither implemented:
- **per phase:** hard-link the same `.bin` / `.idx` / `.lossmask` under a second prefix whose `.lossmask.json` has
  another `weights` table, and switch prefixes at a phase transition (each phase is its own blend anyway);
- **in the run:** scale the loss of one group by a function of the iteration in `loss_func`. The groups are
  already known there (`loss_groups.pop`); a `--loss-group-weight-schedule` would multiply the masked losses of
  the group's samples.

## 3. Tools: making masked chat data

### 3.1 `scripts/posttrain/anneal/build_chat_mask_data.py` (new conversations)

```
python scripts/posttrain/anneal/build_chat_mask_data.py \
    --input '/path/traces/*.jsonl.gz' [--input more ...] \
    --out-dir /gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft/<block>/<dataset> \
    --tokenizer /gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent \
    --workers 32 --valid-fraction 0.002 --valid-max 2000 [--think-weight 1.0] [--max-tokens 65536]
```

- **Input.** jsonl / jsonl.gz / json / parquet, one row per line; the format is detected per row with
  `build_sft_jsonl.py`'s normalization:
  - OpenAI `messages`, incl. `reasoning_content`, `tool_calls`, `tool` turns and row-level `tools`; this is what
    `oellm_autoexp/traces` writes (`{"id", "source", "messages", "meta"}`);
  - ShareGPT `conversations`;
  - prompt / response pairs;
  - **`messages` as a list of conversations** (a packed SFT line): each conversation becomes its own document.

  Trailing non-assistant turns are cut. Dropped: rows with no assistant turn or an empty one, unparsable rows, a
  token straddling a loss span, and conversations longer than `--max-tokens`. That limit includes the BOS added at
  load time; the default 65536 means a conversation fits one 64k sequence.
- **Output.**
  - shards `<out-dir>/<input stem>_<k>_text_document.{bin,idx,lossmask,lossmask.json}`, k = `--docs-per-shard`
    input rows (200k) each;
  - held-out conversations (hash of the conversation id) in `<out-dir>/valid/…`: use one as the P0.5 `chat` fixed
    validation set;
  - `datamix.txt` (`<tokens> <prefix>` per shard, a Megatron `--data-args-path` blend), `manifest.json` (docs,
    tokens, loss tokens, loss fraction, drops by reason, a length histogram).
- **Streaming, multiprocess, resumable.** The main process streams rows and a pool of `--workers` tokenizes. The
  `.lossmask.json` is written last, so a shard that has it is complete. A rerun skips complete shards and rewrites
  partial ones byte-identically.
- **Directory layout the mix expects** (`config/posttrain/anneal_groups_v1.yaml`, group `CH`):
  `anneal_sources/chat_sft/{B1_general,B2_reasoning,B3_if,B4_rc,B5_tools,B6_multilingual,B7_long,B8_safety}/<dataset>/*_text_document`.
  The glob is non-recursive, so `valid/` stays out of the training mix.
- **Multi-turn tool conversations** for `B5_tools` come from [`tool_traces.md`](tool_traces.md) (`tool_traces.py export`
  -> this tool). Their rows carry the `<tools>` block inline in the system text: `build_sft_jsonl` drops a message-level
  `tools` field, which affects the agentic rows of `traces.py convert` (tool_traces.md §5).
- **Decontamination.** The `.bin` / `.idx` are ordinary pretraining-style shards, so `scripts/flag_decontam` scans
  them directly. Dropping documents afterwards means writing a view, with the sidecar linked.

### 3.2 `scripts/posttrain/anneal/mask_chatml_shards.py` (chat data already tokenized)

The v8 agent / reasoning SFT sets in the pretraining mix (G4: Nemotron-Cascade, AceReason, openthoughts, …) are
already ChatML-tokenized. Their masks follow from the token ids alone (`<|im_start|>`=19, `<|im_end|>`=20,
`assistant`=241506, `\n`=123), with the same rule as §1:

```
python scripts/posttrain/anneal/mask_chatml_shards.py \
    --src-root /gpfs/projects/ehpc533/users/korbip/data/v8ml-fresh/s3 \
    --out-root /gpfs/projects/ehpc533/users/korbip/data/v8ml-fresh-masked/s3 \
    --prefix-glob 'Nemotron-Cascade-SFT-Stage-1/**/*_text_document' --workers 8
```

- It writes **masked views**: `.bin` / `.idx` hard-linked, plus the sidecar. The source tree is never written, so
  the same documents stay available unmasked (G4) and masked (`CH_v8_sft_masked`) under two prefixes.
- Documents without turns keep weight 1.
- `mask_chatml_summary.tsv` lists, per view, the documents with turns and the masked fraction: it shows which
  shards are really ChatML.
- Its masks equal `build_chat_mask_data.py`'s on the same conversations (test).

## 4. Configs

| file | change |
|---|---|
| `config/posttrain/anneal_groups_v1.yaml` | new group **CH** (masked chat): the README §5.2 blocks B1-B8 as extras (shares 20/35/8/7/12/12/4/2 % of the new-data part) + `CH_v8_sft_masked` (30 %); `fixed: [G7, CH]`; **`default_shares: {CH: 0.10}`**, so every arm carries 10 % chat unless it sets CH itself; new arms **NC** (no chat = the old pure stage mix), **CH05**, **CH20** |
| `scripts/posttrain/anneal/build_anneal_mix.py` | `default_shares` (an arm's reference = base + defaults; extras of other groups stay out of M0) |
| `anneal_base_mn5.yaml` | `dataloader_loss_mask_sidecar: ${aux.chat_sidecar}` (true), `log_loss_groups: ${aux.loss_groups}`; header: loss normalization; the P0.5 chat valid set via `aux.extra_valid_*`. **Fixed: the fixed-valid list** (`oc.concat` returned a list detached from the root, so `${aux.valid_root}` did not resolve: every anneal config failed to render before this) |
| `anneal_micro_mn5.yaml` | D1 arms now include CH at 10 %; sweep entries NC / CH05 / CH20 |
| `anneal_final_mn5.yaml` | optional **two-phase chat ramp**: `aux.late_mix=<mix> aux.late_frac=0.3` adds a phase transition at end − 0.3 × steps; `aux.phase=1` exits there (`exit_interval` = the transition, so the monitor never resumes phase 1 into phase 2 with the wrong mix); `aux.phase=2` trains the rest on `late_mix`, same output dir; job names `…_p1` / `…_p2` |
| `anneal_decay_probe_mn5.yaml` | sidecar flag and groups off (the main run's own stream, 900 shards) |
| `sft_ambitious_mn5.yaml`, `sft_ambitious_smoke_mn5.yaml` | marked **DEPRECATED** (kept as a reference / fallback) |

## 5. Schedule: chat share, thinking traces, format

- **How much chat.** The epoch cap (≤ 4) binds:
  - 10 % of a 500B anneal is 50B chat tokens (masked tokens included), against a planned SFT pool of 10-20B
    tokens: 2.5-5 epochs;
  - a 10B micro-anneal at 10 % is 1B chat tokens.

  Rule: `share ≤ 4 × pool / anneal tokens`. The micro-anneal arms NC / CH05 / M0 (10 %) / CH20 measure what the
  share costs on the base targets (fixed valid sets, base panel) and buys on the chat targets (the P0.5 `chat`
  set, chat evals of the final save).
- **More chat late in the decay.** A two-phase final anneal (§4) puts most chat where the lr is low. Example: 5 %
  for the first 70 % and 20 % for the last 30 % of a 500B anneal is 17.5 + 30 = 47.5B chat tokens. This sits close
  to an SFT stage at the end of the decay, without a second optimizer phase or warm-up.
  - It costs a second enqueue at the transition, and a packing plan / index bundle per phase.
  - A continuous ramp inside one blend would need time-varying blend weights in Megatron's blending index (not
    implemented).
- **Thinking traces vs 64k.** The anneal trains at 64k throughout, so traces up to ~64k fit as one document.
  `--max-tokens 65536` drops longer conversations. For multi-turn agent traces over 64k, cut the trajectory into
  prefix-consistent pieces when building the data.
  - A conversation cut at a sample boundary loses its tail (`drop_continued`). The expected loss is about half the
    length-weighted mean conversation / 64k: ~12 % of chat tokens at a 16k length-weighted mean.
  - Packing plans with `doc` boundaries for the chat datasets avoid the cut (README §3.1), at the cost of building
    plans for the anneal blend.
- **Late chat ramp (pending the user's decision on the numbers).** `config/posttrain/anneal_groups_v1.yaml`
  `ramps.chat_late`: transition at **70 % of the decay** (`start_frac 0.70` = `aux.late_frac 0.3`), early arm
  CH05, late arm **CH20L** (CH = 20 %, behaviour blocks B1 / B3 / B6 / B8 weighted up through `extra_fractions`),
  `min_late_share: {CH: 0.20}`. `build_anneal_mix.py --ramp chat_late --anneal-tokens 500e9` builds both mixes
  and checks the late share and the epoch caps summed over both phases. The hub's evidence: a chat ramp that
  starts only in the last 5-10 % (lr < 5 % of peak) changes little ([`posttraining_hub_review.md`](posttraining_hub_review.md) §4.1).
- **Epoch caps (enforced).** `epoch_caps.default: 4` (large verified reasoning pools: B2, `CH_v8_sft_masked`), CH
  behaviour sets and G4-IF `max_epochs: 2`. `build_anneal_mix.py` does not write a mix whose extra exceeds its cap
  at `--anneal-tokens` (exit 2; `--epoch-caps warn|off`). Today's pool (5.5B chat tokens, of which 4.7B B2)
  supports ~2-4 % chat in a 500B anneal under these caps; 10-20 % needs the bigger pool (`datasets.md` §6).
- **Packing cuts cost 14-16 % of the reasoning loss tokens.** Without packing plans, `drop_continued` zeroes the
  tail of the conversation that straddles a 64k boundary: per-sample loss fraction 0.84 vs 0.98 per token for
  B2. Long-context chat (B7, 32-60k conversations) keeps its answer in **~30 % of the conversations** (the answer
  sits at the end; the synthetic B7 simulation has a median of 0 loss tokens per sample). B7 needs packing plans
  with `doc` boundaries, or conversations ≤ 16-32k.
- **The think tokens.**
  - Every assistant turn opens a think block: the reasoning, or the empty `<think>\n\n</think>\n\n` of no-think
    data. Both are trained, so the model learns both modes in one phase (README §5.1, a hybrid think / no-think
    model).
  - `--think-weight` can down-weight long reasoning relative to answers (level 2) if traces dominate the chat
    tokens.
  - The no-think / think switch: B1 vs B2 data (the renderer adds the empty block) **plus an explicit mode flag**
    since 2026-12-13: `build_chat_mask_data.py --mode-flag system` (the default) puts `/think` or `/no_think` as
    the system turn's last line of 50 % of the single-mode conversations; the template renders the same with
    `mode_flag=True` ([`anneal_hub_actions.md`](anneal_hub_actions.md) §2).
- **Synthetic behaviour blocks** ([`synthetic_data.md`](synthetic_data.md)): generators for B1 (chat, no-think), B3
  (multi-turn IF), B6 (bridge rows), B7 (long-context QA on real documents, many answer tokens per document), B8
  (safety with a contrast judge, identity) and thinking levels (`/think low|medium|high`, `meta.thinking_level` →
  the builder's flags); proposed shares within CH in its §7.
- **Format risks; base prompts must still work.**
  - ≥ 80 % of every arm is pretraining-style text with full loss, the base model has seen ChatML for ~2 epochs
    (unmasked, G4), and chat only changes behaviour inside ChatML.
  - Base-style (no-template) evaluation is the guard: the fixed sets and the base panel rows. The NC arm is the
    reference, and "no fixed set worse than control by > 3 mnat" applies (README §4.1).
  - One real risk is the model losing the habit of predicting user turns in chat documents (now masked). That
    matters for nothing we evaluate; G4's unmasked chat data keeps it anyway.
  - Watch the think-rate on plain (no-template) math prompts. Chat data teaches `<think>` after
    `<|im_start|>assistant\n` only, but the 32B anneals showed G4-style data spreading the think-first habit.
  - **Double use of G4 documents.** `CH_v8_sft_masked` serves masked views of documents that G4 also serves
    unmasked. Before the final anneal, decide whether G4's ChatML sets move to CH entirely (open item).

## 6. Tests and results

| test | where | result |
|---|---|---|
| sidecar in GPTDataset: weights follow labels (BOS, EOD, levels 0 / 1 / 0.25, continued parts) for add_bos on / off at seq 8 / 16 / 64; flag off and plain datasets unchanged, same cache hash, same tokens; drop_continued off keeps tails; checks (bos_stored + add_bos, size mismatch, unknown level); packing-plan weights incl. a continued segment and the fallback; the loss-group report | Megatron `tests/unit_tests/data/test_loss_mask_sidecar.py` (CPU, local) | **11 passed** |
| regressions: packing plan, add_bos | `test_packing_plan.py`, `test_gpt_dataset_add_bos.py` | passed, except `test_lengths_and_sample_count`, which already fails without this change (9d39abb10 releases `GPTDataset.indices`). The NCCL-based data tests (`test_gpt_dataset`, `test_index_bundle`, `test_get_batch`) cannot run locally (NVML driver mismatch) |
| tool: tokens == HF chat template − BOS + EOS; masks (assistant text trained, user / system / tool results / `<tools>` not; tool calls trained); packed lines; ShareGPT and pairs; think weight + valid split; resume (complete shard skipped, partial rewritten identically); length drops; **the Megatron GPTDataset on the tool's output (subprocess): one whole-epoch sample has exactly the shards' loss tokens as its loss mask** | `tests/unit/test_build_chat_mask_data.py` | **6 passed** (CPU) |
| `mask_chatml_shards.py` == the tool's masks (incl. chunks that cut documents), view links, plain text 1, truncated open turn 0 | same file | passed |
| mix builder: `default_shares` | `tests/unit/test_build_anneal_mix.py` | **8 passed** |
| Megatron mirror regenerated | `tests/unit/test_megatron_mirror.py` | 7 passed |
| **GPU end to end**: tiny ambitious model (every layer kind, FSDP, EP 2), 2 GPUs. Arm A: 50 % plain + 50 % masked chat, document masking + BOS, per-group losses, fixed validation on the masked chat valid shard + plain text. Arm Z: all chat tokens masked (weights [0, 0]), aux / z losses and weight decay off → grad norm must be exactly 0 | `scripts/posttrain/anneal/masked_anneal_smoke.sh` (`run_gpu_tests.sh … anneal`, alogin2 under flock) | **PASS** (§6.1) |

### 6.1 GPU smoke

**`MASKED_ANNEAL_SMOKE PASS`** (2026-12-11; alogin2, GPUs 2-3 under flock, snapshot `autoexp_anneal1`,
`login_node.sh <work> anneal`, ~3.5 min). The first attempt found a bug: BlendedDataset's `dataset_id` is int16,
which cannot index a tensor. Fixed in Megatron `f32546316` (`loss_groups.push` casts to int64, and the unit test
uses int16).

Data: 600 synthetic conversations (chat + pairs) gave 2 masked shards; the held-out chat valid shard has 59
conversations, 10,148 tokens, of which 4,658 carry loss (46 %). 1,500 plain documents.

| step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A `lm loss` | 12.532 | 12.519 | 12.409 | 12.292 | 12.252 | 11.994 | 11.249 | 12.007 | 11.219 | 10.818 | 10.936 | 9.349 |
| A `lm loss [chat]` | 12.540 | – | 12.277 | 12.292 | 11.881 | 11.443 | 11.249 | – | 10.260 | 9.798 | – | 9.349 |
| A `lm loss [plain]` | 12.529 | 12.518 | 12.476 | – | 12.367 | 12.275 | – | 12.007 | 11.706 | 11.337 | 10.936 | – |
| A grad norm | 3.60 | 1.86 | 4.04 | 6.54 | 3.58 | 5.09 | 6.99 | 5.61 | 6.59 | 5.56 | 6.30 | 8.16 |
| **Z grad norm** (all tokens masked) | **0.0** | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

- "–" = the group had no sample in that 4-sample batch. It logs NaN, and the iteration line omits it.
- Where only one group was present, `lm loss` equals that group's loss exactly (steps 7, 8, 11, 12).
- Fixed validation, assistant-only loss on the masked chat valid shard vs plain text: chat 11.266 → 9.697,
  plain 12.154 → 10.182 (steps 6 → 12).
- Arm Z: every chat token masked, aux / z losses and weight decay off. The gradient is exactly zero through the
  whole stack (FSDP, EP 2, CKDA, Engram, mHC, document masking + BOS) at all 12 steps, so masked positions
  contribute no gradient.
- Not covered on the GPU: packing plans with masked segments (CPU-tested only), the 84B layout, and multi-node.

## 7. Launch readiness: what exists, what is missing, the commands

### 7.0 Readiness 2026-12-16: the anneal is the main run's own decay to 10T

**Plan change (user, 2026-12-16).** There is no separate branch anneal from 111,899. The main run keeps its
constant phase and decays to **10T total tokens** with the 1-sqrt + merging schedule
([cooldown_schedule.md](cooldown_schedule.md)). The anneal mix enters as a **new data phase of the main-run config**:
`config/experiments/korbi/posttrain/anneal_main_decay_mn5.yaml`. Same job name, root, ckpt dirs and priority 150 as
the main run. It adds masked chat via sidecars, `--loss-token-floor 1`, the chat packing plan per phase, the online
1-sqrt weight average over the last 25 %, and the two-phase chat ramp (late phase = the last 30 %).
- 10T is step 149,011 (2^26 tokens per step). 8T = 119,209 is already passed: the run was at 125,000 (8.39T) on
  2026-12-16.
- `aux.anneal_tokens=1e12` is the 9T -> 10T variant. `aux.decay_start=<save>` sets the start directly (125,000 ->
  1.61T of decay).
- The micro arms branch from a main-run save near the decay start (`anneal_base_mn5 aux.branch_it`, 124,000 pending;
  no 111,899 copy). `anneal_final_mn5.yaml` is kept only as the template the main-decay config builds on.
- The §7 material below is the dated 2026-12-11 record.

**Built this session**
- **Mix gate.** `build_anneal_mix.py` runs every check before writing anything: epoch caps and `--check-exists`
  independently, plus the joint ramp. It then publishes atomically, with a `<mix>.manifest.json` per mix (sha256,
  tokens, epochs, checks, git rev, SYNC_STAMP). A failed build writes `<mix>.failed.json`, which invalidates an older
  manifest. Every micro / final / main-decay config waits on `build_anneal_mix.py --verify` as a start condition.
- **Token ledger.** `token_ledger.py` (see [data_plan_overview.md §2.2](data_plan_overview.md)).
- **Preflight.** `anneal_preflight.py`, config `config/posttrain/anneal_preflight/v1.yaml`, job `anneal_preflight_mn5.yaml`.
- **Fresh views.** `fresh_doc_views.py --preset main --consumed-to <decay start>`, job `anneal_fresh_views_mn5.yaml`
  (`aux.kind=long` for G7).
- **P0.5 sets.** 12 sets, wired into `aux.extra_valid_*`
  ([anneal_data_collection.md](anneal_data_collection.md)).
- **Render fix.** Every micro / final render had failed since the packing-plan change ("aux.chat_plan not found").
  `aux.chat_plan_on` + a literal `packing_plan_path` fix it.

**Preflight on MN5** (snapshot `autoexp_annealready`, Megatron 7e8ee470e; login node, read-only; report in
`/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/preflight/preflight_20261216.md`):

| item | main_decay_from_125000 | main_decay_1T | micro M0 / K / Dm |
|---|---|---|---|
| render (19 valid sets, sidecar flag, loss floor, 1-sqrt average, phases `23691,<start>`) | PASS | PASS | PASS |
| snapshot Megatron (all required flags; no git in the snapshot for the ancestry test) | PASS | PASS | PASS |
| checkpoint | PASS: tracker 125,000 == start (the main run is still running past it) | WARN: 125,000 < 134,110 | WARN: not seeded, the main run's iter_0124000 exists |
| mix + manifest | **FAIL**: no anneal mix built (none can pass the caps today, §7.0 below) | **FAIL** | **FAIL** |
| packing plans | **FAIL**: none built | **FAIL** | **FAIL** |
| fixed valid sets (7 + 12 P0.5, sidecars checked) | PASS | PASS | PASS |
| tokenizer, data cache | PASS | PASS | PASS |
| export 115000 (`.downstream_ready`, chat template, eos [2, 20] = `<eos>`, `<\|im_end\|>`) | PASS | PASS | PASS |
| start conditions (tracker test, plan `complete.json`, mix gate) | plan + gate FAIL | all FAIL | seed + plan + gate FAIL |

**What blocks the launch.**
1. **Chat data.** The ledger shows that no CH mix passes its caps with today's 4.53B pool, not even M0 at 10B
   (B1 at 8.4 epochs). The decay needs 17-74B unique chat tokens.
2. **The decay start** [user]. After it come the fresh views at it, `mask_chatml_shards.py` on them, and
   `build_anneal_mix.py --ramp chat_late --anneal-tokens <decay tokens> --path-map v8ml-stages/s3=v8ml-fresh/s3
   --check-exists`.
3. **The packing plans per phase.** Render with `--dry-run`, then `prepare_anneal_chat_plan.py cache / plan / check`.
4. **The main run's exit.** The main run must save and stop at the decay start before `anneal_main_decay_mn5`
   (`--replace`) is enqueued. The preflight's tracker check must then pass with no later save.


**Rendered locally** (`run_autoexp.py --dry-run --dry-run-root <scratch>`), all rc 0:
- micro M0 / G1-G6 / NC / CH05 / CH20 / D2_01 / VERIFY;
- decay probes dec149 / dec894;
- final a500b (one phase, and p1 / p2 of the two-phase option);
- merge probe (6 jobs);
- sft_ambitious (deprecated).

Rendered values checked: `--phase-transition-iterations 23691,111899` (two-phase `…,117114`), `--train-iters` /
`--exit-interval` 112495 (micro) / 119349 (final) / 117114 (p1), lr 4.25e-4 (micro) / 8.5e-4, `--log-loss-groups`,
the sidecar flag (off in the probes).

**Checked on MN5 (read-only, 2026-12-11):**

| item | state |
|---|---|
| main-run branch checkpoint `…/fork_bg_learned_62900/ckpt/iter_0111899` (tracker 111899, 1.1 TB) | exists |
| protected branch copy `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/branch_111899` (P0.1) | **missing**: `/gpfs/scratch/…/posttrain` does not exist yet; `protect_branch_ckpt.sh protect` not run |
| per-arm ckpt dirs (seeded links) | **missing** (seed step) |
| base datamix (opt81 stage 2), source report, tokenizer, engram token map, 7 fixed valid sets, training image, pylibs | exist |
| packing plans q3e128p2_g91000-g121000 + index bundle `v4b_p2_09a2a1c4` (decay probes) | exist |
| fresh-document views `data/v8ml-fresh` (P0.2) | **missing** (`fresh_doc_views.py --preset main_111899`, a CPU node) |
| anneal mix files `hybrid_v019/data/anneal/anneal_v1_<arm>_mn5.txt` | **missing** (`build_anneal_mix.py`); with no chat data yet, only **NC** builds. Every arm with CH > 0 fails ("group CH has share 0.1 but no source"), checked offline on the real spec + datamix |
| chat data: `data/anneal_sources/chat_sft/*`, `data/v8ml-fresh-masked` | **missing** (the data agent's job, §3) |
| other TODO-data extras: G2e, G4-IF, G5, G7 | missing (as before) |
| P0.5 fixed valid sets (chat, rc_qa, math_en_solutions, if, per language) | missing |
| HF exports 95k / 100k / 105k (merge probe) | exist, `.downstream_ready` |
| HF export 110k | **missing** (merge probe step 1 makes it; `iter_0110000` exists) |
| compute | ehpc533 over its budget since 12-08; `mn5_pool_e264` has pending 264-node host jobs (none running) |

**Commands, in order, for when nodes come** (nothing submitted). `$R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019`;
snapshot `autoexp_anneal1` (re-sync it before use: `./sync_to_marenostrum.sh anneal1`, while nothing is queued
from it).

```bash
# 0. login node, file operations only (hard links)
cd $R/autoexp_anneal1
scripts/posttrain/anneal/protect_branch_ckpt.sh protect
scripts/posttrain/anneal/protect_branch_ckpt.sh seed \
    /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/decay_probe/{dec149,dec894}/ckpt \
    /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/micro_v1/{M0,G1,G2,G3,G4,G5,G6,NC,CH05,CH20}/ckpt

# 1. decay probes: runnable right after step 0 (the main run's own stream, plans + bundle exist)
scripts/korbi/mn5_autoexp.sh scripts/run_autoexp.py --no-monitor --monitor-state-dir $R/pool_state \
    --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
    --config-name experiments/korbi/posttrain/anneal_decay_probe_mn5 --yes "aux.only=[dec149,dec894]"

# 2. data (CPU): fresh views, masked v8 SFT views, new chat data (the data agent), then the mixes
python scripts/posttrain/anneal/fresh_doc_views.py --preset main_111899        # on a CPU node
python scripts/posttrain/anneal/mask_chatml_shards.py --src-root /gpfs/projects/ehpc533/users/korbip/data/v8ml-fresh/s3 \
    --out-root /gpfs/projects/ehpc533/users/korbip/data/v8ml-fresh-masked/s3 --prefix-glob '<each G4 ChatML set>/**/*_text_document'
python scripts/posttrain/anneal/build_chat_mask_data.py --input ... --out-dir /gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft/<block>/<dataset> ...
python scripts/posttrain/anneal/build_anneal_mix.py --spec config/posttrain/anneal_groups_v1.yaml --all-arms \
    --out-dir $R/data/anneal --path-map v8ml-stages/s3=v8ml-fresh/s3 --check-exists

# 3. micro-anneals D1 + chat share (64 nodes each: 4 arms per 264-node host)
scripts/korbi/mn5_autoexp.sh scripts/run_autoexp.py --no-monitor --monitor-state-dir $R/pool_state \
    --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
    --config-name experiments/korbi/posttrain/anneal_micro_mn5 --yes "aux.only=[M0,NC,CH20,G1]"
#    ... then "aux.only=[G2,G3,G4,G6]", "aux.only=[CH05,G5]" (G5 needs its data)

# 4. merge probe A0.1: the merge_probe_a01_mn5.yaml header (110k export first)

# 5. the final anneal (after the fits): one phase
scripts/korbi/mn5_autoexp.sh scripts/run_autoexp.py --no-monitor --monitor-state-dir $R/pool_state \
    --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
    --config-name experiments/korbi/posttrain/anneal_final_mn5 --yes \
    aux.anneal_mix=$R/data/anneal/anneal_v1_VERIFY_mn5.txt
#    or two phases (chat ramp): the same + aux.late_mix=$R/data/anneal/anneal_v1_<late arm>_mn5.txt (phase 1),
#    after its exit at the transition the same command + aux.phase=2
```

Seed the final anneal's dir first: `protect_branch_ckpt.sh seed /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/anneal/a500b/ckpt`.
The micro arms' start condition waits for their seeded tracker, so an enqueue before the seed just waits.

## 8. Open items and decisions

- **Chat share** (prior 10 %) and **ramp** (one phase vs two phases, e.g. 5 % → 20 % for the last 30 %): set by the
  micro arms NC / CH05 / M0 / CH20 and the epoch cap. [open]
- **G4's ChatML sets:** unmasked in G4, masked in CH, or both (they are the same documents). [open]
- **Per-token vs per-sequence normalization:** decided 2026-12-13: `--loss-token-floor 1` (token-weighted;
  [`anneal_hub_actions.md`](anneal_hub_actions.md) §1). The blend weights of CH now mean token shares × loss
  fraction; set B7's weight by its loss tokens.
- **Chat ramp numbers and epoch caps** (`ramps.chat_late`, `CH20L`, `max_epochs`): implemented, the numbers are
  pending the user's decision.
- **Packing plans for the anneal blend:** without them a conversation that straddles a sample boundary loses its
  tail (§5). With plans and `doc` boundaries for chat, nothing is lost.
- **R0 (rejection-sampling FT, README §6.1)** "then SFT on them" becomes an RL-stage job. The single phase ends at
  the anneal; R0's filtered samples feed RL or a small masked continuation, which the user would have to allow.
- Not done: a continuous chat ramp (needs time-varying blend weights), step-dependent per-token weights (§2), the
  group report under TP > 1, and the per-group report in `pretrain_gpt.py`.
