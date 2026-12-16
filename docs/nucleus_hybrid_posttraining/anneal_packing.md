# Anneal packing: whole conversations, related-document groups

User, 2026-12-13: "Packing is a real topic, we will keep the annealing mostly at 64k as the current pre-training."
User design input (same day): "For the packing we can again re-introduce cross-'document' masking. Potentially, we
can also keep it off for related 'documents' (chats)."

**Result.** Chat-aware packing plans serve every masked chat sample of the anneal as **whole conversations**. On
the real chat shards (simulated in a real Megatron blend cache, 10 % chat):
- 100.0 % of the reasoning (B2) loss tokens are kept, against 86.0 % with plain packing;
- 99.9 % of the 32-60k long-context (B7) answer tokens are kept, against 28.1 %.

Text samples are untouched. There is no padding; 0.017 % of the chat-sequence tokens are text filler. Related
conversations (same `group_id`) are packed next to each other and attend across each other; everything else keeps
document masking. The plan for a 500B anneal builds in about 45 s of CPU (estimated).

Contents: [1 Problem](#1-the-problem) · [2 Design](#2-design) · [3 Measurements](#3-measurements-on-the-real-shards) ·
[4 What is kept](#4-what-is-kept-the-must-keeps) · [5 Related-document groups](#5-related-document-groups-data-format) ·
[6 Commands](#6-commands-before-the-anneal) · [7 Tests](#7-tests) · [8 Open items](#8-open-items-and-decisions)

---

## 1. The problem

Megatron packs each blend dataset on its own: it shuffles the documents, puts a `<bos>` before each
(`--dataloader-add-bos`), concatenates them and cuts the stream into 64k + 1-token samples. A conversation that
straddles a cut is split. Its continuation in the next sample has no prompt, so the sidecar gives it weight 0
(`drop_continued`, [`single_phase_anneal.md`](single_phase_anneal.md) §1). The measurement in
[`anneal_hub_actions.md`](anneal_hub_actions.md) §1.1 showed that 14 % of the reasoning loss tokens are lost this
way, and ~70 % of the long-context answer tokens.

## 2. Design

**Mechanism: a packing plan** (`--packing-plan-path`, Megatron `megatron/core/datasets/packing_plan.py`). The plan
names blended sample indices and gives a precomputed sequence for each. The sampler, the consumed samples, the
checkpoints and the data order at step level stay as they are. Megatron refuses a plan built for another blend hash
or another sampler geometry (gbs, reference layout, phase start, train_iters).

**Builder:** `scripts/posttrain/anneal/build_chat_packing_plan.py`. It is deterministic (no random numbers) and
resumable per window of steps. It works as follows:

1. **Sampler replay.** It replays the run's sampler exactly (`cds_data.StepSampler`, the reference-layout sampler)
   and reads the blend's cached indices (`BlendStream`). This gives every step's samples, their datasets and their
   document pieces.
2. **Text samples are not in the plan.** Megatron serves them exactly as without it. Text documents are still cut
   at sample boundaries, as today.
3. **Chat samples** are the samples of a dataset with a `.lossmask` sidecar.
   - **Start ownership:** every conversation whose start (its BOS, virtual offset 0) lies in a chat sample of the
     phase becomes one pending conversation, taken whole. The continuation pieces of cut conversations are dropped
     where they occur, because they are placed together with their start.
   - **Too long for a sequence** (> 65,537 tokens): the conversation is truncated after its last complete
     assistant turn that fits, and its later turns are dropped. A conversation with no complete turn inside 64k is
     dropped. Current shards are capped at 65,536 tokens, so this never happens with them (0 truncated in §3).
4. **Packing per chat slot, in step order:**
   - **Head.** The sequence starts with the oldest pending conversation of the slot's own dataset. If the oldest
     conversation of any chat dataset has waited more than `--max-lag` 128 chat slots, that one heads instead; this
     bounds the delay of conversations that pack badly, such as B7.
   - **Best fit.** Then the longest pending conversation of the same dataset that still fits. Then
     (`--cross-fill`) the longest of any chat dataset.
   - **Candidates** are the conversations that arrived up to `--lookahead` 128 chat slots ahead. This crosses
     window boundaries: the state file remembers what arrived early.
   - **Filler.** The gap left over is filled with **text**: the next samples that the blend never draws from the
     single-epoch text datasets. The dataset is chosen in proportion to its blend weight, and the text is cut to
     the gap. No token of the phase is used twice, and no epoch-capped dataset gets an extra epoch.
5. **Leftovers.** Conversations not placed by the end of a window carry over to the next window. At the phase's
   last step, the rest is dropped (0.017 % of the chat tokens in §3).

**Chosen: chat sequences + a text filler.** Chat conversations get their own sequences (mostly one dataset each),
and the small gaps are filled with text. The alternative, chat-only sequences of one dataset, would leave gaps:
- 4.5 % filler without cross-fill (§3), and B7 sequences hold one 32-60k conversation plus a ~20k hole;
- the gaps would need padding, or text anyway.

Mixed sequences are fine with `--loss-token-floor 1`: the loss is a token mean with a constant denominator, so the
per-sample loss fraction does not matter. Per-dataset logging stays exact through per-token dataset ids (§4).

**Masking (the user's design input).**

| | main run (v4b) | anneal default |
|---|---|---|
| masking flags | `--dataloader-inter-document-masking` + `--dataloader-add-bos` | the same flags |
| packing plans | semantic plans (`q3e128p2_*`) since step 51k | chat-aware plan |
| `--packing-plan-boundaries` | `group` | `group` |
| text samples | groups of similar documents attend to each other ([cross_doc_seqs](../cross_doc_seqs/)) | plain document masking |
| chat conversations | (no masked chat data) | each conversation is its own cu_seqlens segment: attention, CKDA state and Engram restart per document |
| related-document groups | (none) | one segment, attention across conversations (§5) |

- The chat-aware plans write `seg_group` = the segment index, except that the conversations of one related group
  share one id. So the `group` mode equals document masking everywhere except inside related groups.
- Semantic text plans for the anneal blend can be added next to the chat plan; see §6 (optional).

## 3. Measurements on the real shards

`scripts/posttrain/anneal/chat_packing_sim.py`:
- **`scan`** ran on the MN5 login node over the 10 train shards of `data/anneal_sources/chat_sft/`: document
  lengths plus the runs of loss tokens of 757k conversations, 26 MB.
- **`simulate`** ran on the workstation. It builds a real Megatron blend cache (`BlendedMegatronDatasetBuilder`; the
  `.bin` files are sparse stand-ins) of:
  - the 10 shards at 1 epoch each, weighted by tokens;
  - synthetic B7 (20k conversations: 32-60k prompt, 10-50-token answer) and B4-like data (20k: 1-8k context, 5-50
    answer), as in anneal_hub_actions §1.1;
  - a single-epoch text dataset with lengths resampled from a dclm shard.

  The chat share is 10 %. The geometry is the anneal's: gbs 1024 × 64k, reference layout 512 × 1, phase from
  111,899. This gives 970 steps and 99,329 chat slots. It then builds the plan and counts, from the loss runs:
  - the loss tokens Megatron would train with plain packing (`drop_continued`);
  - the loss tokens with the plan;
  - in both cases over the loss tokens of every conversation that starts in the phase.

**Loss tokens kept, by block** (plan built with the defaults: window 500, lookahead 128, max-lag 128, cross-fill on):

| block | loss tokens of the conversations | plain packing | **chat-aware plan** |
|---|---:|---:|---:|
| B1 general | 19.1M | 97.6 % | **100.0 %** |
| B2 reasoning | 4,601.8M | 86.0 % | **100.0 %** |
| B4-like reading comprehension (synthetic) | 0.6M | 92.8 % | **100.0 %** |
| B5 tools | 491.6M | 95.3 % | **100.0 %** |
| B6 multilingual | 113.7M | 95.5 % | **100.0 %** |
| B7 long context 32-60k (synthetic) | 0.6M | 28.1 % | **99.9 %** |

**Loss tokens kept, by conversation length:**

| length | loss tokens | plain packing | plan |
|---|---:|---:|---:|
| 0-8k | 1,065M | 96.4 % | 100.0 % |
| 8-16k | 1,156M | 90.3 % | 100.0 % |
| 16-32k | 2,792M | 83.4 % | 100.0 % |
| 32-64k | 214M | 72.8 % | 100.0 % |

- **Loss tokens per chat sample, p1 / p5 / p50:** plain packing 0 / 0 / 53.0k; plan 1.9k / 9.0k / 63.3k. With
  plain packing, 5 % of the chat samples carry no loss token at all; most of these are B7 samples.
- **Padding and filler:**
  - 0 padding tokens;
  - text filler is 0.017 % of the chat-sequence tokens (per sequence: p50 2, p99 165, max 711 tokens);
  - 0 sequences made only of filler.
- **Per-dataset chat-token shares** (tokens placed / tokens of the dataset's own samples): 0.9991-1.0017 for all
  12 datasets. The blend weights hold.
- **Conversations:**
  - 797,269 of 797,356 placed;
  - 87 left at the phase end (1.08M tokens, 0.017 %);
  - 173k (22 %) placed in another chat dataset's slot (cross-fill);
  - 1.03B continuation tokens of plain packing (15.8 % of the chat tokens: context with weight 0) are now trained
    together with their own prompt.
- **Data-order displacement:** a conversation is served at most 1,527 chat slots after the slot it started in
  (p99 1,137). At 10 % chat that is about 11-15 steps out of 7,450.
- **Build time:** 970 steps took 5.8 s of CPU on the workstation, linear in the chat slots. A 500B anneal (7,450
  steps) therefore needs about 45 s at 10 % chat and about 90 s at 20 %, plus GPFS reads of the index arrays (the
  chat datasets' arrays are loaded up front). This fits the login node's limit; `--max-cpu-s 250` chunks the build
  with a carried state anyway.

**Parameter sweep** (same blend):

| lookahead / max-lag | B2 kept | B7 kept | filler | p99 displacement (chat slots) |
|---|---:|---:|---:|---:|
| no cross-fill (1024 / 2048) | 96.5 % | 85.9 % | 4.49 % | 48k |
| 1024 / 2048 | 100.0 % | 99.3 % | 0.08 % | 8.5k |
| 4096 / 1024 | 100.0 % | 97.3 % | 0.31 % | 44k |
| 256 / 256 | 100.0 % | 99.8 % | 0.026 % | 2.5k |
| **128 / 128 (default)** | **100.0 %** | **99.9 %** | **0.017 %** | **1.1k** |
| 64 / 64 | 100.0 % | 99.8 % | 0.031 % | 0.8k |

- A longer lookahead lets a backlog of conversations that fit badly build up.
- The first build without lookahead across windows put 98 % of its filler into the last ~1k slots of every window.
  It now crosses windows.

## 4. What is kept (the must-keeps)

| requirement | how |
|---|---|
| **blend weights** (per-dataset token shares) | Text samples are untouched. Chat datasets keep their tokens through start ownership (§3: 0.999-1.002). The filler (0.017 %) adds a little text, drawn by blend weight |
| **determinism, resume** | The plan is a pure function of (blend cache, geometry, parameters). A window state file is written after every window. One-shot and chunked builds give identical bytes (test). Megatron checks the blend hash and geometry. A node-count change needs the reference-layout sampler (both anneal configs set it) |
| **index bundle, shared cache** | The plan reads the cached indices and never writes them; the dataset cache keys are unchanged, so a bundle built for the blend stays valid |
| **loss-mask sidecar** | `PackingPlanDataset.plan_weights`: whole conversations carry their sidecar weights (BOS 0); text and filler weigh 1. Served `loss_mask` == sidecar (test + GPU smoke) |
| **per-dataset loss logging** | Plans carry `"token_dataset_ids": true`. Megatron adds `token_dataset_id` (the dataset of every label position) to every sample it serves, and `--log-loss-groups` attributes each loss token to its own dataset (Megatron `loss_groups.py`, context parallelism 1; per sample otherwise) |
| **fresh-document views** | The plan works on whatever datasets the blend lists, views included. Document groups are keyed by `.bin` byte pointer, which views keep (§5) |
| **4-epoch / 2-epoch caps** | Chat: every occurrence a dataset's samples start is placed once, no more. Filler: only from single-epoch text datasets, beyond the blend's draws |
| **efficiency** | 0 padding; 0.017 % filler; the plan's sequences are seq + 1 tokens like regular samples |
| **BOS** | as today: each conversation starts at its BOS, and filler pieces start mid-document without one (or at offset 0 with it) |

## 5. Related-document groups (data format)

Some conversations belong together, and with their group they attend to each other across documents:
- several sessions of one user or persona, or of one project (follow-up sessions);
- tool sessions that continue in the same workspace;
- several chats about one long document.

Masking stays on against everything else. (The pretraining data's semantic text groups are a separate mechanism:
the cross_doc_seqs plans.)

**In the conversation jsonl:** a top-level string field **`group_id`**. It is optional; null or absent means no
group. Conversations with equal `group_id` form a group, in the order they should appear (session order). The
synthetic-data track's `conv_row(..., group_id=...)` already writes this field (`oellm_autoexp/traces/synth/common.py`).

**Next to the token dataset:** `<prefix>.docgroup.npz`, written by
`build_chat_packing_plan.write_doc_groups(prefix, group_ids)`:
- `group_ids` holds one entry per document in `.idx` order (None for no group);
- the file stores `format` = `oellm-docgroup-v1`, `pointer` (the sorted `.bin` byte offsets of the grouped
  documents) and `group` (the 63-bit blake2b of the id);
- it is keyed by byte pointer, so a view of the dataset (same `.bin`, subset `.idx`) finds its documents' groups;
- the masking tool that writes `.lossmask` should call this with the rows' `group_id`. That tool is
  `build_chat_mask_data.py`, owned by another track, so the call is not wired in yet.
- **A group must sit in one shard** (one blend dataset). Groups are per dataset.

**Packing:**
- The first conversation of a group whose start comes up brings the whole group: its training-split members in
  document order, as one unit placed adjacently in one sequence, with one shared `seg_group`.
- The other members are skipped when their own starts come, once per occurrence; another epoch brings the group
  again.
- A group longer than a sequence is cut at conversation boundaries into units that fit, and the masking restarts
  between them.
- Members outside the training split are never pulled in.
- The loss stays per token, because each conversation keeps its own sidecar weights (`--loss-token-floor 1`).

**Megatron:** `--packing-plan-boundaries group` gives one cu_seqlens segment per group run. The default in the
anneal configs is `group`; without groups it is identical to `doc`.

**Caveat (for the data track): do not group near-duplicates.** Level variants of one prompt (the same question
answered at several reasoning levels) are a bad group: with attention across them, the second answer can be copied
from the first. That is a free lunch for the loss and teaches copying (the cross_doc_seqs pipeline separates copies
on purpose). Group related but distinct conversations only.

## 6. Commands (before the anneal)

The plan is built per blend (per arm, per phase) **before** the run is enqueued. The anneal configs' start
condition waits for `<plan>/complete.json`.

```bash
cd $R/autoexp_<snapshot>          # MN5; inside the training image for steps 1 and 3
# 0. render the run without submitting it: the sbatch holds the exact Megatron arguments
python scripts/run_autoexp.py --dry-run --dry-run-root $D --config-name experiments/korbi/posttrain/anneal_final_mn5 \
    --yes aux.anneal_mix=$R/data/anneal/anneal_v1_<arm>_mn5.txt          # (+ aux.late_mix=... aux.phase=2: phase 2)
S=$(find $D -name '*.sbatch' | head -1)
python scripts/posttrain/anneal/prepare_anneal_chat_plan.py show --sbatch $S     # phase, plan dir, mix
# 1. the blend's dataset indices on ONE node (tools/prepare_cache.py with the run's own arguments at the phase start;
#    ~1 h for a large blend; optional --bundle <prefix> writes the index bundle in the same pass)
python scripts/posttrain/anneal/prepare_anneal_chat_plan.py cache --sbatch $S [--bundle <prefix>]
# 2. the plan: login node, chunked under the 300 s CPU limit (exit 3 = rerun)
until python scripts/posttrain/anneal/prepare_anneal_chat_plan.py plan --sbatch $S; do [ $? -eq 3 ] || break; done
# 3. the check through Megatron's datasets (expect CHECK_CHAT_PACKING_PLAN PASS)
python scripts/posttrain/anneal/prepare_anneal_chat_plan.py check --sbatch $S
# 4. enqueue as usual (anneal_final_mn5 / anneal_micro_mn5 header): the run loads aux.chat_plans
```

- **Where the plan goes:** `aux.chat_plans` defaults to
  `${posttrain_root}/packing_plans/<suite>/<arm>[_p<phase>]`, i.e. `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/
  packing_plans/...`. The phase suffix applies to the two-phase anneal.
- **Switching the plan off:** `aux.chat_plan_on=false` (the start condition stops waiting for it) plus
  `backend.megatron.packing_plan_path=null` (decay probes, adaptability probe and micro arm NC set both). Text plans next
  to the chat plan: `'backend.megatron.packing_plan_path=[<chat plan>,<text plan>,...]'`. (The former
  `aux.chat_plans` list never rendered: its interpolated element reached Megatron's argument list detached; fixed
  2026-12-16.)
- **Optional semantic text plans** of the same blend: run the cross_doc_seqs pipeline with
  `extract_doc_stream.py --skip-chat`, then list them in `backend.megatron.packing_plan_path` after the chat plan. The two plan sets replace disjoint
  samples. Megatron merges their overlapping step ranges (`plan_coverage`, `351058c49`).

## 7. Tests

| test | where | result |
|---|---|---|
| Megatron: per-token dataset ids (plan / unplanned samples, flag off = unchanged), per-token group report, overlapping plan ranges | `tests/unit_tests/data/test_packing_plan.py`, `test_loss_mask_sidecar.py` (local) | **23 passed** |
| CPU, tiny real Megatron blend (2 text + 2 masked chat datasets, multi-turn, long conversations): plan slots == chat samples; no conversation cut (BOS start, whole or turn-boundary truncation); every start placed once; no padding; filler only from undrawn single-epoch text; per-dataset tokens; deterministic + chunked == one shot; Megatron serves tokens / cu_seqlens / loss weights / token ids; more loss tokens; groups adjacent in one attention segment, split at conversation boundaries, served in group mode; checker PASS; `--skip-chat` stream | `tests/unit/test_chat_packing_plan.py` (local) | **12 passed** |
| cross_doc_seqs pipeline after the `dataset_pieces` refactor | `tests/unit/test_cross_doc_seqs.py` (local) | **13 passed** |
| real shards, loss tokens / filler / shares / build time | `chat_packing_sim.py` (§3) | §3 |
| **GPU smoke** (tiny ambitious model, FSDP, EP 2; 2 GPUs) | `chat_packing_smoke.sh`, `run_gpu_tests.sh chatpack`; alogin2 GPUs 0-1 under flock, snapshot `autoexp_packing` | **CHAT_PACKING_SMOKE PASS** (below) |

**GPU smoke setup:**
- Masked synthetic chat (2 shards) plus plain text at 50 / 50. Sidecar, document masking + BOS,
  `--loss-token-floor 1`, groups chat / plain, reference layout 2 × 1, 12 steps.
- Arm "base" has no plan. Then document groups are written for the first chat shard (consecutive conversations in
  threes; 160 groups), and the plan is built and checked.
- Arm "plan" is base + `--packing-plan-path` with boundaries `group`.

**GPU smoke results:**
- **Step-1 losses:** `lm loss` is 12.529 (base) and 12.532 (plan); `lm loss [plain]` is 12.529 and 12.528, the
  same text samples plus filler.
- **Training:** both arms trained 12 finite, decreasing steps (base 12.53 → 9.74, plan 12.53 → 10.38). The plan arm
  stops at its plan end (`[exiting program at iteration 12]`, `--packing-plan-at-end exit`).
- **Offline check:** 0 failures over 3 plans. 24/24 planned samples were served exactly as planned (tokens, labels,
  cu_seqlens in group mode, weights, token ids), and the text samples were unchanged. 49 conversations were joined
  to a group.
- **Loss tokens** on the 24 chat slots: **17,290 → 23,619 (+36.6 %)**. The synthetic conversations are short, and
  the sequence is 2k.
- An earlier run with `doc` boundaries and no groups also passed its checks (+26.1 % loss tokens). Its verdict
  failed only because it expected `[after training is done]` and the plan arm ends at its plan end; the verdict now
  accepts that.

## 8. Open items and decisions

- **The cache step needs a node per blend.** `prepare_anneal_chat_plan.py cache` must run once per arm or phase,
  on one node, before the plan can be built. Otherwise the start condition waits forever. Micro anneals have 10-18
  arms, so this is ~10-18 node-hours of index building that rank 0 used to do at each arm's start. If that cost is
  unwanted, switch the plan off (above) for the D1 / D2 arms (the ranking of the mixes is unaffected) and use plans for
  the chat-share arms CH05 / CH20, VERIFY and the final. *Decision for the user.*
- **Not run on MN5 data yet:** the `cache` / `plan` / `check` stages on a real anneal mix. No anneal mix exists on
  MN5 yet (`data/anneal/` is empty). They are tested on the tiny blend (GPU smoke) and through the simulation.
- **`group_id` is not wired into `build_chat_mask_data.py`** (another track's file). It needs one call to
  `write_doc_groups(prefix, [row.get("group_id") for row in rows_in_document_order])` per output shard, and groups
  kept within one shard. See also the near-duplicate caveat in §5.
- **Semantic text groups in the anneal** (README §3.1) are possible next to the chat plan (§6) but not built. They
  need the stream extracted and new sources embedded per blend.
- **Too-long conversations: truncation is the choice.** The plan cuts after the last complete turn and drops the
  later turns; the alternative was dropping the whole conversation (`--long-chat drop`). It is not exercised on the
  current shards (max 64k by construction).
- **Small effects:**
  - Conversations left at the phase end are dropped (0.017 %).
  - Members pulled in by a group near the phase end can add one extra occurrence of those documents.
  - Data order shifts by up to ~15 steps for chat conversations.
