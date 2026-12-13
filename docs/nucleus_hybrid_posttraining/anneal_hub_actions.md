# Hub-review action items for the single-phase anneal: what was implemented

Source of the items: [`posttraining_hub_review.md`](posttraining_hub_review.md) §3-§6 (the OpenEuroLLM
post-training-hub review). Setting: [`single_phase_anneal.md`](single_phase_anneal.md) (one anneal with masked chat
data, then RL). Snapshot used on MN5: `autoexp_annealfix`. Date: 2026-12-13.

| # | item | state |
|---|---|---|
| 1 | loss normalization for short-answer chat | **`--loss-token-floor`** (Megatron), anneal default 1.0; measured on the MN5 shards |
| 2 | thinking-mode flag | `/think` / `/no_think` in the system turn, 50 % omitted; template `mode_flag`; `mode_compliance.py` |
| 3 | translation stage | 5 % in-language reasoning, bridge rows, script whitelist, ga / mt / is / et spot checks |
| 4 | chat-shard hygiene | `chat_shard_check.py`; run on all MN5 shards; **found 65 % truncated traces in OpenThoughts3** |
| 5 | eval gates, ramp, epoch caps | README §7.1 / §7.3; `ramps.chat_late` + `max_epochs` in the spec, enforced by `build_anneal_mix.py` |

---

## 1. Loss normalization

### 1.1 The problem, measured

Before this change, the anneal divided each micro-batch's loss by its own loss tokens (Megatron's default without
`--calculate-per-token-loss`). A micro-batch is one 64k sample from one blend dataset. So a loss token's weight is
65,536 / n relative to a text token, where n is the number of loss tokens in its sample.

`scripts/posttrain/anneal/chat_shard_check.py` simulates the packing of every real shard: documents shuffled, a
`<bos>` each, cut into 64k windows, and the conversation continued from the previous window weighs 0
(`drop_continued`). Run on all masked shards in `data/anneal_sources/chat_sft/` (5.47B tokens, 757k conversations;
login node, chunked under the 300 s CPU limit):

| block | conversations | loss fraction (tokens) | loss fraction (per 64k sample) | loss tokens / sample p1 / p5 / p50 | mean up-weight per loss token (F = 0) | max |
|---|---:|---:|---:|---|---:|---:|
| B1 general | 26,210 | 0.633 | 0.618 | 28.7k / 31.7k / 37.9k | 1.62× | 2.9× |
| B2 reasoning | 394,172 | 0.981 | 0.844 | 36.1k / 43.3k / 56.5k | 1.19× | 3.0× |
| B5 tools | 136,999 | 0.815 | 0.771 | 43.0k / 45.9k / 50.9k | 1.30× | 2.0× |
| B6 multilingual | 199,637 | 0.766 | 0.726 | 27.4k / 35.4k / 47.5k | 1.38× | 10.7× |
| **B7 long context (synthetic: 32-60k prompt, 10-50-token answer)** | 20,000 | 0.0006 | 0.0002 | 0 / 0 / 0 | **2,205×** | **21,845×** |
| B4-like reading comprehension (synthetic: 1-8k context, 5-50-token answer) | 20,000 | | | median 365 | **178×** | |

- The blocks that exist (B1 / B2 / B5 / B6) are mild: 1.2-1.6× on average, at most 10.7× (Aya's one-word answers).
- B4 and B7 do not exist yet. Their shape (long prompt, short answer) is the risk: under the old normalization a
  B7 answer token would weigh ~2,000× a text token, the hub's "1-token answer to a long prompt" failure amplified.
- **Second finding: packing loses long-chat answers.** Without packing plans, a 32-60k conversation keeps its answer
  only when it starts early enough in its window: **29.7 % of the B7 answer tokens survive**, 57.6 % of B7 samples
  carry no loss token at all (16-32k: 63.5 % kept; 8-16k: 81.7 %). For B2 the per-sample loss fraction is 0.844
  against 0.981 per token: **14 % of the reasoning loss tokens are lost to packing cuts** (16 % for
  Nemotron-v1 math). Packing plans with `doc` boundaries (README §3.1) would recover them; B7 needs them, or
  conversations ≤ 16k.

### 1.2 Options and the choice

| option | effect | verdict |
|---|---|---|
| (a) `--calculate-per-token-loss` | global token mean | the MoE aux loss is then scaled by 1 (not 1 / micro-batches) and divided by the global token count with the LM gradient: it shrinks by ~64k× (the RL track saw this). Would need a separate aux-loss fix, and the effective lr changes with the batch's token count |
| **(b) a floor on the divisor** (`--loss-token-floor F`) | divisor = max(n, ⌈F × 65,536⌉) | **chosen.** F = 1 is a token mean with a **constant** denominator: equal per-token weights like (a), no aux / z-loss interaction (the schedule still divides by the micro-batch count), no lr change for text samples (n = 65,536 already). 0 < F < 1 caps the up-weight at 1 / F |
| (c) per-dataset weights in the sidecar table | down-weight LC docs by hand | fragile: one number per dataset, but the up-weight varies per sample (it depends on what was packed together) |

- **Default: F = 1 in every anneal config** (`aux.loss_token_floor: 1.0` in `anneal_base_mn5.yaml`; the decay probes
  keep 0, the main run's normalization for its unmasked stream).
- Consequence for the mix: a dataset's gradient share is now **blend weight × per-sample loss fraction** (the
  `share_factor_floor1` column of the checker: B1 0.62, B2 0.84, B5 0.77, B6 0.73). A 10 % CH blend gives ~8 % of
  the gradient. B7 at its blend weight contributes almost nothing until packing plans keep its answers; set its
  weight by its loss tokens.
- The reported `lm loss` (and `lm loss [group]`) keeps the true token count: the logged losses are unchanged.
- MTP: not used by the anneal; an MTP loss would keep its own per-micro-batch normalization.

### 1.3 Implementation and tests

| piece | where |
|---|---|
| `floored_token_count(loss_mask, num_tokens, F)` | Megatron `megatron/training/loss_groups.py` |
| applied in `loss_func` after the report (gradient divisor only) | `pretrain_hybrid.py`, `pretrain_gpt.py` |
| `--loss-token-floor F` (validate: 0 ≤ F ≤ 1, not with `--calculate-per-token-loss`) | `megatron/training/arguments.py` |
| config | `anneal_base_mn5.yaml` (1.0), `anneal_decay_probe_mn5.yaml` (0.0); mirrors regenerated |

Megatron `a408191f7`, superproject `8670b046`, config `f50bccd0`.

- CPU, local: `tests/unit_tests/data/test_loss_mask_sidecar.py` **14 passed** (new `test_loss_token_floor[0, 0.25,
  1]`: per-token gradient of a 4-of-64 sparse sample = 1/4, 1/16, 1/64 against 1/64 for a full sample);
  `tests/unit/test_megatron_mirror.py` 7 passed.
- Dry renders (`run_autoexp.py --dry-run`): micro NC and final a500b carry `--loss-token-floor 1.0`; the decay probe
  carries none (default 0).
- GPU smoke: `masked_anneal_smoke.sh` arm F (§6).

## 2. Thinking-mode flag

- **Format.** `/think` or `/no_think` as the last line of the system turn (after `\n\n`; a system turn holding only
  the flag when there is none; a `<tools>` block follows it). `oellm_autoexp/hf_export/chat_template.py`:
  `apply_mode_flag(messages, think)`, `conversation_mode(messages)` (True / False / None for mixed),
  `requested_mode(messages)`.
- **Template** (`chat_template_oellm.jinja`): new opt-in kwarg `mode_flag=True` renders the flag from
  `enable_thinking` (true or unset → `/think`). Without `mode_flag`, the rendering is byte-identical to before
  (all old tests pass). Test: for every test conversation and both modes, `mode_flag=True` == Megatron's chatml on
  `apply_mode_flag(messages)`, with and without the generation prompt (**40 passed**).
- **Data** (`build_chat_mask_data.py`): `--mode-flag system` (default) flags single-mode conversations,
  `--mode-flag-omit 0.5` leaves half unflagged (hash of the conversation id, salted), mixed conversations stay
  unflagged. Counts in `manifest.json`. **The shards on MN5 were built before this and carry no flags: rebuild them
  before the anneal** (together with the hygiene rebuild, §4).
- **Gate** (`scripts/posttrain/evals/mode_compliance.py`): `run` renders each prompt three times (flag think,
  flag no_think, unflagged) WITHOUT the empty-think prefill, so the model must choose; `score` reports compliance
  per mode and language, unclosed think, cap hits, the unflagged think rate; gate ≥ 0.99 in both modes.
- **For the RL owner (not changed here, `megatron/rl` is theirs):** `megatron/rl/inference/vllm_remote.py` renders
  with `enable_thinking`. To use the flag in RL prompts, pass `mode_flag=True` in the chat-template kwargs (with
  `enable_thinking` as now); without it the prompt is the unflagged default mode. vLLM serving: the same kwarg in
  `chat_template_kwargs`. `enable_thinking=false` still prefills the empty think block; the flag-only behaviour
  (what the compliance gate measures) is `mode_flag=True` with the prefill dropped (render with
  `apply_mode_flag(messages, False)` and no `enable_thinking`).

## 3. Translation stage (`oellm_autoexp/traces/translate.py`, `config/posttrain/traces/translate_v0.yaml`)

- `reasoning: fraction`, `reasoning_fraction: 0.05` (was 0.25; the hub found translated `<think>` its worst source).
- Every translated row records `meta.translation.format`: `bridge` (EU prompt → English reasoning → EU answer),
  `native` (translated reasoning) or `no_think`. `bridge_note: true` appends "The user wrote in X, so I will answer
  in X." to the English reasoning (off by default; a decision).
- `script_check` (on): per-language Unicode script whitelist on the translated prose outside protected spans, relative
  to the source (a script or mixed-script word the source already has is fine); ≤ 2 Latin letters outside the
  language's alphabet. Catches the hub's mid-word slips (el 16 %, sl 9 %, mt 8 %) that document-level LID passes.
- `spot_check_languages: [ga, mt, is, et]`, `spot_check_fraction: 0.02`, at least one row per language and run:
  `meta.translation.spot_check = true`. Icelandic added to the language names.
- Tests: `tests/unit/traces/` **41 passed** (new: script whitelist, bridge format + note, spot-check flags).

## 4. Chat-shard hygiene (`scripts/posttrain/anneal/chat_shard_check.py`)

Per conversation: loss tokens, visible answer tokens, reasoning tokens, assistant turns, unclosed `<think>` in the
target, stray control tokens in the target (added-vocabulary ids other than `<eos>`, `<tool_call>`, `</tool_call>`,
`<think>`, `</think>`, `<|im_end|>`), the last token and inner `<eos>`. `scan` is chunked and resumable (exit 3 =
more to do) for the login node; `report` aggregates per block / dataset and runs the packing simulation of §1.

Results on the MN5 shards (2026-12-13, all 13 train shards):

| block / dataset | conversations | tokens | loss fraction | empty answer | ≤ 8 loss tokens | unclosed `<think>` | stray-token convs | no `<eos>` end / inner `<eos>` | loss tokens / conv p5 / p50 / p95 | no-think share |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| B1 general | 26,210 | 30.1M | 0.633 | 0.01 % | 0 | 0.01 % | 1 | 0 / 0 | 68 / 503 / 2,099 | 49.9 % |
| B2 reasoning | 394,172 | 4,690M | 0.981 | 13.3 % | 0 | **13.9 %** | 6 | 0 / 0 | 1,089 / 10,840 / 26,382 | 0 % |
| — of which openthoughts3 | 84,472 | 1,511M | 0.957 | 62.3 % | 0 | **64.6 %** | 4 | 0 / 0 | 10,092 / 18,167 / 19,590 | 0 % |
| — nemo_v1 code / math / stem, s1k | 309,700 | 3,179M | 0.97-1.0 | ≤ 0.001 % | 0 | ≤ 0.05 % | 2 | 0 / 0 | | 0 % |
| B5 tools (nemo_v1_tool) | 136,999 | 603M | 0.815 | 0 | 0 | 0.19 % | **255** | 0 / 0 | 988 / 3,126 / 7,809 | 0 % |
| B6 multilingual | 199,637 | 148M | 0.766 | 0.01 % | 0 | 0.01 % | 35 | 0 / 0 | 15 / 99 / 2,340 | 92.5 % |

"Empty answer" = no visible answer after the think block and no tool call; in B2 it is the unclosed traces
(everything is inside `<think>`). The no-think share shows the mode imbalance the hub warned about: all
reasoning (B2), tools (B5) and most of B1 are think-mode; no-think rows come almost only from Aya (B6) and OASST.

- **OpenThoughts3 (B2): 54,602 of 84,472 conversations (64.6 %) are truncated QwQ traces**: the `<think>` never
  closes, the trace drifts into Chinese / mixed scripts at ~18-20k tokens, and the target ends in
  `<|im_end|><eos>` inside the reasoning (example tails in the run log). Trained as is, they teach "never close the
  think block", language drift and stopping mid-reasoning. They are 1.0B of B2's 4.7B tokens.
- Stray control tokens: Nemotron-v1 tool (B5) 255 conversations (mostly a literal `<tools>` block written by the
  assistant, also `<tool_response>`, `<|start|>`); Aya (B6) 34 (`<unk>` in answers); 3 reasoning docs with a literal
  `<|im_start|>`.
- Empty or ≤ 8-token targets: none (the builder already drops empty assistant turns). EOS: every conversation ends
  in `<eos>`, none has an inner `<eos>`.
- Exported eos ids: `refresh_export.py` / `export_q35.py` write the tokenizer's `<eos>` 2 only into
  `generation_config.json`; the chat data trains `<|im_end|>` then `<eos>` after the last turn, so 2 stops a
  single turn. Adding 20 is recommended for chat serving (README §7.3 gate).

**Fixes (`dc0634f6`):**
- `build_chat_mask_data.py` drops conversations whose target has an unclosed `<think>` or a stray control token
  (`--keep-bad-targets` keeps them); counted as `unclosed_think` / `control_token_in_target` in the manifest.
- `mask_chatml_shards.py` sets every weight of such conversations to 0 (views cannot drop documents); count in
  `.lossmask.json` and the summary.
- `build_chat_mask_data.py --max-answer-chars N` drops document echoes (the hub's > 8k-char trap; for B7: 8000).
- **To do (data owner):** rebuild the chat shards with the new defaults (bad targets dropped + mode flag). Not done
  here: the shards belong to the data track and nothing reads them yet.

## 5. Docs, eval gates, ramp and epoch caps

- README §7.1: a chat-hygiene table (mode compliance, LangOK per language × both modes, Rep24 / truncation / cap
  hits / think length, Multi-IF T3 + IFBench, the abstention + fabrication pair, XSTest both modes with two judges,
  FLORES / WMT in no-think mode). §7.3: the format gate before RL.
- `config/posttrain/anneal_groups_v1.yaml`:
  - `epoch_caps: {default: 4.0}`; group CH `max_epochs: 2.0` (curated behaviour sets), B2 and `CH_v8_sft_masked`
    4.0, G4-IF 2.0;
  - `ramps.chat_late`: `start_frac 0.70`, early CH05, late **CH20L** (CH 20 %, `extra_fractions` up-weighting B1 /
    B3 / B6 / B8), `min_late_share {CH: 0.20}`;
  - **the numbers are pending the user's decision.**
- `build_anneal_mix.py`: caps enforced (a mix over its cap is not written, exit 2; `--epoch-caps warn|off`), a
  `max_epochs` column in the report, `--ramp NAME` (both arms, late-share check, caps summed over both phases),
  per-arm `extra_fractions`. Tests: `tests/unit/test_build_anneal_mix.py` **9 passed**.

## 6. Tests

| test | where | result |
|---|---|---|
| Megatron sidecar + floor | local CPU, `tests/unit_tests/data/test_loss_mask_sidecar.py` | 14 passed |
| mirror files | `tests/unit/test_megatron_mirror.py` | 7 passed |
| template + mode flag | `tests/unit/test_chat_template_oellm.py` | 40 passed |
| builder (mode flag, answer length, bad targets) | `tests/unit/test_build_chat_mask_data.py` | 8 passed, 1 skipped (the Megatron-dataset subprocess) |
| checker + zeroing | `tests/unit/test_chat_shard_check.py` | 3 passed |
| mode compliance | `tests/unit/test_mode_compliance.py` | 1 passed |
| translation | `tests/unit/traces/` | 41 passed |
| mix builder | `tests/unit/test_build_anneal_mix.py` | 9 passed |
| GPU smoke (alogin2, 2 GPUs under flock) | `masked_anneal_smoke.sh`: arms A / Z (as before) + F (floor 1) | **`MASKED_ANNEAL_SMOKE PASS`** (snapshot `autoexp_annealfix`, GPUs 0-1, 2026-12-13): step-1 `lm loss` 12.5288 in A and F (the report is unchanged), step-1 grad norm 6.58 (A) vs **1.49 (F)**; F's loss falls 12.53 → 9.74 in 12 steps; Z grad norm 0 at every step. The first two attempts were lost to GPU sharing: an OOM next to other users' 42 GB processes, then a flock timeout |

## 7. Open decisions for the user

1. The chat ramp numbers: transition point (70 % proposed), early / late chat shares (5 % / 20 %), the CH20L block
   weights.
2. The epoch caps (2× curated / 4× reasoning, from the hub) and, with them, the chat share the pool supports.
3. `bridge_note` on or off; the in-language reasoning fraction (5 %, ablate 0 / 25 %).
4. Packing plans for the chat datasets (recovers the 14-16 % of reasoning loss tokens and B7's answers) vs a ≤ 16k
   cap for B7.
5. Adding `<|im_end|>` (20) to the exported `generation_config.json` eos ids.
