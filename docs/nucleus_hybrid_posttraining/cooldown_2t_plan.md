# The 2T cooldown with ~20 % chat / agentic data: data, generation, schedules

Written 2026-12-16. User decisions of 12-16:
- The cooldown is **2T tokens** (20 % of the run).
- Chat / agentic tool traces make up **~20 % of it** (≈ 400B sampled tokens).
- Preferred order: **generate all data first** (constant phase on 128 nodes, generation fleet on the other 128), then run the
  full decay on 256 nodes. The alternative is to start the decay on 128 nodes and switch to 256 once the data is mostly
  generated.

The main run was at step 125,000 (≈ 8.4T, 2^26 tokens per step) on 12-16.

Labels: **[V]** measured on MN5, **[est.]** arithmetic, **[open]** needs the user's decision.

| what | where |
|---|---|
| G4 audit | `scripts/posttrain/anneal/g4_chat_audit.py`, `config/posttrain/anneal_ledger/g4_chat_audit.yaml`, job `anneal_g4_chat_audit_mn5.yaml`; output `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/ledger/g4_chat_audit_v1{.md,_report.json}` |
| ledger | `token_ledger.py` (masked views + generation budget), scenarios `cool2t_ch20_clean` / `cool2t_ch20_all` in `config/posttrain/anneal_ledger/v1.yaml`; output `.../ledger/ledger_v1_cool2t{.md,.json}` |
| schedules (render only) | `cool2t_constant128_mn5.yaml`, `cool2t_decay_mn5.yaml` (`aux.schedule=genfirst|ramp128`), `cool2t_genfleet_mn5.yaml` |
| tests | `tests/unit/test_g4_chat_audit.py` (3), `tests/unit/test_token_ledger.py` (2, incl. masked views + budget) |

---

## 1. Summary

1. **G4 already contains 493B tokens of usable ChatML conversations [V].** As assistant-only masked views they hold
   356B loss tokens.
   - Only **102B of them (100B loss tokens) come from generators our registry allows** (ok / ok_attribution).
   - Removing Nemotron-Competitive-Programming-v1 leaves **74B**: 94.5 % of its prompts are just `-`.
   - The big pools are needs_legal: Nemotron-Cascade-2 (156B), SWE-ZERO (116B), Nemotron-Math-v2 (47B, gpt-oss-120b).
2. **~190B of G4's "SFT" sets are not ChatML** (plain text: a header + question + `<think>`).
   - Examples: glaive, OpenThoughts3, AceReason, OpenScience, OmniThought, openthoughts GLM / Qwen code, ring-lite,
     ling-coder, Nemotron-SFT-Math-v3.
   - Masking them needs a re-render from the source data. Several of these are licence-clean.
3. **400B of chat at a 2x epoch cap needs ~120-140B of generated (kept) tokens** on top of the masked views. That is
   **~48-59k GPU-h, or 3.9-4.8 days on the 64-server fleet** at the measured 6.3k tok/s per server, with no slack.
   With realistic slack (drops, judge passes, loading, restarts, ×1.5) it is **~6-7 days**.
4. **Recommendation: schedule A, "generate first"** (§4).
   - The constant phase continues on 128 nodes for ~5-7 days, then the 2T decay runs on 256 nodes (~6.3 days).
   - Total ≈ 11-14 days. The run ends at ≈ 11.2-11.6T (the constant-phase tokens are training, not waste).
   - Schedule B saves ~3-4 days of wall-clock. Its cost: 40-60 % of the decay runs before the generated data exists,
     and there is a node-count switch inside the decay.

---

## 2. Where 400B of chat / agentic tokens come from

### 2.1 Audit of G4 [V]

`g4_chat_audit.py` used a random sample of 2,000 documents per source from the stage-3 views the main run trains on
(the ledger inventory). Language checks decoded 200 documents per source. It ran on the MN5 login node inside the
training image, read-only, in about 4 min of CPU. The rules match `mask_chatml_shards.py` and `chat_shard_check.py`.
A document with an unclosed `<think>` or a stray control token in its target gets weight 0 in the masked view.

ChatML sources (usable = view tokens × ChatML share × (1 − share of zeroed tokens)):

| source | kind | generator / decision | view B | loss % | think % | tool % | hygiene finding | usable B | loss B |
|---|---|---|---:|---:|---:|---:|---|---:|---:|
| Nemotron-Cascade-2-SFT-Data | chat (8 domains) | several / needs_legal | 156.3 | 83.8 | 95 | 11.8 | clean (runaway > 12k tok 8 %, non-Latin answers 1.5 %) | 156.1 | 130.9 |
| SWE-ZERO-12M-trajectories | agentic (bash, 15 turns) | ? / needs_legal | 116.4 | 18.8 | 0 | 0 (inline bash) | clean | 116.2 | 21.8 |
| Nemotron-Math-v2 | reasoning | gpt-oss-120b / needs_legal | 47.3 | 96.5 | 100 | 23.4 | runaway 13 % | 47.2 | 45.6 |
| Nemotron-Cascade-SFT-Stage-2 | reasoning | R1-0528 / Qwen3-235B, ok_attr. | 38.3 | 96.9 | 76 | 5.6 | runaway 26 % | 38.3 | 37.1 |
| Nemotron-Cascade-SFT-Stage-1 | reasoning | R1-0528 / Qwen3-235B, ok_attr. | 30.7 | 97.3 | 100 | 0 | runaway 13 % | 30.7 | 29.8 |
| Nemotron-Competitive-Programming-v1 | reasoning | R1-0528, ok_attr. | 28.0 | 99.7 | 100 | 0 | **94.5 % empty prompt (`user: -`)**, runaway 45 % | (28.0) excluded | |
| marin-open-thoughts-4-math | reasoning | Qwen3-32B, ok_attr. | 24.6 | 98.8 | 100 | 0 | **84 % unclosed think** (cut at the generation limit) | 3.4 | 3.4 |
| Nemotron-SFT-Competitive-Programming-v2 | reasoning | ? / needs_legal | 20.8 | 97.3 | 100 | 0 | runaway 66 % | 20.7 | 20.2 |
| agenttrove-0.0 | agentic (terminal, JSON) | ? / needs_legal | 17.8 | 37.5 | 19 | 1 | **24 % unclosed think** | 13.9 | 5.2 |
| Nemotron-SFT-Science-v2 | reasoning | ? / needs_legal | 14.6 | 96.6 | 100 | 3.5 | clean | 14.6 | 14.1 |
| marin-open-thoughts-4-code | reasoning | Qwen3-32B, ok_attr. | 7.1 | 91.8 | 100 | 0 | **94 % unclosed think** | 0.3 | 0.3 |
| Nemotron-SFT-Math-v4 | reasoning | ? / needs_legal | 6.5 | 98.2 | 100 | 9.9 | runaway 28 % | 6.5 | 6.3 |
| Nemotron-Terminal-Corpus | agentic | ? / needs_legal | 6.1 | 63.1 | 100 | 0 | runaway 15 % | 6.1 | 3.9 |
| Superior-Reasoning-SFT-gpt-oss-120b | reasoning | gpt-oss-120b / needs_legal | 6.0 | 98.5 | 100 | 0 | runaway 42 % | 6.0 | 5.9 |
| misc_instruct | chat | several / needs_legal | 5.0 | 85.0 | 10 | 0 | 53 % ChatML | 2.7 | 2.3 |
| marin-open-thoughts-4-science | reasoning | Qwen3-32B, ok_attr. | 2.0 | 93.1 | 98 | 0 | 26 % unclosed think | 1.2 | 1.1 |
| hermes-agent-reasoning-traces | agentic | Kimi / GLM-5.1, ok_attr. | 0.4 | 19.8 | 100 | 100 | clean | 0.4 | 0.1 |
| Themis-CodePreference | chat | several / needs_legal | 0.4 | 74.8 | 0 | 0 | clean | 0.4 | 0.3 |
| **all ChatML** | | | | | | | | **492.7** | **356.2** |
| **ok / ok_attribution only** | | | | | | | | **102.3** (74.3 without CP-v1) | **99.8** |

Across all sources:
- Empty answers ≤ 0.1 %.
- Stray control tokens ≤ 0.2 %.
- Answer / reasoning script leaks (CJK / Cyrillic) ≤ 0.5 %.
- Open last turns 0.

**Not ChatML** (0 % `<|im_start|>`: rendered as text, so a masked view would be a no-op), view B:
- nemotron-pretraining-specialized 1.0 / 1.1 / v1.2: 315 B (synthetic pretraining text, correctly G4 text)
- glaiveai-reasoning 34.3 (exclude: Llama-distill)
- nemo_science_math 20.1 (exclude)
- openthoughts3-glm4.7 18.6
- ling-coder-syntheticqa 18.0
- open_thoughts3 17.2
- nvidia_openscience 16.1
- P3 14.8 (exclude)
- ring-lite-sft 14.5
- AceReason-1.1-SFT 11.0 (format `### Math: OpenMathReasoning\n\n<q>\n\n<think>…`)
- openthoughts-4-code-qwen3 10.3
- ling-coder-sft 6.0
- prism_math 5.5
- math 4.6
- Nemotron-SFT-Math-v3 3.7
- pyedu 3.0
- OmniThought ×2 4.2
- websight, math_word_problems, dart-math, ling-coder-dpo ~2.3

The **licence-clean, non-ChatML reasoning sets add up to ~77B**: openthoughts3-glm, open_thoughts3, openscience, AceReason,
openthoughts-4-code, OmniThought. Re-rendering them as ChatML (from the HF copies, `tokenize_gt.py`'s chat renderer)
would double the clean masked-view pool [open, §6].

The registry decisions for the G4 sets are **proposals from the dataset cards** (the config is marked `[card]`). The
user / legal confirms them before a set is up-weighted as a behaviour target. Every one of these sets is already in
the pretraining mix unmasked (~2 epochs): moving it to CH changes its mask and weight, not whether it is trained on.

### 2.2 Double counting (decided in the tooling)

In the decay, a ChatML G4 set **moves** into CH as a masked view and leaves G4. There is no unmasked copy next to it.
- `token_ledger.py` `masked_views`: G4 loses the moved sources' base weight, and the freed share goes pro rata to the
  other non-fixed groups.
- `CH_v8_sft_masked` (the same documents) is dropped.
- The views take `fraction` of CH, split by usable tokens.
- Sets that stay unmasked in G4: the non-ChatML ones, the excluded generators and (in `_clean`) the needs_legal sets.

### 2.3 The token ledger: 2T, CH 17 % early / 27 % late (19.6 % overall), agentic-heavy

Both scenarios use the same phases:

| phase | share of the decay | CH | G5 | G7 |
|---|---:|---:|---:|---:|
| early | 70 % | 17 % | 2 % | 3 % |
| late | 30 % | 27 % | 3 % | 3 % |

Inside CH, the non-view blocks are weighted (early / late):

| block | early | late |
|---|---:|---:|
| B5 tools / agentic | 30 % | 28 % |
| B1 no-think | 16 % | 18 % |
| B6 multilingual / bridge | 14 % | 16 % |
| B2 reasoning (levels) | 14 % | 8 % |
| B3 IF / multi-turn IF | 10 % | 12 % |
| B4 RC | 6 % | 6 % |
| B7 long context | 6 % | 7 % |
| B8 safety | 4 % | 5 % |

The masked views take 42 % / 30 % of CH in `_clean` (at their 2x cap) and 55 % / 40 % in `_all`.

| | `cool2t_ch20_clean` | `cool2t_ch20_all` |
|---|---:|---:|
| chat sampled / supervised | 400 / 308.5 B | 400 / 272.1 B |
| masked views sampled (epochs) | 148.6 B (2.0x on 74.3 B) | 195.7 B (0.42x on 470 B) |
| B5 tools / agentic sampled | 73.2 B | 59.3 B |
| generated blocks: needed unique (cap 2; B2 4) | B1 21.2, B2 7.1, B3 13.7, B4 7.5, B5 36.6, B6 18.7, B7 8.1, B8 5.6 | B1 17.3, B2 5.7, B3 11.2, B4 6.1, B5 29.7, B6 15.3, B7 6.6, B8 4.6 |
| + G2e 10.9, G4-IF 7.2 / 5.1, G5 span QA 7.5, G7 tasks 3.0 | | |
| **gap to generate (unique, kept)** | **142.6 B** | **119.1 B** |
| **generated teacher tokens** | **139.1 B** | **112.5 B** |
| **GPU-h** (423 per 1B generated) | **58.8k** | **47.6k** |
| **fleet days** (64 servers, 29.0 B / day) | **4.8** | **3.9** |
| decay GPU-h (71 per 1B) | 142k | 142k |
| G4 base sources, max epochs | 0.68 (Themis) | 0.58 |

Two ratios drive the generation costs (measured with DS-V4.1-Flash, synthetic_data.md §4 / tool_traces.md):
- **GPU-h per 1B generated tokens: 423.** That is 8 GPUs at 6,304 tok/s per server (DSpark, teacher_speed_mn5.md),
  ×1.2 for uncached prefill.
- **Generated teacher tokens per kept token, per block:**

| block | generated / kept | from |
|---|---:|---|
| B1 no-think | 1.06 | spec prompts 12-17: nothink 0.93, chat 0.98 (cool2t_items.md §8.1) |
| B2 levels | 4.76 | |
| B3 IF | 1.05 | spec prompts: if 1.01, mtif 1.22 |
| B4 RC | 0.5 | [est.] |
| B5 agentic | 0.73 | env 0.41, pi 0.26, fc_mock 0.55, fc_sim 3.85 |
| B6 bridge | 1.20 | **spec prompts: 2.16** (53 % reasoning_lang drops) |
| B7 long context | 0.23 | |
| B8 safety | 1.37 | spec prompts: edgy 1.04, unsafe 1.28 |
| G2e | 1.1 | [est.] |
| G5 span QA | 0.5 | [est.] |

The cheapest blocks are the agentic tool sessions: tool results and system prompts are not generated. Their loss
fraction is low, though (0.33 with DS).

Raising the tool share has costs:
- SWE-ZERO (116B, 19 % loss) would make B5's volume cheap, but it is needs_legal and uses inline bash, not tool
  calls.
- Of the clean sets, only hermes (0.35B) is agentic.

**So the agentic part of an all-clean CH must be generated** (env / pi / browser / MCP sessions): ~36B kept ≈ 26B
generated ≈ 0.9 fleet days.

---

## 3. What to generate, by category (clean scenario; `_all` in parentheses)

| category | generator (synthgen / tool_traces) | kept B | generated B | GPU-h | fleet days |
|---|---|---:|---:|---:|---:|
| agentic tool sessions: env / pi / browser / MCP, fc_mock, some fc_sim | `tool_conversations`, `tool_sessions`, browser_mcp_env | 35.9 (29.0) | 26.2 | 11.1k | 0.9 |
| no-think general chat + identity | `nothink`, `chat`, `identity` | 21.2 (17.3) | 22.5 | 9.5k | 0.8 |
| multilingual bridge + EU no-think | `bridge`, `nothink` (EU) | 18.6 (15.1) | 22.3 | 9.4k | 0.8 |
| IF / multi-turn IF (B3 + G4-IF) | `mtif`, IF checkers | 20.9 (16.2) | 22.0 | 9.3k | 0.8 |
| reasoning levels | `levels` | 3.5 (2.1) | 16.4 | 7.0k | 0.6 |
| English worked solutions (G2e) | verified math | 10.9 | 11.9 | 5.1k | 0.4 |
| RC / abstention + span QA (B4 + G5) | `span_qa_synth` | 15.0 | 7.5 | 3.2k | 0.3 |
| safety | `safety` | 5.6 (4.6) | 7.7 | 3.2k | 0.3 |
| long context (B7 + G7 tasks) | `longctx` | 11.1 | 2.6 | 1.1k | 0.1 |
| **total** | | **142.6 (119.1)** | **139.1 (112.5)** | **58.8k (47.6k)** | **4.8 (3.9)** |

**Update 12-17 (spec-prompt probe, cool2t_items.md §8.1):** with the measured generated / kept of the written-prompt
modes, B6 bridge costs ~17.0k GPU-h instead of 9.4k (2.16 generated per kept token), B1 / B3 / B8 change by < 1k
each: **~66k GPU-h total (~5.4 fleet days) instead of 58.8k**. The spec pools hold more kept tokens per item than
assumed (B1 26.1B, B3 22.3B, B6 24.2B, B8 10.8B at the selected counts), so task targets can be cut.

The fleet is 64 two-node DS servers on 128 nodes: 403k tok/s decode = 34.9B per day, or 29.0B per day with prefill.
- Loading is staggered in waves of 8, 25 min apart: a cold load reads 510 GB in ~17 min + ~5 min init. All 64 servers
  serve ~3.3 h after the enqueue.
- The 4-5 days are throughput only. Drop rates of new categories, judge passes, restarts and the 3-day host limit make
  **~6-7 days** the realistic figure [est.].

---

## 4. Schedules

Measured numbers [V]:
- **256 nodes** (dp 1024, 1 micro-batch): median **17.0 s per step** over 125,498-125,880 (12-16, log
  `slurm-mn5-pool-e264.0247.log`).
- **128 nodes** (dp 512, 2 micro-batches): **31.1 s vs 15.9 s** at 256 in the same segment pair (11-26, c136.2377 /
  p264.2529), ×1.95. So ~33.7 s now [est.].

The main run already uses the reference-layout sampler at **dp 512, mbs 1** (gbs 1024 × 64k). A 128-node run IS the
reference layout, so 256 → 128 → 256 keeps the exact sample order. **Do not change the reference flags.**

A 2T decay is 29,802 steps: **6.0 days at 256 nodes** (~6.3 with saves / evals / restarts) and 11.6 days at 128.

| | A: generate first (`genfirst`) | B: decay on 128, then 256 (`ramp128`) |
|---|---|---|
| configs | `cool2t_constant128_mn5` (exit at `decay_start`) + `cool2t_genfleet_mn5`, then `cool2t_decay_mn5 aux.schedule=genfirst` (2 phases on 256) | `cool2t_decay_mn5 aux.schedule=ramp128` phase 1 on 128 (+ fleet), phases 2-3 on 256 |
| gen 4.8 d (throughput only) | +12.3k constant steps (0.83T); decay 137.3k → 167.1k (11.2T); **wall 11.1 d** | p1 = 41 % of the decay; ends 154.8k (10.39T); **wall 8.5 d** |
| gen 7.2 d (×1.5 slack) | +18.4k steps (1.24T); decay 143.4k → 173.2k (11.6T); **wall 13.5 d** | p1 = 62 %; **wall 9.6 d** |
| GPU-h (gen 7.2 d) | 88k constant + 147k decay (+ fleet 88k) | 144k (+ fleet 88k) |
| mix | every decay phase sees the final, audited data; one ledger / build | p1 has only masked views + existing chat; generated blocks are crammed into 0.4/0.6-1.0 of the decay (higher epochs), mixes rebuilt per phase |
| risk | none inside the decay; the 128-node constant segment is the same config at another node count | node-count switch and new blend mid-decay; generation slip moves the switch |

**Recommendation: A**, as the user prefers.
- The whole decay trains on the final mix.
- The generated data can be audited (hygiene, judge, chat-eval rows) before the lr drops.
- The decay has no node-count change.
- The extra 0.8-1.2T of constant training is not lost.

B pays off only if the end date or the total token count is binding. Then use `switch_frac` ≈ fleet days / 11.6.

Order of work for A:
1. Mask views (`mask_chatml_shards.py` over the fresh views of the chosen G4 sets) and run the audit on them.
2. Prerequisites of §6.
3. Switch the main run to 128 nodes at a save (`--replace`, `cool2t_constant128_mn5`) and start the fleet.
4. When the data is in: build the mixes with the ledger scenario, packing plans and preflight. Then run
   `cool2t_decay_mn5 aux.decay_start=<the 128-node run's exit save>` on 256 nodes.

---

## 5. Tests and renders

- `tests/unit/test_g4_chat_audit.py`: ChatML share, masked loss fraction, bad / empty / no-prompt rates,
  language-drift flags, usable tokens. `tests/unit/test_token_ledger.py`: masked views move sources (pro-rata freed
  share, no double counting, `CH_v8_sft_masked` dropped) and the generation budget (per-member gaps, no netting).
  Local: 5 passed.
- Dry-run renders (`--dry-run-root`, nothing submitted):
  - `cool2t_constant128_mn5` differs from the live main run's render in exactly `--nnodes 128`,
    `--exit-interval 146000`, `--rerun-skip-reproducible-max 100` and account ehpc533; `train_iters` 236,733 and the
    reference flags are unchanged.
  - `cool2t_decay_mn5`:
    - genfirst: phases `23691,146000,166862`, `train_iters` 175,802, `lr-wsd-decay-iters` 29,802, 256 nodes.
    - ramp128: phases `23691,125500,129970,146362` with p1 on 128 nodes (switch_frac 0.15 in that render; default now
      0.4).
  - `cool2t_genfleet_mn5`: 64 jobs, `sleep 0 … 10500`, parts S00-S63, 2 nodes, 24 h, qos acc_xehpc.
- The audit ran on MN5 [V] (CPU only, read-only). The ledger table was computed locally from the MN5 inventory + audit
  JSON and copied to `.../ledger/ledger_v1_cool2t.{md,json}`.

## 6. Open items / decisions [open]

1. **Licence scope of the masked views**: clean only (74B, more generation) or include the needs_legal pools
   (Cascade-2, SWE-ZERO, Nemotron-Math-v2 / SFT-*, Terminal, agenttrove, gpt-oss sets). The registry entries are
   card-based proposals.
2. **Re-render the clean non-ChatML sets** (~77B: OpenThoughts3 ×2, OpenScience, AceReason, OmniThought,
   openthoughts-4-code) as ChatML. This would roughly double the clean view pool and cut B2 / views pressure.
3. **Hygiene inside G4 itself**:
   - marin-open-thoughts-4 math / code are 84 / 94 % truncated traces, and stay that way in the unmasked G4 copy.
   - Nemotron-Competitive-Programming-v1 has empty prompts.
   - Drop or down-weight both in the decay's G4, not only in CH.
   - Runaway reasoning (> 12k tokens) is 13-66 % of several Nemotron sets: keep (64k sequences) or apply the hub's
     48k-character drop?
4. ~~`build_anneal_mix.py` does not implement `masked_views` yet.~~ Done 12-16 (§7).
5. ~~Fleet prerequisites: a sharded plan S00-S63 and a "yield only" guard mode.~~ Done 12-16 (§7).
   ~~Item pools at tranche-1 scale.~~ Built 12-16 ([cool2t_items.md](cool2t_items.md), plan `cool2t_v1.yaml`):
   68.75B clean kept (+1B seed-only, 51.3M items; final 12-18). B1 / B3 / B6 / B8 are at target, mostly spec prompts. Still short:
   - B5 tools ~31B (the programmatic families are diversity-capped); 12-17: teacher-designed session families
     added to `cool2t_v1.yaml` (`sess_*`, tag `sessfam`; [session_families.md](session_families.md) §5 for their
     expected kept tokens and GPU-h: ~30.7B kept, ~44B generated, ~18.7k GPU-h [est.]);
   - B7 long context ~6B;
   - B2 levels ~2.4B.
6. The CH block weights, 17 % / 27 %, and the 0.70 switch are planning values. They are not fitted (micro-arm readouts).
7. The decay start (A: the end of the 128-node constant segment) and the moment of the switch to 128 nodes.

## 7. Prerequisites: implementation status (2026-12-16, evening)

| prerequisite | status | where |
|---|---|---|
| mix builder: G4 ChatML sets as masked views in CH (licence scope switch, no double counting, epoch caps, manifest) | **done** (5bb3c235) | `build_anneal_mix.py` (spec `masked_views`, arm `masked_views`, `--view-scope clean\|all`, `--view-path-map`, `--audit`); arms `cool2t_early` / `cool2t_late`, ramp `cool2t` in `anneal_groups_v1.yaml` |
| ledger = builder | **done** | `token_ledger.py` uses the builder's selection / move functions; its "today" split pins the view fraction like the builder |
| masked views job (mask_chatml_shards.py over the fresh views of the chosen sets) | **done, dry-run only** | `build_masked_views.py`, job `anneal_masked_views_mn5.yaml` (guarded pool run, `aux.fresh_tag`, `aux.scope`, `aux.dry=--dry-run`) |
| generation plan sharded into 64 parts | **done** (7e29d860) | synthgen `shards` / `part: shards`, merge, `config/posttrain/synthgen/cool2t_fleet.yaml`; synthgen_unification.md §10.6 |
| "yield only" guard mode | **done** (8c43f37d) | `synthgen_run.py --placement excluded_only\|yield_only` (default excluded_only); `cool2t_genfleet_mn5 aux.placement`; synthgen_mn5.md §1 |
| re-render of the licence-clean non-ChatML sets (§6.2) | **not done** (§7.4) | |
| item pools for ~140B kept tokens | **done for B1 / B3 / B6 / B8; B5 / B7 / B2 short** (12-16) | `cool2t_items.py` + `cool2t_items_v1.yaml` -> `_items_cool2t/<pool>/S00..S63`; plan `cool2t_v1.yaml` (`ShardedJsonlSource`, `SpecGenerator`, `exclude_tags: [seed_only]`); [cool2t_items.md](cool2t_items.md) |

### 7.1 The masked views in the builder

- **Selection** (`select_view_sources`): ChatML token share ≥ 0.5 in the audit.
  - `clean`: registry decision ok / ok_attribution.
  - `all`: every decision except exclude / text.
  - Minus `masked_views.exclude` (Nemotron-Competitive-Programming-v1 in both scopes); or an explicit `sources` list.
- **Move**: the moved sets leave G4. G4 loses their base weight's part of its share, and the freed share goes pro rata
  to the other non-fixed groups with a share > 0 (fixed = the arm's fixed groups + the groups its `shares` sets).
  This is the ledger's model.
- **Views**: per set, its base shards mapped by `--view-path-map` (default `v8ml-stages/s3=v8ml-fresh-masked/s3`;
  for the decay `v8ml-stages/s3=v8ml-fresh-<start>-masked/s3`). Named `CHv:<set>`.
  - They take `fraction` of CH (per scope: `{clean: 0.42, all: 0.55}` early, `{clean: 0.30, all: 0.40}` late), or
    all of CH if no other chat block exists yet. The other existing CH blocks share the rest by their fractions.
  - Split by usable tokens: view shard tokens × the audit's usable / view-token ratio (marin-ot4-math: 0.14).
  - `CH_v8_sft_masked` (the same documents) is dropped. Cap: `masked_views.max_epochs` = 2 on usable tokens (joint
    over a `--ramp`).
  - Missing view files are an error unless `--no-tokens`.
- **Manifest**: `masked_views` = scope, fraction, split, moved sets, exclude, path map, usable ratios, audit path +
  sha256.
- `--all-arms` skips arms with views (they are built by `--arm` / `--ramp`), so the micro-arm builds are unchanged.
- Build for the decay (after the fresh + masked views exist):
  `build_anneal_mix.py --spec config/posttrain/anneal_groups_v1.yaml --ramp cool2t --anneal-tokens 2e12
  --view-scope clean --view-path-map v8ml-stages/s3=v8ml-fresh-<start>-masked/s3
  --path-map v8ml-stages/s3=v8ml-fresh-<start>/s3 --check-exists --out-dir ...`

### 7.2 Fleet sharding and placement

- `cool2t_fleet.yaml`: `shards: 64`, 11 tasks with `part: shards`.
  - Server k (`cool2t_genfleet_mn5 aux.server=k`) serves shard S<k> of every task.
  - Item shard = a hash of the item id. The 64 shards partition each task's first `target` items.
  - Outputs go to `<out_root>/<task>/shards/S<k>/`. Every shard resumes on its own.
  - `synthgen.py shards` reports progress. `synthgen.py merge` (or `synthgen_export.py --parts shards`) builds
    `<task>/<stem>.jsonl` plus a `_merged.json` summary.
- `aux.placement=yield_only` only while the main run trains on 128 nodes. The default `excluded_only` makes a fleet
  run on healthy nodes exit at once.

### 7.3 Tests and checks

Local CPU tests (workstation, 12-16):
- `tests/unit/test_mix_views.py`: 7 tests. They cover the clean scope (no double counting: the stage shards of a
  moved set are not in the mix), the `all` scope with its own fraction, and missing view files. Also: a view over its
  cap publishes nothing, `--no-tokens`, the selection rules, and the view build job (dry run, refusal of a missing
  fresh view, build, the builder reading the view).
- **Ledger and builder agree** on the sampled tokens of every group / source / block, for both scopes
  (`test_ledger_and_builder_agree`).
- With `test_build_anneal_mix.py` + `test_token_ledger.py`: 21 passed.
- `tests/unit/synthgen/` 75 passed (9 new sharding tests); `tests/unit/traces/test_synthgen_run.py` 8 passed
  (2 new placement tests); `test_synthgen_export.py` 1 passed.

On MN5 (login node, snapshot `autoexp_coolprep` = 7e29d860, CPU only, nothing submitted):
- `build_anneal_mix.py --ramp cool2t --no-tokens --anneal-tokens 2e12 --view-scope clean|all`. G5 / G7 have no data
  yet, so the builder refuses their shares; they got stand-in shard globs in a scratch copy of the spec (weights only).
  The builder's mixes against the ledger's `ledger_v1_cool2t.json`:

  | scope / phase | moved sets | max \|group share diff\| | max \|view split diff\| | G4 | views / CH |
  |---|---:|---:|---:|---:|---:|
  | clean early | 6 (= ledger) | 8e-17 | 2e-11 | 15.07 % | 0.42 |
  | clean late | 6 | 8e-17 | 2e-11 | 12.94 % | 0.30 |
  | all early | 17 (= ledger) | 8e-17 | 3e-12 | 10.55 % | 0.55 |
  | all late | 17 | 8e-17 | 3e-12 | 9.07 % | 0.40 |

  Outputs: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/ledger/coolprep_check/{clean,all}/`.
- `build_masked_views.py --dry-run --count-tokens --fresh-tag=-125000` (12 s, 19 s CPU each):
  - clean: 6 sets / 6 view prefixes (Cascade-SFT Stage-1 30.7B, Stage-2 38.3B, hermes 0.4B, marin-ot4 code 7.1B /
    math 24.6B / science 2.0B);
  - all: 17 sets / 21 prefixes.
  - Stage-view tokens = the audit's view tokens. 0 fresh views exist (the decay start is not set).
  - Plans: `coolprep_check/masked_views_plan_{clean,all}.json`.
- Note: the clean scope moves the marin-ot4 math / code sets, whose truncated traces (84 / 94 %) get weight 0 in
  their views. They are thereby out of the decay entirely: G4 loses them, and their views carry only the 3.4 / 0.3B
  intact documents. That answers §6.3 for these two sets.
- Renders (`run_autoexp --dry-run --dry-run-root`):
  - `anneal_masked_views_mn5 aux.dry=--dry-run`: 1 node, acc_xehpc, `synthgen_run.py --wrap --` around the image
    python;
  - `cool2t_genfleet_mn5 aux.placement=yield_only`: 64 jobs, part S07 = `--part S07 ... --placement yield_only`.

Not tested:
- the mask build at scale (time per 100B tokens unknown; `mask_chatml_shards.py` has run on test shards only);
- a sharded plan in a real pool run;
- `--placement yield_only` against a live pool.

### 7.4 Not done / open

- **Re-render of the licence-clean non-ChatML sets (§6.2, ~77B)**: not prepared. What it needs:
  - Only openthoughts-4-code-qwen3-32b-32k has its HF copy on MN5 (`v8_sources/hf/laion`; tokenize_gt.py already
    renders it as a ChatML pair). OpenThoughts3-1.2M, openthoughts3-glm4.7, OpenScience, AceReason-1.1-SFT and
    OmniThought ×2 must be downloaded on the workstation (disk is tight) and transferred.
  - Field mappings: new `tokenize_gt.py` SOURCES entries under new names, e.g. `<set>-chatml`.
  - Then `mask_chatml_shards.py`.
  - The builder needs a "replace" rule: the re-rendered set enters CH and its text copy leaves G4, as with the
    masked views. Today a CH extra would double count.
- Item pools: built, except the B5 / B7 / B2 gaps and the unmeasured yields of spec prompts
  ([cool2t_items.md](cool2t_items.md) §7). The user's decisions in §6.1 / §6.3 / §6.6 / §6.7; §6.1 now also covers
  the seed-only regen tasks (`exclude_tags`).

## 8. [proposal] More weight on RC, long context and tools (wave 2, 2026-12-19)

User, 12-19: "Tools, long context, reading comprehension should receive more emphasis also." The generators, item
pools, probes and volumes behind this proposal are in [rc_longctx_tools_wave2.md](rc_longctx_tools_wave2.md). This
section only proposes new CH block weights; **nothing in the ledger config (`anneal_ledger/v1.yaml`) is changed**
until the user decides. Labels as in §1: **[est.]** arithmetic.

**Why.** Coverage of the unique tokens the ledger needs, before wave 2 ([mix_overview.md](mix_overview.md) §2): B4 RC 0
(no generator), B7 long ×0.22, B5 tools ×0.99 (54 % of it one family, English only). The capability evals point the
same way: over-abstention (SQuAD v2 14 %, CoQA 37 %), BFCL multi-turn 4.5 vs 27, planning, held-out agentic envs at
half of Qwen3.5 ([blind_spots.md](blind_spots.md) §4). Meanwhile B1 / B3 / B8 are over-covered (×1.3 / ×1.6 / ×1.9),
and B2 is source-limited (×0.19: 21 epochs at its weight; most reasoning comes from the masked views).

**Proposal A (within the 400B CH budget).** Non-view CH sampled tokens: 138.0B early + 113.4B late (§2.3, clean
scenario; the masked-view fractions 0.42 / 0.30 unchanged). Needed unique = sampled / 2 (generated data at a 2x epoch
cap; B2 at 4x).

| block | early: now → proposed | late: now → proposed | sampled B: now → proposed | needed unique B: now → proposed |
|---|---:|---:|---:|---:|
| B4 RC / abstention | 6 → **9** | 6 → **9** | 15.1 → 22.6 | 7.5 → **11.3** |
| B5 tools / agentic | 30 → **33** | 28 → **31** | 73.2 → 80.7 | 36.6 → **40.3** |
| B7 long context | 6 → **9** | 7 → **10** | 16.2 → 23.8 | 8.1 → **11.9** |
| B1 general / no-think | 16 → 13 | 18 → 15 | 42.5 → 34.9 | 21.2 → 17.5 |
| B3 IF | 10 → 8 | 12 → 10 | 27.4 → 22.4 | 13.7 → 11.2 |
| B8 safety | 4 → 3 | 5 → 3 | 11.2 → 7.5 | 5.6 → 3.8 |
| B2 reasoning (levels) | 14 → 11 | 8 → 6 | 28.4 → 22.0 | 7.1 → 5.5 (cap 4) |
| B6 multilingual / bridge | 14 | 16 | 37.5 | 18.7 |
| **sum** | 100 | 100 | 251.4 | |

What it takes from where:
- **B1 / B3 / B8** give 3 / 2 / 1-2 points: they are over-covered and, after the export-time semantic dedup
  (semantic_breadth.md §4), still at or above the new needs (planned kept B1 ~27B, B3 ~22B, B8 ~11B vs 17.5 / 11.2 /
  3.8). They are then sampled at < 1 epoch: part of their generated data is not seen (the generation policy of 12-18
  says do not trim generation; this only lowers the sampling weight).
- **B2** gives 3 / 2 points: its generated pool is source-limited (1.3B planned vs 7.1B needed). At the old weight
  it would be repeated ~21x; at the new one ~17x. The reasoning signal comes from the masked views (69 of 74B).
- **B6** stays: bridge / grounded bridge cover it at ~1x, and the wave-2 RC / long / tool tasks add ~45 % EU-language
  tokens of their own.

Epochs of the raised blocks at the wave-2 plan volumes (rc_longctx_tools_wave2.md §6) stay ≤ 2.

**Proposal B (raise CH).** Keep every old block's sampled tokens and add the B4 / B5 / B7 increase on top: CH ~430B
instead of 400B (21.5 % of the decay instead of 20 %), taken from G4 pro rata. Cleaner for the over-covered blocks,
but it changes the CH share the user set (§1) [you].

**Also possible without a ledger change:** G5 (2-3 % of the decay, "synthetic span QA" 7.5B needed) and G7 (3 %,
"long tasks" 3.0B) are plain-text pretraining-format groups. The label-checked questions of the RC / long-document
records (verbatim answers, verified unanswerable questions) are RC items in the G5 format (`rc_render.py`); an
exporter is not built [open].
