# Data plan overview: generation, gaps, evals, and how the Prelude mix was built

Written 2026-12-14. Companion to [`README.md`](README.md) §3-§5, [`synthetic_data.md`](synthetic_data.md) and
[`posttraining_hub_review.md`](posttraining_hub_review.md). Every number below is measured on MN5 with the
current trees, not estimated, unless marked [est.].

Labels: **[V]** measured, **[est.]** arithmetic, **[open]** needs the user's decision.

---

## 1. What the mix machinery produced

`scripts/posttrain/anneal/build_anneal_mix.py --spec config/posttrain/anneal_groups_v1.yaml --all-arms` builds
every arm from the main run's own stage-2 datamix. The base mix (arm `NC`, no chat) classifies completely — 68
sources, 531 shards, no unclassified shard:

| group | content | share | tokens on MN5 |
|---|---|---:|---:|
| G1 | web, high quality | 25.12 % | 5,522.9 B |
| G2 | math | 11.42 % | 382.2 B |
| G3 | code | 22.58 % | 2,875.0 B |
| G4 | reasoning / SFT-shaped (mv1-instruct + agent/reasoning SFT) | 20.88 % | 1,047.9 B |
| G6 | multilingual (flag-ml) | 20.00 % | 4,466.5 B |
| G5 | reading comprehension + abstention | 0 % | — (no data yet) |
| G7 | long documents / synthetic long tasks | 0 % | — (no data yet) |
| CH | masked chat | 0 % (10 % in M0) | 4.53 B pool, capped |
| | **total** | | **14,294.6 B** |

Consequence: a 500 B anneal consumes 3.5 % of the base pool, so G1-G4 and G6 have no volume problem. All volume
pressure sits in CH, G5 and G7.

---

## 2. What is still missing, measured

The inventory (`scripts/datamix_v8/inventory.py`) lists 60 sources; its "missing on MN5" rows are path-layout
artifacts, not absent data:

| looked missing | reality |
|---|---|
| 22 sets "not tokenized (HF only)" | in the mix as G4 sources: Nemotron-Cascade-2 156.3 B, SWE-ZERO-12M 116.4 B, Nemotron-Math-v2 47.3 B, Nemotron-Pretraining-Specialized-v1.2 39.4 B, AceReason-1.1 11.0 B, … |
| 16 mv1-instruct "0 on MN5" | `flag/mixture-vitae-1.0` (1.6 TB ≈ 400 B tokens); in the mix: glaiveai-reasoning 34.3 B, open_thoughts3 17.2 B, P3 14.8 B, … |
| `stackexchange` "JUPITER → MN5" | on MN5 at `data/v8-decon-agenttok/mv1sub/stackexchange`, 22.9 B in the mix |

**Genuinely missing** — the builder's own warnings, all generate-or-gather, none transfer:

```
G2e_english_worked_solutions     G4_instruction_following
G5_public_rc                     G5_synthetic_span_qa
G7_long_docs                     G7_synthetic_long_tasks
CH: B3_if, B4_rc, B7_long, B8_safety, CH_v8_sft_masked
```

### 2.1 The chat pool is the binding constraint

| CH block | tokens | cap | max at cap |
|---|---:|---:|---:|
| B1 general chat | 0.030 B | 2× | 0.06 B |
| B2 reasoning traces | 3.645 B | 4× | 14.58 B |
| B5 tool use | 0.706 B | 2× | 1.41 B |
| B6 multilingual | 0.149 B | 2× | 0.30 B |
| **total** | **4.53 B** | | **16.35 B** |

So the pool supports **3.27 %** of a 500 B anneal, **6.54 %** of 250 B. The builder refuses a CH share it cannot
fill (`epoch caps exceeded` → mix not written). Generated tokens needed:

| anneal | CH 4 % | CH 5 % | CH 10 % |
|---|---:|---:|---:|
| 250 B | covered | covered | +8.7 B |
| 500 B | +3.7 B | +8.7 B | +33.7 B |
| 1 T | +23.7 B | +33.7 B | +83.7 B |

Generation cost, at 444 GPU-h per 1 B generated tokens [est., tool_traces.md §7]: +8.7 B ≈ **3.8k GPU-h**
(≈480 h on 2 buffer nodes, ≈10 h on 100 nodes); +33.7 B ≈ **15k GPU-h**.

**The anneal length and the chat share are coupled**: 250 B at CH 10 % and 500 B at CH 5 % need the same
~7-9 B generated tokens, which is almost exactly the §7 synthetic plan (27.7 % of CH).

---

## 2.2 Token ledger (2026-12-16, plan: the main run decays to 10T)

User 2026-12-16: no separate branch anneal. The main run keeps its constant phase and decays to **10T total tokens**
(1-sqrt + merging, [cooldown_schedule.md](cooldown_schedule.md), config `anneal_main_decay_mn5.yaml`). Main case
~8T -> 10T (2T of decay), variant 9T -> 10T (1T). The main run was at 124,900 (8.38T) on 2026-12-16, so a 2T decay
ending at 10T is no longer possible; from the next save 125,000 it is 1.61T. Chat sits mainly in the moderate-lr
window: the late phase is the last 30 % of the decay at <= 20 % chat, 2-5 % before it.

Made by `scripts/posttrain/anneal/token_ledger.py` (typed config `config/posttrain/anneal_ledger/v1.yaml`, bash-backend
job `anneal_token_ledger_mn5.yaml`). The scan read the .idx of all 548 shards of the base mix and the spec's extras on
MN5 (login node, inside the training image, 46 s CPU; inventory `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/ledger/inventory_v1.json`).

How to read it:
- **[planning] assumptions** in the main rows: G5 at 2 % early / 3 % late, G7 at 3 %, and the extras of CH / G2
  (G2e = 25 % of G2) / G4 (IF = 5 % of G4) / G5 / G7 all planned in. Loss fractions of blocks without data are
  defaults (B7 0.2, B4 0.3, B3 / B8 0.6, masked v8 views 0.7, other chat 0.75).
- **Supervised** = loss tokens kept after packing (chat plans keep 100 %; text 1:1). **GPU-h** = 71 per 1B tokens.
- **Needed unique** = sampled tokens summed over both phases / the cap (2x curated, 4x reasoning pools). Bold =
  more than exists.
- **"A build today"** spreads a group's share over the extras that exist, so a missing block's share lands on the
  existing ones. Those are the epochs of the last column.


| scenario | tokens | phases: CH share | chat sampled | supervised (all) | chat supervised | GPU-h | GPU-h / 1B sup. | GPU-h / 1B chat sup. | max epochs of an existing extra (a build today) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| main_2T_lo | 2,000.0 | early 70 %: 2 %, late 30 %: 10 % | 88.0 | 1,974.3 | 62.3 | 142,000 | 71.9 | 100.3 | 2487.3x G2e_english_worked_solutions |
| main_2T_hi | 2,000.0 | early 70 %: 5 %, late 30 %: 20 % | 190.0 | 1,944.7 | 134.7 | 142,000 | 73.0 | 100.2 | 2346.9x G2e_english_worked_solutions |
| main_1T_lo | 1,000.0 | early 70 %: 2 %, late 30 %: 10 % | 44.0 | 987.1 | 31.1 | 71,000 | 71.9 | 100.3 | 1243.7x G2e_english_worked_solutions |
| main_1T_hi | 1,000.0 | early 70 %: 5 %, late 30 %: 20 % | 95.0 | 972.3 | 67.3 | 71,000 | 73.0 | 100.2 | 1173.4x G2e_english_worked_solutions |
| micro_NC (ref.) | 10.0 | all 100 %: 0 % | 0.00 | 10.0 | 0.00 | 710 | 71.0 | nan |  |
| micro_M0_K_Dm (ref.) | 10.0 | all 100 %: 10 % | 1.00 | 9.72 | 0.72 | 710 | 73.0 | 98.0 | 8.4x CH_B1_general_chat |
| micro_CH05 (ref.) | 10.0 | all 100 %: 5 % | 0.50 | 9.86 | 0.36 | 710 | 72.0 | 98.0 | 4.2x CH_B1_general_chat |
| micro_CH20 (ref.) | 10.0 | all 100 %: 20 % | 2.00 | 9.45 | 1.45 | 710 | 75.1 | 98.0 | 16.8x CH_B1_general_chat |
| micro_CH20L_ramp (ref.) | 10.0 | early 70 %: 5 %, late 30 %: 20 % | 0.95 | 9.72 | 0.67 | 710 | 73.0 | 100.2 | 9.1x CH_B1_general_chat |
| ref_250B_CH10 (ref.) | 250.0 | all 100 %: 10 % | 25.0 | 243.1 | 18.1 | 17,750 | 73.0 | 98.0 | 209.8x CH_B1_general_chat |
| ref_500B_CH05 (ref.) | 500.0 | all 100 %: 5 % | 25.0 | 493.1 | 18.1 | 35,500 | 72.0 | 98.0 | 209.8x CH_B1_general_chat |
| ref_500B_ramp (ref.) | 500.0 | early 70 %: 5 %, late 30 %: 20 % | 47.5 | 486.2 | 33.7 | 35,500 | 73.0 | 100.2 | 455.6x CH_B1_general_chat |

Needed unique tokens at the epoch cap (phases summed) vs what exists (B; **bold** = gap):

| component | cap | exists | main_2T_lo | main_2T_hi | main_1T_lo | main_1T_hi | micro_NC | micro_M0_K_Dm | micro_CH05 | micro_CH20 | micro_CH20L_ramp | ref_250B_CH10 | ref_500B_CH05 | ref_500B_ramp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CH total | 2/4 | 4.53 | **34.2** | **73.5** | **17.1** | **36.7** | 0.00 | 0.36 | 0.18 | 0.73 | 0.37 | **9.09** | **9.09** | **18.4** |
| CH B1 general (no-think) | 2 | 0.03 | **7.36** | **15.7** | **3.68** | **7.85** | 0.00 | **0.07** | **0.04** | **0.14** | **0.08** | **1.75** | **1.75** | **3.92** |
| CH B2 reasoning | 4 | 3.64 | **4.71** | **10.3** | 2.36 | **5.14** | 0.00 | 0.06 | 0.03 | 0.12 | 0.05 | 1.53 | 1.53 | 2.57 |
| CH B3 IF | 2 | 0.00 | **3.78** | **7.96** | **1.89** | **3.98** | 0.00 | **0.03** | **0.01** | **0.06** | **0.04** | **0.70** | **0.70** | **1.99** |
| CH B4 RC / abstention | 2 | 0.00 | **2.49** | **5.32** | **1.24** | **2.66** | 0.00 | **0.02** | **0.01** | **0.05** | **0.03** | **0.61** | **0.61** | **1.33** |
| CH B5 tools | 2 | 0.71 | **3.58** | **7.74** | **1.79** | **3.87** | 0.00 | 0.04 | 0.02 | 0.08 | 0.04 | **1.05** | **1.05** | **1.94** |
| CH B6 multilingual | 2 | 0.15 | **4.78** | **10.1** | **2.39** | **5.07** | 0.00 | 0.04 | 0.02 | 0.08 | 0.05 | **1.05** | **1.05** | **2.54** |
| CH B7 long context | 2 | 0.00 | **1.29** | **2.78** | **0.65** | **1.39** | 0.00 | **0.01** | **0.01** | **0.03** | **0.01** | **0.35** | **0.35** | **0.69** |
| CH B8 safety | 2 | 0.00 | **1.10** | **2.29** | **0.55** | **1.15** | 0.00 | **0.01** | **0.00** | **0.01** | **0.01** | **0.17** | **0.17** | **0.57** |
| CH v8 SFT masked views | 4 | 0.00 | **5.10** | **11.2** | **2.55** | **5.62** | 0.00 | **0.07** | **0.04** | **0.15** | **0.06** | **1.88** | **1.88** | **2.81** |
| G2e English solutions | 4 | 0.02 | **12.9** | **12.2** | **6.45** | **6.08** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| G4 IF | 2 | 0.00 | **9.43** | **8.89** | **4.71** | **4.45** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| G5 public RC | 4 | 0.06 | **4.03** | **4.03** | **2.01** | **2.01** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| G5 synthetic span QA | 4 | 0.00 | **7.47** | **7.47** | **3.74** | **3.74** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| G7 long documents (views) | 4 | 0.00 | **12.0** | **12.0** | **6.00** | **6.00** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| G7 synthetic long tasks | 4 | 0.00 | **3.00** | **3.00** | **1.50** | **1.50** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Per phase of the main-run decay (share · sampled / supervised B):
| scenario / phase | tokens | G1 | G2 | G3 | G4 | G5 | G6 | G7 | CH | supervised | GPU-h / 1B sup. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| main_2T_lo / early | 1,400.0 | 23.4 % · 327.1 / 327.1 | 10.6 % · 148.7 / 148.7 | 21.0 % · 294.0 / 294.0 | 19.4 % · 271.8 / 271.8 | 2.0 % · 28.0 / 28.0 | 18.6 % · 260.4 / 260.4 | 3.0 % · 42.0 / 42.0 | 2.0 % · 28.0 / 20.3 | 1,392.3 | 71.4 |
| main_2T_lo / late | 600.0 | 21.1 % · 126.6 / 126.6 | 9.6 % · 57.6 / 57.6 | 19.0 % · 113.8 / 113.8 | 17.5 % · 105.2 / 105.2 | 3.0 % · 18.0 / 18.0 | 16.8 % · 100.8 / 100.8 | 3.0 % · 18.0 / 18.0 | 10.0 % · 60.0 / 42.0 | 582.0 | 73.2 |
| main_2T_hi / early | 1,400.0 | 22.6 % · 316.5 / 316.5 | 10.3 % · 143.9 / 143.9 | 20.3 % · 284.5 / 284.5 | 18.8 % · 263.0 / 263.0 | 2.0 % · 28.0 / 28.0 | 18.0 % · 252.0 / 252.0 | 3.0 % · 42.0 / 42.0 | 5.0 % · 70.0 / 50.7 | 1,380.7 | 72.0 |
| main_2T_hi / late | 600.0 | 18.6 % · 111.5 / 111.5 | 8.5 % · 50.7 / 50.7 | 16.7 % · 100.3 / 100.3 | 15.4 % · 92.7 / 92.7 | 3.0 % · 18.0 / 18.0 | 14.8 % · 88.8 / 88.8 | 3.0 % · 18.0 / 18.0 | 20.0 % · 120.0 / 84.0 | 564.0 | 75.5 |
| main_1T_lo / early | 700.0 | 23.4 % · 163.6 / 163.6 | 10.6 % · 74.3 / 74.3 | 21.0 % · 147.0 / 147.0 | 19.4 % · 135.9 / 135.9 | 2.0 % · 14.0 / 14.0 | 18.6 % · 130.2 / 130.2 | 3.0 % · 21.0 / 21.0 | 2.0 % · 14.0 / 10.1 | 696.1 | 71.4 |
| main_1T_lo / late | 300.0 | 21.1 % · 63.3 / 63.3 | 9.6 % · 28.8 / 28.8 | 19.0 % · 56.9 / 56.9 | 17.5 % · 52.6 / 52.6 | 3.0 % · 9.00 / 9.00 | 16.8 % · 50.4 / 50.4 | 3.0 % · 9.00 / 9.00 | 10.0 % · 30.0 / 21.0 | 291.0 | 73.2 |
| main_1T_hi / early | 700.0 | 22.6 % · 158.3 / 158.3 | 10.3 % · 71.9 / 71.9 | 20.3 % · 142.3 / 142.3 | 18.8 % · 131.5 / 131.5 | 2.0 % · 14.0 / 14.0 | 18.0 % · 126.0 / 126.0 | 3.0 % · 21.0 / 21.0 | 5.0 % · 35.0 / 25.4 | 690.4 | 72.0 |
| main_1T_hi / late | 300.0 | 18.6 % · 55.8 / 55.8 | 8.5 % · 25.4 / 25.4 | 16.7 % · 50.1 / 50.1 | 15.4 % · 46.3 / 46.3 | 3.0 % · 9.00 / 9.00 | 14.8 % · 44.4 / 44.4 | 3.0 % · 9.00 / 9.00 | 20.0 % · 60.0 / 42.0 | 282.0 | 75.5 |

Effective epochs of the base groups' most-repeated source per scenario: main_2T_lo: G1 0.222 (hplt-4.0/eng_Latn/ccc), G2 0.406 (megamath-0.0.0), G3 0.401 (stackexchange), G4 0.802 (Themis-CodePreference), G6 0.377 (finepdfs-edu-1.0.0); main_2T_hi: G1 0.209 (hplt-4.0/eng_Latn/ccc), G2 0.383 (megamath-0.0.0), G3 0.379 (stackexchange), G4 0.756 (Themis-CodePreference), G6 0.356 (finepdfs-edu-1.0.0); main_1T_lo: G1 0.111 (hplt-4.0/eng_Latn/ccc), G2 0.203 (megamath-0.0.0), G3 0.201 (stackexchange), G4 0.401 (Themis-CodePreference), G6 0.188 (finepdfs-edu-1.0.0); main_1T_hi: G1 0.105 (hplt-4.0/eng_Latn/ccc), G2 0.191 (megamath-0.0.0), G3 0.189 (stackexchange), G4 0.378 (Themis-CodePreference), G6 0.178 (finepdfs-edu-1.0.0).

What the ledger says:
- **Not even the micro arms build today.** M0 at 10B samples B1 (30M tokens) at 8.4 epochs (cap 2). The share of
  the missing blocks B3 / B4 / B7 / B8 / v8-masked falls on B1 / B2 / B5 / B6. CH20 reaches 16.8x. With today's pool,
  only NC builds. Every CH arm needs the synthetic B1 (no-think) data first, or B1's fraction lowered.
- **The main-run decay needs 17-74B unique chat tokens** at the caps (1T lo to 2T hi), against 4.53B. Even the
  smallest variant (1T, 2 % / 10 %) needs **17.1B**: about 3.8x the pool, and ~2x the 7-9B of the §7 synthetic plan.
  Per block, B1 general / no-think (3.7-15.7B against 0.03B) and B6 multilingual (2.4-10.1B against 0.15B) are the
  largest gaps. B2 reasoning is covered only in 1T lo (2.4B needed, 3.6B exist).
- **G2e, G4-IF, G5, G7 at the planned shares** need 6-13B (G2e), 4.5-9.4B (G4-IF), 5.8-11.5B (G5) and 7.5-15B (G7)
  unique tokens. Today there are 0.02B G2e (gsm8k / MATH / AQuA train), 0.06B G5 public, and no G4-IF or G7.
  - G7 long documents are fresh views (`anneal_fresh_views_mn5 aux.kind=long`): volume is not the problem there,
    only the build.
  - G2e and G4-IF need a large licence-clean source (OpenMathReasoning ~0.3B, script ready) or synthesis. Otherwise
    their fractions must come down by ~10-100x.
- **The base groups are no constraint.** The most-repeated base source reaches 0.2-0.8 epochs over the decay
  (Themis-CodePreference in G4 at 2T). These are epochs over the stage-3 views. The fresh views at the decay start
  hold fewer tokens, so they will be somewhat higher.
- **Cost:** 71k GPU-h per 1T of decay (2T: 142k). The GPU-h per 1B supervised tokens is 71.4-75.5, because masked
  chat tokens cost compute without loss. Chat alone costs ~100 GPU-h per 1B supervised chat tokens.

---

## 2.3 The 2T cooldown with ~20 % chat (2026-12-16)

Plan: [cooldown_2t_plan.md](cooldown_2t_plan.md). The user fixed the decay at 2T with ~20 % chat / agentic data
(~400B sampled). G4's ChatML SFT sets move into CH as assistant-only masked views. Measured by `g4_chat_audit.py`:
- 493B usable ChatML tokens, of which 102B are licence-clean (74B without Nemotron-CP-v1's empty prompts).
- ~190B of G4's "SFT" sets are plain text, not ChatML.

The remaining gap to generate is 119-143B kept tokens (113-139B generated, 48-59k GPU-h, 3.9-4.8 days on 64
two-node DS servers at 6.3k tok/s each). The agentic tool sessions are the largest block, ~30-36B kept.

This supersedes the 17-74B chat-need rows of §2.2 for the decay. Those rows assumed CH 2-5 % / 10-20 % and no masked
G4 views.

## 3. Planned data generation

| block | generator | volume at CH 10 % of 500 B | notes |
|---|---|---:|---|
| levels (low / high / no-think rows) | `synth/levels.py` | 2.0 B | most expensive generator (4.8 generated per kept token) |
| no-think (general + IF + multilingual) | `synth/nothink.py` | 3.0 B | hub: ≥ 6 % no-think at all times |
| bridge (EU prompt → EN think → EU answer) | `synth/bridge.py` | 2.5 B | ≥ 1/3 of B6 |
| multi-turn IF | `synth/mtif.py` | 0.75 B | loop risk above 2 % |
| safety | `synth/safety.py` | 1.0 B | judge contrast filter for hidden refusals |
| identity | `synth/identity.py` | 0.1 B | placeholders rendered first |
| long context | `synth/longctx.py` | 2.0 B (loss tokens) | ~20 % of its tokens are loss tokens |
| general chat | `synth/chat.py` | 2.5 B | persona × task, both modes |
| seed-only regeneration | `synth/regen.py` | part of the above | licence-blocked sets give prompts only |
| problem synthesis (RL) | `synth/problemgen.py` | 100k tasks [est.] | math / code / IF / tool |

Item files are built and dry-run validated on MN5 (`scripts/posttrain/traces/build_synth_items.py`):

```
nothink 54,512   bridge 28,219   safety 20,769   levels 40,847   mtif 8,790   identity 274
```

Operating rule from this session: the mass run is a **large-allocation job**, not a buffer-node job. Two buffer
nodes give ~5,000 tok/s aggregate, i.e. ~111 h per 1 B tokens kept; they are for validation and first batches.

---

## 4. How the current evaluations inform the data work

The evals are the target vector. Each measured weakness maps to one block, which is why the mix is searched on
those rows rather than on generic loss.

| eval finding [V] | data consequence |
|---|---|
| FLAG total flat at 0.493-0.502 since 85k; only `instruction` regresses (0.442 → 0.405) | G4-IF and B3 are the lever; more constant-lr tokens are not |
| SQuAD v2 over-abstains 14-24 % vs 4-7 % for the Qwens; CoQA −15 F1; empty answers on FDA / SWDE | G5 (public RC + synthetic span-QA, 20-25 % unanswerable) and B4 |
| MATH500 22 % plain vs 62 % with a `think` prefill | think-first habit: G4 up-weighting and the `/think` mode flag in CH |
| MGSM-en 54 % vs 79 % for the same problems in Spanish | G2e English worked solutions (not contamination) |
| Winogrande closer-mention bias at 0-shift, gone at 5-shot | keep it as a guard row, not a data target |
| hub's Propella warning: long EN traces give strong AIME but weak Multi-IF / BFCL / language compliance | B1 / B3 / B6 must grow before the final anneal; include a "current pool only" micro arm to measure it |
| in-mix safety works without DPO (99.5-100 % XSTest) | B8 inside the anneal is sufficient; audit compliance rows for hidden refusals |

The readout of every micro-anneal arm is therefore: the 7 fixed validation sets + the new P0.5 sets (precise,
2-7 mnat standard error), the fast panel (downstream), and the chat hygiene rows (mode-flag compliance, LangOK,
Rep24 loops, truncation, over-refusal).

---

## 5. How the Prelude annealing datamix was done (and what we adopt)

From the hub review of Prelude's 9B SFT v3 ([`posttraining_hub_review.md`](posttraining_hub_review.md) §4.3):

| their Stage-1 (23 B tokens) | share | our block | adoption |
|---|---:|---|---|
| EN `think` (Silo + Dolci-Think) | 77 % | B2 reasoning | keep as a share of new data; our pool is already ~90 % reasoning, so the Propella failure mode is the risk |
| no-think instruct + tools + safety (Dolci-Instruct) | 5.9 % | B1 / B5 / B8 | B1 is 0.030 B today → needs teacher-written no-think answers; ≥ 6 % of CH at all times |
| EU bridge (EU prompt → EN think → EU answer) | 3.9 % | B6 | ≥ 1/3 of B6 in bridge format; hold B6 constant into the late phase (their no-think EU compliance decayed as EN reasoning grew) |
| EU no-think | 2.6 % | B6 | the rest of B6; total EU ≤ 25-30 % of CH |
| multi-turn IF (prefix-split) | 1.0 % | B3 | ok; watch Rep24 loops |
| long context ≤ 65k | 4.3 % | B7 | filter RULER-template tasks out of generated LC data (1-token answers) |
| FinePDFs EU prose | 5.2 % (dropped in cooldown) | the text part | nothing to add; check the answer-length tail |
| identity | ~0 % | B8 | ok |

Their other rules, adopted here:

- **Epoch caps**: ≤ 2× per source (≤ 1.8× stage 1 + 0.2× reserve), EN reasoning ≤ 1×. Ours is ≤ 4×; proposal:
  ≤ 2× for small curated behaviour sets, ≤ 4× only for large verified reasoning pools.
- **Fresh tokens first**: the remaining Nemotron v1 (+15-25 B) and OpenThoughts3 (+18 B) before any repeat.
- **Do not filter reasoning traces by n-gram repetition** (it clips legitimate STEM traces). Drop instead:
  unclosed `think`, runaway traces (> 48k chars), CJK/Cyrillic leaks inside English reasoning, raw
  prompt-wrapper rows.
- **Ramp placement**: transition at t/T ≈ 0.70, chat ≥ 20 % late, behaviour blocks weighted up in the late mix.
- **Licences**: the hub's own multilingual and IF levers are largely blocked (Gemma / OpenAI / Llama outputs),
  which is why the synthetic generators carry B1, B3, B6 and B8 here.

---

## 6. Open decisions

0. **2T cooldown** (2026-12-16): the licence scope of the masked G4 views, re-rendering the non-ChatML sets, and
   schedule A vs B ([cooldown_2t_plan.md](cooldown_2t_plan.md) §6).
1. **Decay length × chat share** (superseded 2026-12-16: the main run decays to 10T, §2.2): 1T or ~1.6-2T of
   decay at 2-5 % early / 10-20 % late chat needs 17-74B unique chat tokens at the caps (§2.2), against 4.5B today.
   The old 250B / 500B rows are kept in §2.2 as references.
2. **Generation allocation**: 2 buffer nodes for validation only; the mass run needs ~50-100 nodes for a day.
3. **Target-vector weights** (Sampo-uniform + chat + multilingual minimums) and the EU language list.
4. **Two-phase chat ramp**: `start_frac` 0.70, early 5 % / late 20 % (`CH20L` block weights are [PENDING]).
5. **G2e and G4-IF sources**: still to be collected; they are the only missing pieces that are not synthetic.
