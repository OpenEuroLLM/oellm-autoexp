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

1. **Anneal length × chat share**: 250 B at CH 10 %, or 500 B at CH 5 % (both ≈ 7-9 B generated tokens), or
   500 B at CH 10 % (≈ 34 B, 2.4× the §7 plan).
2. **Generation allocation**: 2 buffer nodes for validation only; the mass run needs ~50-100 nodes for a day.
3. **Target-vector weights** (Sampo-uniform + chat + multilingual minimums) and the EU language list.
4. **Two-phase chat ramp**: `start_frac` 0.70, early 5 % / late 20 % (`CH20L` block weights are [PENDING]).
5. **G2e and G4-IF sources**: still to be collected; they are the only missing pieces that are not synthetic.
