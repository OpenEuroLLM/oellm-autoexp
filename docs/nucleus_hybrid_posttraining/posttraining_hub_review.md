# Review: OpenEuroLLM post-training-hub, and what it means for our single-phase anneal

Source: [`OpenEuroLLM/post-training-hub`](https://github.com/OpenEuroLLM/post-training-hub) at `da5e512` (2026-12-13).
I read all of `docs/`, `README.md` and `AGENTS.md`, the mix specs (`configs/mixes/`), the eval-suite manifests, the
validation gates (`scripts/validation/`), the stage-2 result JSONs (`results/canary/`, `results/broad/`) and the 3
open issues (no PRs exist). Below, *hub:`path` §n* cites a hub file. All hub numbers are as the hub reports them:
single seed, mostly 0.5B-token pilots on a 9B dense model, so 1-4 pp deltas on small-N tasks are noise by their own rule.
Some numbers differ slightly between hub documents (e.g. Exp 2C EUROPA 87.7 vs 89.3, two language sets).

Our side: user decision 2026-12-11, **one training phase (anneal with masked chat data), then RL**
([`single_phase_anneal.md`](single_phase_anneal.md), [`README.md`](README.md) §3, §5).

---

## 1. What the hub contains

| item | content |
|---|---|
| role | A coordination repo, not a trainer. Training runs in `OpenEuroLLM/post-training` (TRL 1.17.1 + FSDP2, `qwen3.jinja`, `assistant_only_loss`, packing with varlen FA2). Evals run in lighteval / lm-eval / Harbor / JudgeArena. Mixes are declarative YAML with a code-enforced ≤ 2.0× epoch cap (hub:`README.md`, `AGENTS.md`, `docs/how-we-work.md`). |
| model | **Prelude 9B** (`openeurollm/prelude-base`, 256k context, rope 20M, 256k vocab), on TensorWave MI325X. |
| legacy tracks | **Marianna SFT v2**: Megatron-Bridge, 4.5B midtrain, then 37.7B EN-only SFT at 2e-5, 1 epoch. **Prelude v0.2**: 58B Propella-Excellent at 8e-5, 2 epochs. **DPO-AD**: 50B SFT at 8e-5, then DPO (255k pairs, lr 1e-6, β 0.01). (hub:`docs/prelude-posttrain-dataset-audit.md` §1.1, §2.3) |
| new track | **SFT v3**: 30 SFT pilots of 0.5B tokens each, then a 23.07B Stage-1 (65k pack, 2e-5 → 4e-6 piecewise cosine), then a Stage-2 ladder of ~1.1B-token cooldowns (4e-6 → 1e-6, 6 arms), an LC specialist, and a planned linear/SLERP weight merge (results pending) (hub:`docs/weekend-training-plan.md` §3, §6-8; `docs/prelude-clean-ablation-results.md`). |
| DPO / RL | DPO is **deferred and conditional**: it caused most of the legacy regressions. RLVR (`LumiOpen/prime-rl`) or `rpo_alpha` DPO run only if a specific gap is left (`weekend-training-plan.md` §7 item 7). No RL results yet. |
| data | 17 audited datasets with 6-section cards (hub:`datasets/registry.yaml`, `datasets/audits/`). The v3 pool: Silo-SFT-v1 EN (12.6B, EN `<think>`), Dolci-Think-SFT EN (6.0B), Dolci-Instruct EN (1.5B, no-think + tools + safety), Silo EU bridge (0.5B, EU prompt → EN `<think>` → EU answer), EuroMultiSynth 33L (0.33B, no-think), SmolTalk2 multi-turn IF (0.125B), synth-long-context (≤ 65k), FinePDFs EU34 native prose (replay), model identity 36L (hub:`docs/prelude-clean-sft-mix-decision.md` §2). |
| multilingual strategy | English `<think>`, native answers in all 35 release languages; a small bridge set teaches the language switch; native EU prose replay guards retention (hub:`docs/prelude-clean-posttrain-roadmap.md` §1). |
| evals | **Canary** (7 benchmarks, ~15-75 min/ckpt with explicit go/no-go thresholds), `sft-ablation-v1` (~50 min), `posttrain-broad-v1` (9 pillars × 35 languages, 4-8 h) + `+ruler`, `+tblite`, `+val-loss` (hub:`configs/eval-suites/README.md`, `roadmap.md` §3). Every accuracy is paired with hygiene: truncation, Rep24 loops, per-language LangOK, response / `<think>` lengths. |

## 2. What worked (with their evidence)

| finding | evidence | where |
|---|---|---|
| **LR window is narrow: 2e-5** (AdamW, wd 0, warm-up 3 %) | 1e-5 underfits multi-turn IF (Multi-IF T3 30.8 → 13.2 %, SimpleQA abstention 3.1 → 11.5 %); 4e-5 erodes EU priors (FLORES +0.017 bpb, Tier-C +0.023, EUROPA −4.5 pp); at 8e-5, 58-67 % of the 2-epoch bpb forgetting happened by 0.25 epochs and the whole EU entity-recall collapse by 0.42 | ablation-results §2 Q1, dataset-audit §1.2b |
| **Low LR + replay keeps the base** | Stage-1 at 23B: FLORES 35L 0.842 bpb (base 0.829, 8e-5 run 1.304), WMT24++ 58.92 (base 58.99), RULER 131k 66.3 % (base 59.6, SFT v2 32.9) | weekend-plan App. A.1/A.2 |
| **Keeping multilingual chat is protective even when defective** | leave-one-out at 8e-5: dropping EuroMultiSynth cost +0.36 bpb overall, +0.58 Tier-C, −4.05 chrF++ | dataset-audit §1.2 |
| **Small EU bridge fixes `/think` language drift** | EN-only reasoning data: `/think` LangOK 10.2 % (0 % in 8/9 languages); +6 % bridge: 89.0 % (84-94 % every language); full scale 98.4 %, worst language 96 % | ablation-results Q5, §5.2 |
| **EU share saturates at ~25-30 % (pilots)** | 40 % EuroMultiSynth: no FLORES / WMT gain, Multi-IF T3 30.8 → 21.4 %, `/think` LangOK 79.8 → 70.6 % | ablation-results Q7 |
| **Multi-turn IF data is the largest single lever** | +7 % prefix-split SmolTalk2: Multi-IF T3 +15.7 pp; but loops (Rep24) 13.8 → 27.3 %. Capped at ~1-2 %: T3 36 %, Rep24 14 % | ablation-results Q6 |
| **5-7 % native-prose replay helps, more hurts** | 5-7 % FinePDFs vs 0 %: FLORES −15 to −25 mbpb, WMT +0.1-0.3, IFBench +0.6-3.7 pp, Multi-IF equal; 10 % dips IFBench; 15 % doubles open-answer truncation | ablation-results Q8, §4.5 |
| **Clean long-context SFT beats none** | 5 % clean 65k LC: RULER 65k 76.2 vs 72.9 %, 131k 67.1 vs 65.4 %, real QA +8-11 pp | ablation-results Q9, §4.6 |
| **Mixed think / no-think data, both needed** | 100 % long-trace data (Propella): AIME 36.7 %, but Multi-IF T3 14.2 %, BFCL 71.4 %, Rep24 24 %; its gradients are 3-15× smaller (grad norm 0.71 vs 2.39). Stripping `<think>` recovers chat (+8.5 pp T3) and kills STEM (AIME 6.7 %) | ablation-results Q4, §4.4 |
| **In-mix safety without DPO** | ~116k safety rows inside Stage-1 → 99.5-100 % appropriate refusal (XSTest); 36L europa-alignment refusal calibration 81.7 %, #1 in cohort | weekend-plan §5.4 |
| **Pipeline gates found real bugs** | `transform: null` turned 6.55 % of rows (tool dialogues) into 7-token empty targets; stale Qwen3 EOS ids in `generation_config.json`; F32 export | roadmap §5, `scripts/validation/gate1-4` |
| **Behaviour is learned early, reasoning keeps scaling** | at 4.1B tokens (step 1000): Multi-IF T3 44.8 %, EUROPA `/think` 97.1 %, Rep24 5.8 %. AIME rises 35.4 → 45.8 % to 23B | weekend-plan App. A.1 |
| **Mode routing per task** | `/think` hurts sentence MT on 30/30 pairs (−2.18 chrF++ at 10.7× tokens) but halves benign over-refusal (28.4 → 13.6 %) and fabrication (`/no_think` 55-64 % vs `/think` 4-8 %) | weekend-plan §1, §5.4 |

## 3. What did not work, downsides, open problems

- **DPO on defective preference data** caused 65 % of the WMT collapse (−6.2 chrF++, 75 % longer outputs, 25× truncation) and
  72 % of the SimpleQA over-abstention (3.3 → 28.5 %). Anti-degeneration pairs added +6.8 pp abstention. Causes: stripped
  hidden CoT in winners, forced-choice "both bad" winners, length / refusal bias, and **`thinking_conditioning` disabled in
  DPO while on in SFT** (template mismatch) (dataset-audit §1.2, §4.1, §4.7, §5 item 3).
- **High LR on a narrow chat distribution** (8e-5, Propella, EN-only `<think>`) gave Tier-C starvation and early, mostly
  irreversible forgetting; finishing the decay recovered only +1.5-2.7 chrF++ (dataset-audit §1.2b).
- **Synthetic multilingual data from Gemma-4** has mid-word foreign-script slips (el 16 %, sl 9 %, mt 8 %, `<unused30>`)
  that document-level LID and LLM judges pass; Irish was gibberish; translated `<think>` sets shipped 35 % failed rows and
  translator disclaimers (dataset-audit §3, §4.2, §4.4).
- **Repetition filtering backfired:** dropping traces with Rep24 ≥ 3 clipped STEM traces (−5.4 pp EUROPA, −3 pp HE+ / GPQA)
  (ablation-results Q3).
- **Long-context data traps:** RULER-template rows inflate RULER and hurt real QA (−3 pp), IFBench (−6 pp), BFCL (−2 pp);
  assistant turns that echo whole documents (>8k chars) dominate the gradient, cost BFCL −3 pp and suppressed EUROPA `/think`
  to 0 %; 1-token MCQ "idk" answers on 100k prompts hurt HotpotQA and IFBench (ablation-results Q9).
- **Multi-turn supervision:** `qwen3.jinja` trains only the final assistant turn (history reasoning is stripped), so
  multi-turn data must be prefix-split (`how-we-work.md` §2).
- **Still open after Stage-1 and the cooldown ladder:**
  - `/no_think` language compliance (LangOK 85-88 %, worst nl / es 62-64 %) and EUROPA `/no_think` (89.8 % at 4B → 78.5-84 %
    later) drift as English reasoning data accumulates;
  - **the 1.1B-token cooldowns at 4e-6 → 1e-6 did not fix them** (S2-0 / S2-1 / S2-2: EUROPA `/no_think` 79-81 % vs 82 %
    at Stage-1 final, LangOK 85-88 % vs 87 %). The only S2 moves beyond noise are AIME (+1-3 pp) and `/no_think`
    fabrication (64 → 56-61 %) (`results/canary/prelude-s2-*.json`; S2-2s canary not yet published);
  - benign over-refusal in `/no_think` 28 % (peers 5-9 %): "compliance" rows from WildGuardMix / WildJailbreak inside
    Dolci-Instruct carry hidden refusals (25 %); a gemma-4-31b judge contrast filter drops 13.7 % of 40k safety rows;
  - reasoning cap hits (GPQA 28 % at 32k, PolyMath 40 % at 16k): a short-think STEM cooldown arm is queued;
  - `/no_think` fabrication 55-64 %.
- **Method limits** they state: single seeds, 0.5B pilots vs 23B scale, n=30 AIME, same-family judge for Gemma peers
  (fixed with a two-judge panel). Open issues: #2 cross-dataset dedup + multilingual decontamination at mix time, #1 a
  dataset review checklist, #3 moving evals onto `oellm-eval`.

## 4. Mapping onto our single-phase anneal

Our setting differs in four ways that matter: an 84B MoE hybrid (2.9B active), Muon (`peak_lr 8.5e-4`,
`anneal_base_mn5.yaml`), a 500B-token 1-sqrt decay to 0 in which chat is 5-20 % of tokens, and **≥ 80 % of every
batch is pretraining-style text** (a far stronger replay anchor than the hub's 5 % FinePDFs).

### 4.1 Where chat sits in the decay (LR)

- The hub's absolute LRs (AdamW on a dense 9B) do not transfer to Muon. What transfers:
  1. the chat-relevant LR window is narrow, about 2× either way;
  2. forgetting happens early at too-high LR;
  3. a **near-zero-LR tail changes little** (the S2 cooldowns).
- In a 1-sqrt decay the lr ratio is r = 1 − √(t/T). The last 30 % runs at r ≤ 0.163; the last 10 % at r ≤ 0.051.
  - From t/T = 0.70 to 0.935 the lr falls 5×, the same span as the hub's Stage-1 (2e-5 → 4e-6). At 20 % chat that window
    carries ~23B chat tokens, about the hub's whole Stage-1.
  - The tail (t/T > 0.935, 32B tokens) corresponds to their S2 cooldown.
- **Proposal** ([`single_phase_anneal.md`](single_phase_anneal.md) §5): keep the two-phase ramp, transition at t/T ≈ 0.7
  (`aux.late_frac=0.3`), not later. Behaviour blocks (multi-turn IF, EU bridge, no-think, safety) must sit inside the
  moderate-lr window. A ramp that only starts in the last 5-10 % repeats the S2 result: little change.
- A smaller prior share early (5 %) still gives the high-lr phase some format exposure. The hub's risk at high lr was
  forgetting from a chat-only stream, which our 80 % text replay removes.

### 4.2 Loss normalization: a concrete risk in our current setting

- The hub uses a **global token mean**. It notes that "per sequence/rank" averaging gives assistant-token gradient
  imbalance for long-prompt / short-answer data (mix-decision §3.3). That is our setting: the per-micro-batch mean over
  loss tokens, where one micro-batch is one 64k sample from one dataset (`single_phase_anneal.md` §2).
- A sample's gradient weight is fixed, so a token's weight is 1 / (loss tokens in its sample):
  - fine for reasoning traces (loss fraction ~0.95; e.g. `nemo_v1_math` 1,587M of 1,594M tokens);
  - extreme for **B7 long context** and **B4 reading comprehension**: one 32-60k prompt plus a 10-50 token answer per
    sample means **~10³× per-token weight** on those answers. This is exactly the hub's "idk"-row failure, amplified.
- Fix, choose one before the final anneal:
  - (a) `--calculate-per-token-loss` for the whole anneal (text samples have full loss, so text is unaffected);
  - (b) a floor on loss tokens per chat sample: drop or merge docs with assistant tokens < ~1 % of the sample;
  - (c) sidecar levels that down-weight short-answer LC docs.
- Also adopt the hub's caps: no assistant turn that echoes > 8k chars, no 1-token answers to long prompts.

### 4.3 Data mixture and volumes

| hub Stage-1 (23B) | share | our block ([`README.md`](README.md) §5.2) | proposed change |
|---|---|---|---|
| EN `<think>` (Silo + Dolci-Think) | 77 % | B2 reasoning 35 % | ok as share of new data; our pool is already ~90 % reasoning (`datasets.md` §6) → the Propella failure mode is the risk, see below |
| no-think instruct + tools + safety (Dolci-Instruct) | 5.9 % | B1 20 %, B5 12 %, B8 2 % | B1 is 0.18B today: needs teacher-written no-think answers; keep ≥ 6 % of CH at all times |
| EU bridge (EU prompt → EN think → EU answer) | 3.9 % | B6 12 % | make ≥ 1/3 of B6 bridge-format; hold B6 share constant into the late phase (their no-think EU compliance decayed as EN reasoning grew) |
| EU no-think | 2.6 % | B6 | rest of B6; cap total EU at ~25-30 % of CH |
| multi-turn IF (prefix-split) | 1.0 % | B3 8 % | ok; watch loops (Rep24) |
| LC ≤ 65k | 4.3 % | B7 4 % | ok after §4.2; filter RULER-template tasks out of generated LC data |
| FinePDFs EU prose | 5.2 % (dropped in cooldown) | the 80-90 % text part | nothing to add; check answer-length tail (more prose → longer answers) |
| identity | ~0 % | B8 | ok |

- **Propella warning.** Our current CH pool (Nemotron v1 math / code / stem, OpenThoughts3) is the analogue of their Exp 1C:
  long English traces, few no-think / IF / multilingual turns. Expect strong AIME and weak Multi-IF, BFCL and language
  compliance unless B1 / B3 / B6 grow before the final anneal. The micro arms should include one **with the current pool
  only**, to measure this.
- **Epochs.** The hub caps every source at 2.0× (≤ 1.8× Stage 1 + 0.2× reserve), EN reasoning at ≤ 1×.
  - Our rule is ≤ 4×. The hub has no evidence above 2× except run3's ~12× EuroMultiSynth (still protective on bpb).
  - Proposal: ≤ 2× for small curated behaviour sets (IF, multi-turn, safety, identity, bridge), ≤ 4× only for large
    verified reasoning pools, and fresh tokens first: the rest of Nemotron v1 (+15-25B) and OpenThoughts3 (+18B).
  - Today's 5.5B pool supports only ~2-4 % of a 500B anneal at 2-4×; 10 % needs ~25-50B unique tokens (`datasets.md` §6).
- **Do not filter reasoning traces by n-gram repetition.** Drop instead: unclosed `<think>`, runaway traces (> 48k chars),
  CJK / Cyrillic leaks inside English `<think>`, and raw prompt-wrapper rows (hub:`scripts/clean/clean_dolci_think_en.py`,
  `clean_silo_sft_en.py`).

### 4.4 Licences: which hub sources we can use

Our generator rule (`datasets.md` §1) excludes Gemma, OpenAI and Llama outputs. That removes most of the hub's
multilingual and IF levers:

- **Silo-SFT-v1** (EN and EU bridge): teacher gemma-4-31B-it, so `needs_legal`. The bridge is their best `/think`-LangOK
  lever. We have to build our own bridge from teacher traces (§4.6).
- **EuroMultiSynth, openeurollm-model-identity**: Gemma-4, so excluded.
- **Dolci-Instruct-SFT**: GPT-4.1 for WildChat, so `needs_legal`. It is the hub's no-think, tool and safety source.
- **SmolTalk2 multi-turn IF**: GPT-4o personas, so excluded by our registry (the hub says Qwen3-32B on Tulu prompts).
  Their +15.7 pp Multi-IF lever has to be regenerated by our teachers on B3 prompts.
- **Usable as-is: Dolci-Think-SFT** (clean subsets; the hub's cleaning recipe applies), Nemotron v1, OpenThoughts3.

### 4.5 Format, template, masking, packing

- **Already equivalent or better:**
  - assistant-only loss incl. think and tool calls;
  - `drop_continued` (= their `truncated_span_action: drop`);
  - doc-boundary packing at 64k;
  - **history keeps its reasoning** in `chat_template_oellm.jinja`, so every assistant turn is trained consistently and
    no prefix-split is needed. Serving and multi-turn RL must not strip history reasoning either.
- **Missing: an explicit mode flag.**
  - Our no-think mode is a data property (an empty think block); `build_chat_mask_data.py` adds no system flag.
  - The hub trains `/think` and `/no_think` tags with the tag omitted for 50 % of rows (default mode), the same in every
    stage.
  - The flag is what lets RL and evals route per task: think for reasoning and safety, no-think for MT.
  - Proposal: render a system mode flag in the tool with 50 % omission. Gate on "the flag is obeyed" in both modes.
- **Gates their code checks that we should check on CH shards:**
  - the fraction of conversations with an empty or ≤ 8-token target, per block (their tool-transform bug);
  - think closure;
  - stop token `<|im_end|>` (+ `<eos>`) and the exported `generation_config.json` eos ids;
  - no `<unused>` / control tokens in targets.

### 4.6 Multilingual (B6, post-translation)

- **Keep the reasoning English.** The hub's evidence supports English `<think>` → native answer; translated `<think>`
  data was its worst source. Our `translate.py` default (25 % in-language reasoning) should start at **0-10 %**, with the
  0 / 25 % ablation kept.
- **Make translated rows bridge rows:** translated prompt, English reasoning, translated answer. Their 6 % bridge is what
  moved LangOK; no-think EU chat alone did not.
- **Add their per-language Unicode script whitelist** (outside code) to `translate.py` validation; stop-word LID misses
  mid-word script slips. Spot-check Tier-C languages (ga, mt, is, et) by hand: Irish was gibberish there.
- Add no-think EU rows with **explicit "answer in the user's language"** pairs; `/no_think` LangOK is their unsolved
  metric.

### 4.7 Safety and hallucination (B4, B8)

- In-mix safety works without DPO, but **audit "compliance" rows for hidden refusals** (judge contrast filter): this was
  the source of their 28 % benign over-refusal.
- For B4 calibrated abstention, use free-text abstention in natural answers, not MCQ letters. Gate on the pair
  (SimpleQA-style abstention ≤ 10 %, fabrication down). Their DPO showed how fast abstention runs away.

### 4.8 What a separate SFT gives that the anneal may lose, and the compensation

| SFT property | risk in the single phase | compensation |
|---|---|---|
| ~95 % chat at a tuned constant-ish lr: format and IF learned in ~4B tokens | chat at 5-20 % may sit mostly at too-high or near-zero lr | ramp from t/T ≈ 0.7 at 20 %+; behaviour blocks in the late phase; per-group loss logging (`lm loss [chat_*]`) to see it learn |
| many cheap ablations (30 × 0.5B pilots, 2-3 node-h each) | each micro-anneal is ~0.7k GPU-h | keep **1B-token masked-chat continuation probes** from a micro-anneal checkpoint purely as a data-ranking tool ([`README.md`](README.md) §5.2 "SFT data optimality"); they are not a pipeline phase |
| epochs on small high-quality sets | sets diluted to < 1 % of the tokens | upweight via the blend weight inside CH, ≤ 2×, concentrated in the late phase |
| a clean branch point for merges | — | merge the last 3-5 anneal checkpoints (planned); optional: two short tail branches (chat-high / chat-low) from the transition checkpoint, merged with an alpha sweep (the hub's S2-Merge idea; pending results there) |
| format adherence before RL | RL rewards are zero on format errors | gate before RL: think closure, stop rate, tool-call parse rate, mode-flag compliance ≥ 99 % |

### 4.9 Arguments against dropping SFT (honest)

1. All the hub's positive evidence comes from a dedicated chat phase at a tuned, low, nearly constant lr. Their
   low-lr tail (S2) did almost nothing for behaviour. A single phase has to hit the right lr window with enough chat
   volume. Nobody has shown that for chat at 5-20 % inside a 1-sqrt decay; our micro-anneal arms CH05 / CH20 are the
   first test.
2. **Volume.** The hub spent 23B chat tokens (18.6B unique reasoning) on a 9B model. We have 5.5B. A 10 % share now means
   ~9 epochs, far above both caps.
3. **Iteration cost.** A separate SFT is cheap to redo when RL or evals reveal a data problem. In a single phase every
   chat fix costs part of an anneal. In practice, a short masked continuation after the anneal (README §6.1 R0 already
   needs one) is an SFT phase by another name: it needs the user's permission.

In favour of the single phase:
- The hub's main failure, forgetting from a narrow chat stream, is what our 80 % text replay prevents.
- Its best fixes (replay, multilingual anchors, low lr at the end) are built into an anneal.
- Its behaviour gains saturate after a few B tokens, which a 30 % late phase easily provides.

## 5. Eval gates to adopt (additions to [`README.md`](README.md) §7.1 / §7.3)

The fast panel's chat rows lack the hub's hygiene metrics. Add these per checkpoint (every ~4B tokens of the late
phase, and on micro-anneal finals):

| gate | hub threshold | our form |
|---|---|---|
| base retention | FLORES 35L bpb ≤ base + 0.06; WMT24++ ≥ base − 2.5 chrF++ | fixed valid sets vs NC (already); add FLORES / WMT rows in no-think mode |
| prompt-language compliance (LangOK) | ≥ 95 %, report the **worst language**, both modes | 10 EU languages × both modes |
| loops / length | Rep24 ≤ 15 %, truncation < 0.5 % (MT), cap-hit rate per task, `<think>` length | from the chat harness outputs |
| calibration | SimpleQA abstention ≤ 10 %, accuracy ≥ base; fabrication on unknown entities | pair the two always |
| multi-turn IF | Multi-IF turn-3 ≥ 40 %, IFBench ≥ 25 % | add Multi-IF T3 |
| over-refusal | XSTest balanced, both modes, two judges | B8 gate |
| long context | RULER 64k ≥ base | already |

Their tiering is worth copying: a fast canary every checkpoint, broad evals on key checkpoints, slow agentic suites only
on finalists. So is their rule never to rank on 1-4 pp single-seed deltas for n ≤ 200.

## 6. Action items (ranked)

1. **Loss normalization for short-answer chat** (§4.2): choose per-token loss or a loss-token floor for B4 / B7 before
   any CH micro-anneal is read. Doc: `single_phase_anneal.md` §2, §8.
2. **Grow the non-reasoning CH blocks** before the final anneal:
   - B1 no-think answers, B3 multi-turn IF (regenerated; SmolTalk2 MT-IF is excluded for us), B6 bridge rows, B8 safety
     with a hidden-refusal filter;
   - add a micro arm "current pool only" to measure the Propella-style imbalance.
   - Doc: `datasets.md` §7, `teacher_traces.md` §9.
3. **Ramp placement:** transition at t/T ≈ 0.7, chat ≥ 20 % late, behaviour blocks weighted up in the late mix; no
   chat-only tail at r < 0.05 expected to fix behaviour. Doc: `single_phase_anneal.md` §5, §8.
4. **Epoch caps** (§4.3): ≤ 2× for curated behaviour sets, ≤ 4× for large reasoning pools; pull the rest of Nemotron v1
   and OpenThoughts3. Config: `anneal_groups_v1.yaml` CH extras.
5. **Mode flag** in `build_chat_mask_data.py` (50 % omission), the same in RL prompts and serving; mode-compliance gate.
6. **`translate.py`:** reasoning translated fraction default 0-10 %, bridge format, per-language script whitelist.
7. **Eval gates** (§5): add LangOK per language × mode, Rep24 / truncation / cap-hit, Multi-IF T3, the
   abstention + fabrication pair, XSTest both modes. Doc: README §7.1 / §7.3.
8. **CH shard hygiene checks:** empty-target rate per block, think closure, `<unused>` tokens, export eos ids.
9. **Legal asks** that unlock the hub's best levers: Silo-SFT-v1 (Gemma teacher), Dolci-Instruct (GPT-4.1),
   Dolci-Think safety subsets.
10. Optional: tail-branch merge (chat-high × chat-low) if the CH arms show a base / chat trade-off.
