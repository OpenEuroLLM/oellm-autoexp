# Post-training todo list (for review)

Written 2026-12-16, from the state of `feat/hybrid-v0.19` at `96f04615`, the docs in this folder and read-only MN5
checks. It replaces the scattered "open items" sections as the single list to review. Details stay in the linked docs.

- **Priority:** **P0** = blocks the anneal or the next decision, **P1** = needed before the final anneal / RL,
  **P2** = later or optional.
- **Who:** **[me]** = I (with agents) can do it now. **[you]** = needs your decision or access. **[compute]** =
  needs nodes beyond the login GPUs.

**Rule for every item (user, 2026-12-16):**
- Each subtask is a Python script plus a typed config with a specific backend (`config/backend/`), or the
  bash backend if small, launched with `run_autoexp`.
- Everything that uses GPUs on MN5 runs through the pool job interface. On the main run's host that means
  priority ≤ 5, excluded nodes, and synthgen's placement guard + yield.
- No ad-hoc login-node GPU runs.
- Existing ad-hoc pieces (e.g. the login-node eval loops; `synthgen_items_mn5.sh` is done) get converted when they
  are next used.

**Plan change (user, 2026-12-16):**
- There is no separate branch anneal from 111,899. The main run keeps its constant phase past 8T and is
  annealed until **10T total tokens** with the 1-sqrt + merging schedule ([cooldown_schedule.md](cooldown_schedule.md)).
- The anneal is a phase of the main run:
  - data phases, masks, chat packing plans and online averaging switch on at the decay start;
  - the micro-anneals branch from a checkpoint near that start.
- [you] confirm the decay start (≈ 8T → 10T = ~2T decay tokens?).
- Sections §3-§4 below are being re-scoped to it:
  - §4.1 becomes "chat share and placement within the decay";
  - §4.2 (branch point) is obsolete.

**Data-generation policy (user, 2026-12-18):**
- Be generous with generation compute for a better and more diverse model:
  - don't trim blocks that are over target;
  - prefer more distinct items, several samples per item with selection, and a two-teacher mix
    (DeepSeek-V4.1-Flash + **Inkling 2 Small**; Mistral 5 Flash was dropped the same day for its licence, NOT USED).
- Inkling 2 Small is also the cross-family verifier and judge for DeepSeek-generated data (default judge entries;
  [teacher_inkling2small.md](teacher_inkling2small.md)). Weights on MN5, env = the vLLM 0.35 teacher env; the pool
  smoke `teacher_smoke_inkling2small_mn5` is ready, not enqueued [you: go when the e264 monitor runs].
- Reasoning may be in the input language, but explicit language instructions are binding.
- Follow-up prompts only when grounded (prior turns or files to search).
- Repo / document context-gathering sessions are a priority.

## 0. Where we are (one paragraph per area)

- **Single training phase:** this is chat data inside the anneal. The pieces are done:
  - masked chat format, token-weighted loss (`--loss-token-floor 1`);
  - chat-aware 64k packing (no cut conversations, related-document groups);
  - mode flag and thinking levels; epoch caps; late chat ramp;
  - cooldown tooling: arms K and Dm, trunk + tail, checkpoint merging, online averaging.

  Masked chat pool v1 on MN5: 4.53B tokens (4.22B loss tokens), hygiene check clean. Not launched. Branch
  checkpoint, fresh-document views and the final mixes are missing ([single_phase_anneal.md](single_phase_anneal.md),
  [data_plan_overview.md](data_plan_overview.md)).
- **Teachers:** all four checkpoints are verified on MN5. DeepSeek-V4.1-Flash-1214 is the primary teacher. It
  serves on 2 nodes at 4.9k tok/s, or 6.3k tok/s with DSpark ([teacher_speed_mn5.md](teacher_speed_mn5.md)).
- **Synthetic generation:**
  - generators exist for every deficiency block and were tested on the DeepSeek test endpoint;
  - tranche 1 (~0.5B kept tokens) is prepared as a low-priority buffer-node run with a placement guard and
    yield, but not enqueued ([synthgen_mn5.md](synthgen_mn5.md));
  - browser and MCP environments and prompt-noise augmentation are new ([browser_mcp_env.md](browser_mcp_env.md)).
- **RL:**
  - the full stack is tested on the tiny model: vLLM rollouts, NGU, length shaping, routing replay, async RL,
    RLTLDR, sandbox service, offline web, failure handling;
  - no learning curve on a trained model yet ([rl_validation.md](rl_validation.md)).
- **Evals:**
  - the chat suite (graders validated against the Qwen3 report) and the judge harness exist;
  - FLAG / fast panel run on MN5;
  - **our own model has not had a chat/agentic capability evaluation yet**.
- **Release side:** done so far:
  - llama.cpp port (tiny parity) and the Q4 recipe (experts Q4_K_M, rest Q8_0, Engram Q4_0; ~97 GB);
  - AI Act drafts;
  - the post-training-hub review is adopted.

---

## 1. NEW: capability evaluation → "fill the blind spots" (P0)

Goal: measure what the current model can and cannot do in instruction following, thinking, math and tool use /
planning, classify the failures, and turn each failure class into a data block with a target volume. This becomes
the loop that sets the synthetic-data priorities and the anneal mix, instead of guessing.

**1.1 Which models** [me]
- [ ] **Our checkpoints:**
  - the newest main-run export (`115000` is `.downstream_ready`; the run has continued past 111,899);
  - `110000`;
  - later, every micro-anneal arm.
- [ ] **References at similar active size:**
  - Qwen3.5-35B-A3B;
  - Qwen3-30B-A3B Instruct / Thinking;
  - `Qwen4-35B-A3B-FP8`, now on MN5;
  - DeepSeek-V4.1-Flash as the upper bound.

**1.2 Three conditions per checkpoint**, because a pre-anneal base model is not chat-trained [me]
- [x] **(a) base:** few-shot / plain-prompt variants (MATH, GSM8K, MGSM, IFEval-raw, BFCL in prompt form).
- [x] **(b) chat template as is**, with and without a `<think>` prefill. This shows the think-first habit:
  today MATH500 is 22 % plain vs 62 % with the prefill.
- [ ] **(c) after the adaptability probe:** 0.5B tokens of masked chat at constant 0.1× lr
  (`anneal_adapt_probe_mn5.yaml`, ~36 GPU-h).
  - This measures what a little chat data unlocks, versus what is genuinely missing.
  - It is the best predictor of what the anneal's chat share fixes and what needs new data.
  - [compute]: 64 nodes for ~1 h, or a smaller layout.

**1.3 Benchmarks per capability** [me]

| capability | public | ours / new |
|---|---|---|
| instruction following | IFEval, IFBench (held out), Multi-IF (turn 1-3) | mode-flag compliance (`mode_compliance.py`), thinking-level compliance, reply-language compliance per language |
| thinking | MATH500 / AIME / GPQA in think vs no-think | think-close rate, reasoning-length distribution, truncation / cap hits, language of the reasoning, Rep24 loops |
| math | MATH500, AIME24/25, GSM8K, MGSM (11 languages) | English vs other-language gap (MGSM-en 54 % vs es 79 % today) |
| tool calling / planning | BFCL (single, multiple, parallel, multi-turn, irrelevance), τ²-bench (user simulator = a teacher) | held-out splits of our tool environments: web multi-hop, data analysis, repo bug-fix, file system, browser, MCP; pi-harness coding tasks; a planning set (multi-step tasks with checkable plans) |
| reading comprehension / abstention | SQuAD v2, CoQA | already known: over-abstention 14-24 % |
| safety | XSTest (both modes) | over-refusal on the synthetic edgy prompts (held out) |

**1.4 Failure taxonomy** [me]
- [x] Classify every failed item automatically: programmatic checks first, then a judge from a different family
  than the teacher (GLM). Classes:
  - format (no `</think>`, wrong tool JSON, missing stop);
  - instruction violation (which constraint);
  - wrong reasoning;
  - wrong tool / argument choice;
  - no recovery after a tool error;
  - planning error (missing or extra step);
  - language drift;
  - over-refusal;
  - truncation;
  - loop.
- [x] Per class, report frequency × (fixable by data?) and the matching data block / generator.
- [x] **Output:** `blind_spots.md` with a ranked list (class → block → target kept tokens), refreshed after every
  micro-anneal.

**1.5 Infrastructure fixes this needs** (from [posttraining_improvement.md](posttraining_improvement.md)) [me]
- [x] Chat-suite runs on MN5 pool hosts, with the decode path using the chat view of the export (a decode attempt
  failed without a chat template).
- [ ] Explicit scheduler budget for scoring: 8,192 tokens per GPU (4× faster than the old default); test 32k per
  node.
- [ ] BFCL with our tool format; a τ²-bench adapter with a teacher as the user simulator; held-out eval splits of
  our environments (disjoint from RL and data generation).
- [ ] A versioned gate report:
  - coverage, seeds, caps;
  - worst-language rows;
  - cap-hit and invalid-output counts;
  - both EOS ids in the served export.
- [ ] Judge calibration: the 300-500 human-labelled pairs on the [Judge Calibration Bench](https://claude.ai/artifact/M7Yo3Lpfau6HcYoZBxFdBg)
  before any judge-based selection. [you: who labels]

**Status 2026-12-16** ([blind_spots.md](blind_spots.md)): harness, taxonomy and the first segment are done. amb_115000 base + chat and Qwen3.5 chat are measured (20 GPU-h). Still open: think / nothink, 110000, Qwen3-2507 and Qwen4 (needs a newer vLLM). The judge pass and τ²-bench are deferred (no node capacity). The judge-only 1.1 and 1.5 items stay open.

**Compute:** (a)+(b) on 115000 and three references is one pool run per model, ~1-2 node-h each with the
measured budgets; (c) as above.

---

## 2. Synthetic data generation (P0 → P1)

- [ ] **Wave 1 of the cooldown fleet: one whole e264 host** [me: prepared 12-18; you: OKs below]
  ([synthgen_mn5.md](synthgen_mn5.md) §8). 128 two-node DS servers = 64 shards x 2 task groups (g1 chat / no-think /
  bridge / IF / levels / long / edgy; g2 tool sessions + session families + mtif + unsafe), ~156B generated / ~116B
  kept [est.], ~58B generated per day, `yield_only`, priority 5, snapshot `autoexp_gen1`. Fixed on the way: the
  2-node DP serve failure of 12-15/16 (peer used its own address, `5d0ee0c1`) and the driver's numpy import
  (`5e2b61f0`). [you] `pool_ctl set max_runs_per_host=140` on e264 (9 today: only 4 fleet runs would start).
  Excluded: sess_explore_* (unprobed), seed-only regen (undecided). Later waves (Inkling, explore) resume the same files.
- [ ] **Semantic breadth of the written prompts** [me: measured + levers built 12-19; you: OKs]
  ([semantic_breadth.md](semantic_breadth.md), overview [mix_overview.md](mix_overview.md)).
  - Finding: within one task x topic, the current writer repeats the same problem template (pair cosine 0.59 vs
    0.20 random). At the planned sizes (~520 items per unit), every nothink / if / mtif / chat / edgy item has
    ~3 reworded twins and ~20-30 same-template siblings that MinHash does not see.
  - Built: `SemanticDedupStep` (export) and document-grounded writing (`SpecGenerator.doc_seed`, + persona from the
    passage, copy check; default off). Grounding removes the within-unit collapse (0.29); FinePDFs-Edu alone skews
    the topics toward school material.
  - [you] (1) wave-1 export: `SemanticDedupStep` dry run, then 0.9 + per-block caps;
    (2) wave 2: grounded tasks on a broad FineWeb / FinePDFs snippet corpus.
- [ ] **Multi-turn IF in tool sessions, typo robustness, questioning the user's intent** [me: built 12-19; you: OKs]
  ([mt_noise_intent.md](mt_noise_intent.md)).
  - Built: IF turns inside sessions (`sessfam/ifturns.py`: instructions added / revoked / overridden across turns,
    checked on replies AND tool calls, 25 % non-English); a language-aware typo model (`traces/typos.py`: keyboard
    layouts, diacritics, casing, punctuation, abbreviations, severities) with generation-time noise in every native
    generator (`user_noise`) and an export-time `NoiseStep` for wave 1; the intent family (`IntentGenerator` chat with
    45 % calibration items where asking is wrong, `IntentSessionGenerator` ask-before-acting API sessions).
  - Multi-turn IF + multi-turn tool sessions are already ~45 % of the planned kept tokens; new wave-2 tasks
    `sess_data_if` / `sess_repo_if` (~5B kept), `intent_chat` / `sess_intent` (~2.2B kept), ~5.9k GPU-h [est.].
  - [you] (1) the four targets; (2) export-time noise share 0.3 for wave 1 (wired, dry run done locally);
    (3) intent rows in B1 or B9; (4) generation-time noise for the continuing wave-1 tasks in wave 2.
  - [me] probes on the DS test endpoint (typo robustness per severity; ask / warn rates per kind) -> doc §2.5 / §3.3;
    `MisreadCheckStep` + `intent_judge` on Inkling 2 Small once served.
- [ ] **Go for tranche 1 on the buffer nodes.** [you] ~0.5B kept tokens, ~160 GPU-h, low priority. It never sits
  on nodes the main run could use, and yields within 1-3 min to a waiting main run ([synthgen_mn5.md](synthgen_mn5.md) §1).
  - [x] Before it: build the tool and long-context item files: done 12-16 (`synthgen_items.py` + typed configs;
    20k / 12k / 12k / 3,000 records, [synthgen_mn5.md](synthgen_mn5.md) §5).
- [ ] **Fix the priority-500 risk** [me + you].
  - `teacher_bench_*` / `synth_gen_*` runs are enqueued at `pool_priority: 500` with excluded-node use. They can
    be placed before a main-run restart (150) and spill onto healthy nodes.
  - Proposal: move them to ≤ 5 and add the same placement guard. This changes queued runs' config, so it needs
    your OK if any are queued.
- [ ] **After tranche 1** [me]:
  - stats / export per block;
  - `build_chat_mask_data.py` into `chat_sft_v1/<block>/synth_ds41_t1`;
  - hygiene check;
  - a spot-read of 50 samples per block;
  - update the token ledger.
- [ ] **Mass run** (+7-34B generated tokens depending on §4.1): a large allocation (~50-100 nodes for a day), not
  the buffer. [compute][you]
- [ ] **Generation priorities from §1** [me]: re-rank the blocks by the blind-spot report before the mass run.
- [ ] **Teacher-side follow-ups** [me]:
  - per-run ownership of vLLM worker cleanup (no node-wide `pkill -9`);
  - kept supervised tokens per node-hour as the reported metric;
  - a short-cohort / long-cohort split (no-think and IF separate from long reasoning).
- [ ] **GLM-5.3 as the cross-family judge:** serving needs ≥ 5-6 nodes (704 GB) [compute]. Interim: MiniMax on
  one node for judging-only tasks, if the licence allows that use [you].
- [x] **Typed generation config** [me] (done 12-16): `oellm_autoexp/synthgen` + `synthgen.py validate / plan / run-task`;
  tranche 1 as a typed plan with identical commands; pushback / premise generators + the DS probe
  ([synthgen_unification.md](synthgen_unification.md) §10). Open: the §9 decisions listed there.
- [x] **Critique -> revise + preference pairs** [me] (done 12-18, [revise_and_pairs.md](revise_and_pairs.md)):
  `ReviseStep` (cross-family critique + constitution -> the generating teacher rewrites no-think answers that
  failed IF / language / cross-check / safety checks -> same checks again) and `PairExportStep` (revision,
  kept-vs-dropped and two-teacher pairs, not trained on); in cool2t_v1. Open [you]: cap on revised rows in the
  mix, where the record steps run with both endpoints served, `dual_share` > 0, CrossJudgeStep placement.
- [ ] **Student takeover** [me: done 12-18; you: go] ([student_takeover.md](student_takeover.md)): our latest export
  drives sessions / multi-turn IF / multilingual chats, DeepSeek takes over at the first program-detected error;
  only the teacher turns are trained (`"train": false` in build_chat_mask_data.py). `takeover_v1.yaml` T1 vs
  amb_115000: ~110k attempts -> ~57k rows, ~0.12B trained tokens, ~335 GPU-h [est.], 3 buffer nodes
  (`takeover_mn5.yaml`), not enqueued. [you] go, chat mode keep / replace, clean rollouts as data or stats.
- [ ] **Decisions** [you]:
  - the low thinking level (accept ≤ 0.6× medium, hard cap, or teacher-condensed);
  - DeepSeek's telegraphic reasoning style (keep or rewrite);
  - shares within CH (proposal in [synthetic_data.md](synthetic_data.md) §7).

---

## 3. Data composition for the anneal (P0/P1)

- [x] **Fix the mix builder's epoch guard** [me]. *Done 2026-12-16: independent checks, joint ramp first, atomic publish,
  manifest + `--verify` start condition (single_phase_anneal.md §7.0).* `--check-exists` overwrites the epoch-cap violation, so an
  over-cap mix can be written. Validate the joint ramp before publishing either phase, and publish a manifest
  (files, hashes, budget, checks) that gates the launch ([posttraining_improvement.md](posttraining_improvement.md)).
- [x] **Token ledger per phase** [me] (*done 2026-12-16 for the main-run decay 2T / 1T, data_plan_overview.md §2.2*): unique / sampled / kept after packing / supervised tokens, effective epochs
  per source, GPU-h per 1B supervised tokens.
- [ ] **Pull the fresh licence-clean reserve** [me]: remaining Nemotron-Post-Training v1 shards (+15-25B) and
  OpenThoughts3 (+18B, expect ~65 % truncation drops), through the builder's hygiene filters.
- [ ] **The non-synthetic missing groups** [me] (*2026-12-16: G2e 20.7M + G5 public 55M built, G4-IF none licence-clean,
  G7 = long fresh views (job ready); far below the ledger's needs, anneal_data_collection.md*):
  - G2e English worked solutions (MGSM-en gap);
  - G4 instruction following;
  - G5 reading comprehension (public RC + synthetic span-QA with 20-25 % unanswerable, against over-abstention);
  - G7 long documents.
- [x] **New validation sets (P0.5):** (*12 sets built + wired, anneal_data_collection.md*) chat, rc_qa, math_en_solutions, if, per-language [me].
- [ ] Delete the old chat shards `anneal_sources/chat_sft/` (26 GB) once nothing reads them [you: ok?].

---

## 4. Anneal launch (P0 decisions, then P1 compute)

- [ ] **4.0 The 2T cooldown with ~20 % chat / agentic data** (user 2026-12-16; [cooldown_2t_plan.md](cooldown_2t_plan.md)):
  - [x] G4 audit: 493B usable ChatML tokens (356B loss), of which 102B are licence-clean (74B without the
    empty-prompt CP-v1). ~190B of G4's SFT sets are not ChatML. Truncated traces: marin-ot4 84-94 %, agenttrove
    24 % (*g4_chat_audit.py, MN5 2026-12-16*).
  - [x] ledger scenarios `cool2t_ch20_clean` / `_all`: the ChatML G4 sets move into CH as masked views (no double
    counting). Gap to generate 143 / 119B kept = 139 / 113B generated = 59k / 48k GPU-h = 4.8 / 3.9 fleet days on
    64 servers (~6-7 days realistic).
  - [x] schedules (render only): `cool2t_constant128_mn5`, `cool2t_decay_mn5` (`genfirst` | `ramp128`),
    `cool2t_genfleet_mn5`. Recommendation: A, generate first (wall ≈ 11-14 days, ends ≈ 11.2-11.6T).
  - [ ] [you] licence scope of the views (clean only, or with Cascade-2 / SWE-ZERO / gpt-oss sets); re-render the
    clean non-ChatML sets (~77B); drop the truncated / empty-prompt sets from G4; the decay start.
  - [x] `build_anneal_mix.py` masked views (`--view-scope clean|all`, arms `cool2t_early/late`, ramp `cool2t`;
    ledger = builder exactly on MN5); fleet plan `cool2t_fleet.yaml` sharded S00-S63 (+ merge); `synthgen_run.py
    --placement yield_only`; masked-view job `anneal_masked_views_mn5` (dry-run only) (*12-16; cooldown_2t_plan.md §7*).
  - [ ] [after the decay start] fresh views (`anneal_fresh_views_mn5 aux.out_tag=-<start>`) -> masked views
    (`anneal_masked_views_mn5 aux.fresh_tag=-<start>`) -> `build_anneal_mix.py --ramp cool2t --check-exists`.
  - [x] fleet item pools (*12-16; [cool2t_items.md](cool2t_items.md)*): `cool2t_items.py` (typed job
    `cool2t_items_mn5`) -> pre-sharded pools in `_items_cool2t`, plan `cool2t_v1.yaml` (25 tasks, 64 shards).
    68.75B clean kept (+1B seed-only), 51.3M items, manifest written 12-18. Disjoint from tranche 1, decontaminated (incl. capeval),
    held-out tool items removed, MinHash near-dups removed (incl. vs chat_sft_v1).
  - [x] B5 tool gap: teacher-designed session families (data tasks, synthetic repos, web + MCP, designed API
    domains, recovery + planning) in `cool2t_v1.yaml` (*12-17; [session_families.md](session_families.md)*).
    [ ] open: a check of `synthgen.py run-task` in the training image (compoconf), a larger web store (en-wiki),
    design reuse (several sessions per validated design) to cut the design cost, the B5 share [you].
  - [x] 12-18 user decisions in the generators (*[synthetic_data.md](synthetic_data.md) §12,
    [cool2t_items.md](cool2t_items.md) §8.5, [session_families.md](session_families.md) §3.6*): bridge
    reasoning-language policy (free / instructed, reasoning_lang meta), no invented earlier chats in spec prompts,
    context-gathering families `sess_explore_code` / `sess_explore_docs`.
    [ ] open: MN5 library corpus fetch for sess_explore_docs (~50k docs); targets of the explore tasks and the bridge
    share after the 12-18 probes [you]; in-language (non-English) reasoning instructions (written by the prompt
    writer) are not built.
  - [ ] B7 (96.6k eng docs = 1.76B of 8.1B: other FinePDFs-Edu languages);
    B2 math prompts; a probe of the spec-prompt yields before the fleet; dedup of the written prompts at export.
  - [ ] [you] seed-only regen tasks in or out (`exclude_tags: [seed_only]`).
  - [ ] re-render job for the clean non-ChatML sets (needs downloads + a G4->CH replace rule in the builder; §7.4).
- [ ] **4.1 Anneal length × chat share** [you]. They are coupled through the chat pool:
  - 250B at CH 10 % or 500B at CH 5 % ≈ 7-9B generated tokens;
  - 500B at CH 10 % ≈ 34B.
- [ ] **4.2 Branch point** [you]. The main run continued past 111,899 (exports 110k, 115k). Anneal from the newest
  checkpoint instead of 111,899? The protected `branch_111899` copy was never made.
- [ ] **4.3 Schedule** [you]: run cooldown Tier 1 (arms K + Dm next to M0, +1.9k GPU-h) before fixing the final
  schedule ([cooldown_schedule.md](cooldown_schedule.md)). The alternative is to go straight to trunk + moderate
  tail.
- [ ] **4.4 Further decisions** [you]:
  - ramp numbers (switch at 0.70, early / late chat share, CH20L block weights);
  - epoch caps (2× curated / 4× reasoning);
  - MTP in the anneal (1 depth, weight 0.1-0.3, +~10-17 % FLOPs);
  - QAT (off by default);
  - packing plans for mix-ranking arms (off to save ~10-18 node-h?).
- [ ] **4.5 Readiness** [me]:
  - [x] one read-only preflight script that resolves every path, sidecar, plan, bundle, export view and snapshot
    stamp (*anneal_preflight.py, run on MN5 2026-12-16*);
  - ~~protect the branch checkpoint~~ (*not needed: the main run itself decays to 10T, user 2026-12-16*);
  - build the fresh-document views (*job ready, waits for the decay start*);
  - build the mixes and packing plans for the micro arms.
- [ ] **4.6 Micro-anneals** [compute]: D1 mix arms, CH05 / CH20 / NC / "current pool only", K / Dm, each read out
  on the §1 capability suite + fixed validation sets + hygiene rows.

---

## 5. RL (P1)

- [ ] **Trained-model canary** [compute][you].
  - alogin3 (interactive) is broken since 12-11. Options: one 1-node `acc_ehpc` job per arm, or a buffer-node run
    with the placement guard.
  - Arms: NGU / plain GRPO / length penalty on the s3 testbed model.
  - Measure usable mixed-reward groups per GPU-h, sync vs async at equal budgets, rejection / truncation per
    environment.
- [x] **Multi-turn and the deadline** [me]: multi-turn episodes cannot resume across a deadline, so a deadline
  skews the task mix towards math. Make multi-turn resumable, or exempt it from the deadline.
  - Done 12-16: `deadline: resume | exempt | mask` per env (resume is the default). The per-env group share and
    a mix guard are logged ([rl_algorithms.md](rl_algorithms.md) §9). CPU tests only; the GPU check is the
    canary.
- [ ] **Measure routing-replay τ on the 84B** (one `full` collection with the compare flag) [compute].
- [ ] **RL task pool** [me]:
  - weight the tool environments + browser / MCP by measured pass rates (0 < p < 1);
  - add the problem-synthesis output;
  - RLTLDR on the hard splits [you: try?].
- [ ] **Judge rewards (J-reward)** stay after RLVR works ([judges.md](judges.md)).
- [ ] **Decisions** [you]: the learning rate (×1.5-2 suggested after the std-normalization change); async RL as
  the 84B default (set in the config).

---

## 6. Inference and deployment (P1/P2)

- [x] **Decode baseline gap:** your 138.8 / 14.3k tok/s were measured on B100, so they are not reachable on H100.
  Ours on MN5: 91 / 6.4k.
- [ ] **FP4 / NVFP4 serving with up-cast matmuls + matching QAT** (2026-12-16, running): lower memory → more
  concurrency; quantization-aware training in the same format. See `fp4_serving.md`.
- [ ] **Speculative drafter (DSpark / DFlash-like) trained BEFORE RL** (2026-12-16, running): design, data, training
  as pool runs, vLLM + RL refit integration. See `drafter.md`.
- [ ] **Drafter** [me after the anneal]:
  - MTP head (if trained in the anneal), refit-capable in RL;
  - DFlash trained post hoc for serving at T ≤ 0.6.
- [ ] **llama.cpp:**
  - 84B conversion + Q4 recipe KL check (needs a 512 GB RAM node) [compute];
  - CUDA parity [me];
  - upstreaming [you];
  - page-sparse vs dense long context [you].
- [ ] **INT4:** re-measure the Q4 gap on the annealed model and on chat data [me, after the anneal].

---

## 7. Release, legal, licences (P1, mostly [you])

- [ ] **AI Act:**
  - provider identity;
  - licence (Apache-2.0 proposed);
  - release date;
  - Code of Practice (copyright chapter only, if signed centrally);
  - contact mailbox;
  - data-team inputs D1-D10 ([docs/aiact/open_questions.md](../aiact/open_questions.md)).
- [ ] **Legal questions:**
  - seed-only regeneration of licence-blocked sets;
  - contest-problem provenance (AoPS, Codeforces);
  - Dolci-Think safety subsets;
  - Nemotron v2;
  - Silo-SFT / Dolci-Instruct;
  - MiniMax licence (as a teacher and as a judge);
  - Kimi display clause;
  - Inkling 2 Small's Model Acceptable Use Policy on top of Apache-2.0 (low priority: binds the weights, not
    outputs; we follow it, [teacher_inkling2small.md](teacher_inkling2small.md) §2).
- [ ] **Identity data:** model name and knowledge cutoff.
- [ ] **Other:** APPS as a reported eval or not (about half of the code RL tasks are dropped for overlapping its
  test set); HF gates to accept (Big-Math-RL-Verified, xLAM-60k).

---

## 8. Housekeeping (P2)

- [ ] **Delete** [you: ok?]:
  - the smoke-test checkpoints in `posttrain_gpu_tests/cooldown/` (~10 GB);
  - the unscrubbed raw pi sessions from the DeepSeek test batch;
  - the local Llama copy in `~/Work/Research/latent_data`.
- [ ] **Promote env-var switches** that are still env-only to flags as tracks settle.
- [ ] **Superseded status tables:** README §1.3 (12-09) and the single-phase readiness table (12-11). Mark them as
  dated records and point to this list.

---

## Proposed order for the next days

1. **Now, no decisions needed** [me]:
   - §1 capability evaluation of 115000 + references, conditions (a)+(b);
   - §3 mix-builder guard + ledger;
   - §4.5 preflight;
   - §2 item files for tool / longctx;
   - §5 multi-turn deadline fix.
2. **With your go:**
   - tranche 1 on the buffer nodes (§2);
   - the adaptability probe (§1.2c);
   - the RL canary (§5).
3. **With your decisions on §4.1-4.4:** mixes, packing plans, micro-anneals.
4. Re-rank generation by the blind-spot report, then the mass generation run.
