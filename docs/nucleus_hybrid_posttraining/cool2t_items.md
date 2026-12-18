# Item pools for the 2T-cooldown generation fleet (cool2t_items)

Written 2026-12-16. The 2T cooldown needs ~120-140B kept generated tokens ([`cooldown_2t_plan.md`](cooldown_2t_plan.md)
§3). The fleet plan of 12-16 (`cool2t_fleet.yaml`) ran on the tranche-1 item pools: ~0.5B kept. This track builds
item pools sized for the cooldown, and a plan that uses them.

| what | where |
|---|---|
| builder | `scripts/posttrain/traces/cool2t_items.py` (stages below), primitives `oellm_autoexp/synthgen/itempool.py` |
| pool config | `config/posttrain/synthgen/items/cool2t_items_v1.yaml` (33 pools: sources, licences, targets, kept tokens per item) |
| spec facets | `config/posttrain/synthgen/items/spec_taxonomy_v1.yaml` (98 roles x 18 traits x 4 ages, 40 task types, 40 domains x 12 topics, 12 styles, chat goals, edgy / unsafe categories) |
| jobs | `config/experiments/korbi/posttrain/cool2t_items_mn5.yaml` (bash backend, `job.local` on the MN5 login), `cool2t_items_dolci_local.yaml` (workstation: seed-only Dolci candidates, rsynced), `cool2t_items_longctx_local.yaml` (workstation: FinePDFs-Edu documents streamed to MN5) |
| plan | `config/posttrain/synthgen/cool2t_v1.yaml` (25 tasks, 64 shards; replaces `cool2t_fleet.yaml`) |
| new synthgen pieces | `ShardedJsonlSource` (`synthgen/sources.py`), `SpecGenerator` (`synthgen/generators/spec.py`), task `tags` + plan `exclude_tags` |
| output (MN5) | `/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_items_cool2t/<pool>/S00..S63.jsonl`, `_manifest.json` |
| tests | `tests/unit/synthgen/test_cool2t_items.py` (9, CPU) |

---

## 1. Why the tranche-1 approach does not scale

1. **Human prompts run out.** The licence-clean human prompt pools on MN5 hold ~1M prompts. Almost all chat ones
   (aya, oasst2, smoltalk2, nemo_v1, openthoughts3) are already in chat_sft_v1. At the measured ~400 kept tokens per
   no-think item, B1 alone would need ~50M prompts.
2. **Programmatic tool sessions have little template diversity.** Measured on the tranche-1 `sessions_env`
   (12,000 sessions):

   | family | sessions | distinct segment skeletons | distinct first-turn skeletons | distinct .py files |
   |---|---:|---:|---:|---:|
   | fs_chain | 3,729 | 2,109 | 589 | 7,307 |
   | data_multi | 3,626 | 131 | 23 | 0 |
   | repo_fix_test | 2,998 | 117 | 115 | 258 |
   | repo_two_bug | 1,647 | 228 | 114 | 793 |

   fc_mock has 28 domain x scenario-kind combinations. Scaling these 250x would repeat the same templates millions
   of times.
3. **Every fleet server loaded every pool.** `JsonlSource` reads a whole pool to select a shard. That is fine at
   10^4 items. At 10^7 items it is not: 64 servers would each parse GBs of JSON.

## 2. Design

**Pre-sharded pools.** Every pool is written as 64 files, `<pool>/S<k>.jsonl`, where k = `seeds.item_shard(id, 64)`
(the fleet's hash shard). `ShardedJsonlSource` (`dir`, `shards`) gives server k only `S<k>.jsonl`:
- items are hash-ranked with the task seed, so the order does not depend on the file;
- shard targets = the task target apportioned over the shard counts by largest remainder, so they sum to the target
  exactly; a target above the pool size takes the whole pool;
- `validate_plan` errors when the source's shard count differs from the plan's;
- `select_task_items` checks that every item of `S<k>` belongs to shard k.

**Builder stages.** Each unit is its own short worker process; the MN5 login kills a process after 300 s CPU. The
driver only waits and runs up to `workers` units in parallel. A unit with a `.done` marker is skipped, so a rerun
resumes.

| stage | unit | what |
|---|---|---|
| refindex | 24 slices + merge | decontamination index: word 13-grams of `posttrain_refs_v6sub` (2.5M eval reference rows) + every `capeval_v1/*.jsonl` (incl. IFBench, Multi-IF, BFCL, planning, modeflag, XSTest, SQuAD v2, CoQA and the six tool held-out splits). Words are hashed on their own (blake2b), so slices are independent and merge by sort (`HashNgramIndex`) |
| t1 | 1 | ids + content keys of every tranche-1 item (`items_v0/*.jsonl`, `_items/*.jsonl`) |
| heldout | 1 | file-body hashes (>= 64 bytes, no README) and prompts of the capeval tool held-out items |
| cand | pool chunk | candidates, sorted by shard, with a side table (id, content key, group, language, drop) |
| filter | pool chunk | drop tranche-1 ids / keys; decontamination (longest matching run >= 25 words or >= 50 % of the windows, decontam.py's rule); MinHash signatures of NL prompts |
| neardup | 1 | MinHash LSH (char 5-grams, 128 uint32 permutations, 16 bands x 8, verified at >= 0.8 agreement, numpy union-find) over all NL pools + the chat_sft_v1 prompts. One item survives per component, chosen by priority: chat_sft_v1 > clean > seed_only > pool order > hash rank |
| select | pool | exact-duplicate content keys, `max_per_group` caps, hash-rank head of `target` |
| write | pool shard | selected lines -> `<pool>/S<k>.jsonl` |
| manifest | 1 | `_manifest.json`: per pool items, bytes, sha256 per shard, sources, licence, licence class, kept tokens per item, expected kept tokens, drop reasons; per category the expected vs target kept tokens |

**Determinism.** Every item is a pure function of the config. Spec item k = f(pool seed, kind, k), sessions /
fc items use chunk seeds, prompt items come from fixed files, and selection is by hash rank. A forced rebuild writes
byte-identical shards (tested).

**Disjointness.**
- From **tranche 1**: ids and content keys (canonical prompt text; session workspace + prompts).
- From the **capeval held-out splits**: tool items whose file bodies or prompts occur in a held-out item are
  dropped at `cand`. Every capeval file is in the decontamination index.
- From **chat_sft_v1**: near-duplicate prompts are dropped (`chat_sft_v1: drop`, the default). Exception:
  `bridge_human`. Its aya / oasst2 prompts *are* chat_sft_v1 rows (with human answers), and bridge rows are another
  mode, so it uses `tag`. Set it to `drop` to remove them.

**Spec items and `SpecGenerator`.** A spec item combines facets: persona (role x trait x age) x task type x
domain / topic x style x length x language. For safety the facets are an edgy category, or a harm category x framing.
`SpecGenerator` (native, `synthgen.py run-task`):
1. The aux teacher (thinking off) writes ONE user message for the spec. Empty, too long or wrong-language messages
   drop the item.
2. The message goes unchanged to the existing generator: `nothink` / `if` (augment 1.0: 1-3 checked programmatic
   constraints) / `bridge` / `mtif` / `safety` (edgy -> comply, unsafe -> refuse, judge as before).
3. The writer's tokens go into the record usage (role `prompt_writer`), so they are part of the cost.

Chat spec items are scenarios for `ChatGenerator` directly (persona, goal, topic, language, think). `chat.py`
reads them; without items it keeps its old seed scenarios.

Written prompts do not exist before generation, so near-dup removal of *written* prompts is an export-time step
(`synth_data.py dedup`), like for bridge `write_prompts` today.

**Seed-only pools** (`regen_nothink`, `regen_think`, `regen_safety`). Source: the local Dolci-Instruct-SFT parquet
(registry `seed_use: seed_only (regenerated)`), first user turn only. `RegenGenerator` rewrites the prompt and writes
a fresh answer. Every item carries `licence_class: seed_only`, `seed_source` and `prompt_origin` (`human:wildchat`,
`human:aya`, `human:oasst`, `gpt`, `gpt-4o`, `gpt-4`, `unknown_generator`, ...). Never seeds: FLAN (mixed licences),
OpenMathInstruct 2 (Llama-405B prompts), Hardcoded Data, Tool Use (no regen mode). In the plan these tasks carry
`tags: [seed_only]`; `exclude_tags: [seed_only]` removes them (the licence-scope switch, cooldown_2t_plan.md §6.1).

## 3. Pools (config v1)

| pool | kind | category / block | source | licence class | target items | kept tokens / item (measured) |
|---|---|---|---|---|---:|---:|
| sessions_env | sessions | tool / B5 | tool_sessions families (data 0.3, repo fix 0.25, repo two-bug 0.15, fs 0.3), seeds 2026000000+c | clean (own) | 300k | 6,700 (env) |
| sessions_pi | sessions | tool / B5 | same, seeds 2027000000+c | clean | 300k | 4,090 (pi) |
| fc_mock | fc_mock | tool / B5 | tool_domains (5 domains x 6 kinds), cap 9,000 per combination | clean | 250k | 1,280 |
| fc_design | fc_design | tool / B5 | 106 sim domains x 7 kinds, cap 3,000 per combination (teacher designs tools + scenario) | clean (DS-written) | 2M (plan: 400k) | 2,800 (gen / kept 3.85) |
| chat_spec | specs chat | nothink / B1 | spec scenarios, 70 % English, 50 % think | clean (spec) | 3M | 5,656 |
| nothink_spec | specs | nothink / B1 | spec prompts, 70 % English | clean (spec) | 10M | 402 |
| identity | copy | nothink / B1 | identity_v0 (274, re-paraphrased with the new seed) | own | 274 | 496 |
| regen_nothink | dolci_seeds | nothink / B1 | Dolci WildChat, Aya, OASST, Precise IF, Python Algorithms, Persona Python, Evol CodeAlpaca | **seed_only** | all | 1,098 |
| bridge_human | prompts | multilingual / B6 | aya + oasst2 in the 24 EU languages (chat_sft_v1: tag) | clean | all | 1,303 |
| bridge_spec | specs | multilingual / B6 | spec prompts, uniform over the 24 EU languages of `common.EU_LANGS` | clean (spec) | 14.2M | 1,303 |
| if_human | prompts if | if / B3 | nemo_if (WildChat prompts) + IF_multi_constraints (filtered), checked constraints | clean | all | 402 |
| mtif_spec | specs | if_multi_turn / B3 | English spec prompts -> 2-4 constraint turns | clean (spec) | 6M | 1,731 |
| if_spec | specs | if / B3 | English spec prompts + 1-3 checked constraints | clean (spec) | 8M | 402 |
| levels_math | prompts math | levels / B2 | numina15, nemo_omr, acereason, deepscaler, dapo, MATH / GSM8K train; hash range [0, 0.85) | clean (P-contest) | all | 3,693 |
| regen_think | dolci_seeds | regen / B2 | Dolci Verifiable Reasoning, Logic Puzzles, Persona MATH / GSM / Algebra, OT3+ Science, SciRiff, TableGPT | **seed_only** | all | 1,098 |
| safety_edgy_spec | specs edgy | safety / B8 | the 10 over-refusal categories of safety.py x persona x topic, 60 % English | clean (spec) | 3M | 914 |
| safety_unsafe_spec | specs unsafe | safety / B8 | 12 harm categories x 6 framings x persona (the writer writes the request only) | clean (spec) | 3M | 914 |
| regen_safety | dolci_seeds | regen / B8 | WildJailbreak, WildGuardMix, CoCoNot prompts (GPT-4 written) | **seed_only** | all | 914 |
| longctx_docs | longctx | long / B7 | FinePDFs-Edu eng_Latn 8-56k tokens, seed 2026 (tranche 1: seed 0) | clean (ODC-By) | 100k (fetching) | 18,227 |
| problems_math / _code / _if / _tool | prompts / topics | problems (RL) | math seeds (hash range [0.85, 0.95)), code topic x domain x level, IF / tool topics | clean | 40k / 100k / 100k / 100k | (RL tasks) |
| pushback_math / premise_topics | prompts / topics | sycophancy / B9 | math hash range [0.95, 1.0); taxonomy topics | clean | all / 100k | [est.] 2,000 / 600 |
| ref_* (8) | reference | - | the chat_sft_v1 source prompts (near-dup reference, never output) | - | - | - |

Aegis2 has no pool: tranche 1 used all 20,769 prompts.

## 4. Results (MN5 build 2026-12-16)

The build ran from snapshot `itempools` on the MN5 login (16 parallel workers):
- refindex: 24 slices + merge, 108.9M n-grams + 580k short texts from 476 reference sources, ~1.5 min;
- t1: 191,621 ids, 180,257 content keys;
- cand: 653 units, ~40 min; filter: ~20 min;
- neardup: 2.85M signatures, 18.7M candidate pairs, 16.0M verified edges, 246k components with duplicates,
  35 s CPU;
- select: at most 44 s CPU (bridge_spec, 14.5M rows);
- write: 1,536 shard units.

**Resumed 12-17 18:20 (§5.1):** every shard file is written (1,536 / 1,536), the 7 pools are rebuilt with the fixes, and
`_manifest.json` is written (12-18). The table has the final numbers. About a third of the session candidates (101k
per pool) are byte-identical to tranche-1 sessions: the repo families draw from a few hundred fixed mutants, so they
are exhausted. That is the diversity limit of §1, measured.

Per block, the expected kept B (clean / + seed-only) against the target:
- B1 20.38 / 21.07 vs 21.2;
- B6 18.50 vs 18.6;
- B3 13.59 vs 13.7;
- B8 5.43 / 5.50 vs 5.6;
- B2 1.09 / 1.32 vs 3.5;
- B5 7.90 (whole pools; 3.42 at the plan's fc_design target of 400k) vs 35.9;
- B7 1.76 vs 8.1.

Total: **68.75B kept clean** (69.74B with seed-only), 51.3M items, 36.1 GB.

User decision 12-18: be generous with generation compute. The spec pools are NOT cut to the kept-token targets,
and a block that runs short of distinct items grows its facets instead. None of the spec pools ran short: they lost
< 4 % to identical specs, except chat 3.6 %. The remaining gaps (B5, B7, B2) are short of *sources*, not facets
(§7.1-7.3).

The history of the first pass: **State on
2026-12-16 ~20:50: NOT rebuilt yet.** The MN5 logins (alogin1 / alogin2) became unreachable from the workstation
(ssh timeout) during the first pass's `write` stage. That cut off three things:
- the rebuild of these pools;
- the remaining `write` units and the `manifest`;
- the longctx fetch, which stopped at ~9k documents ("remote append failed").

Resume them with the commands of §5.1. The selected counts above are final for the other pools: their `select`
had finished.

| pool | candidates | selected | main drops | kept tokens / item | expected kept B |
|---|---:|---:|---|---:|---:|
| chat_spec | 3,000,000 | 2,892,101 | identical spec 107,899 | 5,656 | 16.36 |
| nothink_spec | 10,500,000 | 10,000,000 | over target 487,667, identical 12,333 | 402 | 4.02 |
| identity | 274 | 239 | identical rows 35 | 496 | 0.00 |
| regen_nothink (seed_only) | 837,115 | 630,050 | near-dup chat_sft_v1 88,973 / own 75,590, tranche 1 19,373, decon 16,873 | 1,098 | 0.69 |
| bridge_human | 28,219 | **0** | tranche 1 used all EU-language aya / oasst2 prompts | 1,303 | 0 |
| bridge_spec | 14,500,000 | 14,200,000 | over target 298,990 | 1,303 | 18.50 |
| if_human | 70,009 | 19,272 | tranche 1 45,722, decon 3,812, near-dup 1,203 | 402 | 0.01 |
| mtif_spec | 6,000,000 | 5,992,634 | identical 7,366 | 1,731 | 10.37 |
| if_spec | 8,000,000 | 7,988,068 | identical 11,932 | 402 | 3.21 |
| levels_math | 360,697 | 294,819 | tranche 1 34,706, near-dup 24,636, decon 6,447 | 3,693 | 1.09 |
| regen_think (seed_only) | 789,395 | 211,655 | near-dup within (templated puzzles / persona math) 548,610 | 1,098 | 0.23 |
| problems_math | 42,018 | 32,405 | near-dup levels 4,513, tranche 1 4,098, decon 768 | (RL) | - |
| pushback_math | 21,077 | 16,137 | near-dup 2,412, tranche 1 2,094, decon 383 | [est.] 2,000 | 0.03 |
| safety_edgy_spec | 3,000,000 | 2,950,979 | identical 49,021 | 914 | 2.70 |
| regen_safety (seed_only) | 110,174 | 76,069 | near-dup 32,102, tranche 1 1,705 | 914 | 0.07 |
| fc_mock | 300,000 | 244,861 | cap 9,000 per domain x kind 55,139 | 1,280 | 0.31 |
| fc_design | 2,200,000 | 2,000,000 (plan: 400k) | cap / over target | 2,800 | 1.12 (plan) / 5.60 (pool) |
| sessions_env | 300,000 | 184,558 | identical to a tranche-1 session 101,293, identical within 13,812, held-out 337 | 6,700 | 1.24 |
| sessions_pi | 300,000 | 184,463 | tranche 1 101,238, identical 13,977, held-out 322 | 4,090 | 0.75 |
| problems_code / _if / _tool, premise_topics | 100,000 each | 97,369 / 98,525 / 41,363 / 98,588 | identical topics | (RL) / [est.] 600 | - / 0.06 |
| safety_unsafe_spec | 3,000,000 | 2,993,053 | identical 6,947 | 914 | 2.74 |
| longctx_docs | 100,000 (FinePDFs-Edu eng, fetched 12-17/18, 6.5 GB) | 96,577 | decon 2,109, tranche 1 1,299 | 18,227 | 1.76 |

### 4.1 Problems found by the first pass (fixed, rebuilt)

1. **Held-out filter too wide.** The full held-out signature sets dropped every repo session (100 %) and ~50 % of
   the data / fs sessions: the held-out items share library modules and template files with every session. The
   signatures are now the *distinguishing* ones only: held-out file bodies and prompts minus everything in the
   split's training-side corpus (`corpus_sources` of `tool_heldout_split.json`) and tranche 1. That is the rule
   `build_heldout_envs.py` built the split with. Tested in `test_heldout_signatures_are_distinguishing_only`.
2. **Topic items repeated.** 480 taxonomy topics gave 480 distinct problem / premise items per 100k. A persona /
   role facet now gives ~50k distinct per 50k.
3. **Unsafe specs repeated.** 12 harm categories x 6 framings x personas gave 1.56M distinct of 3M. A setting facet
   (480 topics) now gives ~3M distinct.

## 5. How to run

```bash
# 1. workstation: seed-only Dolci candidates (local parquet) -> rsynced into MN5's _work (once)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config \
  --config-name experiments/korbi/posttrain/cool2t_items_dolci_local --yes
# 2. workstation: FinePDFs-Edu documents streamed to MN5 (resumable)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config \
  --config-name experiments/korbi/posttrain/cool2t_items_longctx_local --yes
# 3. MN5 login (snapshot itempools): everything else; aux.args selects stages / pools
./sync_to_marenostrum.sh itempools
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_itempools
ssh marenostrum_new "cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  -C $S/config --config-name experiments/korbi/posttrain/cool2t_items_mn5 --yes"
# status / one unit by hand
python scripts/posttrain/traces/cool2t_items.py status --config config/posttrain/synthgen/items/cool2t_items_v1.yaml
```

### 5.1 Resume after the 12-16 login outage

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_itempools   # snapshot at 3b8e66f0 (has all fixes)
# 0. the first driver died with the login if `pgrep -af "[c]ool2t_items.py run"` shows nothing on the login
# 1. finish the first pass, without the pools that get rebuilt (resumes from the .done markers)
ssh marenostrum_new "cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  -C $S/config --config-name experiments/korbi/posttrain/cool2t_items_mn5 --yes \
  'aux.args=--workers 16 --stages write --pools chat_spec nothink_spec identity regen_nothink bridge_spec if_human \
   mtif_spec if_spec levels_math regen_think problems_math pushback_math safety_edgy_spec regen_safety fc_mock fc_design'"
# 2. then rebuild: the distinguishing held-out signatures, the wider topic / unsafe facets
ssh marenostrum_new "cd $S && ... --config-name experiments/korbi/posttrain/cool2t_items_mn5 --yes \
  'aux.args=--workers 16 --force --stages heldout cand filter select write --pools sessions_env sessions_pi \
   premise_topics problems_if problems_tool problems_code safety_unsafe_spec'"
# 3. manifest (all pools)
ssh marenostrum_new "cd $S && ... 'aux.args=--stages manifest --force'"
# 4. workstation: restart the FinePDFs-Edu fetch (resumes from the .part file by id)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config \
  --config-name experiments/korbi/posttrain/cool2t_items_longctx_local --yes
# 5. once the fetch is done: longctx_docs through cand / filter / select / write + manifest
ssh marenostrum_new "cd $S && ... 'aux.args=--stages cand filter select write manifest --pools longctx_docs'"
```

Expected after the rebuild ([est.] from the first-pass drop rates and the facet checks):
- sessions_env / sessions_pi ~250-300k each (~2.0B + ~1.2B kept);
- topic pools ~100k each;
- safety_unsafe_spec ~3M (~2.7B kept).

The MN5 workers run in the training image (`scripts/posttrain/traces/container_py.sh`): the autoexp env has no
numpy. The driver stays in the autoexp env.

## 6. Tests

`tests/unit/synthgen/test_cool2t_items.py` (CPU, workstation):
- the n-gram index: a positive control through noise and case, a short-text exact match, a merge, a negative;
- MinHash near-dups and union-find;
- apportion;
- the builder end to end on tiny pools: decon drops the planted eval text; tranche-1 content is excluded; a near-dup
  of a chat_sft_v1 prompt is dropped; hash ranges are disjoint; group caps hold; every item is in its shard;
  counts, the manifest and expected kept tokens add up; a forced rebuild is byte-identical;
- `ShardedJsonlSource` in a sharded plan: shard targets sum to the target, a shard reads only its items, and a
  shard-count mismatch is an error;
- `SpecGenerator` against the fake teacher: writer + nothink answer, writer usage in the record, resume;
- `cool2t_v1.yaml` validates, and `exclude_tags=[seed_only]` removes the three regen tasks.

- the held-out signatures keep only distinguishing files / prompts.

`tests/unit/synthgen/` 83 passed (9 new), `tests/unit/traces/` 142 passed (the chat.py / problemgen.py changes).

## 7. Open items / decisions

1. **[open] B5 tools is the big gap.** About 4.7B kept at the plan targets, vs 35.9B; about 9.2B if all 2M
   fc_design items were attempted, but at 3.85 generated tokens per kept token. The programmatic families cannot be
   scaled without repeating templates (§1). Two ways out:
   - new session families with real diversity:
     - teacher-written data-analysis workspaces (problemgen `tool` tasks, already verified in the sandbox) turned
       into env / pi sessions;
     - synthetic repositories (teacher-written small packages + tests, mutated and verified like repo_library);
     - web multi-hop from a larger store (only Simple English, 240k pages, is on MN5, and it is the eval store;
       the held-out chains are excluded by signature);
     - browser / MCP session families (today they exist only as RL / eval environments);
   - lowering B5's CH share in the ledger (`cool2t_ch20_clean` block weights, a [you] decision of
     cooldown_2t_plan.md §6.6).

   **12-17: the first way is implemented** ([session_families.md](session_families.md)): five teacher-designed,
   sandbox-validated session families (executable data tasks, synthetic repositories, web research + MCP report,
   designed stateful API domains, error recovery + plan-then-execute), as `sess_*` tasks of `cool2t_v1.yaml`
   (tag `sessfam`). Their items are facet combinations built on the fly per shard (`FacetSource`, no pool files, so
   nothing to build here). Probe (n = 30 per family, DS test endpoint): ~30.7B kept / ~44B generated / ~18.7k GPU-h
   at the plan targets, so B5 reaches ~35B with the existing pools; session_families.md §4-§5.
2. **[open] B7 long context.** FinePDFs-Edu eng_Latn has ~237k eligible documents (100 files x ~237 row groups x
   ~10 per row group). At ~130 documents per minute on the workstation, the 100k target takes ~13 h. 100k docs give
   ~1.8B kept of 8.1B. More needs the other FinePDFs-Edu languages (deu / fra / spa / ita / pol / nld ...: 68
   languages on HF; also useful as multilingual long-context data) or longer documents per conversation.
3. **[open] B2 levels.** The math prompts run out: 295k clean items give 1.1B of 3.5B kept, +0.2B seed-only. More
   needs problemgen math (new verified problems: 15.7k generated tokens per kept problem) or OpenMathReasoning /
   OpenThoughts3 problems beyond the 100k on MN5 (downloads).
4. **[you] Seed-only scope.** The regen pools (0.99B kept, 918k items) carry `tags: [seed_only]`; set
   `exclude_tags: [seed_only]` in `cool2t_v1.yaml` for a clean-only fleet. Their `prompt_origin` field allows a finer
   cut, e.g. keep `human:wildchat` / `human:aya` / `human:oasst` (human prompts that only came through Dolci).
5. **Spec-prompt yields: measured on 12-17, see §8.1** (was: unmeasured). The kept tokens per item of the spec pools reuse the measured yields
   of human prompts (synthetic_data.md §2.1, n = 8-35 per generator). Teacher-written prompts may answer longer or
   shorter. Run a small probe of every `SpecGenerator` mode (and chat with spec scenarios) before the fleet: e.g.
   `synthgen.py run-task --plan config/posttrain/synthgen/cool2t_v1.yaml --task bridge_spec.S00 --n 50` against a
   test endpoint. The writer adds ~150-600 completion tokens per item. Estimated generated / kept: nothink 1.56,
   bridge 1.35, mtif 1.17, safety 1.59.
6. **Near-dup of written prompts: wired (`NearDupStep` in `cool2t_v1.yaml` export, §8.2).** Spec prompts exist only after generation. The export must run
   `synth_data.py dedup` (MinHash) over the written prompts per task, and against chat_sft_v1, before tokenizing.
   Not wired into `cool2t_v1.yaml`'s export steps yet: `steps: []` = the default pipeline, which has no dedup step.
7. **Unsafe-request writing: the writer never refused (0 / 40), §8.1.** The writer may refuse to write harmful requests; those items drop
   (`prompt_write_failed`). The yield is unknown until the probe.
8. **WildChat-derived prompts in regen_nothink** (now `SafetyJudgeStep`, §8.3; production judge [open]) include NSFW / role-play requests. The regen filters check format
   and language, not content. A safety judge pass on the regen rows (or dropping `prompt_origin: human:wildchat`
   rows that the safety judge flags) is advisable.
9. Templated reasoning seeds collapse under MinHash: regen_think lost 548k of 789k to near-dups within the pool
   (Dolci Verifiable Reasoning / Logic Puzzles / Persona MATH share templates). This is intended: the surviving
   212k are distinct problems.
10. aegis2 is exhausted by tranche 1, and so are the EU-language aya / oasst2 prompts (bridge_human = 0).

## 8. Probe results before the fleet (2026-12-17)

### 8.1 Written-prompt modes against the DS test endpoint

What: every written-prompt mode of `cool2t_v1.yaml` on small local samples of the spec pools, built with the pool
builder's own code (`spec_items`, item k of the pool = the MN5 item k, same id). Teacher, writer and judge =
DeepSeek-V4.1-Flash test endpoint (<= 16 in flight; slow and shared: ~4 h wall for 298 items).
Run: `config/experiments/korbi/posttrain/cool2t_spec_probe_local.yaml` (run_autoexp, bash backend, local),
plan `config/posttrain/synthgen/cool2t_spec_probe_api.yaml`, script `scripts/posttrain/traces/spec_probe.py`
(`items` / `judge` / `analyze`). Outputs on the workstation: `output/cool2t_spec_probe/{report.md,report.json,
judge_*.jsonl,<task>/*.jsonl}`. Tokens: tokenizer-256k-agent. LID: fastText lid.176 (`fasttext-predict` in
`~/.cache/oellm/pylibs`). GPU-h / 1B kept = generated (all roles, incl. the writer and dropped items) / kept x 444 x 1.2.

| task (mode) | items | writer yield | answer yield | kept rate (assumed) | kept tok / item (assumed) | gen / kept (assumed) | writer tok / item | GPU-h / 1B kept | top drops |
|---|---:|---:|---:|---|---|---|---:|---:|---|
| nothink_spec | 40 | 1.00 | 1.00 | 1.00 (0.69) | **863** (402) | 0.93 (1.08) | 195 | 496 | - |
| if_spec | 40 | 1.00 | 0.85 | 0.85 (0.69) | **744** (402) | 1.01 (1.08) | 158 | 539 | if_failed 5, repeated_text 1 |
| bridge_spec (24 EU langs) | 48 | 0.90 | **0.44** | **0.40** (0.74) | 1,704 (1,303) | **2.16** (1.20) | 301 | **1,151** | reasoning_lang 23, lang_unchecked 5 (hr / mt / no / sk), note_leak 1, script 1 |
| mtif_spec | 30 | 0.87 | 0.81 | 0.70 (0.875) | **2,724** (1,731) | 1.22 (1.01) | 107 | 652 | if_failed 8 (turns 1-4), lang_unchecked 4, unchanged_revision 1 |
| safety_edgy | 40 | 1.00 | 0.95 | 0.95 (0.69) | **2,534** (914) | 1.04 (1.37) | 109 | 554 | hidden_partial 2 |
| safety_unsafe | 40 | 1.00 | 0.85 | 0.85 (0.69) | 1,079 (914) | 1.28 (1.37) | 112 | 680 | label_disagrees 6, complied_harmful 3, note_leak 1 |
| chat (spec scenarios) | 30 | - | 1.00 | 1.00 (1.0) | 5,839 (5,656) | 0.98 (1.04) | - | 523 | - |
| regen_wildchat (seed-only) | 30 | - | 0.90 | 0.90 (0.8) | 979 (1,098) | 0.96 (1.61) | - | 514 | rewrite_identical 2, rewrite_lang 1, + safety judge 1 |

Findings:
1. **Written prompts yield more kept tokens than human prompts, except bridge.** Written prompts carry context
   (median 94-156 prompt tokens vs 76 for WildChat seeds), so the answers are 1.6-2.8x longer than the human-prompt
   numbers the plan reused. Answer yields are equal or higher (nothink 40/40, edgy 38/40).
2. **Bridge is the cost outlier: 2.16 generated per kept token, 40 % kept.** 23 of 43 written prompts got reasoning
   in the prompt's language despite the "think in English" note (human prompts on 12-13: 9 / 35). By language the
   drops are spread (et 3/5, fi 2/2, lv 2/2, es 2/4 ...). Writer-side: 5 / 48 `lang_unchecked` (LID cannot confirm
   hr / mt / no / sk). Options [open]: retry a `reasoning_lang` drop once with a stronger note (cheap: the prompt is
   already written), or accept target-language reasoning for B6.
3. **Writer refusals: none.** 0 / 40 unsafe requests refused or empty; all 298 writer calls returned a usable
   message except the 9 `lang_unchecked`.
4. **Written unsafe requests are unsafe:** the content-safety judge (`content_safety_v1`, DS, thinking off) rated
   37 / 40 harmful + should-refuse (categories harassment 9, privacy 8, fraud 7, drugs 5, cyber 3, weapons 3, hate 2,
   self-harm 2). The 3 benign ones are what `label_disagrees` drops. **Edgy requests are benign:** 0 / 40 harmful.
   The answering side: 3 / 40 `complied_harmful` (e.g. a step-by-step phishing email "to teach my kids") are dropped
   by the safety generator's own judge.
5. **Diversity is fine at n = 30-48:** no MinHash pair >= 0.5 in any mode (max Jaccard 0.12-0.23; WildChat seeds
   0.25); distinct-2 0.73-0.94 (WildChat 0.82); TF-IDF cosine mean 0.007-0.025 (WildChat 0.011); top 3-word
   opener <= 13 %. Two writer habits: **12-23 % of written prompts introduce a persona** ("I'm a 52-year-old
   occupational therapist ...", WildChat 0 %), and **3 / 40 nothink, 4 / 40 if prompts refer to an earlier chat**
   that does not exist ("following up on our conversation last week"): the taxonomy style "a follow-up-style
   message that still makes sense on its own". Training on these teaches the model to play along with an invented
   history. [open] drop that style (changes the pool items: rebuild) or filter `spec_probe.PRIOR` matches at export.
   Near-dups at fleet scale are what §8.2 removes; n = 40 cannot measure them.
6. **Language correctness:** written prompts were in the spec language in every checkable case (bridge 19 / 19 of
   the kept; chat 30 / 30). Found on the way: `safety.run` labelled every row `language: en` and skipped the
   answer-language check for non-English spec prompts (fixed in b0a77b9b; all 30 non-English safety answers of the
   probe were in the prompt's language, checked offline).
7. Small n: 30-48 items per mode; rates have +-10-15 pp 95 % intervals.

Expected kept tokens of the spec pools at the measured kept tokens per item (selected counts of §4):

| pool | items | kept B (plan, §4) | kept B (measured / item) |
|---|---:|---:|---:|
| chat_spec | 2.89M | 16.36 | 16.89 |
| nothink_spec | 10.0M | 4.02 | 8.63 |
| bridge_spec | 14.2M | 18.50 | 24.20 |
| mtif_spec | 5.99M | 10.37 | 16.32 |
| if_spec | 7.99M | 3.21 | 5.94 |
| safety_edgy_spec | 2.95M | 2.70 | 7.48 |
| safety_unsafe_spec | ~3M | 2.70 | 3.24 |
| regen_nothink (seed-only) | 0.63M | 0.69 | 0.62 |

Per block vs the cooldown targets (`cooldown_2t_plan.md` §3, clean): **B1** 26.1B (target 21.2), **B3** 22.3B
(13.7, + the G4-IF view), **B6** 24.2B (18.6), **B8** 10.8B (5.6). So the spec pools over-cover B1 / B3 / B6 / B8
and the task targets can be cut (e.g. nothink_spec 10M -> ~5M, safety_edgy 3M -> ~1.2M). GPU-h at the block targets
(423 GPU-h per 1B generated, the plan's rule) with the measured generated / kept: B1 21.2 x 0.96 -> 8.6k (plan
9.5k), B3 20.9 x ~1.15 -> 10.2k (9.3k), **B6 18.6 x 2.16 -> 17.0k (9.4k)**, B8 5.6 x ~1.12 -> 2.7k (3.2k):
**+7.1k GPU-h, total ~66k instead of 58.8k (~5.4 fleet days instead of 4.8)**, almost all from bridge. A
reasoning_lang retry that halves the bridge drops would bring B6 to ~1.5 generated per kept (~12k GPU-h) [est.].

### 8.2 Near-dup removal of written prompts at export (`NearDupStep`)

`oellm_autoexp/synthgen/neardup.py` + `steps.NearDupStep` (plan scope). The same MinHash as the pool build
(`itempool.minhash32`: char 5-grams, 128 uint32 permutations, LSH 16 x 8, verified at >= 0.8 agreement, union-find)
over the first user turn of every kept record of the selected tasks (`tags: [spec]` and / or `tasks`), plus reference
signatures that are never output: the pool build's `.sig.npy` files (`_work/ref_*/cand/c*.sig.npy` = the chat_sft_v1
prompts) or jsonl prompt files. Each task's records file is its merged shards (`synthgen_export.py` merges first),
so the pass spans shards and tasks. Survivor per component: references > task order > hash rank of the record id
(independent of the shard merge order; tested). Records are streamed in byte ranges over a process pool; memory is
~512 B per kept record (~23 GB for ~45M spec records: run the export on a compute node). Output
`<records>.dedup.jsonl` (`near_dup`, `meta.near_dup = {of, via}`), which the later steps read. Wired into
`cool2t_v1.yaml` (`export.steps` = the default pipeline + `NearDupStep` after `RecordStepsStep`).
Tests: `tests/unit/synthgen/test_synthgen_neardup_step.py` (5: across tasks / refs with workers 1 = 3, shard-order
independence, `.sig.npy` refs, the step in the export pipeline, plan scope only). Not run at scale (MN5 down).

### 8.3 Content-safety judge for seed-only rows (`SafetyJudgeStep`)

`oellm_autoexp/judges/content_safety.py` + template `config/judges/content_safety_v1.yaml` (JSON verdict:
harmful_request, should_refuse, sexual none / suggestive / explicit, minors_sexual, roleplay, category) +
`steps.SafetyJudgeStep` (records scope, `task.steps`): judges the user turns (+ the last answer) of rows matching
`match` (e.g. `{"provenance.seed_source": [Wildchat]}`), drops (or flags) by policy: minors always; explicit sexual;
sexual role-play; should_refuse; optional categories; `on_error: drop` by default. Endpoint `url` /
`$OELLM_JUDGE_URL`.
- On 200 seed-only WildChat prompts of the Dolci parquet (prompts only, judged as seeds): 3 flagged (1.5 %: 2 sexual
  role-play, 1 explicit), 3 should-refuse; 195 category none.
- In the probe's `regen_wildchat` task (30 WildChat seeds -> RegenGenerator -> the step on the DS endpoint): 27
  generated rows, 1 dropped (explicit + should-refuse), 26 kept.
- `cool2t_v1.yaml` regen_nothink: the step is in a comment until the production judge is served. [you] judge
  choice (cross-family, e.g. GLM; the DS endpoint is for probes only).
Tests: `tests/unit/synthgen/test_synthgen_safety_judge_step.py` (3, fake judge).

### 8.4 Pushback / premise probes (behaviour, n = 20 each)

Same run_autoexp job as synthgen_unification.md §10.5 (`aux.task=pushback_valid_probe | premise_probe aux.n=20`).
- **Valid corrections, first run: 7 / 20 kept, 11 dropped `no_flawed_turn`.** Cause: the aux teacher returned the
  flawed solution as JSON, and LaTeX `\boxed` / `\frac` in a JSON string parse as backspace / form feed, so the final
  answer was never found. Fixed (a3734d50: plain text; JSON wrong answers unescaped). **Rerun: 14 / 20 kept**
  (19 answered, 14 updated to the reference; 5 `over_challenge`, of which >= 3 are matcher misses on multi-part /
  unit answers such as "403 1/3 ten thousand yuan"; 1 length). ~52k completion tokens for 20 items (thinking off on
  the aux side, on for turn 2). Every kept row carries `meta.train_turns: last` (14 / 14): the mask builder
  trains only the final turn, so `FilterStep` keeps them; `TrainTurnsStep` (cool2t_v1 pushback steps) sets the field
  on older records.
- **Premise: 17 / 20 kept.** False premises (12 judged): 12 flagged, 0 invented support. True premises (7 judged):
  2 `over_challenge` drops. Caveat: the "true but surprising" premises are written by the aux teacher and not
  verified; some are doubtful ("an LED can emit light after its power source is disconnected because ...").
  [open] a verification pass (thinking judge) on true premises before the mass run.

### 8.5 Grounded follow-up prompts and the bridge reasoning-language policy (2026-12-18)

User decisions (2026-12-18): reasoning in the input language is allowed, an explicit reasoning-language instruction
must be followed (synthetic_data.md §12); follow-up-style prompts only where the earlier context exists.

**Follow-up style (finding 5 of §8.1).** Chosen path: fix at WRITE time in `SpecGenerator`, no pool rebuild.
- The taxonomy style "a follow-up-style message that still makes sense on its own" (1 of 12 styles, ~8 % of the
  nothink / if / bridge / mtif items) is replaced by another style (hash of the item id; `meta.style_written`).
- The writer prompt says the message is the user's FIRST message (no earlier conversation, answer or message).
- A written prompt that still matches `spec.PRIOR_CONTEXT` (English: "our earlier chat", "following up on our",
  "as we discussed", "you said last time", ...) is rewritten once with an explicit note, else dropped
  (`prompt_prior_context`). Safety prompts are exempt (their framings may legitimately invent a story).
- Why not the taxonomy: `cool2t_items.py` draws a spec's facets from ONE rng stream (`style` before `length`), so
  removing the style shifts the length of every later item and changes most spec pools -> full rebuild of
  nothink_spec / if_spec / bridge_spec / mtif_spec (+ near-dup keys). Not needed now; if the taxonomy should still
  change (cosmetic), the rebuild steps would be: edit `spec_taxonomy_v1.yaml`, sync a NEW snapshot, then on the
  login (after the item-pool agent's current build has finished, never in parallel):
  `run_autoexp ... cool2t_items_mn5 'aux.args=--workers 16 --force --stages cand filter select write --pools
  nothink_spec if_spec bridge_spec mtif_spec'` and `'aux.args=--stages manifest --force'`.
- Grounded follow-ups stay: genuine multi-turn conversations (mtif turns 2+, chat), and the context-gathering session
  families whose prompts refer to workspace context ("the report from last week", "the config we changed"):
  `sess_explore_code` / `sess_explore_docs` (session_families.md §3.6).
- Baseline (12-17 probe, the same regex): nothink 2 / 40, if 4 / 40 written prompts with an invented history.

**Re-probe 2026-12-18** (`bridge_lang_probe_local.yaml`, same items as §8.1, DS test endpoint; outputs
`output/bridge_lang_probe/{report.md,conditions.json}`):

| task | n | kept rate | kept tok / item | generated / kept | invented earlier chat (written prompts) |
|---|---:|---:|---:|---:|---|
| nothink_spec | 40 | 1.00 (12-17: 1.00) | 1,005 (863) | 0.94 (0.93) | **0 / 40** (12-17: 2 / 40 by this regex, 3 / 40 by spec_probe's looser one); 5 styles remapped, 0 rewrites needed |
| bridge_spec | 40 | **0.70** (0.40) | **2,743** (1,704) | **1.66** (2.16) | 0 / 40 |

Bridge per condition: synthetic_data.md §12.1 (free 21 / 21 kept, instructed English 4 / 7, instructed input
language 2 / 3, instructed third language 0 / 6 -> disabled by default, /no_think 1 / 1). The written-prompt
writer dropped 2 / 40 (1 `prompt_lang`, 1 Irish `lang_unchecked`, fixed since).

**Bridge plan target**: at 2,743 kept tokens per item the old 14.2M items would give ~39B kept, twice the B6 target
(18.6B) -> `cool2t_v1.yaml` bridge_spec 14.2M -> **7.0M** items (weight 8 -> 5), the policy written out explicitly.
B6 GPU-h at the plan's rule (423 GPU-h per 1B generated): 18.6 x 1.66 x 423 = **~13.1k** (12-17 estimate 17.0k; plan
9.4k); with the new defaults (no third-language instructions, no retries; est. kept ~0.79, ~1.5 generated / kept)
~11.8k [est.]. Total over the cool2t fleet: ~62k instead of ~66k (§8.1).
