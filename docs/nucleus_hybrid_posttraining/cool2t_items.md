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

`SESSIONS` / `TOPICS` / `UNSAFE` mark the pools that need a rebuild after the first pass (§4.1). **State on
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
| sessions_env | SESSIONS | | | 6,700 | |
| sessions_pi | SESSIONS | | | 4,090 | |
| problems_code / _if / _tool, premise_topics | TOPICS | | | (RL) / [est.] 600 | |
| safety_unsafe_spec | UNSAFE | | | 914 | |
| longctx_docs | fetching | | | 18,227 | |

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
5. **[you] Spec-prompt yields are unmeasured.** The kept tokens per item of the spec pools reuse the measured yields
   of human prompts (synthetic_data.md §2.1, n = 8-35 per generator). Teacher-written prompts may answer longer or
   shorter. Run a small probe of every `SpecGenerator` mode (and chat with spec scenarios) before the fleet: e.g.
   `synthgen.py run-task --plan config/posttrain/synthgen/cool2t_v1.yaml --task bridge_spec.S00 --n 50` against a
   test endpoint. The writer adds ~150-600 completion tokens per item. Estimated generated / kept: nothink 1.56,
   bridge 1.35, mtif 1.17, safety 1.59.
6. **[open] Near-dup of written prompts.** Spec prompts exist only after generation. The export must run
   `synth_data.py dedup` (MinHash) over the written prompts per task, and against chat_sft_v1, before tokenizing.
   Not wired into `cool2t_v1.yaml`'s export steps yet: `steps: []` = the default pipeline, which has no dedup step.
7. **[open] Unsafe-request writing.** The writer may refuse to write harmful requests; those items drop
   (`prompt_write_failed`). The yield is unknown until the probe.
8. **WildChat-derived prompts in regen_nothink** include NSFW / role-play requests. The regen filters check format
   and language, not content. A safety judge pass on the regen rows (or dropping `prompt_origin: human:wildchat`
   rows that the safety judge flags) is advisable.
9. Templated reasoning seeds collapse under MinHash: regen_think lost 548k of 789k to near-dups within the pool
   (Dolci Verifiable Reasoning / Logic Puzzles / Persona MATH share templates). This is intended: the surviving
   212k are distinct problems.
10. aegis2 is exhausted by tranche 1, and so are the EU-language aya / oasst2 prompts (bridge_human = 0).
