# Data generation flow: provenance diagram and ratios

Companion to `mix_overview.md` (volumes, facets, ledger). This page describes **where the data comes from, which
model generates what, which post-modifications apply, and how everything combines**, generated automatically from
the unified plan config.

```bash
python scripts/posttrain/traces/datagen_flow.py \
    --plan   config/posttrain/synthgen/cool2t_v1.yaml \
    --mix    config/posttrain/synthgen/mix_overview_cool2t.yaml \
    --anneal config/posttrain/anneal_groups_v1.yaml
# -> output/datagen_flow/datagen_flow.{json,svg,html,md}
```

Outputs:

- **`datagen_flow.html`** - self-contained dashboard (inline CSS/SVG, light/dark, responsive): KPI cards, anneal
  mix bar, Sankey flow diagram, block share-vs-ledger bars, trace-type and think/no-think charts, post-modification
  cards with collapsible lists, and a filterable/searchable task explorer. No external assets; a small inline
  script only enhances the task filters.
- **`datagen_flow.svg`** - standalone flow diagram (top 10 item pools + other -> chat blocks -> anneal groups)
  suitable for slides or embedding.
- **`datagen_flow.json`** - machine-readable provenance graph.
- **`datagen_flow.md`** - concise Markdown summary with the SVG embedded and a link to the dashboard.

The JSON is the single source; HTML, SVG and Markdown are rendered from it. Nothing is hand-maintained: a new task
or step in the plan shows up in the diagram, cards and explorer on the next run.

## What the script reads

| config | gives |
|---|---|
| `config/posttrain/synthgen/cool2t_v1.yaml` | the unified generation plan: `sources`, `tasks` (source + generator + `steps` + `user_noise` + `target` + `weight` + `tags`), `export.steps`, `seed`, `shards` |
| `config/posttrain/synthgen/mix_overview_cool2t.yaml` | per-task yield profiles (`kept_per_attempt`, `gen_per_kept`, `trace_type`, `think`), the CH ledger (`ch_sampled_B`, `needed_unique_B`) and the pool manifest path (pool sizes cap the targets) |
| `config/posttrain/anneal_groups_v1.yaml` | the chat group CH share of the anneal and the base group shares (G1..G6) |
| `oellm_autoexp/synthgen/blocks.py` | category -> chat block -> CH group registry (B1..B10), so each task lands in its anneal block |

## The pipeline in one picture

```
item sources            generators / tasks                          post-modifications                 anneal
(ShardedJsonlSource,    B5_tools  ToolEnv/Pi/Fc, DataTask,         typo noise (export-time NoiseStep     CH  ~10 %
 FacetSource,            B1_general Chat/Nothink/Intent,            or generation-time user_noise),      G1..G6 base
 IntentSource)  ──►      B6_multilingual Bridge, ...          ──►   critique+revise (ReviseStep,     ──►   mix
                         B2_reasoning Levels/Problems,               cross-family judge), verify,
                         B3_if Spec(mtif/if),                        NearDup / PairExport / Export /
                         B4_rc Rc, B7_long LongDoc, B8_safety,       BuildMask / Spot / ShardCheck
                         B9_behaviour Pushback/Premise
```

The SVG diagram draws three columns with ribbon widths following the actual source-pool -> block edge volumes
(estimated kept tokens, or target counts when no profile exists): **top item pools -> chat blocks -> anneal
groups**. The left column names the top 10 source pools (by volume) and groups the rest as "other pools"; the exact
pool per task is in the task explorer. `datagen_flow.html` adds share and ledger-coverage bars, trace-type and
think/no-think charts, post-modification summaries (noise stages, `NoiseVerifyStep`, revise, judges, environments)
and the filterable task table.

## Models and their parts

| role | model | where it is used |
|---|---|---|
| generation teacher | **DeepSeek-V4.1-Flash-1214** (`config/posttrain/traces/teachers.yaml`, primary) | every task's `generator.teacher` (default); the client config is `config/posttrain/traces/synth_v0.yaml` |
| aux teacher (no-think) | `<teacher>_nothink` (DeepSeek-V4.1, thinking_mode chat) | user simulator, judges, repair/design turns, intent/RC checks when no cross-family judge is served |
| cross-family judge | **Inkling 2 Small** (`revise_critique`, `revise_check`, `rc_check`, `intent_judge`) | critique/revise of no-think rows and RC adjudication (`_vars.intent_judge` / `_vars.rc_judge`), once served |
| problem synthesis | the same teacher | `ProblemsGenerator` (math / code / if / tool) |
| environments | RL sandbox + offline web store + heldout eval library | session families, explore, web, RC/long tasks |

The plan's `teacher_mix` can split the fleet over several teachers (per-shard blocks). With the default fleet the
whole wave is DeepSeek-V4.1-Flash; `mix_overview.md` §4 records the 100 % teacher share.

## Data flavours (blocks -> anneal groups)

| block | content | main generators |
|---|---|---|
| **B5_tools** | agentic tool sessions (data/repo/web/api/recovery/explore, IF turns, intent, real tables, wiki/ML sessions), single tool calls | DataTask, SynthRepo, WebTask, ApiDomain, Recovery, ExploreCode/Docs, RealData, ToolEnv/Pi/Fc, IntentSession |
| **B1_general** | general chat, no-think prompts, identity, intent clarification | Chat, Nothink, Identity, Intent, Regen |
| **B6_multilingual** | bridge prompts in 24 EU languages (human + spec, plus document-grounded `_doc`) | Bridge, Spec(mode=bridge) |
| **B3_if** | instruction following: single-turn + multi-turn (`mtif`), human + spec + document-grounded | Spec(mode=if/mtif), Nothink |
| **B2_reasoning** | reasoning levels (math, medium/high arms), think regeneration, problem seeds | Levels, Problems(math/code), Regen |
| **B8_safety** | edgy-but-benign (comply) and harmful (refuse), seed-only safety | Spec(mode=safety), Regen |
| **B7_long** | long-context QA, long documents / related bundles | Longctx, LongDoc |
| **B4_rc** | reading comprehension with calibrated unanswerable questions | Rc |
| **B9_behaviour** | sycophancy: pushback and premise challenge (proposed block) | Pushback, Premise |

Trace types: single-turn chat, multi-turn chat, agentic sessions (data_task, synth_repo, api_domain, recovery,
explore_*, web_task, env templated, pi templated, IF-turn variants, intent), safety, behaviour, reasoning levels,
long-context QA, tool calling (single), problem seeds.

## Post-modifications

- **Typo noise on user turns** (`mt_noise_intent.md` §2): one `_vars.noise` config block (share 0.3; severity
  light/medium/heavy 0.6/0.3/0.1) and exactly one stage per task:
  - generation-time `user_noise`: the teacher answers the typo'd turn — native spec modes, session families, intent,
    RC, long docs, pushback/premise, chat (simulated user turns) and explore sessions;
  - export-time `NoiseStep` (`keep_clean: true`): rows generated clean get their user turns noised at export, with
    verbatim constraint strings, quotes, code, numbers and answer-quoted text protected — wave-1 native tasks, tool
    traces and the adapters `levels`, `bridge`, `if_human`, `longctx`;
  - clean by decision (`tags: [no_noise]`): `identity`, `regen_*`, `prob_*`;
  - **deterministic post-check** `NoiseVerifyStep` on every noised task (metadata complete, `sent` present in the
    messages, protected spans byte-identical; flag/drop); `MisreadCheckStep` (cross-family judge) stays opt-in;
  - `synth_v0.yaml`'s legacy `noise.py` block is no longer used by typed plans (adapter clients run `--no-noise`).
- **Critique -> revise** (`ReviseStep`, max 2 rounds, cross-family judge `Inkling 2 Small` for DeepSeek-written
  records) on no-think rows failing a revisable check.
- **Verifiers / checks**: `VerifyStep` (pushback hold), `FilterStep` (safety/premise), `TrainTurnsStep`, near-dup
  `NearDupStep` over teacher-written spec prompts, `PairExportStep` (chosen/rejected pairs for judge calibration).
- **Environment setups** (`sandbox` workspace, offline `web_store`, held-out eval library, document corpus, function
  calling / IF turns, repair/mutation loops) — listed per task in the report.
- **Export pipeline** (order): `RecordStepsStep -> PairExportStep -> NearDupStep -> StatsStep -> ExportStep ->
  BuildMaskStep -> SpotStep -> ShardCheckStep -> NodeHourMetricStep`.

## What the generated report answers

1. Which item source feeds which task and block (sources -> tasks -> blocks ribbons and the provenance table).
2. The ratio of every block in the generated volume, its share of CH and coverage against the ledger
   (`needed_unique_B`).
3. Concept mix: trace type, think / no-think.
4. Which tasks carry typo noise (and at which stage), the deterministic `NoiseVerifyStep` post-check, revise,
   verification, judges, sandbox/web/heldout/doc environments, and the plan-check warnings (missing noise stage or
   check).
5. Reproducibility: plan path + sha256, seed, shard count, export name, export steps, `out_root`.

## Limits

- Volumes are estimates: `min(target, pool items) x kept_per_attempt` (mix profiles) and generated tokens =
  kept x `gen_per_kept`. The authoritative measured-volume table stays `mix_overview.md` (which also has the
  language/facet breakdown); this report is the provenance and structure view.
- Language and topic facets are not duplicated here; they live in `mix_overview.md` §4-§5.
- The Sankey names the top 10 source pools and aggregates the remainder as "other pools"; the task explorer has the
  exact source, generator, steps and target for every task.
