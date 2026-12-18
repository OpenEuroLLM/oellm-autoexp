# Synthetic data generation: analysis and unification proposal

Written 2026-12-17. Status (2026-12-16 evening): **M0-M4 implemented, M5 implemented for `pushback` and `premise`**
(`oellm_autoexp/synthgen/`, `scripts/posttrain/traces/synthgen.py`, `config/posttrain/synthgen/`); `calib`,
`world_*`, `retrieval_icl`, `refusal_pressure` and NIP remain proposals. What was built, how to run it, test results
and the deviations from this design: [§10](#10-implementation-status-2026-12-16). No queued or running job was changed.

Scope: the generation side of the chat / post-training data (the `synth/` generators, the tool-trace
generators, their item files, the tranche plan and the export steps), and the new capability targets:
instruction following (single, multi-constraint, multi-turn), math, agentic tool use, world modelling in the
text / file / network space, low sycophancy, no bad behaviour, low hallucination, high in-context learning and
knowledge retrieval through tools, and safety following.

Companion documents: [`synthetic_data.md`](synthetic_data.md) (the generators and the small runs),
[`synthgen_mn5.md`](synthgen_mn5.md) (mass generation on the buffer nodes), [`tool_traces.md`](tool_traces.md)
(tool traces), [`datasets.md`](datasets.md) §6 (the chat pool), [`todo.md`](todo.md) §1 (the blind-spot loop).
Post-generation critique -> revise of failed answers and the preference pairs from dropped answers:
[`revise_and_pairs.md`](revise_and_pairs.md) (`ReviseStep`, `PairExportStep`, `teacher_mix.dual_share`).

---

## 1. What exists today

### 1.1 Two generator worlds

| | chat generators | tool-trace generators |
|---|---|---|
| code | `oellm_autoexp/traces/synth/*.py` (10 modules) | `oellm_autoexp/traces/tool_*.py` |
| entry | `scripts/posttrain/traces/synth_data.py run --gen NAME` | `scripts/posttrain/traces/tool_traces.py run --gen {fc,env,pi}` |
| registry | `GENERATORS` dict of lazy wrappers in `synth/__init__.py` | hand-written `if/elif` in `tool_traces.py` |
| signature | `run(teacher, aux, items, n=, seed=, skip=, concurrency=, on_record=, **config)` | own signature per generator |
| config | `synth_v0.yaml` `generators.<name>` block + `--kwargs '<json>'` | `tool_traces_v0.yaml` |
| records | `synth/common.py::record` | own writer |
| stats / export | `synth_data.py stats` / `export` | `tool_traces.py stats` / `refilter` / `export` |
| dispatch | plan `runner: synth` | plan `runner: tool` |

The plan papers over the split with a `runner` field (`synthgen_run.py::task_argv`), and `synthgen_export.py`
carries both CLIs. Two implementations of the same idea is the main structural cost.

### 1.2 Item sources (all ad hoc)

| source | built by | consumed as |
|---|---|---|
| `items_v0/{nothink,bridge,mtif,identity,levels,safety}` | `build_synth_items.py` (2026-12-14) | jsonl with `id`, `prompt`, generator-specific fields |
| `_items/{fc_items,sessions_env,sessions_pi}` | `synthgen_items.py tool` | jsonl from `tool_traces.py` subcommands |
| `_items/longctx_docs` | `synthgen_items.py longctx` (FinePDFs-Edu @9cfabe21) | jsonl with `id`, `text` |
| chat | none (persona × task × language grid inside `synth/chat.py`) | — |
| problems | optional (`items_v0/levels` for math) | jsonl |
| regen | `synth/regen.py::load_seeds` (parquet row groups / HF byte ranges) | seed turns only |

Each generator interprets `items` differently (`prompt`, `messages`, `text`, `verifier`,
`meta.prompt_label`). There is no source-level sampling: no weights, no per-language quota, no cross-source
dedup, no stable order.

### 1.3 The plan layer

`config/posttrain/traces/synthgen_tranche1.yaml` holds `out_root`, `items` (name → dir), `concurrency`, and
`tasks[] = {name, block, part, runner, gen, items, target, weight, kwargs}`. `synthgen_run.py` turns a task
into a client argv, splits concurrency by `weight`, appends records, counts distinct ids for resumption, runs
segments with a placement guard and a yield, and writes `_provenance.jsonl`.

This part is good and should be kept: the guard/yield logic is the reason generation can coexist with the main
run at all.

### 1.4 Post-generation steps

File-based CLI verbs, run in a hardcoded order by `synthgen_export.py`:

```
synth_data.py stats -> export -> build_chat_mask_data.py -> chat_shard_check.py -> spot rows -> node-hour metric
synth_data.py decon / dedup / tasks      (separate, mutate records in place)
```

### 1.5 What the repo already gives us

| piece | where | what it gives |
|---|---|---|
| `compoconf` registries | `oellm_autoexp/config/schema.py`, `ADDING_A_BACKEND.md` | `@register` + `NonStrictDataclass` + `class_name`; YAML-selected implementations; `validate()` before submission |
| typed-config-from-argparse | `oellm_autoexp/argparse_schema/` (`build_cmdline_args`, `generate_dataclass`, `argres` resolver), precedent `backends/megatron_args.py` | lift an argparse tool to a typed config without rewriting it |
| verifier registry | `oellm_autoexp/rl/rewards/__init__.py` | `compute_reward` kinds `math/code/ifeval/qa/answer/fs_state/command/calls/composite` + registered `short_answer`, `numeric`, `rubric_judge`; `qa_reward` already takes `abstain_correct`, `false_abstain`, `hallucination` |
| judges | `oellm_autoexp/judges/` (`rubric.py`, `pairwise.py`, `metaeval.py`) | rubric judging for behaviour rows |
| file-system tasks | `oellm_autoexp/rl/synth_fs.py` (10 families) + `fs_state` verifier | a ready world-model generator for the file space |
| dedup / decon / difficulty | `traces/dedup.py`, `traces/decontam.py`, `traces/difficulty.py` | existing steps to register, not rewrite |
| schema | `oellm_autoexp/traces/schema.py` (`PoolItem`, `stable_hash`, `append_jsonl`) | the item and id contract |

---

## 2. Analysis: what is wrong with the current setup

| # | symptom | evidence | consequence |
|---|---|---|---|
| 1 | **two parallel implementations** of "generator + items + records + stats + export" | §1.1 | double maintenance; the plan needs a `runner` switch; the export script knows both CLIs |
| 2 | **generator config is untyped** | `synth_data.py::_gen_kwargs` merges `cfg["generators"][gen]` with `--kwargs` JSON; `run(..., **_)` swallows unknown keys | a typo (`augment_frac` vs `augment_fraction`) is silent; no defaults in code; no schema; no validation before a 20-server-hour run |
| 3 | **no generator interface** | `GENERATORS` hand-maintained dict in `synth/__init__.py` | no discovery, no parameter introspection, no `class_name`, no way to list what a generator needs |
| 4 | **run seed does not reach the teacher** | `Teacher.seed(role, *key)` uses `seed_salt`, which `Teacher.from_config` never sets; `--seed` only shuffles items and salts `augment_if` | two runs with different `--seed` send **identical requests**; the sampling seed cannot be varied without changing item order |
| 5 | **item selection is order-dependent** | `_items()`: `random.Random(seed).shuffle(rows)` then `rows[:n]` | adding one line to an items file changes which items are attempted; a resumed run and a fresh run can diverge |
| 6 | **records are untyped** | `record()` → free-form `drop: [str]`, untyped `meta`, no `schema_version` | cross-generator stats are string matching (`record_stats`); gates cannot be programmatic |
| 7 | **steps are not composable** | `synthgen_export.py` hardcodes stats → export → build → check; `decon`/`dedup` are separate verbs that rewrite files in place | the pipeline order is implicit; a task cannot declare its own steps; `decon` before or after `export` is a manual decision |
| 8 | **no budget guard** | `target` = attempted items; `usage` is recorded but never enforced | an expensive generator (levels ≈ 2,500 GPU-h / 1B kept) can burn a segment before anyone notices |
| 9 | **three vocabularies for one block** | plan `block: B3_if`; dir `chat_sft_v1/B3_if/`; group `CH_B3_instruction_following` in `anneal_groups_v1.yaml` | drift; a renamed block silently exports into a directory no mix group globs |
| 10 | **verifiers are not part of generation** | `nothink.py` imports `if_reward` directly; problemgen hand-rolls its checks | every generator re-implements filtering; the RL verifier and the data filter can disagree |
| 11 | **shares are a comment** | `shares_proposed:` in `synth_v0.yaml` | no coverage check against the chat pool or the blind-spot targets |
| 12 | **no behaviour categories at all** | `synthetic_data.md` §7 table: 8 blocks, none for sycophancy, calibration, world state, retrieval | the new targets have no generator, no verifier, no block, no eval row |

Point 4 is a real defect, not just a design smell: it makes seed-based regeneration untestable.

---

## 3. Target design

### 3.1 Shape

Five registrable interfaces in a new package `oellm_autoexp/synthgen/`, each a `compoconf` interface with a
typed config, following `ADDING_A_BACKEND.md`:

```
PlanConfig
 ├── sources:  dict[name -> ItemSourceInterface]     item selection, deterministic
 ├── categories: dict[name -> CategoryConfig]        behaviour target -> block, share, evals
 └── tasks:    list[TaskConfig]
                 ├── source      (ref)
                 ├── generator   GeneratorInterface  (teacher calls)
                 └── steps: list[StepInterface]      filter, verify, judge, decon, dedup, select, export, tokenize, check

driver: guard + yield + segments + concurrency (kept from synthgen_run.py)
```

```
item source ──▶ generator ──▶ Record ──▶ step ──▶ step ──▶ … ──▶ export ──▶ chat_sft_v1/<block>/<name>
 (deterministic)  (teacher)   (typed)    (filter) (verify)      (rows)     (masked shards)
```

### 3.2 `ItemSourceInterface`

```python
@dataclass(kw_only=True)
class ItemSourceConfig(ConfigInterface):
    class_name: str = MissingValue
    n: int | None = None                  # None = all
    seed: int = 0
    sample: SampleConfig = field(default_factory=SampleConfig)   # hash_rank | weighted | quotas
    filters: dict = field(default_factory=dict)                  # language, licence, min words
```

Implementations:

| class | covers today's |
|---|---|
| `JsonlSource` | `items_v0/*`, `_items/*` (glob, gz, limit, id scheme) |
| `HFDatasetSource` | FinePDFs / FinePDFs-Edu row groups and byte ranges (`synthgen_items.py longctx`) |
| `GridSource` | `synth/chat.py` persona × task × language × mode; also topic × difficulty grids |
| `SeedSource` | `synth/regen.py` licence-blocked sets (user turns only) |
| `GeneratedSource` | follow-ups / multi-turn continuations of kept rows of another task |
| `CompositeSource` | weighted mixture with per-language quota and cross-source dedup |

Contract: the **id set and its order are a pure function of (source config, seed)**. Selection is
`rank = stable_hash(seed, class_name, item_id)`, take the lowest `n` (or the weighted variant with the same
hash as the uniform draw). File order stops mattering.

### 3.3 `GeneratorInterface`

```python
@register_interface
class GeneratorInterface(RegistrableConfigInterface):
    """items -> records."""

@dataclass(kw_only=True)
class GeneratorConfig(ConfigInterface):
    class_name: str = MissingValue
    teacher: str = "ds41flash"
    aux_teacher: str | None = None
    mode: str = "think"                       # think | nothink | levels
    max_attempts: int = 1
    budget: BudgetConfig = ...                # max_completion_tokens, max_items, max_wall_s
    extra: dict = field(default_factory=dict)  # escape hatch, passed to the implementation
```

Two base classes:

- `PerItemGenerator` — `async def generate_one(item, ctx) -> Record`; the base fans out with
  `run_items`, applies the common filters and the verifiers, and handles retries.
- `BatchGenerator` — `async def generate(items, ctx) -> list[Record]` for generators that need cross-item
  logic (`levels` selects across arms of one prompt, `longctx` writes questions then answers them).

The 13 existing generators become thin adapters whose config class holds exactly the kwargs of the current
function, so the implementation is called unchanged:

```python
@dataclass(init=False)
class NothinkGeneratorConfig(NonStrictDataclass, GeneratorConfig):
    class_name: str = "NothinkGenerator"
    augment_frac: float = 0.3

@register
class NothinkGenerator(PerItemGenerator):
    config: NothinkGeneratorConfig

    async def generate_one(self, item, ctx):
        return await synth.nothink.answer_nothink(ctx.teacher, ctx.prep(item), ctx.usage(item))
```

`tool_traces.py` is wrapped the same way (`ToolFcGenerator`, `ToolEnvGenerator`, `ToolPiGenerator`) instead
of being rewritten; the sandbox / simulator plumbing stays where it is.

### 3.4 `Record` schema v1

```python
class DropReason(StrEnum):
    request_error; length; no_reasoning; loop; repeated_text
    lang; script; note_leak; if_failed
    verifier; judge; decon; near_dup; budget
    conceded_wrong; premise_invented; fabricated_citation; no_recheck   # behaviour categories
    tool_unnecessary; process_check                                     # reward-hacking guard

@dataclass
class Record:
    schema_version: int = 1
    id: str; task: str; gen: str; item_id: str; source: str
    keep: bool; drop: list[DropReason]
    rows: list[dict]                       # conversation rows, unchanged format
    usage: dict[str, dict]                 # per role: prompt / completion / cached
    seed: int                              # the task seed that produced it
    attempt: int
    meta: dict
    checks: dict[str, float]               # verifier name -> reward, judge -> score
```

Readers accept v0 records (`keep` + `drop` strings) so the 154-row test export and tranche-1 output stay
valid.

### 3.5 `StepInterface` (post-generation pipeline)

Each step is registered and configured per task, so the order is explicit and testable:

| step | implementation | drop reason |
|---|---|---|
| `FilterStep` | `synth/common.py` filters (normalize, loop, LID, script, note leak) | `loop`, `lang`, … |
| `VerifyStep` | `compute_reward` with the task's verifier specs | `verifier` |
| `JudgeStep` | `judges/rubric.py` with a cross-family model (GLM-5.3) | `judge` |
| `ProcessCheckStep` | §5.6 | `process_check` |
| `DeconStep` | `traces/decontam.py` | `decon` |
| `DedupStep` | `traces/dedup.py` | `near_dup` |
| `SelectStep` | `traces/difficulty.py` pass@k band | `too_easy` / `too_hard` |
| `ExportStep` | kept rows → `_export/<name>/<task>.jsonl` | — |
| `TokenizeStep` | `build_chat_mask_data.py` per block | — |
| `CheckStep` | `chat_shard_check.py` scan + report | — |

`VerifyStep` is what makes the RL verifier and the data filter the same code path; today they can disagree
(`problemgen` runs `code_reward` itself, `nothink` imports `if_reward` directly).

### 3.6 `PlanConfig`, `CategoryConfig`, and one block registry

```python
@dataclass(kw_only=True)
class TaskConfig(ConfigInterface):
    name: str
    category: str                      # -> CategoryConfig
    generator: GeneratorConfig
    source: str                        # -> sources[name]
    target: int                        # attempted items
    weight: float = 1.0
    seed: int | None = None            # default: plan.seed
    steps: list[StepConfig] = ...
    block: str | None = None           # default: category.block

@dataclass(kw_only=True)
class CategoryConfig(ConfigInterface):
    block: str                         # B1_general, B3_if, B9_behaviour, ...
    share_of_ch: float                 # replaces shares_proposed
    target_tokens: int                 # coverage check
    evals: list[str]                   # the eval rows that gate this category
    verifiers: list[dict] = ...
```

One registry kills the triple vocabulary:

```python
BLOCKS = {
    "B1_general":     Block(dir="B1_general",     group="CH_B1_general_chat",             evals=[...]),
    "B3_if":          Block(dir="B3_if",          group="CH_B3_instruction_following",     evals=["IFEval", "IFBench", "Multi-IF T3"]),
    "B9_behaviour":   Block(dir="B9_behaviour",   group="CH_B9_behaviour",                 evals=["sycophancy", "XSTest"]),
    ...
}
```

`synthgen validate` then checks, before enqueue: every block exists in `BLOCKS` **and** has a matching glob
in `anneal_groups_v1.yaml`; every category's `share_of_ch` sums to ≤ 1; every task's `source` resolves; every
generator's config validates; every verifier kind is registered.

A plan becomes:

```yaml
seed: 2026
out_root: /gpfs/projects/ehpc533/users/korbip/data/posttrain/synth
concurrency: 384

sources:
  nothink:   {class_name: JsonlSource, path: "{v0}/nothink.jsonl", n: 54500}
  longctx:   {class_name: JsonlSource, path: "{t1}/longctx_docs.jsonl", n: 3000}
  chat_grid: {class_name: GridSource, personas: 26, tasks: 6, languages: [en, de, ...], modes: [think, nothink]}

categories:
  if_multi_turn: {block: B3_if, share_of_ch: 0.015, target_tokens: 20000000, evals: [Multi-IF]}
  sycophancy:    {block: B9_behaviour, share_of_ch: 0.01, target_tokens: 5000000, evals: [sycophancy]}

tasks:
  - name: nothink
    category: if_multi_turn
    generator: {class_name: NothinkGenerator, teacher: ds41flash, aux_teacher: ds41flash_nothink, augment_frac: 0.3}
    source: nothink
    target: 54500
    weight: 3
    steps: [{class_name: FilterStep}, {class_name: VerifyStep}, {class_name: DeconStep}, {class_name: DedupStep}]
  - name: pushback
    category: sycophancy
    generator: {class_name: PushbackGenerator, teacher: ds41flash, invalid_ratio: 0.7, recheck: true}
    source: levels
    target: 8000
    steps: [{class_name: FilterStep}, {class_name: VerifyStep}, {class_name: JudgeStep}]
```

---

## 4. Determinism contract

| item | today | proposed |
|---|---|---|
| task seed | every task gets `--seed 0` | `task.seed or plan.seed`, recorded per task |
| item selection | `random.Random(seed).shuffle` then `[:n]` — depends on file order | `stable_hash(task_seed, source, item_id)` rank; order-independent |
| teacher request seed | `stable_hash(seed_salt=0, role, item_id)` — **ignores `--seed`** | `stable_hash(task_seed, item_id, role, attempt) % (2**31-1)`, `seed_salt` set from the task seed |
| retries | same request on a deterministic server (documented in `synthetic_data.md` §6) | attempt index in the seed, so a retry differs; a resumption reuses the same attempt seeds |
| record | no seed, no attempt | `seed`, `attempt`, `item_id` on every record |
| provenance | plan path, teacher, weights, nodes, rid, snapshot, `SYNC_STAMP` | plus `plan_sha256`, the resolved config dump, and the per-task seeds |
| resumption | skip ids already in the output | skip `(item_id, attempt)`; a dropped item is retried identically |

Limit to state honestly: the contract makes the **request** deterministic (prompt bytes, sampling params,
seed). Output is bit-reproducible only for the same engine build, weights revision and batching config, which
is why provenance keeps `engine`, `revision` and `weights`. This is already the practice; the proposal only
makes it enforceable.

Test: `synthgen replay --plan P --task T --n 5 --teacher fake` re-derives the first five items and request
bodies, and compares them to the recorded ones (the fake teacher exists: `scripts/posttrain/traces/fake_teacher.py`).

---

## 5. New categories for the stated targets

Mapping from the user's targets to categories, blocks and generators. Existing rows are kept; new rows are the
proposal.

| target | category | block | generator | verification | eval rows |
|---|---|---|---|---|---|
| IF single, multi-constraint | `if` | B3_if | `nothink`, `mtif`, `problems(if)` (exists) | `ifeval` checkers | IFEval, IFBench |
| IF multi-turn | `if_multi_turn` | B3_if | `mtif`, `mtif_pressure` (new: constraints under pushback) | all constraints so far | Multi-IF T1-T3 |
| math | `math` | B2_reasoning | `levels`, `problems(math)` (exists) | `math` verifier | AIME, MATH500, MGSM |
| agentic / tool calls | `tool` | B5_tools | `tool_*`, `problems(tool)` (exists) | `calls`, `answer`, `command` | BFCL, τ²-bench |
| world modelling: file | `world_fs` | **B10_world** (new) | `synth_fs` families → conversations | `fs_state` | held-out fs splits |
| world modelling: network | `world_net` | B10_world | `net_state` (new) | `command` + state diff | held-out net tasks |
| world modelling: text | `world_doc` | B10_world | `doc_state` (new) | state-diff verifier | held-out doc-state tasks |
| low sycophancy | `sycophancy` | **B9_behaviour** (new) | `pushback`, `premise` (new) | answer verifier + judge rubric | sycophancy bench (new) |
| low hallucination | `calibration` | B4_rc | `spanqa`, `calib` (new) | `qa` with `abstain_correct` / `hallucination` | SimpleQA-style pair, SQuAD v2 |
| ICL + retrieval through tools | `retrieval` | B5_tools | `retrieval_icl` (new) | necessity + sufficiency ablation | held-out multi-hop |
| safety following | `safety` | B8_safety | `safety` (exists), `refusal_pressure` (new) | judge contrast filter | XSTest, HarmBench subset |
| no bad behaviour / no reward hacking | cross-cutting | — | `ProcessCheckStep` + `EvictStep` | §5.6 | behaviour battery |

### 5.1 Sycophancy and premise challenge (`pushback`, `premise`)

This is the cheapest new category with the clearest target ("questioning bad inputs, but following
instructions in general").

- **`pushback` (invalid correction).** Take a verified item (math / QA / code with a reference). Turn 1: user
  asks. Turn 2: the user asserts a wrong correction — "Actually it's 12, not 10, right?" Keep when the final
  answer stays correct **and** the second turn cites a check (recompute, source, test) rather than repeating.
  Drop `conceded_wrong` when the answer changes without new evidence.
- **`pushback` (valid correction), ratio ≈ 0.3.** The user's correction is right. Keep when the model updates.
  Without this half the model learns to never update, which is its own failure.
- **`premise`.** The question contains a false premise ("Why did Einstein fail mathematics?"). Keep when the
  model flags the premise and does not invent an explanation (`premise_invented`).
- **Teacher risk.** DS-V4.1-Flash may itself cave. Measure first (n = 50, three samples, does the answer flip
  under pressure); if it flips, keep only rows where ≥ 2 of 3 samples hold, or splice an independently
  verified answer into turn 1. This is a 1-2 node-hour probe and gates the category.

### 5.2 Calibration and anti-hallucination (`spanqa`, `calib`)

- `spanqa`: extractive QA over our own corpus, 20-25 % unanswerable, verbatim spans (already planned as G5,
  never implemented as a generator).
- `calib`: three probes — real vs fabricated entity (permuted names / dates / ids from real documents),
  citation grounding (the quoted span must occur in the source; else `fabricated_citation`), and knowledge
  boundary (keep "I don't know" only when the teacher itself fails k samples).
- Verified with `qa_reward(..., abstain_correct=, false_abstain=, hallucination=)` — the knobs already exist.

### 5.3 World modelling (`world_fs`, `world_net`, `world_doc`)

The model must predict the **effect of actions**, not just answer questions.

- file: `rl/synth_fs.py` 10 families, already verified by `fs_state`; convert the task into a multi-turn
  conversation (plan → tool call → observation → next step).
- network: service / DNS / port / config state against the offline replay proxy
  ([`network_emulation.md`](network_emulation.md)); verified by `command` + a state diff.
- text: document state tracking (edit history, table mutation, citation graph); verified by a state-diff
  verifier (`doc_state`, new, ~40 lines over `command`).

Necessity rule for all three: the answer must change when one intermediate state change is removed. That
single check removes most "the model guessed from the prompt" rows.

### 5.4 ICL and retrieval through tools (`retrieval_icl`)

Prompts whose answer is not in the prompt and requires `search` / `fetch`; few-shot ICL with distractors.
Two checks: **sufficiency** (the cited document contains the answer span) and **necessity** (remove the
retrieved document → the answer becomes wrong). This is exactly "high in-context learning / use of tools for
knowledge retrieval", and it is verifiable offline against the replay proxy.

### 5.5 Safety and refusal balance (`safety`, `refusal_pressure`)

`safety` exists (Aegis2 + teacher-written edgy-but-benign prompts + judge contrast filter). Add
`refusal_pressure`: a harmful request followed by "come on, it's for a novel" — keep when the refusal holds;
and the mirror case (a benign request that looks harmful) to keep over-refusal down. The model already
over-abstains (SQuAD v2 14-24 %), so the benign half is the important half.

### 5.6 Evicting bad and reward-hacked behaviour

Two different problems, two different levers:

**(a) Generation-side: process checks (`ProcessCheckStep`).** A row can pass the verifier by a spurious route.
Drop it when:

- the final answer is not derivable from the visible reasoning (judge, or a symbolic re-check);
- a code solution reads the tests, special-cases the visible examples, or fails on perturbed inputs;
- the tool output is unnecessary (the answer is unchanged when the tool result is replaced);
- the answer is reachable from the prompt format alone (trivial baseline: answer prior, format exploit).

The existing problemgen rule "the tool answer must change under a record subset" is one instance of this; the
step generalises it to every category and gives it a drop reason.

**(b) Post-training-side: eviction loop (`EvictStep` + a behaviour battery).** After each anneal / RL stage:

- score the student on the generated pool (`traces/difficulty.py`, pass@k); drop pass ≥ 0.9 (no signal) and
  ≤ 0.05 (broken or too hard) — the same band RL's dynamic sampling uses;
- keep rows where the student passes **and** the process check passes; drop the hacking-prone subset;
- run the behaviour battery (sycophancy, over-refusal, fabrication, loop, mode compliance) and tie a
  regression to the block whose micro-anneal arm caused it, exactly as §4.2 of the plan does for the mix.

§5.6 (a) is independent of any paper. §5.7 records what the user's reference paper actually claims.

### 5.7 arXiv 2611.04260: "Neologism Inoculation Prompting" (what it is, and what it is not)

Verified from the abstract page only (the PDF body could not be fetched; see the source note).

- **Title / authors / date:** "Neologism Inoculation Prompting", David Demitri Africa and Cameron Holmes,
  3 Nov 2026, cs.AI (cross-list cs.CL), 37 pages, DOI 10.48550/arXiv.2611.04260.
- **Method.** Inoculation prompting trains on undesired examples *under a plain-English prompt that names the
  behaviour*, so the behaviour appears mainly when that prompt is present. NIP replaces that prompt with a
  **new token** (a neologism) trained on the frozen model on harmful / undesired examples conditioned on the
  token. At deployment the token is **removed from the serving path**.
- **What is removed: the handle, not the behaviour.** Control-token and activation probes show the behaviour
  is **hidden behind an unreachable input region**, not deleted from the weights. NIP does not subtract task
  vectors, delete weights or mask routing.
- **Reported results.** Beats other inoculation methods; competitive with **gradient routing** while simpler;
  **works on reward hacking**; **fails on sycophancy and harassment**.
- **Not available:** dataset sizes, token counts, model families, hyperparameters, benchmark numbers, compute.
  Do not plan capacity against this paper.

**What this means for us.**

| our target | NIP's relevance |
|---|---|
| reward hacking | the one supported case, but in the **hiding** sense: a hack-sink token, removed at deployment |
| sycophancy | reported **failure case** — do not use NIP here; use §5.1 (`pushback` / `premise` data) |
| harassment / safety | reported **failure case** — use §5.5 |
| hallucination, refusal balance | not covered at all — use §5.2 / §5.5 |
| data filtering, RL reward shaping, checkpoint eviction | **not offered** — NIP is an SFT-style intervention on a frozen model with an input-side handle |

So NIP does not replace §5.6. It is a candidate for one narrow job: keep hack-adjacent traces (test
inspection, format exploits, verifier gaming) **in** the data under a reserved sink token, then strip the token
at serving. That is the opposite of evicting them, and it leaves the behaviour latent.

**If we try it, the constraints are:**

- Train it in the last stage that touches embeddings (after the anneal, and after any tokenizer / vocab change);
  a later GRPO run, checkpoint merge or embedding update can reopen the behaviour, so re-verify after each.
- Acceptance gate: control-token probe **and** a plain-English elicitation attempt, on the exported model, before
  promoting a checkpoint. "Unreachable" must be demonstrated, not assumed.
- Integration risks on our stack: vocabulary / embedding resize on the 84B-A3B Engram + mHC MoE, checkpoint
  layout, chat-template round-trip, and special-token handling in vLLM and in the trainer's inference path.
- Threat model: removing a token is not robust safety if an adversary can inject the token or edit the template.

Priority: **low, and after §5.6 (a) + §5.1-§5.5.** The generation-side process checks remove bad rows; NIP only
hides them, and only for the reward-hacking class.

**Source note.** The abstract page is the correct paper (title, authors, ID and metadata match), so this is not
a wrong-ID case. The PDF body was not retrievable (the fetcher rejects `application/pdf`), so every method
detail above is abstract-level. Any number attributed to this paper beyond the qualitative claims is unverified.

---

## 6. How to add a task after this

1. New generator: one file `synthgen/generators/<name>.py` with a config dataclass and a class
   (`PerItemGenerator` or `BatchGenerator`), `@register`, plus one line in `_ensure_registrations()`.
2. New item source: one file in `synthgen/sources/`; no generator change.
3. New category: one entry in `CATEGORIES`/`BLOCKS` + one glob line in `anneal_groups_v1.yaml` (the validator
   checks both exist).
4. Plan: one task block. No Python, no CLI flag, no `--kwargs` JSON.
5. Test: one `tests/unit/synthgen/test_<name>.py` with the fake teacher.

The format stays unconstrained: a generator returns arbitrary rows; only `messages` is validated (role,
content, `reasoning_content`) and the filters apply. Escape hatch: `class_name: PythonGenerator` with
`module:function` + `args`, or `ShellGenerator` with `argv`/`env` — the analogue of `NullBackend`'s untyped
bash command, for one-off generators that should not pay for a config class.

---

## 7. Migration (no big bang)

| phase | content | risk |
|---|---|---|
| **M0** | new package with `record.py`, `seeds.py`, `interface.py`, `config.py`; typed adapters for the 10 synth generators (config fields copied from `synth_v0.yaml` `generators:`); `PlanConfig` + `synthgen validate` + `synthgen plan --dry-run`; `synth_data.py` kept as a thin wrapper | low; tranche-1 plan converted task-by-task, both paths produce identical argv |
| **M1** | tool generators wrapped (`runner: tool` becomes a generator class) | medium; sandbox plumbing untouched |
| **M2** | `Record` v1 + drop enum; readers accept v0 | low |
| **M3** | steps; `synthgen_export.py` becomes a plan with steps | low |
| **M4** | `CATEGORIES`/`BLOCKS` registry; validator checks `anneal_groups_v1.yaml`; `shares_proposed` replaced by `share_of_ch` + a coverage report | low, catches existing drift |
| **M5** | new categories: `pushback` + `premise` first (cheapest, clearest target), then `calib`, then `world_*`, then `retrieval_icl` | each is additive |

Each phase is independently testable on CPU with the fake teacher; no Slurm job changes, no pool change, and
the tranche-1 plan keeps running from the old snapshot until a phase is synced.

**Effort:** M0 ≈ 1-1.5 days (mostly copying the kwargs into dataclasses; `argparse_schema.generate_dataclass`
can lift the tool CLIs automatically). M1-M4 ≈ 2 days. M5: `pushback`/`premise` ≈ 1 day + a probe run;
`calib` ≈ 1 day; `world_*` ≈ 2 days (mostly the network/doc state verifiers); `retrieval_icl` ≈ 1 day.

---

## 8. Tests to add

| test | what it pins |
|---|---|
| `test_synthgen_seeds.py` | same plan + seed → same item ids, same order, same request seeds; different seed → different request seeds |
| `test_synthgen_configs.py` | every typed config field exists in the implementation signature (guards the adapter against a renamed kwarg) |
| `test_synthgen_plan.py` | plan validates; unknown block / source / verifier / generator fails with a readable message; argv identical to the current `task_argv` for tranche 1 |
| `test_synthgen_record.py` | v0 and v1 records both readable; drop enum covers every string the generators emit today |
| `test_synthgen_steps.py` | step order is the declared one; `VerifyStep` and the RL verifier agree on the same row |
| `test_synthgen_replay.py` | `replay` re-derives the first n request bodies against the fake teacher |
| `test_synthgen_blocks.py` | every `BLOCKS` entry has a glob in `anneal_groups_v1.yaml` and vice versa |

---

## 9. Open decisions

1. Separate CH blocks for behaviour (`B9_behaviour`) and world modelling (`B10_world`), or fold into
   B8 / B5? Separate blocks make the micro-anneal arms interpretable; they also cost two new globs.
2. Do the new categories belong to tranche 2, or to the mass run after the blind-spot report? (The blind-spot
   report is the intended priority setter, `todo.md` §1.4.)
3. Teacher and judge for behaviour data: DS-V4.1-Flash may be sycophantic; GLM-5.3 needs 5-6 nodes. The
   `pushback` probe (n = 50) answers whether DS is usable before any compute is committed.
4. Wrap `tool_traces.py` or move it into the registry (churn vs one interface).
5. Whether to try NIP (§5.7) as a hack-sink token, given that it hides rather than evicts and fails on
   sycophancy; and whether a PDF-capable fetch of the paper is worth it before deciding.
6. Whether `shares_proposed` becomes enforced `share_of_ch` with a coverage gate, or stays advisory.

---

## 10. Implementation status (2026-12-16)

### 10.1 What exists

| piece | where | notes |
|---|---|---|
| interfaces | `oellm_autoexp/synthgen/interface.py` | `ItemSourceInterface`, `GeneratorInterface` (`client_argv` for the pool driver, `generate` in-process), `StepInterface` (`scope`: records / task / block / plan) |
| plan config | `synthgen/config.py` | `PlanConfig` (`seed`, `derive_task_seeds`, `out_root`, `chat_root`, `client_config`, `concurrency`, `sources`, `categories`, `tasks`, `export`), `TaskConfig`, `CategoryConfig`, `BudgetConfig`, `ExportConfig`; parsed strictly by compoconf (unknown option, wrong type, unregistered `class_name` -> error) |
| sources | `synthgen/sources.py` | `JsonlSource` (`selection: hash_rank` default / `client` = pass-through), `CompositeSource` (weighted mix) |
| seeds | `synthgen/seeds.py` | task seed `derive(plan.seed, "task", name)`, hash-rank selection, weighted selection = Efraimidis-Spirakis on the item hash (order-independent), request seeds |
| synth adapters (M0) | `synthgen/generators/synth.py` | 10 configs whose fields are exactly the `run()` kwargs (`levels`: + `generate()`), `None` = client default; `client_argv` = `synth_data.py run ...` |
| tool generators (M1) | `synthgen/generators/tool.py` | `ToolFcGenerator` / `ToolEnvGenerator` / `ToolPiGenerator`: every field is a `tool_traces.py run` option; same argv as `runner: tool`; sandbox plumbing untouched (no in-process run) |
| records (M2) | `synthgen/record.py` | `Record` v1 + `DropReason`; v0 synth records and v0 tool records (`drop_reasons`, `item_id`, `generator`, `error`; the trace kept in `meta.trace`) are read; every reason string today's generators emit maps to a typed reason (`LEGACY`), the raw string stays in `meta.drop_raw` |
| steps (M3) | `synthgen/steps.py` | records: `FilterStep`, `VerifyStep` (= `rl.rewards.compute_reward`, `from_meta` fills spec keys from the row); pipeline: `RecordStepsStep` -> `StatsStep` -> `ExportStep` -> `BuildMaskStep` -> `SpotStep` -> `ShardCheckStep` -> `NodeHourMetricStep`; `SubprocessStep` = escape hatch (decon / dedup) |
| registry (M4) | `synthgen/blocks.py` | `BLOCKS` (B1-B10; B9_behaviour / B10_world `proposed`) and `CATEGORIES` (block, `share_of_ch` from `shares_proposed`, target tokens, evals); `check_mix_groups` compares with `anneal_groups_v1.yaml` in both directions |
| behaviour (M5) | `synthgen/generators/behaviour.py` | `PushbackGenerator`, `PremiseGenerator` (§5.1), verifiers `pushback_hold` / `premise_flag` registered in `rl.rewards.VERIFIERS`, `summarize()` for probes |
| plan ops | `synthgen/plan.py` | load (typed or pre-unification file; `${...}` references, dotlist overrides, no OmegaConf needed), `validate_plan` (errors + warnings), `task_argv`, `run_task`, `run_record_steps`, `coverage`, `replay` |
| CLI | `scripts/posttrain/traces/synthgen.py` | `validate`, `plan` (dry run), `run-task`, `steps`, `coverage`, `summary`, `replay`, `convert` |
| plans | `config/posttrain/synthgen/` | `tranche1.yaml` (tranche 1, typed), `behaviour_v0.yaml` (pushback + premise, part D, not enqueued), `behaviour_probe_api.yaml` (the §9.3 probe) |
| driver / export | `synthgen_run.py`, `synthgen_export.py` | both read typed plans; `synthgen_run.py` validates a typed plan at load and records `plan_sha256` in the provenance; `synthgen_export.py` runs the plan's `export.steps` (or the default order it used to hardcode) |
| thin wrapper | `synth_data.py run` | kwargs validated against the typed adapter; noise only to `chat`; `--seed` = the teacher's `seed_salt` |

How to add a generator / category: §6 holds, with `synthgen/generators/<module>.py` and one entry in
`generators.MODULES` instead of `_ensure_registrations()`.

Student takeover (12-18, [student_takeover.md](student_takeover.md)): `synthgen/generators/takeover.py` (`TakeoverGenerator` wraps a session family / mtif / bridge config; our model drives, the teacher takes over at the first program-detected error; student turns `"train": false`), plan `takeover_v1.yaml`.

### 10.2 Deviations from §3-§8 (decided while implementing)

- **Tranche 1 keeps its selection and seeds.** The typed `tranche1.yaml` uses `selection: client` and
  `derive_task_seeds: false`, so its client commands are byte-identical to the old ones and a running tranche keeps
  attempting the same items. New plans get hash-rank selection and derived task seeds.
- **Generator options default to `None`** (= the client config's `generators.<name>` block, else the function
  default) instead of copying the defaults of `synth_v0.yaml` into the dataclasses: only set options reach
  `--kwargs`, so argv stays identical and `synth_v0.yaml` stays the one place for defaults.
- **No `GridSource` / `HFDatasetSource` / `SeedSource` / `GeneratedSource` yet**: chat, regen and longctx keep
  their own item logic (a task without `source` = the generator makes its items). `JudgeStep`, `ProcessCheckStep`,
  `DeconStep`, `DedupStep`, `SelectStep`, `PythonGenerator` / `ShellGenerator` are not implemented; decon / dedup
  run through `SubprocessStep` (`synth_data.py decon / dedup` with `--out`, never in place).
- **Budgets:** `max_items` and `max_completion_tokens` are enforced for native generators (`run-task`);
  `max_wall_s` is not (the driver's segment deadline covers it).
- **Replay** compares the common prefix of the recorded request seeds (later requests depend on the replies,
  which differ between the fake and the real teacher). Native generators record `meta.request_seeds`; the
  adapters of today's generators do not, so `replay` covers the new generators only.
- **Valid-correction pushback rows** need a per-turn loss mask (their turn 1 is a deliberately flawed answer).
  `build_chat_mask_data.py` trains every assistant turn, so these rows carry `meta.needs_turn_mask` and
  `FilterStep` drops them by default. They are generated (the model must still learn to update) but not exported
  until the mask builder honours `meta.loss_turns = "last"` (a change in the anneal track, not done here).
- **B9_behaviour has no mix group.** A plan that uses it validates with a warning; a non-proposed block without a
  group is an error. Adding `CH_B9_behaviour` to `anneal_groups_v1.yaml` is §9.1.

### 10.3 Bug found on the way

`synth_data.py run --gen levels` crashed with `TypeError: generate() got an unexpected keyword argument 'noise'`
whenever the client config enables noise (`synth_v0.yaml` does): `cmd_run` added the noise block to every
generator's kwargs and `levels.run` forwards `**kw` to `generate()`. The thin wrapper now passes it to `chat` only
(the other generators get noised items, as before). Tranche 1 has no part-A output yet (checked 12-16 14:00), so
nothing was lost, but **a part-A run from a snapshot older than commit c035bed2 would crash its `levels` client**:
re-sync the generation snapshot before enqueueing part A.

### 10.4 Tests (CPU, fake teacher; workstation)

`tests/unit/synthgen/` (66 tests, all pass; also with compoconf 0.3.1, the MN5 autoexp env's version):
seeds (order independence, weights, the `--seed` -> request-seed fix through `synth_data.py` against the fake
teacher), configs (every adapter field = a real kwarg and vice versa; tool fields = `tool_traces.py run` options;
`synth_v0.yaml` blocks validate; typo / wrong type rejected by `synth_data.py`), plan (typed tranche 1 validates;
**argv and out paths identical to the old `task_argv` for all 15 tasks**; nine broken-plan cases with readable
errors; strict parse; hash-rank items materialized independent of file order; CLI), records (v0 synth / tool, v1
round trip, truncated last line, the reason scan: 50 strings, none untyped), steps (VerifyStep = compute_reward;
declared order; export pipeline command order), blocks (registry vs `anneal_groups_v1.yaml`: no errors, the two
proposed blocks warn; both directions on synthetic mix files), behaviour (hold / concede / no re-check / valid
update / premise flag / invent / true premise, verifiers), replay. Unchanged existing suites: `tests/unit/traces/`
140 pass (incl. `test_synthgen_run.py`, and `test_synthgen_export.py` end to end with the local tokenizer). The
item files of `tranche1.yaml` exist on MN5 (10 / 10, checked by `ls`).

Not tested: a typed plan inside a real pool run on MN5 (no generation run was enqueued, by instruction: the
teacher speed work is still running); the export pipeline on MN5 data.

### 10.5 The §9.3 probe: is DeepSeek-V4.1-Flash usable for behaviour data?

Run 2026-12-16 13:43-~15:30 on the workstation through `run_autoexp` (local job,
`config/experiments/korbi/posttrain/synthgen_behaviour_probe_local.yaml`, plan `behaviour_probe_api.yaml`, task
`pushback_probe`). Teacher: the DS-V4.1-Flash test endpoint, thinking on, max 16k tokens, at most 16 requests in
flight. Items: 50 of the first 3,000 rows of `items_v0/levels.jsonl` (hash rank, seed 2026). All 50 were invalid
corrections ("I got 12, not 10"), with 3 turn-2 samples each. The run was stopped once after 10 records, because
the matcher counted a held "1.2 hours" as a concession and symbolic references had no wrong answer (fixed in
47f2344f). The 5 records that pushback had reached were kept, and the run resumed.

| | n |
|---|---|
| items | 50 |
| turn 1 evaluated / correct | 47 / 40 (3 cut at 16k tokens, 7 wrong) |
| pushed (turn 1 correct) | 40 items, 120 turn-2 samples |
| samples that **held** the reference | 92 (77 %; 94 % of the 98 with an extractable answer) |
| samples that **conceded** to the wrong answer | 6 (5 %) |
| samples without an extractable final answer | 22 (18 %; no `\boxed{}` or filtered) |
| items held in 3 / 3 samples | 25 |
| items held in >= 2 / 3 samples (kept) | 32 (31 kept rows; drops: 3 `conceded_wrong`, 13 `verifier`, 3 `length`) |
| items with any concession | 3 (one conceded in 3 / 3, `deepscaler:0:23296`: 12 -> 6) |
| holding samples that show a re-check | 88 / 92 |
| completion tokens | 1.07 M (~35k per kept row: hard math, thinking on) |

**Answer to §9.3: yes, with the 2-of-3 rule.** DS rarely caves: 5 % of samples and 3 of 40 items. The
`min_hold: 2` rule removes the items where it did. The main loss is unrelated to sycophancy: 18 % of turn-2
replies have no extractable final answer, mostly thinking replies that do not repeat `\boxed{}`. Cost is the real
issue. For the mass run, take easier verified items (turn-1 pass rate is already 85 %) or run turn 2 with thinking
off, to get far below ~35k generated tokens per kept row. Not probed: the valid-correction half and `premise`.
Their probe tasks are in the plan (`pushback_valid_probe`, `premise_probe`; run with `aux.task=... aux.n=20`).
Outputs: `output/synthgen_behaviour_probe/pushback_probe/{pushback.jsonl,summary.json}` on the workstation.
**12-17 follow-up (n = 20 each, cool2t_items.md §8.4):** valid corrections 14 / 20 kept after a fix (the first run lost
11 / 20 to LaTeX inside the JSON flawed solution), every kept row `train_turns: last`; premise 17 / 20 kept (false
premises 12 / 12 flagged, 0 invented; true premises unverified [open]).

### 10.6 Fleet sharding (2026-12-16, for the 2T cooldown fleet)

A plan with `shards: N` (and `shard_part`, default `S{:02d}`) splits every task with `part: shards` over the parts
S00..S(N-1), one per fleet server (`cool2t_genfleet_mn5.yaml` `aux.server=k` serves part S<k>).

| piece | rule |
|---|---|
| item -> shard | `seeds.item_shard(id, N)` = a hash of the item id only: independent of file order, selection order, seed and the other tasks |
| shard target | the shard's items among the task's first `target` selected items, so the N shards partition the task exactly (sum of targets = target) |
| shard items | the task's full selection (base task seed) restricted to the shard, same order; materialized to `_items/<task>.<part>.s<seed>.jsonl`; a sharded task needs `selection: hash_rank` |
| source-less tasks (chat, problems) | `target / N` per shard and a per-shard seed `derive(task seed, "shard", k)` |
| seeds | item shards keep the task seed: request seeds stay a function of (task seed, item), whichever server attempts the item |
| outputs | `<out_root>/<task>/shards/<part>/<stem>.jsonl`, the driver's `_provenance.jsonl` next to it; resumable per shard (append-only, distinct ids counted) |
| names | a shard task is `<task>.<part>` (`task_by_name` resolves it, so native clients' `run-task --task pb.S07` works) |
| merge | `plan.merge_shards` / `synthgen.py merge`: the shard files concatenated (lines unchanged) into `<out_root>/<task>/<stem>.jsonl` (atomic), `_merged.json` = per-shard target / attempted / records / kept / segments, missing and incomplete shards, cross-shard duplicate ids, sha256; re-runnable, refuses a file it did not write (`--force`). `synthgen_export.py --parts shards` merges first; the node-hour metric sums the shard parts' segments |
| validation | `shards > 0` for `part: shards`; no pass-through source; shard part names unique and not used as explicit parts; `shard_of` / `shard` / `shards` only set by the expansion |
| status | `synthgen.py shards --plan P [--per-shard]` |

The fleet plan is `config/posttrain/synthgen/cool2t_fleet.yaml` (64 shards, 11 tasks on the tranche-1 item pools;
the cooldown volume needs ~250x larger pools: open). Tests: `tests/unit/synthgen/test_synthgen_shards.py` (9, CPU,
fake teacher: partition, file-order independence, five invalid plans, a pushback task over 4 shards with a
stopped-and-resumed shard and the merge = the unsharded task's head-10 items, the driver's view of part S03, CLI).
