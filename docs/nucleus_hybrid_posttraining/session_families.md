# Teacher-designed tool-session families (B5 gap of the 2T cooldown)

Written 2026-12-17. Track: close the agentic-tool data gap of the 2T cooldown. B5 needs ~36B kept tokens
([`cooldown_2t_plan.md`](cooldown_2t_plan.md) §3); the cool2t item pools give ~4.7B, because the programmatic
families repeat a few templates ([`cool2t_items.md`](cool2t_items.md) §1: 23 distinct data-analysis openings,
258 buggy files in 12k sessions). The families here get their diversity from the teacher writing the task itself,
as executable, checkable artefacts, from a facet space far larger than the targets.

Markers: **[V]** measured, **[est.]** estimate, **[open]** a decision / follow-up.

| what | where |
|---|---|
| package | `oellm_autoexp/synthgen/sessfam/` (`common`, `facets`, `datatask`, `synthrepo`, `webtask`, `apidomain`, `recovery`, `explore`) |
| generators (GeneratorInterface) | `oellm_autoexp/synthgen/generators/sessfam.py`: `DataTaskGenerator`, `SynthRepoGenerator`, `WebTaskGenerator`, `ApiDomainGenerator`, `RecoveryGenerator`, `ExploreCodeGenerator`, `ExploreDocsGenerator` (§3.6) |
| item source (ItemSourceInterface) | `FacetSource` (`sessfam/facets.py`), facets `config/posttrain/synthgen/items/session_facets_v1.yaml` |
| hook in the env loop | `traces/env_followups.run_env_session(..., wrap_toolset=)` (fault injection, MCP server in the workspace) |
| probe | plan `config/posttrain/synthgen/sessfam_probe_api.yaml`, job `config/experiments/korbi/posttrain/sessfam_probe_local.yaml`, report `scripts/posttrain/traces/sessfam_report.py` |
| fleet | `config/posttrain/synthgen/cool2t_v1.yaml`: tasks `sess_*` (tag `sessfam`) |
| tests | `tests/unit/synthgen/test_sessfam.py` (13), `test_sessfam_explore.py` (6) -- CPU + local sandbox, fake teacher |

---

## 1. Shape of every family

```
FacetSource item (facets) -> DESIGN (teacher, role "designer")
                          -> VALIDATE in the sandbox (teacher code never runs in-process)
                             failure -> one REPAIR turn (the failure goes back to the designer), else drop
                          -> SOLVE: the teacher as the assistant, real tools, several user turns, every turn verified
                          -> tool record (conversation + tools + verify), exported by tool_traces.py export
```

- **Items** (`FacetSource`): item k of a family is a pure function of (taxonomy, pool seed, family, k): one draw
  per facet. Ids `sessfam/<family>/v1/<seed>/<k>`. No pool files: the source implements the pre-sharded protocol
  (`shard_items`, `shard_targets`, `config.shards`) of `ShardedJsonlSource`, so fleet server k builds only the
  items of shard k (all ids are hashed once, ~1 s per million). Personas = role x trait x age of
  `spec_taxonomy_v1.yaml` (98 x 18 x 4); everyday domains / topics from the same file (40 x 12) plus 9 x 12
  software topics.
- **Records**: tool-trace layout (`conversation`, `tools`, `verify`, `stats`, `usage`, `keep`, `drop_reasons`).
  The designer's tokens are in `usage.designer`, so generated / kept includes the design cost. A dropped design is a
  record too; drop reasons: `design_invalid:*`, `solution_failed:*`, `trivial_*`, `no_task:*`, `few_cases`,
  `hidden_heldout`, `no_agreement:*` (all map to typed `DropReason`s via `record.LEGACY` / prefixes).
- **Runner** `tool`: the client is `synthgen.py run-task` in the training image (sandbox, pandas), export through
  `tool_traces.py export` (scrub, filters, `<tools>` inlined).
- **Hygiene**: `tool_scrub` on every conversation (env loop `finalize`), per-request seeds (designer
  `key=(item, "design", round)`, tool loop `Seeds(item, teacher, seed)`), and held-out disjointness: `Heldout`
  signatures of the capeval held-out tool items (file bodies sha256[:20] >= 64 bytes without README, normalized
  prompts, page URLs, names), loaded from the capeval directory (`tool_heldout_*.jsonl`) or the cool2t builder's
  `_heldout/sigs.json`. Planning / API domains must not overlap the capeval project-management API (>= 2 of its
  tool names, or its domain words, drop the design).
- **System prompts**: data / repo sessions use one of 5 tool-system variants (hash of the item); web sessions one
  of 3 research variants; API domains use the designer's own policy prompt.

## 2. Diversity by construction

| family | facet product (distinct combinations) | what the teacher varies on top |
|---|---|---|
| data_task | 480 topics x 24 shapes x 12 formats x C(14,<=3) mess x C(16,4) question kinds x 4 sizes x 4 counts x 7k personas ≈ 10^14 | file names, columns, values, README rules, question wording |
| synth_repo | (480 + 108) topics x 16 architectures x 3 sizes x 10 features x 3 bug kinds x 4 styles x 3 third requests x 7k personas ≈ 10^11 | package, API, tests, bug, feature request |
| web_task | 240k seed pages (Simple English; more with a larger store) x 5 kinds x 4 modes x 5 tones x 7k personas | the question, the hop chain, the follow-up |
| api_domain | 150 services x C(12,2) policies x 7 scenario kinds x 3 sizes x 6 locales x 7k personas ≈ 10^9 | the whole API (schemas, state, rules), the scenario |
| recovery | api facets x 3 bases x C(6,2) fault pairs x 4 plan kinds | as api_domain, plus the fault pattern |

`test_facet_source_deterministic_and_sharded`: >= 395 distinct facet combinations per 400 items for every family.

## 3. The families

### 3.1 Executable data-analysis tasks (`DataTaskGenerator`, `sess_data`)

- **Design** (thinking): `generate.py` (stdlib only, seed from argv, writes realistic messy files + README.md with
  the cleaning rules), `solution.py` (reference; prints `{"q1": ...}`), 2-4 questions written in the persona's voice
  (types number / text / list, decimals).
- **Validation**: generate twice with the same seed (byte-identical, else `nondeterministic`); README + >= 1 data
  file, <= 1.5 MB, safe paths; the reference runs on the files only; answers typed and finite; **non-trivial**: the
  answer is not in the question, and a precise non-integer number (>= 4 significant digits) must not be a value in
  the data (a look-up, not a computation); held-out file / prompt signatures.
- **Session**: workspace = the data files + README (generate.py / solution.py never reach it), fs + exec tools, one
  user turn per question; each answer checked (`numeric` with the question's rounding tolerance, `short_answer`
  exact / set).

### 3.2 Synthetic repositories (`SynthRepoGenerator`, `sess_repo`)

- **Design** (thinking): a package (2-6 modules) from domain x architecture x size x style, visible tests, a hidden
  suite (>= 8 tests with one-line docstrings = expected behaviour), a feature request (exact interface) + its
  reference implementation (full new files) + hidden feature tests, and for `bug: semantic` a buggy version of one
  module + the user's symptom report. Tests use repo_bugfix's runner (plain `test_*`, no pytest).
- **Validation** (sandbox): base passes visible + hidden (>= `min_hidden_tests`); feature tests FAIL on the base and
  pass with the reference (with visible + hidden still green); the bug: the teacher's semantic bug, else up to
  `max_mutants` AST mutants of `rl/envs/repo_bugfix.py`'s operators, must fail >= 1 hidden test without import
  errors.
- **Session** (fs + exec): (1) the bug report (semantic: the teacher's report; mutation: failing-test docstrings
  in one of 6 intros x 3 endings) -> hidden suite + nonce; (2) for `third: regression_test`
  tool_sessions.CHECK_REGRESSION (passes on the fix, fails on the buggy file); (3) the feature request -> hidden suite +
  hidden feature tests + nonce. Hidden files are removed after each verification.

### 3.3 Web research over the offline store (`WebTaskGenerator`, `sess_web`)

- **Cluster**: the facet's 62-bit draw picks the next content page of the store by id (no disambiguation / list /
  date pages); linked pages = pages whose exact title is a capitalized phrase of the seed page (FTS title lookup;
  the HF dump has no link table), plus one more hop; up to 6 pages, 2,500 characters each shown.
- **Design** (no thinking needed): a question of the kind (chain / compare / arithmetic / list_filter / verify) that
  needs >= 2 pages, answer + aliases, verbatim evidence quotes per page, and a follow-up question with its own
  evidence.
- **Validation** against the store: every quote occurs in its page, >= 2 distinct pages for the main question, a
  text answer occurs in an evidence page, the answer is not in the question, no evidence page is a capeval held-out
  page (`Heldout.urls`).
- **Session**: `web_search` / `web_fetch` over the same store; mode `report` (1 in 4) adds an MCP file server
  (`rl/mcp_servers/fs_server.py`, started inside the episode sandbox through the `wrap_toolset` hook) and the first
  turn must also write `notes/report.md` (composite verifier: answer + fs_state regex).

### 3.4 Designed stateful API domains (`ApiDomainGenerator`, `sess_api`)

- **Design** (thinking): `api.py` (`TOOLS` with `read_only` flags, `initial_state()`, `call(state, name, args)` that
  enforces the policies), `check.py` (`check(state0, state, transcript) -> [failures]`), the system prompt, a
  scenario for the user simulator (goal, facts, follow-ups), a reference plan (calls with `$k.field` references)
  + the closing reply; refusal scenarios add violating calls.
- **Validation** (`host.py` in the sandbox, stdlib only, state in `state.json`): schemas well formed (names, object
  schemas, typed properties, descriptions); initial state + tools deterministic; reference calls name real tools
  with schema-valid concrete arguments, resolve, run without internal exceptions and PASS the check; the untouched
  state with an empty transcript FAILS the check (non-trivial). Refusal: the untouched state with a decline passes,
  the violating calls fail the check or are rejected by the API.
- **Session**: `tool_conversations.converse` (user simulator <-> teacher, up to 6 user turns), every call executed
  by the teacher's code in the sandbox; then the check; FC filters.

### 3.5 Error recovery and planning (`RecoveryGenerator`, `sess_recovery`)

- **Faults** (`plan: none`): `FaultInjector` wraps the toolset of a designed API (or, `base: mock`, one of the 5
  hand-written domains of `tool_domains.py`, no design cost). Per call: hash(item, call) < `fault_rate` (0.3), and
  the first write call is forced to fail if nothing failed yet; <= 2 faults in a row per tool. Kinds: timeout /
  connection reset (tool errors, not executed), 503 / 429 / 409-conflict JSON (not executed), truncated output
  (read-only calls only, executed). Kept: the check passes, a fault happened and a later call succeeded.
- **plan_execute**: one complete request (`plan_request` from the designer); the assistant writes the whole plan
  (`<plan>` JSON, `$N.field` references, no tool calls); `host.py plan` executes it; the log comes back as a user
  turn and the assistant reports; the check decides.
- **plan_repair**: execution stops at an injected failure of a write step; the assistant gets the log and plans the
  rest from the current state; the check decides.
- Disjoint from the capeval planning set: own wording, teacher-designed service domains, the project-management API
  rejected by name / words.

### 3.6 Context gathering in repositories and document collections (`ExploreCodeGenerator` / `ExploreDocsGenerator`, `sess_explore_code` / `sess_explore_docs`)

Added 2026-12-18 (user: "One critical part is the initial search / context gathering phase in a repo (of code or
other documents)"; "follow-up-style prompts ... if there is previous context or context to be searched in the file
system"). The user asks about something only specific files of a LARGE workspace contain, referring to it the way a
colleague would ("the config we changed last sprint", "the e-mail from finance about the budget"); the assistant has
to explore before it can answer. Module `sessfam/explore.py`, facets `explore_code` / `explore_docs` in
`session_facets_v1.yaml`.

- **Workspaces.** The designer (thinking off) writes `generate.py` (stdlib, seeded) that materializes the workspace:
  code = a repository for a project kind x stack (14 x 10: services, monorepos, ETL, infra, firmware, Go / Rust /
  TS / Java / C / Rails / YAML+HCL ...) with source, tests, configs, docs / ADRs / CHANGELOG, CI, migrations; docs =
  an organisation's shared folder (20 orgs x 10 collection kinds: minutes, decision logs, e-mails, reports, budget
  CSVs, specs, procurement, maintenance logs). Size facet: >= 70-250 files (target 100-450). Answer facts go into
  ordinary places, NOT the top-level README, next to near-miss distractors (other components' values, superseded
  versions). Docs collections also get `library_docs` (20 / 40 / 80) REAL documents: short FinePDFs-Edu texts
  (600-6000 tokens, ODC-By; `doc_corpus`, fetched by `explore_docs_corpus_local.yaml`) under library-like folders;
  the designer sees two excerpts and must ask >= 1 question answered from them (an extracted needle, `no_task:library`
  otherwise). `exclude_doc_ids` keeps held-out documents out.
- **Questions** (2-3 turns, follow-ups in the same conversation): `message` (no file names), `facts` (1-3 short
  strings a correct answer must contain verbatim: identifier, path, value with unit, version, name, date, amount),
  `evidence` (the files holding them). A path is a valid fact for "where is X configured?".
- **Validation** (sandbox): deterministic (generated twice), >= `min_files`, <= 4 MB / 400 KB per file, UTF-8, safe
  paths; every fact verbatim (case / whitespace normalized) in an evidence file; per question >= 1 fact in <=
  `needle_max_files` (2) files of the whole workspace (`trivial_common_facts` otherwise); no fact / evidence path /
  file name in the message; not answered by the top-level README; weak facts (< 3 chars, bare 1-2 digit numbers,
  yes / no) rejected; capeval held-out file + prompt signatures (`Heldout`).
- **Session**: fs + exec tools, one user turn per question, each verified by `answer.contains` (all facts in the
  reply). **Process checks** on the finished trace (`search_stats` / `process_problems`): a discovery call
  (list_dir / glob / grep, or ls / find / grep / rg / os.walk in bash / python) in the first turn, else
  `no_exploration`; every question's needle facts must have appeared in a tool result (or a read path) of this or an
  earlier turn before the answer, else `answered_without_reading` (a correct answer that was guessed or known is
  rejected); more than `max_calls_per_question` (40) calls in one turn = `search_budget`.
- **Efficiency**: `meta.search` per question: calls, discovery calls, reads, `evidence_read`, results until the needle
  appeared, tool-output characters. `samples` > 1 solves the same design several times and keeps the successful
  sample with the fewest tool calls (then fewest completion tokens); all samples count in the cost
  (`meta.samples`, `meta.selected`). Fleet default `samples: 1` (the probe ran 2 to measure both).

## 4. Probe against the DS test endpoint

Run 2026-12-17 on the workstation through `run_autoexp` (`sessfam_probe_local.yaml`, one launch per family,
`aux.concurrency=3`, so <= 15 requests in flight), teacher = DS-V4.1-Flash test endpoint (`ds41flash_api`, designer
and solver; `ds41flash_api_nothink` = user simulator), local bwrap sandbox, web store = Simple English Wikipedia
built locally (241,787 pages; the MN5 `simplewiki_v1` store is the same build). n = 30 items per family. Outputs:
`output/sessfam_probe/{sess_*/*.jsonl,report.json,samples.md}` (workstation). Tokens: `tokenizer-256k-agent` over
the rendered conversation (system + tools block, user, assistant incl. reasoning and calls, tool results) [V].

**Before the final run** (the probe found these; fixed and committed, earlier records archived in `_old_*`):
- **Designer thinking off.** With thinking, DS spent the whole 24k-token budget on 4 of 4 designs
  (`design_invalid:length`). Off, a design is 2-8k tokens; the sandbox validation + repair turns catch broken code.
- **Repair turns** (2): the failure (stderr, failing tests, check failures, the reference's call log) goes back to
  the designer; 30-50 % of the kept repo / recovery designs needed one.
- **API checks on state only** + `must_mention` strings: the designers' `check(…, transcript)` demanded wording
  their own reference reply did not contain.
- **Planning**: with `tool_choice: none` vLLM drops the tools from the prompt, so the teacher guessed tool names
  (`search_slots`); tools now go natively and a tool-calling reply is dropped. Plan requests must name concrete
  choices and give the confirmation up front (else the teacher refused to plan irreversible steps).
- Tolerant `<file>` parsing (missing `</file>`), web quote matching (ellipsis / punctuation), number-only answer
  tails, and the MCP server started from a relative path (bwrap mounts the workspace at `/workspace`).

| family | attempted | design ok | kept | design yield | solve yield | kept tokens / kept (mean, p50) | kept tokens / attempt | completion tokens / attempt (designer share) | generated / kept |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| sess_data | 30 | 30 | 26 | 1.00 | 0.87 | 14,582 / 12,446 | 12,638 | 9,877 (40 %) | **0.78** |
| sess_repo | 30 | 17 | 14 | 0.57 | 0.82 | 22,755 / 21,784 | 10,619 | 19,609 (66 %) | 1.85 |
| sess_web | 30 | 25 | 10 | 0.83 | 0.40 | 4,478 / 3,311 | 1,493 | 2,940 (16 %) | 1.97 |
| sess_api | 30 | 29 | 15 | 0.97 | 0.52 | 3,357 / 3,391 | 1,678 | 7,476 (75 %) | 4.45 |
| sess_recovery | 30 | 27 | 17 | 0.90 | 0.63 | 5,477 / 4,745 | 3,103 | 9,691 (65 %) | 3.12 |

Drop reasons [V]:
- data: 4 `verify_failed` (wrong answer in a later turn), 1 `user_turns`.
- repo: 11 `solution_failed:base_tests` (the teacher's own tests fail on its code, even after 2 repair turns),
  2 `solution_failed:feature_reference`, 2 `verify_failed`, 1 `repeated_call`.
- web: 12 `verify_failed` (mostly verbose answers: "Moscow (... first mentioned 1147) is older than Helsinki",
  which the strict `short_answer` / single-number checks reject, plus a few wrong numbers), 4
  `trivial_answer_in_question`, 2 `unfinished`, 2 `segment_max_turns`, 1 `no_agreement:answer_not_in_pages`.
- api: 14 `verify_failed` (8 wrong final state, 6 only a `must_mention` string missing), 1 reference failure.
- recovery: by kind kept / attempted: plan_repair 10 / 14, plan_execute 3 / 5, faults (designed) 4 / 8, faults
  (mock) 0 / 1; 9 `verify_failed`, 1 each `no_proposal`, `no_task:no_fault`, reference failures, loops, 1 exception.

**Diversity** [V]: every kept session has a distinct opening (data 26 / 26, repo 14 / 14, web 10 / 10, api 15 / 15,
recovery 17 / 17; also distinct on the first 6 words). API / recovery: 15 / 15 and 17 / 17 distinct tool sets
(14 / 15 services); repo: 52 distinct module files over 17 validated designs; web: 10 distinct seed pages. For
comparison, tranche 1's 3,626 `data_multi` sessions had 23 distinct openings (cool2t_items.md §1). Kept sessions
are long and tool-heavy: data 12.9 tool calls and 3.0 user turns per session (mean), repo 27.1 calls / 2.6 turns,
web 7.0 calls / 2 turns, api 4.7 calls / 5.2 turns.

**Sample** (sess_data, item 368, abridged; full transcripts of every family: `output/sessfam_probe/samples.md`):

```
[user] Hi, I'm really nervous about getting this wrong. I've got the lab stress data from our study (the roster
       plus the replicate runs, and there's a README that explains the cleaning rules). Could you tell me the median
       perceived_stress_score for people in the Lab department ... <answer></answer>
[assistant] list_dir /workspace -> README.md, lab_runs_replicates.tsv, participant_roster.tsv
[assistant] read_file README.md + participant_roster.tsv (two calls in one turn)
[assistant] read_file lab_runs_replicates.tsv  (calibration rows, "TEST RECORD - do not use", hrv > 200 ...)
[assistant] <think> P106 only ... RUN-0014 hrv 223.9 > 200 -> exclude ... median = 19.0 </think> python (verify)
[assistant] <answer>19.0</answer>                                                     verifier numeric: 1.0
[user] Thanks, that helps a lot. Now ... the ratio of the mean salivary cortisol for Field Ops to Editorial ...
[assistant] python ... -> <answer>1.22</answer>                                        verifier numeric: 1.0
```

Caveats: n = 30 per family (a yield of 0.5 has a 95 % interval of about +-0.18); the test endpoint was shared with
another probe and stalled for minutes at times (latency is not measured here); kept tokens include tool results
and system prompts, which are masked in the loss (as for the existing env / pi measurements).

### 4.1 Context-gathering families (`sess_explore_*`), 2026-12-18 -- probe IN PROGRESS

Run: `sessfam_probe_local.yaml aux.tasks=sess_explore_code|sess_explore_docs aux.n=30 aux.concurrency=5
aux.out=output/explore_probe` (samples 2, library corpus = 1,500 local FinePDFs-Edu docs). The DS test endpoint was
down 03:50-04:10 and is very slow under shared load (~4-5 tokens / s per request at 06:30), so no n = 30 numbers yet;
`sessfam_report.py` (`search` block: calls / discovery / reads per question, results until the needle, first-sample
vs selected yield and calls) writes `output/explore_probe/report.json` when the jobs end. What the aborted early runs
showed (each fixed, the probe restarted; older records in `output/explore_probe/_old_*`):
- designs are large and real: 141-544 files per workspace (code 397, docs 144-307 typical);
- `.github/CODEOWNERS` evidence was dropped by the sandbox snapshot (dot files) -> kept now;
- facts that are file names (`status_Q2_2024.md`) -> valid facts;
- a date in 4 of 141 documents failed the flat "<= 2 files" needle rule -> limit max(2, 3 % of the files);
- 2 / 2 solved docs sessions failed the answer check on formatting ("3,150 GBP" vs "3150 GBP") or sentence-long
  facts -> `explore_facts` verifier on normalized tokens, facts <= 8 words;
- 3 docs designs ignored the library-question request after 2 repairs -> optional (`require_library_question`);
- facts drawn at random by generate.py (dates, amounts) -> the repair turn now shows the generated evidence file.
The process checks (`no_exploration`, `answered_without_reading`, `search_budget`) are unit-tested with the fake
teacher only; their real rates come from this probe.

Update at 8 records: **7 / 8 kept** (code 5 / 6, one `design_invalid:length` = the designer hit 16k tokens; docs
2 / 2), 137-452 files, every kept session with both samples kept, 18-27 calls per session (selected).
First records of the restarted run (06:40, after all fixes; NOT the n = 30 result): **4 / 4 kept** (3 code with 249 /
339 / 452 files, 1 docs with 279 files), both samples kept in all 4. Tool calls per session sample 0 vs selected:
27 -> 15, 28 -> 27, 19 -> 18, 12 -> 9; per question 2-14 calls with 0-5 discovery calls (later questions reuse the
first turn's exploration); every needle appeared in a tool result before the answer.

## 5. Scale: expected kept tokens and GPU-h

Plan targets in `cool2t_v1.yaml` (attempted items) x the probe's per-attempt numbers; GPU-h at 423 per 1B
generated tokens (cooldown_2t_plan.md §2.3: 6.3k tok/s per 2-node server, x1.2 prefill) [est.]:

| task | attempted | kept B | generated B | GPU-h | facet space / pool `n` |
|---|---:|---:|---:|---:|---|
| sess_data | 1.5M | 19.0 | 14.8 | 6.3k | ~10^14 / 3M |
| sess_repo | 600k | 6.4 | 11.8 | 5.0k | ~10^11 / 1.5M |
| sess_web | 600k | 0.9 | 1.8 | 0.7k | 240k pages x 500 / 1M |
| sess_api | 800k | 1.3 | 6.0 | 2.5k | ~10^9 / 2M |
| sess_recovery | 1.0M | 3.1 | 9.7 | 4.1k | ~10^10 / 2M |
| **total** | **4.5M** | **30.7** | **44.1** | **18.7k** | |
| sess_explore_code | 400k | [open] | [open] | [open] | >> 10^9 / 1.5M |
| sess_explore_docs | 400k | [open] | [open] | [open] | >> 10^9 / 1.5M |

The explore targets (400k each, weight 1.5) are placeholders until §4.1 ends; a rough [est.] from the sizes seen so
far (designs ~17k completion tokens incl. repairs, sessions of 2-3 questions with 4-8 calls each) is ~2.5-3.5
generated per kept token, ~3-5k GPU-h per 400k attempts.

With the existing B5 pools (~4.7B kept at their targets, cool2t_items.md §7 item 1) B5 reaches ~35.4B of 35.9B. The cost
is higher than the plan assumed for B5 (0.73 generated / kept): 1.44 overall, because designs are generated
(55 % of all completion tokens are the designer's) -> ~1.5 fleet days at 29B / day instead of 0.9. Levers:
- **Design reuse** (implemented for API domains: `sessions_per_design`, other user personas over the same validated
  design; tested with the fake teacher only). At 3 conversations per design the API family would drop from 4.45 to
  ~2.1 generated / kept [est.]. Data tasks could reuse a design with new questions over the same files (not built).
- **Shift volume to data tasks** (cheapest: 0.78) -- the facet space supports far more than 1.5M; the open question
  is how much single-family data B5 should hold (skill balance, a [you] call).
- Web tasks are cheap per attempt but short; a larger store (English Wikipedia) would also lift the page-reuse
  ceiling (600k attempts over 240k Simple English pages = ~2.5 tasks per seed page, different kinds / personas).

Fleet mechanics: the items need no pool build (each server builds its shard: ~5 s for 3M ids); records land in
`<out_root>/sess_*/shards/S<k>/`, export via `tool_traces.py export` (runner `tool`).

## 6. How to run

```bash
# CPU tests (fake teacher, local sandbox)
python -m pytest -q tests/unit/synthgen/test_sessfam.py
# the local web store for the web family (Simple English Wikipedia, ~1 min, 552 MB)
OUT=output/sessfam_probe/web_store WIKI_HF="https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet" \
  bash scripts/posttrain/rl/web/build_store.sh
# probe (workstation, DS test endpoint), one family per launch (or all: the default aux.tasks)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --config-name experiments/korbi/posttrain/sessfam_probe_local \
  --yes 'aux.tasks=sess_data' aux.n=30 aux.concurrency=3 job.name=sessfam_probe_sess_data
# context-gathering families (§3.6): the local library corpus (1,500 short FinePDFs-Edu docs, ~1 min), then the probe
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/explore_docs_corpus_local \
  --yes aux.out=$PWD/output/explore_probe/corpus aux.n=1500 'aux.remote_args='
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --config-name experiments/korbi/posttrain/sessfam_probe_local \
  --yes 'aux.tasks=sess_explore_code sess_explore_docs' aux.n=30 aux.concurrency=3 aux.out=$PWD/output/explore_probe
# the fleet corpus on MN5 (~50k docs, streamed through ssh, resumable; not run yet)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/explore_docs_corpus_local --yes
# one shard of the fleet plan by hand
python scripts/posttrain/traces/synthgen.py plan --plan config/posttrain/synthgen/cool2t_v1.yaml --part S07
```

## 7. Open items

1. **[open] Container check.** The fleet client is `synthgen.py run-task` in the training image (`runner: tool`).
   The native generators so far ran in the autoexp env; whether the image's Python has `compoconf` (and
   `hydra`-free imports of `synthgen.plan`) is NOT checked (MN5 was down). If not: add it to the pylibs on PYTHONPATH,
   or run these tasks with a runner that uses the autoexp env + a sandbox-capable host.
2. **[open] Untested on MN5**: the rlimit + Landlock sandbox backend with teacher code (validation and the API host
   run `python3 -B` in the workspace; the web MCP server is staged into the workspace), and the node-local
   `workspace_root: /tmp/sessfam_ws`. Run a 1-shard smoke (`synthgen.py run-task --plan cool2t_v1.yaml --task
   sess_data.S00 --n 5`) in a pool job before the fleet.
3. **[open] Held-out signatures** are read from the capeval directory on MN5 (`${_vars.capeval}`); the probe ran
   without them (no local copy). The filters are unit-tested (file signature, prompt, URL, names, planning API).
4. **[open] Repo design yield (0.57)**: the teacher's own tests failing on its own code is the main loss even after
   2 repair turns. Options: thinking on for the repo designer only with a larger budget, or relaxing to "the
   reference passes >= 90 % of its tests and the failing ones are dropped from the hidden suite".
5. **[open] Web answer strictness**: 12 / 25 solved sessions failed on verbose answers. A judged equivalence or a
   looser `contains` (more extra tokens) would roughly double the web yield; kept strict for now.
6. **[you] B5 composition / cost**: ~18.7k GPU-h for ~30.7B kept (above the plan's B5 0.9 fleet days); data-heavy
   by cost. Alternative: lower B5's CH share (cooldown_2t_plan.md §6.6).
7. pi harness: the validated data / repo sessions have the `tool_sessions.py` layout, so they could also run
   through `ToolPiGenerator` (a dump step for validated sessions is not built).
8. JS / shell repositories (the task mentioned them) are not built: Python only.
9. **[open] Context-gathering families (§3.6)**: the MN5 library corpus is not fetched yet
   (`explore_docs_corpus_local.yaml`, default target `_items_cool2t/_work/explore_docs/longctx_docs.jsonl`; without
   it `sess_explore_docs` designs collections without library documents and `no_task:library` never fires). The
   capeval held-out set has no document-collection items today; if one is added, pass its document ids as
   `exclude_doc_ids`. `samples: 1` in the fleet (the probe measured 2); raising it buys shorter searches at the cost
   of a full extra solve.
10. **Student takeover** ([student_takeover.md](student_takeover.md)): every family can be wrapped by
    `TakeoverGenerator` (our model as the assistant in pass 1, the teacher continues from its first error in
    pass 2; design and user simulator memoized). Detectors per step: invalid call / schema, tool error (off for
    recovery's injected faults), repeated call, format, length, segment verifier. Plan `takeover_v1.yaml`.

