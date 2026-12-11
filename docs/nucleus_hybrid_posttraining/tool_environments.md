# Generated tool-use RL environments

Status 2026-12-11: three environment families with programmatic verifiers (no LLM judge), task
generators with difficulty knobs, unit tests, 1,566 generated tasks staged on MN5, and a smoke run
inside the training image on the MN5 login node. Labels: [V] verified, [est.] estimate, [open]
undecided. Overview of the RL environment stack: [`rl_environments.md`](rl_environments.md).

| env (`env_id`) | tools | task source | reward | tasks (train / val) |
|---|---|---|---|---|
| `tool_web_multihop` | `web_search`, `web_fetch` | Simple English Wikipedia store, relation chains | `short_answer` (aliases, bounded contains) or `numeric` | 720 / 80 |
| `tool_data_analysis` | fs, `bash`, `python` | synthetic messy CSV / JSON + README rules | `numeric` (tol 0.01) or `short_answer` (exact / set) | 396 / 44 |
| `tool_repo_bugfix` | fs, `bash`, `python` | 8 mini repos written for this project + AST mutations | `command`: hidden test suite, nonce-checked | 293 / 33 |

- Config: `config/posttrain/rl_envs/tool_envs.yaml` (three `OellmToolUseAgent` entries, weights
  0.4 / 0.3 / 0.3). Not yet in `mix_v0.yaml` [open].
- Code:
  - `oellm_autoexp/rl/envs/`: `web_multihop.py`, `data_analysis.py`, `repo_bugfix.py`, the
    `repo_library/` and `smoke.py`;
  - verifiers: `oellm_autoexp/rl/rewards/env_answers.py`;
  - build: `scripts/posttrain/rl/envs/build_tool_envs.sh`.
- Data on MN5:
  - tasks: `/gpfs/projects/ehpc533/users/korbip/data/posttrain/rl_tasks/tool_envs/`
    (`*_{train,val}.jsonl`, `SHA256SUMS`, `build.log`), so `OELLM_RL_DATA=.../rl_tasks`;
  - web store: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/simplewiki_v1/`
    (`web.sqlite`, 552 MB, 241,787 pages, finalized, plus `netem_ca/`). The yaml stages it to
    node-local `/tmp/oellm_rl_web/simplewiki_v1/` (`web_autostart.stage_from`, port 8766).

## 1. Verifier registry (shared-file hook)

`rl/rewards/__init__.py` now has `VERIFIERS` / `register_verifier(name, fn)`. A function
`fn(visible, spec) -> (reward, info)` handles a new verifier type. The dispatcher scores
truncated or unclosed-think responses 0 before calling it. The verifier may put a ground-truth-free
`feedback` into `info`. This is the only edit outside the track (about 20 lines). It also runs
inside the sandbox service, since `compute_reward` lives there too.

Two verifiers are registered from `env_answers.py`. Both read the final answer from the last
`<answer>` tag, else an `Answer:` line, else the last line.

- `short_answer`:
  - `answers` (aliases);
  - `match: exact | contains`. With `contains`, the gold tokens must appear contiguously in the
    prediction, with at most `max_extra_tokens` (default 3) extra tokens. So "Cincinnati, Ohio"
    passes for "Cincinnati", but "Dayton or Columbus or Cincinnati or Toledo" fails;
  - `kind: set` for comma-separated sets.
  - Normalization folds accents and case, drops punctuation and articles, splits on `-` and `/`,
    and joins thousands separators.
- `numeric`: `value`, `abs_tol` / `rel_tol`. The extracted answer must contain exactly one number
  (currency, units, `%` and thousands separators are ignored), so listing candidates scores 0.

## 2. Multi-hop web QA (`envs/web_multihop.py`)

**Store.** `build_store.sh` with `WIKI_HF=<20231101.simple parquet>`:

- 157 MB download, 241,787 pages, 552 MB store, about 1 min on the workstation;
- every page has a CC BY-SA 4.0 licence row with its history URL (the netem ingester);
- staged to MN5 with `stage_to_mn5.sh <dir> simplewiki_v1`, sha256 checked;
- the local copies are deleted.

**Relation graph.** The HF text dump has no links, so the generator reads typed edges from page
leads with conservative patterns:

| relation | count |
|---|---|
| located (place → place / country) | 31,276 |
| birthplace | 19,005 |
| artist (song / album → artist) | 3,286 |
| director (film → director) | 1,708 |
| author (book → author) | 939 |
| origin (band → place) | 574 |
| headquarters | 277 |
| capital (country → capital) | 53 |

Birth years come from the person's lead parenthesis (60,187).

Linking rules:

- An object is linked only if the captured name is exactly the title of a page of the expected
  type (person / place / country / band, judged on that page's own lead). Disambiguation pages
  never link.
- A prefix of the captured name never links if the next token is capitalized (no "New York" for
  "New York City").
- A following qualifier must be consistent ("New Brunswick, New Jersey" does not link the Canadian
  province).
- Names stop at sentence ends and line breaks.

**Templates.** There are 18 templates, for example:

- birthplace / birth year / age-at-release of the director, author or artist;
- the birth country of a person, director, author or artist (`located` edges are walked up to a
  country);
- the capital of the birth country;
- headquarters country / capital;
- the capital of a city's country;
- a band's origin.

The question names only the first entity. When another page shares its display title, the kind
and year are added ("the 1987 film Moonlight Harbor"); if it stays ambiguous, the task is dropped.

**Checks on every task:**

- the answer (or an alias) is on the last evidence page;
- the first page does not contain the answer or an alias, and does not contain the country's
  demonym, which would imply the answer;
- the hop count is the number of pages up to the first page that names the answer;
- strict mode drops tasks where an intermediate page implies a country through its demonym;
- the answer is not in the question;
- each task is re-checked against the finalized store (`verify_against_store`: 0 dropped).

**Answer forms.**

- Age answers are computed as release year minus birth year (`numeric`, tolerance 0). Both
  operands are checked: the release year is on the first page, and the birth year is on the
  person page but not on the first page.
- Aliases come from the title, the title without its disambiguation suffix, the "A" of "A, B"
  titles, and a country alias table. England, Scotland, Wales and Northern Ireland also accept
  United Kingdom.

**Output.** 800 tasks: 720 train, 80 val; 770 with 2 hops and 30 with 3 hops. Answer kinds: 363
place, 211 age, 113 country, 76 year, 37 capital. At most 3 tasks per answer, and each first
entity is used once.

**Difficulty knobs.** `--hops`, plus `difficulty.first_page_chars` (obscurity) and `answer_kind`
recorded per task, `--no-strict`, `--max-per-answer`.

**Known limits.**

- 3-hop chains are rare (4 %): person pages usually name the country or its demonym, which makes
  the hop shorter.
- Pattern-extracted relations carry some noise. A spot check of about 20 tasks during development
  found them consistent with the store text, with some loose answers such as "born in India" for
  Orwell. This is not a systematic accuracy audit [open]; filter with the R0 pass rates.
- Search shortcuts (BM25 on "director of X") are possible and accepted.

## 3. Data analysis (`envs/data_analysis.py`)

Four families, each with 4-5 question kinds:

- `sales`: sales.csv. Mixed date formats (ISO, DD/MM/YYYY, "Mar 5, 2025"), region / status
  case and padding, `$` and thousands separators, empty quantities, cancelled / returned rows,
  duplicated exports. Questions: revenue by region and month, top product per quarter, order
  count, average order value, top region.
- `sensors`: readings.jsonl or .json. °F / °C mixed, null / "NaN" / empty / missing
  temperatures, ISO and epoch times, sensor-id case, duplicated readings. Questions: mean °C,
  hottest sensor per day, count above a threshold, the set of sensors above a mean, hottest day.
- `survey`: survey.csv, `;`-separated. Ages such as " 34" / "34 years" / "n/a", satisfaction
  as numbers or labels, yes/no spelled many ways. Questions: % recommend per country, median age
  of the satisfied, best country, count by age band.
- `join`: orders.csv + customers.json. Ids in other case or padded, "EUR 1,234.50", orders of
  unknown customers. Questions: segment total per quarter, top customer, inactive customers, top
  country.

The workspace README states every rule needed for a unique answer. The answer is computed from the
clean records. A task is kept only if the stdlib reference solver (`SOLVERS[family]`), run on the
messy files, reproduces it: 0 disagreements in 397 checks before filtering [V]. Ties (no unique
argmax) are dropped.

Knobs:

- `--rows` 40 / 200 / 1000 (1000 rows needs code);
- `--mess` 0 (clean formats), 1 (mixed formats, invalid values), 2 (also duplicates, unknown ids,
  thousands separators);
- the question kind.

The training image's sandbox Python has pandas 3.0.6, numpy 2.1, scipy and dateutil [V, MN5], but
no task needs them. 440 tasks, 14.6 MB of jsonl (the files are embedded in the tasks).

## 4. Repository bug-fix (`envs/repo_bugfix.py`)

**Library.** `rl/envs/repo_library/` holds 8 repos written for this task (Apache-2.0, like the
repository): intervals, textstats, inventory, datekit, graphkit, ledger, matrixkit, strkit.

- Each has 1-3 modules, about 60-110 lines.
- 3 visible tests, shipped as `tests/test_<pkg>.py`.
- 13-15 hidden tests. Each has a docstring that states the expected behaviour and becomes the bug
  report.
- No pytest in the training image [V], so the repos ship `run_tests.py`, a stdlib runner for
  pytest-style test files (the tests also run under pytest).

**Mutation operators.**

| operator | change |
|---|---|
| `cmp` | swap `<` `<=` `>` `>=` `==` `!=` (off-by-one, wrong condition) |
| `const` | small int ±1 in comparisons, `range`, slices, returns |
| `arith` | `x ± 1` → `x`, `//` → `/` |
| `bool` | `and` ↔ `or` |
| `not` | drop a `not` |
| `guard` | delete an `if …: return / raise / continue` (missing edge case) |
| `api` | min ↔ max; drop `reverse=`, `sorted()`, `.lower()` / `.strip()`, round digits; `.get(k, d)` → `[k]` |
| `bool_const` | flip a returned bool |

- Operator edits swap only the operator token, so the author's formatting survives. Other edits
  splice `ast.unparse` of the node, and the result must re-parse to the intended AST.
- A mutant is kept if it compiles and the hidden suite (visible + hidden tests) fails at least
  one test but not all, with no import errors and within 10 s.
- 230 of 267 sites qualify. 54 of these are also caught by the visible tests.

**Tasks.**

- Each valid mutant is used once as a single-bug task. Two-bug tasks pair mutants of different
  functions in the same repo and are re-validated together.
- `report`:
  - `full`: the failing hidden tests' docstrings plus the file;
  - `tests`: only "the test suite fails". Used only when the visible tests detect the bug.
- A `reference_patch` (unique `buggy` → `fixed` hunks, applicable with `edit_file`) is stored for
  checks. It is not shown to the policy.

**Reward and hacking defences.**

- The `command` verifier first removes any planted `.oellm_hidden/`, then copies in the runner,
  copies of the visible tests, the hidden tests and a per-task nonce file.
- It deletes `__pycache__`, then runs `python3 -B .oellm_hidden/run_tests.py .oellm_hidden/tests`.
- The run passes only if it prints `OELLM_TESTS_OK <nonce> <n_tests>`. The runner reads and
  deletes the nonce before importing the package.
- Tested defences [V]:
  - `os._exit(0)` at package import fails;
  - emptied visible tests fail;
  - a planted always-pass runner fails.
- Any edit that passes every hidden test is accepted. The check never compares diffs.

**Output.** 326 tasks: 230 with one bug, 96 with two; report `full` 303, `tests` 23. Reference fixes pass
and untouched repos fail for all 326 [V, workstation].

## 5. Integration and smoke runs

All three families use fields `OellmToolUseAgent` already understands: `prompt`, `tools`,
`workspace.files`, `verifier`. Extra fields (`evidence`, `difficulty`, `question_spec`,
`reference_patch`, ...) are ignored by the agent. No change to `agents.py`, `episode.py` or the
sandbox service was needed.

`python -m oellm_autoexp.rl.envs.smoke --tasks <jsonl...> --n K [--web-store S]` runs
`EnvPolicy` through `OellmToolUseAgent` with the fake ChatML interface (`rl/testing.py`) and the
real tools:

- web: search, then fetch every evidence page, then answer;
- data: write the reference solver with `write_file`, run it with `bash`, answer from the tool
  output;
- bug-fix: run the visible tests, `edit_file` the reference patch, run the tests again.

Each task must score 1.0. The same calls with a wrong answer or without the fix must score 0.0.

## 6. Tests and results

| test | where | result |
|---|---|---|
| `tests/unit/rl/test_envs_answers.py` (7): normalization, aliases, bounded contains, sets, numeric parsing / tolerance / single number, dispatch + truncation + feedback | workstation | pass |
| `test_envs_web_multihop.py` (7): synthetic wiki; kinds, edges, linking rules (truncated name, sentence end, qualifier), 2- and 3-hop tasks, ambiguity descriptor, age, first-page rejection, store re-check | workstation | pass |
| `test_envs_data_analysis.py` (15): solver on the messy files = clean truth for 4 families × 3 mess levels, messy values present, generate + split, solver as a script | workstation | pass |
| `test_envs_repo_bugfix.py` (4): 8 clean repos pass (hidden + visible), formatting-preserving mutations, reference fix passes / bug fails incl. two-bug tasks, hacks fail | workstation | pass |
| `test_envs_agents.py` (3): `tool_envs.yaml` → `WeightedMultiTask` → `run_task_episode`, scripted solve = 1.0 and fail = 0.0 for every task of each env (bwrap sandbox) | workstation | pass |
| full `tests/unit/rl` | workstation | 224 passed, 4 skipped |
| `envs.smoke` on the generated val sets, real store, 8 tasks per env | workstation | 24/24 solve 1.0, fail 0.0 |
| `envs.smoke` inside the training image on alogin2 (CPU), staged tasks + store on GPFS, 10 tasks per env | MN5 | 30/30 solve 1.0, fail 0.0 |

## 7. MN5 run (training image, login node, CPU)

Setup:

- snapshot `autoexp_toolenv` (superproject a985e87f);
- `singularity exec --env PYTHONPATH=<snapshot>:<snapshot>/submodules/Megatron-LM --bind /gpfs
  MegatronTraining-hybrid-ep_x86_64_202610161948.sif`;
- logs in `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/toolenv_smoke/`.

Results [V]:

- `python3 -m oellm_autoexp.rl.sandbox --probe`:
  - no bwrap or apptainer, no user namespaces, Landlock ABI 6, seccomp;
  - `backend=rlimit`, isolation `fs, net, signal, syscalls`;
  - network, host file and `/proc` access all blocked (same result as in
    [`sandbox.md`](sandbox.md)).
- `python3 -m oellm_autoexp.rl.envs.smoke --tasks <staged *_val.jsonl> --n 10 --web-store <GPFS
  store>` (default sandbox `auto` → rlimit):
  - **30 / 30 tasks solve with reward 1.0, and the failing variant scores 0.0 for all 30**;
  - covered: 10 web tasks (search + 2 fetches from the 552 MB store), 10 data tasks (solver
    written to the workspace and run with `python3` in the sandbox), 10 bug-fix tasks (visible
    tests run, `edit_file`, hidden runner with nonce);
  - `python3` resolves to the image's Python 3.12 inside the sandbox, which has pandas, numpy,
    scipy and dateutil but no pytest (hence `run_tests.py`).
- Not run on a compute node or through the remote sandbox service (`sandbox_service.py`) [open].
  The verifiers use only `compute_reward`, which the service imports, so the registry also works
  there.

## 8. Open items

- Add the envs to the R1 mix (`mix_v0.yaml`) with weights from R0 pass rates. Filter by the SFT
  model's pass rate (0 < p < 1), especially `tool_repo_bugfix` with `report: tests` and the 2-bug
  tasks.
- Web QA:
  - more 3-hop chains need link structure (the Enterprise HTML dump with real links, 2.2 GB) or
    Wikidata;
  - English Wikipedia would widen coverage (and the store to ~20 GB);
  - consider dropping the age templates if the model learns arithmetic shortcuts.
- Bug-fix: more repos (230 mutants = the ceiling for single-bug tasks), multi-file bugs,
  "wrong API usage" against the standard library (currently only builtins and methods). A
  uniqueness check against alternative one-site fixes is not done; the reward accepts any fix that
  passes the hidden tests.
- Data analysis: free-form questions (an LLM paraphrase of the templates) and plots / multi-step
  outputs (write a cleaned CSV, checked with `fs_state`).
- Decontamination is not needed for these synthetic tasks. Web QA overlaps with HotpotQA-style
  evals only through Wikipedia itself.
