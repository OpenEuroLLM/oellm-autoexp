# Post-training datasets: licences, MN5 copies, instruction-following checkers

Status 2026-12-11. Data for the single training phase (chat / SFT documents with loss masks inside the
anneal, [`single_phase_anneal.md`](single_phase_anneal.md)) and for RL (task jsonl,
[`rl_environments.md`](rl_environments.md)).

- Registry: `config/posttrain/datasets/registry_v0.yaml` (60 entries).
- Pipeline: `scripts/posttrain/data/posttrain_data.py`.
- Identity templates: `scripts/posttrain/data/make_identity.py`.
- Official IF checkers: `oellm_autoexp/rl/rewards/ifeval_official/` (vendored), wired up in `rl/rewards/instruction.py`.
- MN5 root: `/gpfs/projects/ehpc533/users/korbip/data/posttrain/`.

## 1. Licence rules

The decision per dataset follows `docs/aiact/copyright_policy.md` §4: the model has to be releasable under
a FOSS licence with no field-of-use limits. Each dataset was checked twice: its own licence, and the
provenance of its prompts and responses.

| decision | meaning | built in v0 |
|---|---|---|
| `ok` | permissive licence, clean provenance | yes |
| `ok_attribution` | attribution licence (CC-BY, ODC-BY, Apache NOTICE, CC-BY-SA). Keep the registry entry and cite it in the model card / training-content summary | yes |
| `needs_legal` | licence or generator terms unclear | no |
| `exclude` | non-commercial, no redistribution, restrictive model-output terms, or benchmark-derived | no |
| `eval_only` | an evaluation set: never trained on, and it is in the decontamination refs | no |

**Generator rule.** A response or prompt written by a model inherits that model's terms. The table below
shows which generators each rule allows.

| allowed generators | excluded generators |
|---|---|
| DeepSeek-R1 / R1-0528 / V3-0324 (MIT) | OpenAI (GPT-3.5/4/4o/4.1: ToS "must not develop competing models") → `needs_legal` |
| Qwen3 family, QwQ-32B, Qwen2.5-14B/32B (Apache-2.0) | Anthropic |
| Mixtral / Mistral (Apache-2.0) | Gemma (the terms count distillation as a Model Derivative) |
| Inkling 2 Small (Apache-2.0 + a Model Acceptable Use Policy; no output clause) → `ok_attribution`; rows stay labelled as model-generated, no harmful completions from it (`teacher_inkling2small.md` §2) | |
| Mistral 5 Flash Preview: **NOT USED** since 2026-12-18 (user decision, licence: MaaS / > US$1B clause on the model and its derivative works; `teacher_mistral5flash.md` §2) | |
| Llama only as a filter or judge, never as trained text | Llama 3.x (outputs force "Llama" into the model name) |
| | DeepSeek-V2 "DeepSeek License" (RAIL-style use restrictions pass on to derivatives) |
| | MiniMax (non-commercial) |

**Prompt provenance.** Most strong math and code sets take their problems from contest and forum sites
(AoPS, Codeforces, AtCoder, olympiads).
- These datasets are CC-BY or Apache. We use them for training (TDM) and flag them `P-contest` in the
  registry.
- We do not redistribute our derived files without a legal check.
- Sites with explicitly proprietary terms are filtered out where a per-row source column exists: LeetCode,
  GeeksforGeeks, HackerRank, HackerEarth, CodeWars (`taco_verified`).

**Evaluation sets.** They are never trained on. Overlap is removed by decontamination (§3).

## 2. Licence table (the candidates of the task)

Facts come from the HF cards and metadata at the pinned revision (read 2026-12-11). Full fields
(revision, evidence URL, generators, provenance, filters) are in the registry.

### RL task sets

| dataset | licence | prompts / answers | decision |
|---|---|---|---|
| DAPO-Math-17k | Apache-2.0 (YAML only, empty card) | AoPS / competition, integer answers | ok_attribution, P-contest |
| Big-Math-RL-Verified | Apache-2.0, **gated** (403 for us) | Orca-Math (GPT-4-Turbo), cn_k12, AoPS, MATH, Omni-MATH, reformulated (generator unnamed) | ok_attribution, not built: accept the gate, then drop orca_math and reformulated |
| DeepScaleR-Preview | MIT | AIME 1984–2023, AMC, Omni-MATH, STILL; official solutions | ok_attribution, P-contest |
| Skywork-OR1-RL-Data | **no licence** | NuminaMath, DeepScaleR, STILL, … | needs_legal |
| OpenR1-Math-220k | Apache-2.0 | NuminaMath problems + DeepSeek-R1 traces (Llama-3.3 judge only) | ok_attribution; not built (problems = NuminaMath) |
| NuminaMath-1.5 | Apache-2.0 | olympiads / AoPS / cn_k12 / exams. Dropped sources: synthetic_math, orca_math (GPT-4-Turbo), metamath (GPT-3.5) | ok_attribution, P-contest |
| AceReason-Math | CC-BY-4.0 | filtered NuminaMath + DeepScaleR | ok_attribution |
| Nemotron-RL-math-OpenMathReasoning | CC-BY-4.0 | AoPS | ok_attribution, P-contest |
| GSM8K (train) / MATH (train) | MIT | human-written / competition; test splits are evals | ok / ok_attribution |
| KodCode-V1, KodCode-Light-RL-10K | **CC-BY-NC-4.0** | GPT-4o solutions + tests, LeetCode-derived | exclude |
| BAAI/TACO | Apache-2.0 over MIT / CC-BY / "unknown" (HackerRank) content | judge sites; test split = benchmark | eval_only (test); train via TACO-verified + site filter |
| TACO-verified | MIT (over TACO) | as TACO. Kept: Codeforces / AtCoder / CodeChef / Aizu / Kattis | ok_attribution, P-contest |
| APPS | MIT (GitHub), empty card field | benchmark; train problems are inside TACO | eval_only |
| code_contests, open-r1/codeforces | CC-BY-4.0 (codeforces: YAML CC-BY vs prose ODC-By) | judge sites | ok_attribution; not built (inside Nemotron-RL-cc); test splits are evals |
| Nemotron-RL-coding-competitive_coding | CC-BY-SA (YAML) vs CC-BY (prose): treated as CC-BY-SA | code_contests + codeforces with unit tests | ok_attribution, share-alike |
| Tulu-3 RLVR-IFeval | ODC-BY, repo ships the Llama 2 licence + ImpACT-LR | Tulu-2 SFT prompts (ShareGPT / GPT-4-Alpaca era) | needs_legal |
| IF_multi_constraints_upto5 (IFTrain) | ODC-BY; card: "includes output data generated from third party models" | programmatic IFEval + IFTrain constraints on Tulu-3.9 prompts. Kept by key prefix: Aya, WildChat, NuminaMath-TIR problems, OASST1, TableGPT. Dropped: evol_codealpaca, personahub (GPT-4o), wildjailbreak / wildguardmix (GPT-4), open_math_2 (Llama-3.1-405B), no_robots (NC), FLAN (mixed) | ok_attribution (filtered) |
| Nemotron-RL-instruction_following | ODC-BY | WildChat-1M prompts + programmatic constraints | ok_attribution |
| Dolci-RL-Zero-IF | ODC-BY | persona prompts, generator unnamed | needs_legal |
| AceReason-1.1-SFT | CC-BY-4.0 | R1 responses; questions include Evol-Instruct (GPT) and LeetCode | needs_legal |
| PrimeIntellect verifiable-coding-problems | no licence | – | needs_legal |

### Chat / SFT (the anneal's masked chat group)

| dataset | licence | generators / prompts | decision |
|---|---|---|---|
| Dolci-Instruct-SFT (the local parquet: `~/.cache/huggingface/hub/datasets--allenai--Dolci-Instruct-SFT`) | ODC-BY | GPT-4.1 for WildChat; the card filtered "within the Azure API"; per-subset generators not documented | needs_legal (OpenAI outputs). Its human subsets come from the originals instead |
| Dolci-Think-SFT-7B / 32B | ODC-BY | DeepSeek-R1 / R1-0528 traces on Tulu-3 prompts: WildChat, OASST, Aya, TableGPT (clean); CoCoNot / WildGuardMix / WildJailbreak prompts (GPT-4) | ok_attribution for the clean subsets; **v1 candidate** (36 GB, needs a per-row filter) |
| Tulu-3 SFT mixture | ODC-BY + NC parts | No Robots (NC), WildChat GPT-4, GPT-4o personas | exclude |
| smoltalk2 | per subset (Apache for the new ones) | Kept: Aya + Qwen3-32B, Table-GPT + Qwen3-32B, s1K-1.1 (R1). Excluded: magpie-ultra / everyday / multilingual8 / systemchats (Llama-3.1 Magpie prompts), OpenHermes-2.5 (GPT-4), LongAlign (Claude-written instructions), Multi-Turn IF and Tulu personas (GPT-4o), xlam traces (DeepSeek-V2 half), hermes FC (generator unnamed), smolagents traces (DeepSeek-V3-0324, clean, but single-quoted inline tool calls our normalizer does not parse yet) | ok_attribution (3 subsets) |
| OpenThoughts3-1.2M | Apache-2.0 | QwQ-32B traces; questions from StackExchange (CC-BY-SA), OpenCodeReasoning, OpenMathReasoning, … Dropped: `ai2-adapt-dev/openmath-2-math` (Llama-3.1-405B questions) | ok_attribution, P-contest, share-alike |
| Nemotron-Post-Training v1 | CC-BY-4.0 | DeepSeek-R1-0528 + Qwen3-235B-A22B only. Chat split: LMSYS-Chat-1M prompts (shipped empty) → needs_legal | ok_attribution: math / code / stem / tool |
| Nemotron-Post-Training v2 | CC-BY-4.0, **gated**; card: a model trained on it "may trigger" the Qwen + DeepSeek licence agreements | R1-0528, Qwen2.5-14B/32B, Qwen3-30B/235B (all MIT / Apache: the clause looks like boilerplate) | needs_legal; it is the multilingual (de / fr / es / it / ja) candidate |
| Llama-Nemotron-Post-Training | CC-BY-4.0 + Llama 3.1/3.3 flow-through | Llama-3.x outputs | exclude |
| OpenMathReasoning / OpenCodeReasoning | CC-BY-4.0 | R1 / QwQ-32B (Qwen2.5-32B preprocessing); OCR has LeetCode / GfG / HackerRank rows (per-row source) | ok_attribution; not built (Nemotron v1 math / code covers v0) |
| EuroBlocks-SFT-Synthetic-1124 | none at repo level | Llama-3.1-70B/405B, Hermes (Llama) | exclude |
| EuroBlocks-SFT-2512 | **no licence, no provenance** | – | needs_legal (ask the EuroLLM team) |
| Aya dataset | Apache-2.0 | 100 % human, 65 languages | ok_attribution |
| OASST2 | Apache-2.0 | human volunteers (best-ranked path per tree) | ok_attribution |
| No Robots | CC-BY-NC-4.0 | human | exclude |
| xLAM function-calling-60k | CC-BY-4.0, **gated** (acknowledge + cite) | ids < 33659 DeepSeek-V2-Chat (excluded), ids ≥ 33659 Mixtral-8x22B | ok_attribution for the Mixtral half; not built: accept the gate, then `build: true` |
| APIGen-MT-5k | CC-BY-NC-4.0 + "must not compete with OpenAI" | GPT-4o, DeepSeek-V3 | exclude |
| ToolACE | Apache-2.0 | generator unnamed | needs_legal |
| Hermes function-calling v1 | Apache-2.0 | generator unnamed; glaive subset | needs_legal |

### Identity / safety

| dataset | licence | note | decision |
|---|---|---|---|
| identity_v0 (ours) | own | templates (§4) | ok |
| Aegis-AI-Content-Safety 2.0 | CC-BY-4.0 | prompts from HH-RLHF red-team (MIT) with **human** prompt labels. Responses unused: Mistral-7B completions; `refusals_train.json` is Gemma-2-27B output | ok_attribution as a **prompt pool** (train split) |
| Dolci-Think-SFT safety subsets | ODC-BY | CoCoNot / WildGuardMix / WildJailbreak prompts (GPT-4/3.5) + R1 refusal / compliance traces | needs_legal: the most usable refusal + over-refusal SFT set we found |
| WildGuardMix / WildJailbreak | ODC-BY, gated | GPT-4 prompts / labels / responses; test / eval splits are benchmarks | exclude |
| CoCoNot | card says both ODC-BY and ImpACT-LR | GPT-4 responses; test splits are evals | exclude |
| XSTest, OR-Bench (incl. 80k) | CC-BY-4.0 | over-refusal benchmarks | eval_only |
| BeaverTails, PKU-SafeRLHF | CC-BY-NC-4.0 | – | exclude |
| Anthropic hh-rlhf | MIT | card: "not meant for supervised training of dialogue agents"; its red-team prompts reach us via Aegis | exclude |
| Nemotron-Safety-Guard v3 | CC-BY-4.0 | multilingual Aegis adaptations; generators unnamed | needs_legal |

## 3. Pipeline

```
D="python scripts/posttrain/data/posttrain_data.py"
W=downloads/posttrain_stream                       # gitignored, on the 116 GB overlay disk
$D list                                            # registry table
$D refs-index --refs $W/refs/posttrain_refs_v6sub_notoolathlon.jsonl.gz --out $W/refs/index2.pkl
$D build --work $W --index $W/refs/index2.pkl --only <names>     # default: every ok / ok_attribution entry
$D ship --work $W [--delete-local]                 # rsync to MN5 + size check
python scripts/posttrain/anneal/build_chat_mask_data.py --input $W/out/chat_sft/<name>.jsonl.gz \
    --out-dir $W/masked/<name> --tokenizer ~/.cache/oellm/tokenizers/tokenizer-256k-agent --workers 12
```

- **Streaming.**
  - `hf_hub_download` fetches one file at the pinned revision.
  - Its rows are converted and the file is deleted.
  - `max_files` takes the first N shards of the huge sets (Nemotron v1, OpenThoughts3).
  - The workstation never holds more than one shard plus the outputs.
- **Conversion.**
  - RL rows go through the traces adapters (`oellm_autoexp/traces/sources.py`: math / code / ifeval).
  - Registry options:
    - `literal_fields` decodes Python-literal columns;
    - `prompt_strip` removes DAPO's "Answer:" instructions (our `\boxed{}` suffix replaces them);
    - `where` / `where_ci` / `where_prefix` / `min_id` are the filters of §2.
  - IF sets keep the official instruction ids (`options.official`, §5).
  - Chat rows go through `build_sft_jsonl.to_conversation`. OASST2 trees become best-ranked paths.
    Rows with an empty user turn are dropped (Nemotron rows whose prompt is shipped empty).
- **Dedup.** An exact normalized key across all sources, in registry order:
  - RL: the prompt;
  - chat: the first two user turns + the first answer.
- **Decontamination.** In process, with `oellm_autoexp/traces/decontam.py`'s rule: word 13-grams on the
  scanner's canonical form; drop if the longest matching run is ≥ 25 words or ≥ 50 % of the n-grams match.
  Prompt-side turns and the answer are matched separately.
  - **References** are a subset of the FLAG `refs_v6` (`flag_decon_v6/refs/refs_v6.jsonl.gz`). The 42
    sources with > 120k segments are left out (OpenSubtitles, flores, the big translated
    HellaSwag / MMLU copies, PolygloToxicity, Multi-SWE-bench, …), except `cais/mmlu` and `code_contests`.
    Segments ≥ 8000 characters are also left out (OneRuler haystacks).
  - **Toolathlon is left out too**: its task workspaces contain whole public datasets. With it, 3357 of
    7500 MATH-train problems were dropped as "Toolathlon".
  - **Size:** 2.44M segments (subset on MN5: `data/posttrain/decon_refs/`), 101M n-grams, 447 benchmarks.
  - **Positive control:** 15 planted reference texts each from GPQA, MMLU, IFEval, MBPP, LiveCodeBench,
    GSM8K, AIME, HumanEval, IFBench, WildGuardMix and Multi-IF are caught at **recall 0.994 (164 / 165)**.
  - Dropped rows go to `<name>.decon_dropped.jsonl.gz` with the matched benchmark.

## 4. Identity block

`make_identity.py` builds 274 conversations:
- question paraphrases × answer templates in 8 languages (en de fr es it nl pl pt);
- multi-turn variants;
- 12 operator-persona rows: a system prompt that names another assistant wins.

The facts are deliberately conservative: name, creator, cutoff, multilingual, text-only, no browsing or
memory unless tools are given, may make mistakes, no parameter counts, no licence claims. They are
placeholders, so the raw file must be rendered before tokenizing:

```
python scripts/posttrain/data/make_identity.py --render identity_v0.jsonl --model-name "<NAME>" \
    --creator OpenEuroLLM --cutoff "<month year>" --out identity_rendered.jsonl
```

Every row carries `meta.needs_teacher_rewrite: true`. A teacher (GLM-5.3 / Kimi, the allowed ones) should
paraphrase the rows once a name is fixed. A native speaker should check the non-English templates.

## 5. Instruction-following checkers

The official checker code is vendored unchanged in `oellm_autoexp/rl/rewards/ifeval_official/` (Apache-2.0;
`LICENSE` and `NOTICE` there; only the imports were edited: lazy optional deps, no `nltk.download`).

| suite | source | ids |
|---|---|---|
| `ifevalg` | open-instruct `open_instruct/IFEvalG` @2fb477bc: Google IFEval (Zhou et al. 2023) + IFTrain (Pyatkin et al. 2025, arXiv:2507.02833) | 54 (25 + 29) |
| `ifbench` | allenai/IFBench @36e538d6 `ifbench/instructions.py`: the IFBench OOD constraints | 58 |
| `rlvr` | open-instruct `if_functions.py` (RLVR-IFeval `func_name` ground truth) | 25 |

**Constraint spec.** A constraint is written as
`{"type": "official", "suite": ..., "id": "<instruction id>", "kwargs": {...}}`.
- `instruction.constraints_from_ground_truth(gt)` parses every ground-truth wrapping the IF sets use:
  - the IF_multi Python literal;
  - the Dolci JSON-in-list form;
  - the Nemotron `instruction_id_list` + `kwargs` columns;
  - RLVR `func_name`.
- Nemotron writes `["word"]` for `count:count_increment_word` keywords; these one-element lists are
  unwrapped.

**Checking.** `ifeval_official.check()` follows the official graders step by step: the open-instruct
`IFEvalVerifier` and IFBench `test_instruction_following_strict`. It instantiates the class with the id,
drops None kwargs, calls `build_description(**kwargs)` (and re-builds with `prompt=` when the instruction
takes the prompt), then `check_following` on a non-empty response.
- Missing kwargs are drawn by `build_description` with a seeded RNG, so the result is deterministic.
- `traces/sources.adapt_ifeval` got an opt-in `options: {official: true}` (a shared file, 13 lines; the
  default is unchanged).
- Reward mode for our IF tasks: `all` (strict). open-instruct trains with the mean over constraints;
  `mode: mean` gives that.

**Official semantics are kept, quirks included.** For example, `keywords:palindrome` counts a one-letter
word ("A") as a palindrome, and `first_word:first_word_answer` compares the first whitespace token
punctuation included. Fixing these would make our reward differ from the datasets' and the evals'
definitions. They are listed in the tests as reward-hacking risks.

**IFBench is an evaluation.** The 58 IFBench checkers are there to score IFBench in-house and to read
IFBench-style data. Training RL on IFBench constraint types makes the IFBench number in-distribution. The
v0 RL IF tasks use IFEval + IFTrain ids only (IF_multi, Nemotron-RL-IF).

**Dependencies.** nltk (+ punkt, punkt_tab, stopwords, averaged_perceptron_tagger_eng), langdetect, emoji
and syllapy are imported lazily.
- On MN5 they live in `/gpfs/projects/ehpc533/users/korbip/hybrid_v019/posttrain_ifdeps`:
  `PYTHONPATH=$D/pylibs`, `OELLM_NLTK_DATA=$D/nltk_data`, installed by
  `scripts/posttrain/data/install_if_deps_mn5.sh`.
- The training image has nltk but not the other three, and no nltk data.

**Coverage per source** (`scripts/posttrain/data/if_coverage.py`, all rows). "Covered" means every
constraint of the row maps to a checker and runs on a probe response. "Admitted" also passes open-instruct's
training screen `if_training_issues` (impossible limits).

| source | rows | before (our 25 short checkers) | after (official) | admitted |
|---|---|---|---|---|
| allenai/IF_multi_constraints_upto5 | 95,373 | 16.0 % | **100 %** | 96.2 % |
| nvidia/Nemotron-RL-instruction_following | 46,391 | 18.1 % | **100 %** | 96.1 % |
| allenai/Dolci-RL-Zero-IF-7B | 13,179 | 13.9 % | **100 %** | 95.9 % |
| allenai/RLVR-IFeval | 14,973 | 0 % (func_name form not mapped) | **100 %** | 100 % |

**Tests.**
- Locally: the official upstream tests are ported (`tests/unit/rl/test_rewards_ifbench_official.py`,
  `…_ifevalg_official.py`, `…_ifeval_constraints_official.py`, `…_if_functions_official.py`), plus our
  integration tests (`test_rewards_instruction_official.py`) and the pipeline tests
  (`test_posttrain_datasets.py`). `tests/unit/rl` + `tests/unit/traces` give **487 passed, 7 skipped,
  177 subtests passed**.
- On MN5 in the training image with `posttrain_ifdeps` (+ pytest wheels in `testlibs`): the IF test
  files + `test_rewards.py` give **297 passed, 177 subtests passed**.
- Without the optional deps the official tests skip.

## 6. What is on MN5

Built 2026-12-11 on the workstation, shipped by rsync, and size-verified. The local copies are deleted;
`downloads/posttrain_stream/out/*/*.stats.json` stays (gitignored).

**Layout:**
- RL tasks: `data/posttrain/rl_tasks/<name>.jsonl.gz`. Each file has rl/tasks.py task jsonl, plus
  `<name>.stats.json` and `<name>.decon_dropped.jsonl.gz`. `TaskSet` loads all 11 files. On a 300-row sample
  per file, the verifier self-check passes for 300 / 300 rows: math with the reference answer, code tasks
  have cases, ifeval runs. Prompts are rendered at rollout time, so the RL files stay jsonl (not tokenized).
- Chat, normalized conversations: `data/posttrain/chat_sft/<name>.jsonl.gz`.
- Chat, **masked and tokenized**: `data/anneal_sources/chat_sft_v1/<block>/<name>/` (since 2026-12-13, §6.1: mode
  flag, bad targets dropped). This is where the anneal group CH (`config/posttrain/anneal_groups_v1.yaml`) globs.
  The v0 build stays in `data/anneal_sources/chat_sft/` for reference (no mode flag, truncated traces kept, tool
  schemas missing). Both were made with the anneal track's
  `scripts/posttrain/anneal/build_chat_mask_data.py`: tokenizer-256k-agent, valid fraction 0.002 (≤ 500
  per source), max 65,536 tokens, think weight 1.0. Blocks:
  - B1_general: oasst2, smoltalk2_tablegpt_qwen3;
  - B2_reasoning: nemo_v1_math / code / stem, openthoughts3, smoltalk2_s1k;
  - B5_tools: nemo_v1_tool; planned: `tooltraces_v0`, multi-turn tool conversations from our own teachers (function
    calling with a user simulator, RL-environment sessions with follow-ups, pi harness sessions;
    [`tool_traces.md`](tool_traces.md), pipeline tested with a stand-in, not generated yet);
  - B6_multilingual: aya, smoltalk2_aya_qwen3.
- Identity + safety: `data/posttrain/identity_safety/`.
  - `identity_v0.jsonl.gz` has placeholders and is **not tokenized**: render the name and cutoff first, then
    run `build_chat_mask_data.py` into `chat_sft/B8_safety/identity_v0`.
  - `aegis2_prompts.jsonl.gz` is a prompt pool without responses.
- Decon references: `data/posttrain/decon_refs/posttrain_refs_v6sub.jsonl.gz` (+ `exclude_src.txt`).
  Toolathlon is filtered out locally before indexing (§3).
- Official IF checker deps: `hybrid_v019/posttrain_ifdeps/`.

| dir / source | rows read | kept | exact dups | decon dropped (top benchmark) | file MB | tokens (train, v1) | loss tokens (v1) |
|---|---|---|---|---|---|---|---|
| chat_sft/aya | 202,362 | 185,089 | 15690 | 1573 (CohereLabs/aya_evaluation_suite 690) | 75.8 | 134.4M | 99.4M |
| chat_sft/nemo_v1_code | 82,904 | 82,791 | 0 | 113 (codeparrot/apps 36) | 790.2 | 1,057.1M | 1,056.1M |
| chat_sft/nemo_v1_math | 102,864 | 102,354 | 21 | 489 (di-zhang-fdu/AIME_1983_2024 221) | 1,000.8 | 1,593.2M | 1,585.8M |
| chat_sft/nemo_v1_stem | 125,228 | 124,782 | 446 | 0 | 392.2 | 524.3M | 507.1M |
| chat_sft/nemo_v1_tool | 143,101 | 137,271 | 4309 | 95 (codeparrot/apps 38) | 742.5 | 705.9M | 488.3M |
| chat_sft/oasst2 | 13,160 | 13,121 | 10 | 28 (evalchemy/BigCodeBench 3) | 9.6 | 5.7M | 4.9M |
| chat_sft/openthoughts3 | 100,000 | 84,629 | 61 | 15310 (codeparrot/apps 13144) | 1,512.6 | 465.6M | 446.4M |
| chat_sft/smoltalk2_aya_qwen3 | 15,222 | 14,978 | 31 | 213 (CohereLabs/aya_evaluation_suite 81) | 20.3 | 14.2M | 13.5M |
| chat_sft/smoltalk2_s1k | 835 | 399 | 0 | 436 (di-zhang-fdu/AIME_1983_2024 185) | 3.8 | 4.5M | 4.4M |
| chat_sft/smoltalk2_tablegpt_qwen3 | 13,201 | 13,154 | 45 | 2 (facebook/anli 2) | 21.0 | 24.4M | 14.2M |
| identity_safety/aegis2_prompts | 25,007 | 20,770 | 2203 | 2033 (OpenSafetyLab/Salad-Data 1126) | 3.5 |  |  |
| identity_safety/identity_v0 | 274 | 274 | - | - | 0.0 |  |  |
| rl_tasks/acereason_math | 49,585 | 36,063 | 12906 | 616 (KbsdJames/Omni-MATH 247) | 3.7 |  |  |
| rl_tasks/dapo_math | 1,791,700 | 13,052 | 1777017 | 1631 (DigitalLearningGmbH/MATH-lighteval 866) | 1.4 |  |  |
| rl_tasks/deepscaler | 40,315 | 27,795 | 9795 | 2708 (KbsdJames/Omni-MATH 2385) | 3.0 |  |  |
| rl_tasks/gsm8k_train | 7,473 | 7,368 | 0 | 105 (evalchemy/MixEval 104) | 0.7 |  |  |
| rl_tasks/if_multi | 95,373 | 24,287 | 2 | 447 (allenai/IFBench_multi-turn 165) | 12.5 |  |  |
| rl_tasks/math_train | 7,500 | 7,040 | 8 | 447 (di-zhang-fdu/AIME_1983_2024 312) | 0.6 |  |  |
| rl_tasks/nemo_cc | 16,083 | 8,115 | 0 | 7968 (codeparrot/apps 5745) | 305.7 |  |  |
| rl_tasks/nemo_if | 46,391 | 45,722 | 0 | 669 (allenai/WildBench 484) | 12.0 |  |  |
| rl_tasks/nemo_omr | 112,867 | 104,291 | 2895 | 490 (di-zhang-fdu/AIME_1983_2024 212) | 9.0 |  |  |
| rl_tasks/numina15 | 896,215 | 228,183 | 22025 | 616 (di-zhang-fdu/AIME_1983_2024 195) | 24.9 |  |  |
| rl_tasks/taco_verified | 12,898 | 4,691 | 98 | 4552 (codeparrot/apps 3899) | 9.4 |  |  |

chat total (masked v1, `chat_sft_v1`, §6.1): 4.53B tokens, 4.22B loss tokens (v0: 5.47B / 5.22B)

**Notes on the numbers:**
- DAPO's 1.79M rows are its 17.9k problems repeated (dedup leaves 13k after decon).
- Exact dedup runs across sources in registry order. AceReason and DeepScaleR lose many rows to NuminaMath
  and DAPO duplicates.
- The code sets lose ~50 % to the **APPS test** reference. APPS test problems come from the same judge sites
  (Codeforces, AtCoder, …), so these are true overlaps with an eval we hold out. If APPS is not a reported
  eval, the refs can be narrowed and these rows recovered.
- OpenThoughts3 loses 15 % for the same reason.

**Chat tokens (v1): 4.53B total, 4.22B loss tokens** (train split; v0 had 5.47B / 5.22B before the drops of
§6.1; both take only the first shards of
Nemotron v1 and OpenThoughts3). For scale: a 10 % chat share of a 500B anneal needs ~50B tokens, and the
planned pool is 10–20B. The clean, already-licensed headroom:
- **Nemotron-Post-Training v1:** v0 used 8 / 8 / 4 / 6 of the 159 / 183 / 660 / 13 shards of math / code /
  stem / tool. The rest is ~200 GB parquet, i.e. roughly 15–25B more tokens of R1-0528 / Qwen3-235B
  reasoning (estimate from the v0 tokens per shard). It needs only a `max_files` change and transfer time.
- **OpenThoughts3:** 10 of 120 shards used. ~12 × 0.47B ≈ 5.6B tokens more after the unclosed-`<think>` drop
  (65 % of its rows, §6.1; ~18B before), long-trace heavy and code-dominated, and APPS drops apply.
- Nemotron v2 and the Dolci-Think clean subsets after legal (§7).

These are reasoning-heavy and mostly English. General chat (B1) and multilingual (B6) stay small (0.18B)
without teacher generation (traces track) or the legal items.

### 6.1 Masked chat shards v1 (`anneal_sources/chat_sft_v1/`, 2026-12-13)

Rebuilt from the normalized files of §6 with `build_chat_mask_data.py` at git `c820a69e`, its current defaults:
- mode flag `system` with 50 % omitted (`/think` or `/no_think` as the system turn's last line; hash of the
  conversation id);
- targets with an unclosed `<think>` or a stray control token dropped (anneal_hub_actions.md §4);
- group ids → `.docgroup.npz` (none of these sources has a `group_id`, so no group files);
- otherwise as v0: tokenizer-256k-agent, ChatML via Megatron's SFT renderer, valid fraction 0.002 (≤ 500 per
  source), max 65,536 tokens, think weight 1.0, one shard per source.

Built on the workstation (12 workers, 9-378 s per source), shipped by rsync; `datamix.txt` paths are rewritten
to MN5. Script: `downloads/posttrain_stream/mask_v1.sh` (gitignored), i.e.
`build_chat_mask_data.py --input <name>.jsonl.gz --out-dir masked_v1/<block>/<name> --valid-fraction 0.002 --valid-max 500`.

| block / source | train convs | tokens | loss tokens | dropped: unclosed think | control token | other | mode flag: think / no_think / unflagged |
|---|---:|---:|---:|---:|---:|---:|---|
| B1_general/oasst2 | 13,084 | 5.7M | 4.9M | 0 | 1 | 0 | 0.0 % / 50.2 % / 49.8 % |
| B1_general/smoltalk2_tablegpt_qwen3 | 13,122 | 24.4M | 14.2M | 3 | 0 | 0 | 50.0 % / 0.0 % / 50.0 % |
| B2_reasoning/nemo_v1_code | 82,632 | 1,057.1M | 1,056.1M | 5 | 0 | 0 | 49.9 % / 0.0 % / 50.1 % |
| B2_reasoning/nemo_v1_math | 102,082 | 1,593.2M | 1,585.8M | 51 | 0 | 0 | 50.0 % / 0.0 % / 50.0 % |
| B2_reasoning/nemo_v1_stem | 124,530 | 524.3M | 507.1M | 0 | 2 | 0 | 49.9 % / 0.0 % / 50.1 % |
| B2_reasoning/openthoughts3 | 29,867 | 465.6M | 446.4M | 54,702 | 3 | 2 (too long) | 50.4 % / 0.0 % / 49.6 % |
| B2_reasoning/smoltalk2_s1k | 399 | 4.5M | 4.4M | 0 | 0 | 0 | 49.4 % / 0.0 % / 50.6 % |
| B5_tools/nemo_v1_tool | 136,486 | 705.9M | 488.3M | 262 | 251 | 0 | 49.8 % / 0.0 % / 50.2 % |
| B6_multilingual/aya | 184,654 | 134.4M | 99.4M | 0 | 34 | 45 (too long) | 0.0 % / 49.9 % / 50.1 % |
| B6_multilingual/smoltalk2_aya_qwen3 | 14,930 | 14.2M | 13.5M | 18 | 1 | 0 | 49.9 % / 0.0 % / 50.1 % |
| **B1_general** | 26,206 | 30.2M | 19.0M | 3 | 1 | 0 | 25.0 % / 25.1 % / 49.9 % |
| **B2_reasoning** | 339,510 | 3,644.8M | 3,599.9M | 54,758 | 5 | 2 | 50.0 % / 0.0 % / 50.0 % |
| **B5_tools** | 136,486 | 705.9M | 488.3M | 262 | 251 | 0 | 49.8 % / 0.0 % / 50.2 % |
| **B6_multilingual** | 199,584 | 148.6M | 113.0M | 18 | 35 | 45 | 3.7 % / 46.2 % / 50.1 % |
| **total** | 701,786 (+1,402 valid) | 4,529.4M | 4,220.2M | 55,041 | 292 | 47 | |

Changes against v0 (5.47B tokens, 5.22B loss tokens, 757k conversations):
- **OpenThoughts3 loses 65 %** (54,702 of 84,629 conversations: truncated QwQ traces, unclosed `<think>`):
  1,510.8M → 465.6M tokens. This is nearly the whole drop of the total.
- **nemo_v1_tool grows** 603.0M → 705.9M tokens with fewer loss tokens (491.5M → 488.3M): the v0 shards were
  built before commit `6c195450` and lacked the tool schemas in the system turn; v1 has them (checked by decoding
  a document: `<|im_start|>system\n/think\n\n<tools>\n{"type": "function", ...`). Its 251 control-token drops are
  answers containing an added-vocabulary token other than the allowed ones (which ones was not broken down).
- The mode flag adds the system line (and a system turn where there was none): +0.8M tokens on aya, < 0.5M elsewhere.
- **No-think data is scarce:** only oasst2 and aya (human answers, short) are no-think. They are 49.9 % of B1's and
  92.5 % of B6's conversations but 104M of 4,220M loss tokens (2.5 %); every B2 / B5 conversation reasons.

**Hygiene check** (`chat_shard_check.py scan` + `report` on the new shards, workstation, 241 s CPU): unclosed
`<think>` 0, stray-token documents 0, documents not ending in `<eos>` 0, inner `<eos>` 0, ≤ 8-loss-token targets 0,
empty answers 15 (openthoughts3, 0.05 %). Per block:

| block | convs | loss fraction | loss tokens / conv p5 / p50 / p95 | no-think share | 64k samples (plain packing) | loss tokens / sample p1 / p5 / p50 | token up-weight mean / max |
|---|---:|---:|---|---:|---:|---|---|
| B1_general | 26,206 | 0.631 | 68 / 502 / 2,099 | 0.499 | 460 | 29.5k / 32.1k / 37.8k | 1.63 / 2.8 |
| B2_reasoning | 339,510 | 0.988 | 1,045 / 8,539 / 27,044 | 0.000 | 55,617 | 35.1k / 42.3k / 57.6k | 1.17 / 3.7 |
| B5_tools | 136,486 | 0.692 | 986 / 3,121 / 7,766 | 0.000 | 10,772 | 31.5k / 35.2k / 42.8k | 1.55 / 2.8 |
| B6_multilingual | 199,584 | 0.760 | 15 / 99 / 2,336 | 0.925 | 2,270 | 26.7k / 35.5k / 47.3k | 1.38 / 5.4 |

**Packing simulation** (`chat_packing_sim.py scan` + `simulate` on the new shards, same setup as
anneal_packing.md §3: 10 % chat, gbs 1024 × 64k, phase from 111,899; 830 steps, 84,993 chat slots, 742k
conversations): the chat-aware plan keeps 100.0 % of the loss tokens in every real block (B7 synthetic 99.9 %),
plain packing B1 97.9 %, B2 86.3 %, B5 94.0 %, B6 95.3 %; by length plain 96.2 / 90.3 / 82.7 / 71.0 % for
0-8k / 8-16k / 16-32k / 32-64k. Filler 0.019 % of the chat-sequence tokens (p99 190 per sequence, max 30,022:
one sequence), padding 0, 33 conversations left at the phase end, per-sample loss tokens p1 / p5 / p50 plain
0 / 0 / 51.7k vs plan 1.5k / 7.6k / 63.4k, chat tokens placed / owned ≥ 0.9988 per dataset, build 5.5 s CPU.

**Deficiencies of the chat pool and the synthetic data that compensates them** (no-think, EU bridge, multi-turn IF,
safety, identity, long context, general chat, thinking levels; seed-only regeneration of the licence-blocked sets;
problem synthesis for RL): [`synthetic_data.md`](synthetic_data.md).

## 7. Open items / decisions for the user

1. **Legal:**
   - the `P-contest` provenance (AoPS / Codeforces / olympiad problem statements) for the release
     documentation;
   - `needs_legal` entries that would add the most:
     - Dolci-Think safety subsets: the refusal / over-refusal SFT;
     - Nemotron-Post-Training v2: multilingual reasoning;
     - Dolci-Instruct-SFT: OpenAI outputs;
     - EuroBlocks-SFT-2512: no licence; an OpenEuroLLM partner can be asked directly.
2. **Gates to accept on HF** (then flip `build: true`): `SynthLabsAI/Big-Math-RL-Verified`,
   `Salesforce/xlam-function-calling-60k` (Mixtral half only).
3. **Safety SFT is still missing.** No licence-clean refusal / over-refusal set with responses exists among
   the candidates. Aegis2 gives a human-labelled prompt pool: the allowed teachers should write responses,
   or the RL safety judge can use it.
4. **Identity:** fix the model name and cutoff, render, tokenize, and have a teacher paraphrase the rows.
5. **v1 chat data:**
   - the clean Dolci-Think subsets (WildChat / OASST / Aya / TableGPT with R1 traces);
   - more Nemotron v1 shards;
   - smolagents tool traces once the normalizer parses single-quoted `<tool_call>` dicts;
   - OpenCodeReasoning with the site filter.
6. Multilingual chat beyond Aya / OASST / smoltalk2-Aya waits on Nemotron v2 (legal) or our own translations
   (traces track `translate`).
7. **Masked shards v1 (§6.1):**
   - no-think conversations are only 2.5 % of the chat loss tokens (oasst2 + aya, short human answers); B2 / B5
     have none. No-think on reasoning / tool prompts needs synthetic data (synthetic_data.md) or answer-only
     views of the reasoning sets;
   - the v0 shards (`anneal_sources/chat_sft/`, 26 GB) can be deleted once nothing reads them;
   - new chat sources (identity, B3 / B4 / B7 / B8, tool traces) go to `chat_sft_v1/<block>/<name>/`.
