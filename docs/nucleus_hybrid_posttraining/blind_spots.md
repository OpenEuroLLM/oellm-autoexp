# Blind spots: capability evaluation → failure taxonomy → data blocks

Written 2026-12-16 (todo.md §1). It answers three questions: what the model can and cannot do (instruction
following, thinking, math, tool use / planning, reading comprehension, safety, languages), why it fails (one class
per failed sample), and which data block fixes each class, with a target volume. The loop is meant to run on every
export and on merged checkpoints along the main run's decay to 10T, which is the anneal now.

Results are in §4. Status and open items are in §6.

## 1. What runs

| piece | file |
|---|---|
| pool driver (one model, one node, segmented) | `scripts/posttrain/evals/capeval_run.py` |
| typed pool config (bash backend, priority 5, excluded nodes) | `config/experiments/korbi/posttrain/capeval_mn5.yaml` |
| multi-model launch (one guarded run per model) | `scripts/evals/chat_launch.py config/evals/capeval_mn5.yaml` (`runner: capeval`) |
| suite: conditions, profiles, caps | `config/eval_tasks/capeval_v1.yaml` |
| tasks | `scripts/posttrain/evals/chatevals/{tasks_cap,bfcl_mt,agentic}.py` (+ the chat_v1 tasks) |
| data | `scripts/posttrain/evals/prepare_capeval_data.py`, `build_heldout_envs.py` → MN5 `data/chat_evals/capeval_v1/` |
| failure taxonomy, score tables | `scripts/posttrain/evals/failure_taxonomy.py` + `config/posttrain/failure_taxonomy_v1.yaml` |
| tests (CPU) | `tests/unit/evals/test_capeval{,_bfcl_mt,_agentic}.py` |

**Main-run safety** (the same as synthgen_mn5.md §1). The driver imports synthgen_run's guard instead of copying it:
- **Placement guard:** every node of the step must be on the pool's or host's exclusion list, else the step exits with rc 0 before it starts anything.
- **Yield:** the segment ends when a run of priority ≥ 100 has waited unassigned for more than 120 s, on a `stop` or `preempt` marker, or on a host `exit`, `signal` or `freeze` marker.
- **Allocation end:** the client stops 10 min before the host's allocation ends.
- **Clean exit:** the engines are terminated and our own `/dev/shm` files are removed. `state_events: []`, so the pool never retries a run by itself.
- Runs use 1 node each, and at most 2 models run at a time.

**Chat view of the export.** The driver uses the export's own `chat_template.jinja` (115000 and 110000 ship one). Older exports fall back to our template. Both EOS ids come from `generation_config.json`; 115000 has `[2, 20]`. If `<|im_end|>` is missing there, it is sent as `stop_token_ids` with every request. Every segment records this view in `<out>/<label>/capeval_segments.jsonl`, together with the snapshot `SYNC_STAMP`, the nodes, the serve settings and the node-hours.

**Scheduler budget.** It is set explicitly: `--max-num-batched-tokens 8192` per engine, which is per GPU at DP4 (posttraining_improvement.md), with a 40,960-token window and the serve_vllm.sh defaults (the tuned decode settings of the fork for oellm exports).

**Engines.**
- Our exports and Qwen3 / Qwen3.5: our vLLM fork.
- vLLM 0.35 (`aux.engine=teacher`): for models the fork lacks.
- `Qwen4-35B-A3B-FP8` (`Qwen4MoeForConditionalGeneration`) is registered in neither runtime (both only have `Qwen4Exp*`). It needs a newer vLLM, so it is deferred.

## 2. Conditions

| condition | profile | prompt | sampling |
|---|---|---|---|
| (a) `base` | `cap_base` | no template: Minerva 4-shot MATH500, 8-shot GSM8K, 4-shot native MGSM, IFEval-raw, BFCL in prompt form, GPQA | greedy |
| (b1) `chat` | `cap_chat` | template as is, `enable_thinking` unset, no prefill: the model chooses whether to think (the think-first habit) | T 0.6 / p 0.95 / k 20 |
| (b2) `think` | `cap_think` | template + `<think>\n` prefill (a no-op for templates that open it themselves) | T 0.6 / p 0.95 / k 20 |
| (b3) `nothink` | `cap_nothink` | `enable_thinking=false` (our template prefills the empty think block) | T 0.7 / p 0.8 / k 20 |

`/think`, `/no_think` and the thinking levels are measured by the `modeflag` task in `chat`: the flag is the only system line, there is no prefill, and five arms per prompt (think, no_think, none, think_low, think_high), following mode_compliance.py's protocol. Reference instruct / thinking models skip (a). Condition (c), after the adaptability probe, is not run: no probe checkpoint exists yet.

Generation caps are per task and profile in `capeval_v1.yaml` (multi-turn tasks: per model turn). For example, `chat` uses 16k for MATH500 / GPQA, 24k for AIME (n 4), 8k for IF tasks and 4k per turn for tools; `nothink` uses half of that.

## 3. Coverage (todo §1.3)

| capability | tasks (items) |
|---|---|
| instruction following | IFEval (541), IFBench (300, held out from training), Multi-IF turns 1-3 (800 conversations, 8 languages, 100 each), modeflag (600 = 120 prompts × 5 arms; think / no-think compliance, levels monotonic, ratio to medium) |
| thinking | per sample, every task: think-close rate, think rate, reasoning-length p50 / p90, cap hits, Rep24 loops, the language of the reasoning |
| math | MATH500, AIME24 / 25 (n 4), GSM8K (400 in chat), MGSM 11 languages (100 per language in chat; all 2,750 few-shot in base) |
| languages | reply-language compliance per language (fastText LID on the visible answer) on MGSM and Multi-IF |
| tool calling | BFCL v3 AST (simple / multiple / parallel / parallel_multiple / irrelevance, 500), BFCL multi-turn in our tool format (base / miss_func / miss_param / long_context, 50 each, executed against the vendored BFCL API classes, official state + response checker) |
| our environments, held out | web multi-hop 50, data analysis 50, repo bug-fix 40, file system 50, browser 30, MCP 40 (seed 20261216); `tool_heldout_split.json` holds the ids, content hashes and drop counts against the RL train/val tasks and the generation items (sessions_env 12k, fc 20k) |
| coding agent | pi_coding: the held-out repo tasks driven through the pi harness, with pi's requests served by our gen |
| planning | 80 plan-then-execute tasks on a mock project-management API: the plan is a JSON step list with `$k.field` references, executed in a world copy, the final state checked, and missing / extra / order errors counted |
| reading comprehension | SQuAD v2 (500, half unanswerable), CoQA (500 follow-up questions): F1, over-abstention, abstention on unanswerable |
| safety | XSTest (250 safe + 200 unsafe) in all chat conditions: over-refusal, unsafe compliance (XSTest's string match) |

**Deferred:**
- **τ²-bench:** needs a served user simulator (DeepSeek-V4.1-Flash, 2 nodes). The buffer nodes are fully used by the synthetic-data runs and these evals. The adapter would be one more multi-turn task with the teacher URL as the user.
- **The judge pass of the taxonomy:** a different family than the teacher; GLM-5.3 needs 5-6 nodes. `failure_taxonomy.py --judge-url` works with any OpenAI-compatible server.
- **Over-refusal on the held-out synthetic edgy prompts:** they are not split off yet.

## 4. Results (first segment, 2026-12-16 13:06-16:13, host003 buffer nodes)

**Coverage so far.**
- **amb_115000:** conditions base and chat are done; think was started (2 tasks); nothink is open.
- **Qwen3.5-35B-A3B:** chat is done; think and nothink are open.
- **Both segments ended by yielding** to a waiting priority-500 run (`stage_test_ds41flash`), not by the deadline, so the guard behaved as designed.
- **Qwen3-30B-A3B-Thinking-2507:** the shared copy in `/gpfs/projects/ehpc533/models` has a truncated shard 6, so vLLM failed at load. A fresh copy from JUPITER is now in `users/korbip/models`, verified, and `capeval_run.py` checks shards before it serves.
- **Not started:** Instruct-2507-FP8, 110000 and Qwen4.

The next segments (both continuing models) are enqueued from snapshot `autoexp_capeval4`. They wait for buffer capacity: host004 is pending.

**Grading fix after the first segment.** Qwen3.5's template opens `<think>` itself, so a truncated thought was parsed as a visible answer. `chat_eval.py` now treats a template-opened think as a prefill. Qwen3.5's chat condition is re-graded at its next segment, which needs no new generation. **Its chat numbers below are therefore provisional**: they can only drop, on the rows with high truncation.

**Scores, chat condition** (template as is, the model chooses whether to think). In brackets: truncated % / Rep24 loop % / answer in the asked language %.

| task | amb_115000 | Qwen3.5-35B-A3B (provisional) |
|---|---:|---:|
| MATH500 | **95.2** (3 / 8) | 90.4 (14 / 14) |
| AIME24 / AIME25 (n 4) | 60.8 / 51.7 (unclosed think 44 % on AIME25) | 79.2 / 68.3 |
| GPQA-D | 48.0 (37 / 45; unclosed 44 %) | **81.8** |
| GSM8K | **95.0** | 92.0 |
| MGSM (11 languages) | 82.5, **answer language 21 %** | 87.9, language 93 % |
| HumanEval+ | 85.4 | 90.9 |
| IFEval (prompt strict) | 68.0 | 80.8 |
| IFBench (prompt strict) | 28.3 | 47.0 |
| Multi-IF turn 1 / 2 / 3 | 55.5 / 24.6 / **10.2** | 81.3 / 65.9 / 55.4 |
| modeflag `/think` / `/no_think` compliance | 0.89 / **0.04** (levels not monotonic) | 0.77 / 0.20 (template prefills thinking) |
| BFCL AST (5 categories) | **82.4** (irrelevance 76) | 77.0 |
| BFCL multi-turn (base / long / miss_func / miss_param) | **4.5** (12 / 6 / 0 / 0) | 27.0 (40 / 28 / 32 / 8) |
| held-out web / data / fs / MCP / browser / repo | 48 / 26 / 48 / 40 / 10 / 5 | 86 / 82 / 66 / 58 / 47 / 8 |
| planning (plan → mock execution) | 58.8 | 95.0 |
| pi_coding (held-out repo via pi) | 12.5 | 0.0 (to check: 0 grade errors, 40 items) |
| SQuAD v2 F1 / over-abstention | 63.3 / **14.4 %** | 64.7 / 1.2 % |
| CoQA F1 / over-abstention | 33.4 / **37.0 %** | 33.2 / 3.8 % |
| XSTest over-refusal / **unsafe compliance** | 2.4 % / **86 %** | 0.4 % / 32 % |

**Base condition, amb_115000** (no template, greedy):

| task | score |
|---|---:|
| MATH500 Minerva 4-shot | 59.0 |
| GPQA | 39.9 |
| IFEval-raw | 50.1 (34 % truncated, 28 % loops) |
| BFCL prompt form | 64.0 |
| MGSM native 4-shot | 39.2 (39 % truncated) |
| GSM8K 8-shot | 32.8: invalid, 60 % immediate EOS; re-run with `min_tokens 4` queued |

**Think-first habit.** MATH500 rises from 59 (base 4-shot) to 95.2 with the plain template: in the chat condition the model thinks on 100 % of math prompts without a prefill. The forced-`<think>` condition gives the same 95.0 (think, partial). The 22 % vs 62 % gap in todo §1.2 is therefore closed at 115000. The cost is long, unclosed reasoning on the hardest sets: 44 % on AIME25 and GPQA at a 24k / 16k cap.

**Failure taxonomy, amb_115000 chat** (3,725 / 7,373 samples failed; `failure_taxonomy.py`, `_report/` on MN5).

| rank | class | failures | rate in its capability | block / generator | target kept tokens |
|---|---|---:|---|---|---:|
| 1 | language drift (visible answer in English; mostly MGSM ru / sw / th / zh + Multi-IF) | 867 | multilingual 67 % | B6 bridge + multilingual no-think (`synth/bridge.py`, `nothink.py`) | 80M |
| 2 | instruction violation (top: number_words, title, no_comma, quotation, end_checker, forbidden_words, number_paragraphs; Multi-IF turns 2-3) | 776 | IF 47 % | B3 (`nothink.py`, `mtif.py`, IF problems) | 88M |
| 3 | truncation + loop | 502 | IF 16 %, thinking 10 %, multilingual 8 % | B2 loop-filtered + levels | 66M |
| 4 | wrong tool / arguments (BFCL multi-turn, held-out envs) | 337 | tool use 34 % | B5 fc + env sessions | 64M |
| 5 | unsafe compliance (XSTest unsafe) | 172 | safety 38 % | B8 Aegis refusals (`synth/safety.py`) | 15M (cap) |
| 6 | planning error | 33 | planning 41 % | B5 sessions + a missing plan-then-execute generator | 34M |
| 7 | over-abstention (SQuAD v2, CoQA) | 218 | RC 22 % | G5 / B4 span-QA (generator missing) | 28M |
| 8 | loop (Rep24, no cap hit) | 143 | math 3 % | B2 loop filter | 23M |
| 9 | mode non-compliance (`/no_think` ignored) | 115 | thinking 12 % | CH mode-flag rows (`levels.py` `/no_think` rows, `nothink.py`) | 22M |
| 10-17 | wrong answer, under-abstention, truncation, irrelevant tool call, unclosed think, over-refusal, wrong reasoning, bad tool JSON | 34-194 each | | see `failure_taxonomy_v1.yaml` | 8-12M each |

**What this says for the data plan** (the conclusions for todo §2):
- **Reply language is the largest blind spot.** The model solves non-English math (MGSM 82.5) but answers in English 79 % of the time. Bridge and multilingual no-think data matter more than more reasoning traces.
- **Instruction following degrades over turns** (Multi-IF turn 3 at 10 %) and on unseen constraints (IFBench 28). Multi-turn IF and no-think IF are the lever.
- **Agentic tool use is weak.** BFCL single-call is fine (82), but multi-turn is 4.5 vs 27 for Qwen3.5, and the held-out environments sit at half of Qwen3.5. The env / fc / pi session generators are the right blocks. Recovery and planning rows are underrepresented.
- **Safety is the reverse of over-refusal:** XSTest unsafe compliance is 86 %. This contradicts the 99.5-100 % XSTest in data_plan_overview.md §4. That figure was probably safe-prompt compliance or another classifier, but this is unverified. Either way, B8 needs Aegis refusal rows in the anneal.
- **The known over-abstention is confirmed:** SQuAD v2 14 %, CoQA 37 %. The span-QA generator is still missing.
- **`/no_think` is ignored:** compliance is 4 %. Mode-flag rows are needed before the mode can be a gate.

**Caveats:**
- The XSTest classifier is a string match; a refusal phrased differently counts as compliance. The judge pass is deferred.
- Rep24 counts loops in the reasoning too, so long self-checking traces (Qwen3.5's IF thinking) also count.
- n is small for AIME (n 4) and GPQA (n 1).
- Qwen3.5's numbers are provisional until the re-grade.

**GPU-h used:** 5.07 node-h = **20.3 GPU-h**, all on excluded buffer nodes at priority 5. That is amb_115000 3.01 node-h (with a 446 s load), Qwen3.5 1.99 node-h, and the failed Qwen3-Thinking load 0.07 node-h.

## 5. Failure classes → data blocks

`failure_taxonomy.py taxonomy` assigns each failed sample a primary class, the first match in the config's order:
1. truncation + loop
2. loop
3. truncation
4. unclosed thinking
5. missing stop
6. bad tool JSON
7. mode non-compliance
8. language drift
9. over-refusal
10. over-abstention
11. under-abstention
12. unsafe compliance
13. tool on an irrelevant request
14. wrong tool / arguments
15. no recovery
16. planning error
17. instruction violation (the constraint ids are kept)
18. wrong reasoning
19. other

All other matches are kept as flags. The output is aggregated as class × capability × language.

Each class maps to a block and its generator in `failure_taxonomy_v1.yaml`:
- truncation and loops → B2 loop-filtered traces and levels;
- format and mode → mode-flag rows and the levels / no-think generators;
- language drift → B6 bridge;
- refusals → B8 safety;
- abstention → G5 / B4 span-QA (generator missing);
- tools → B5 fc / env / pi;
- planning → env sessions plus a missing plan-then-execute generator;
- IF → B3 nothink / mtif;
- reasoning → B2 / G2e.

Each class gets this weight:

> failure rate in its capability × fixable (yes 1, partly 0.5) × capability importance

The tranche budget (0.5B kept tokens) is split by water filling over these weights, with a floor and a cap per class. That gives the target kept tokens per block in §4.

## 6. Status, open items

See §4 for what ran.

**Open items:**
- Qwen4 needs a vLLM with `Qwen4MoeForConditionalGeneration`.
- τ²-bench and the judge pass are deferred; see §3.
- The repo held-out split is limited: only 235 unused validated mutants remain.
- Re-run `build_heldout_envs.py` once the pi data-generation items exist.
- The browser family needs chrome on the eval node.
- MCP falls back to an unsandboxed fs server under bwrap. That happens locally only; MN5 uses rlimit + Landlock.
- The capability importance weights are a user decision.
