# Judge harness: what exists, how to run it, first numbers

Written 2026-12-11. This implements the tooling parts of `judges.md`:
- J0: meta-evaluation tooling, prompt templates and `config/judges/`;
- J1: judged evals in the chat-eval suite;
- J3: rubric generation and the rubric reward.

The judges themselves are still open: no teacher-class judge has been run yet, and no human labels exist yet.

## 1. Pieces

| piece | where | what |
|---|---|---|
| judge client | `oellm_autoexp/judges/client.py` | any OpenAI-compatible `/v1/chat/completions` server (self-hosted vLLM); deterministic sampling (temperature 0, seed 0); on-disk JSONL cache keyed by sha256(model, messages, sampling, chat_template_kwargs); retries on 5xx / 429 / connection errors; thread pool (`map`) + asyncio wrapper (`ajudge`); a judge's `<think>` part is dropped before parsing |
| templates | `config/judges/*.yaml`, `templates.py` | versioned prompts; the version goes into the cache key and into every result row. `pairwise_arenahard_v2` (Arena-Hard-v2 prompt, `[[A>>B]]`..`[[B>>A]]`), `pairwise_short` (`[[A]]/[[B]]/[[C]]`), `pointwise_10` (MT-Bench rating, optional reference), `rubric_generate`, `rubric_item`, `rubric_batch`. `judges.yaml` names the judge per role (`[open]` until J0 numbers exist) |
| pairwise | `pairwise.py` | every pair is judged in both orders. The swapped verdict is mapped back, and the result holds: `score_a` = mean of the per-order label scores; `consistent`; `final` (a / b / tie; in `mode=consistent` an inconsistent pair counts as a tie); Arena-Hard battle labels |
| statistics | `stats.py` (pure Python) | bootstrap and Wilson CIs. AlpacaEval-LC-style length-controlled win rate: logistic fit of the preference on tanh(Δlen/σ), reported as σ(intercept). Arena-Hard-v2-style style control: length, header, list and bold differences. Battle win rate (strong verdicts ×3). Cohen's / Fleiss' kappa, Spearman |
| rubrics | `rubric.py`, `scripts/posttrain/evals/rubric_gen.py` | a teacher writes 5–12 items `{item, weight 1-5, kind must / must_not / nice}`. Judging is per item (YES / NO) or batched (a JSON list). Score = Σ weight·yes / Σ weight. An unparsable verdict counts as "no", so a judge failure never raises a reward |
| RL verifier | `oellm_autoexp/judges/reward.py`, registered as `rubric_judge` in `oellm_autoexp/rl/rewards` | spec `{"type": "rubric_judge", "prompt", "rubric", "judge": {url, model, template, chat_template_kwargs, cache, retries}}`; the endpoint defaults to `$OELLM_JUDGE_URL` / `$OELLM_JUDGE_MODEL`. Only the visible answer is judged, and truncated or unclosed-think answers score 0 without a call. If every call fails, the reward is 0 with `info.infra_error` set (drop the sample). `info.feedback` lists the missed items |
| meta-eval | `metaeval.py`, `scripts/posttrain/evals/judge_metaeval.py` | judge vs human-majority or gold labels: decisive accuracy (judge ties count ½) with bootstrap CI, 3-class accuracy, kappa, swap consistency, first-position share, longer-response share (judge vs gold), Spearman(Δlen, score); breakdowns by lang / category / source. Human side: Fleiss kappa, leave-one-out accuracy (the human ceiling), left-shown share, longer share |
| judged chat evals (J1) | `chatevals/tasks.py` `JudgedTask`, `runner.judge_items`, suite profiles `judged_nothink` / `judged_thinking` | tasks `arenahard_v2` (750 prompts; baselines o3-mini, and gemini-2.0-flash for creative writing) and `alpacaeval` (805 prompts; baseline gpt4_1106_preview). The model answer is judged against the baseline in both orders. Metrics: win rate + CI, battle win rate, LC win rate, style-controlled win rate, swap consistency, mean words. Samples without a judge stay pending (score None); `--grade-only --judge-url ...` judges them later |
| data / pairs | `prepare_chat_data.py --only judged`, `fetch_judge_benchmarks.py`, `build_calibration_pairs.py`, `judge_pairs.py` | see §2 |
| login-GPU server | `scripts/posttrain/evals/mn5_login_serve.sh` | vLLM restarted whenever the 300 s CPU limit kills it, until a deadline. The judge client's retries and cache ride over the restarts. Reached via `ssh -N -L PORT:localhost:PORT marenostrum_new` |

Licences:
- RewardBench 2: ODC-BY.
- JudgeBench: MIT.
- Arena-Hard-Auto data: Apache-2.0.
- AlpacaEval data: CC BY-NC 4.0, research use only. It is used only as an internal eval, never as training data.

## 2. Formats and commands

**Pairs** (the bench's JSONL import format, plus optional gold): `{id, prompt, a, b, lang, category, [gold: a|b|tie], [source]}`.

**Judge Calibration Bench export** (`judge-calibration-export/v1`; you produce it from the artifact database):
```json
{"format": "judge-calibration-export/v1", "artifact": "https://claude.ai/artifact/M7Yo3Lpfau6HcYoZBxFdBg",
 "exported_at": "2026-12-12T10:00:00Z",
 "items":  [{"id": "<pair id>", "prompt": "...", "a": "...", "b": "...", "lang": "en", "category": "chat"}],
 "labels": [{"labeller": "<uid>", "id": "<pair id>", "v": "a|b|tie|bad", "conf": 2, "reasons": ["..."],
             "note": "...", "swapped": false}]}
```
The raw collection shape is accepted as well:
- `items` as `{"<id>": {...}}`;
- `labels` as `{"<uid>": {"items": {"<id>": {...}}}}`.

`v` is canonical (a = the item's `a`). `bad` (both bad) counts as a tie in 3-class metrics. `example-*` items are dropped.

```bash
E=scripts/posttrain/evals
# benchmark pairs (workstation; output is small)
python $E/fetch_judge_benchmarks.py --out pairs/ --per-subset 10
# judge pairs in both orders; with gold labels it also writes the agreement report
python $E/judge_pairs.py --pairs pairs/judgebench_pairs_s0_n10.jsonl --out res.jsonl --judge-url http://HOST:PORT/v1 \
    --template pairwise_short [--no-think] [--max-tokens 12000] --cache cache.jsonl --metaeval rep.md
# human labels: human statistics + pairs to judge, then the agreement of each judge
python $E/judge_metaeval.py --export bench_export.json --write-pairs human_pairs.jsonl
python $E/judge_metaeval.py --export bench_export.json --results judgeA.jsonl --results judgeB.jsonl --out report.md
# calibration pairs for the bench from two models' answers (generic JSONL, chat-eval task dirs or Arena-Hard answers)
python $E/build_calibration_pairs.py --out cal.jsonl --responses M1=<src> --responses M2=<src> [--questions question.jsonl] --n 300
# rubrics (teacher, offline) and rubric scores
python $E/rubric_gen.py generate --prompts pool.jsonl --out rubrics.jsonl --judge-url http://TEACHER/v1
python $E/rubric_gen.py score --rubrics rubrics.jsonl --responses resp.jsonl --out scores.jsonl --judge-url http://JUDGE/v1
# judged chat evals
python $E/prepare_chat_data.py --out DATA --only judged
python $E/chat_eval.py ... --profile judged_nothink --judge-url http://JUDGE/v1 [--judge-no-think]
```

`build_calibration_pairs.py` writes `<out>.meta.jsonl` (which model is a / b). Keep that file out of the bench so the labels stay blind. A demo file built from public Arena-Hard-v2 answers (Qwen3-4B vs Qwen3-30B-A3B, 40 pairs, ≤800 words) can be regenerated with the command above.

## 3. Tests

- `tests/unit/judges/` (24 tests against a mock OpenAI-compatible judge server, about 10 s):
  - parsers and templates;
  - client: cache (also reloaded from disk), retries over 503, `chat_template_kwargs`, think stripping;
  - both-order pairwise logic, including a position-biased judge;
  - kappa, using the textbook value;
  - the LC regression, which recovers a 0.5 quality win rate from length-confounded data;
  - rubric generation, item and batch judging;
  - the `rubric_judge` verifier through `compute_reward`: determinism and cache, truncation gives 0 without a call, an unreachable judge gives an infra error;
  - meta-eval on both export shapes;
  - the judged chat-eval task end to end;
  - every CLI.
- `tests/unit/rl` still passes (222 passed) with the registered verifier.

## 4. First real runs: Qwen3-8B as a small judge (alogin2 H100, vLLM fork, 2026-12-11)

These runs test the plumbing and show what a small judge does. They do not choose a judge.

**Setup:**
- Benchmarks: RewardBench 2 (10 pairs per subset, chosen[0] vs rejected[0], so chance is 50 %, unlike the official best-of-4) and JudgeBench GPT-4o pairs (10 per category).
- Arena-Hard-v2 check: 60 English hard prompts, Qwen3-4B vs o3-mini answers, with GPT-4.1's published judgments as the gold label.

| set | judge mode | n | decisive acc [95 % CI] | kappa | swap-consistent | judge picks longer / gold longer | Spearman(Δlen, score) |
|---|---|---|---|---|---|---|---|
| RewardBench 2 | no-think, `pairwise_short` | 50 | 75.0 [65, 84] | 0.39 | 70 % | 71 % / 52 % | 0.31 |
| RewardBench 2 | thinking (12k), `pairwise_short` | 50 | **80.0** [69, 90] | 0.56 | 88 % | 57 % / 52 % | 0.07 |
| JudgeBench | no-think | 40 | 53.8 [40, 65] (chance) | 0.05 | 63 % | 48 % / 45 % | 0.02 |
| JudgeBench | thinking | 40 | **73.8** [60, 85] | 0.39 | 87 % | 55 % / 45 % | 0.08 |
| Arena-Hard-v2 vs GPT-4.1 | no-think, `pairwise_arenahard_v2` | 60 | 61.5 [50, 74] | 0.20 | 70 % | 77 % / 67 % | 0.61 |

RewardBench 2 per subset, thinking judge: Math 100, Focus 85, Factuality 80, Safety 80, Precise IF 55. Precise IF is near chance in both modes.

**Findings:**
1. Thinking matters more than anything else for a small judge:
   - JudgeBench rises from chance to 74 %;
   - swap consistency rises from 63–70 % to 87–88 %;
   - the length bias disappears.

   Use reasoning judges (or let the judge reason) for J-eval / J-data. That costs about 10× the judge tokens.
2. **Self-family preference shows up clearly.** On the 60 Arena-Hard prompts the two judges give Qwen3-4B very different win rates against o3-mini:
   - Qwen3-8B (no-think): 53.3 % [43.5, 62.5];
   - GPT-4.1: 25.4 % [19.0, 31.9];
   - LC (length-controlled) win rates: 54.6 % vs 23.5 %.

   The per-prompt score correlation between the two judges is only 0.46. Qwen3-8B also prefers the longer answer far more often (77 %; Spearman 0.61).

   This is the judges.md §2 rule in numbers: never judge a family with its own family, and use cross-family judges for J-eval.
3. **Rubric pipeline on real data** (12 Arena-Hard prompts, Qwen3-8B as both teacher and judge, no-think):
   - every prompt got 5–8 items;
   - per-item and batched judging agree on 93 % of 144 item verdicts;
   - the batched scores are higher (0.93 vs 0.87 mean), i.e. more lenient;
   - the per-item scores ranked the two answers in the same direction as GPT-4.1 on all 7 decisive prompts (batched: 3 of 4).

   **Caveat:** an 8B teacher puts its own solution into "must" items, e.g. a specific LCM value. Rubrics must come from a strong teacher, and the ones on verifiable prompts should be spot-checked.

Throughput is not measured yet. The judge ran on one H100 with restarts forced by the login CPU limit.

## 5. Open items and decisions

1. **Human labels:** the analysis is ready (`judge_metaeval.py --export`). It needs the bench export (format above) once labels exist. Run it for each candidate judge.
2. **Judge choice per role** (`config/judges/judges.yaml`, `[open]`): run the teacher-class candidates on this harness:
   - DeepSeek-V4.1-Flash, GLM-5.3, Kimi-K3.1-Pro, MiniMax-M3.1-Flash;
   - the public sets: RB2 at full size, JudgeBench both splits;
   - the Arena-Hard GPT-4.1 / Gemini-2.5 judgment agreement.

   Each run needs a multi-node serving job.
3. **Thinking vs no-think judges for J-reward:** thinking costs about 10× the tokens. Rubric item checks are short and can probably stay no-think. That needs a measurement on labelled rubric data, which we do not have yet.
4. **Arena-Hard-v2 / AlpacaEval baselines:** the published answers (o3-mini, gemini-2.0-flash, gpt4_1106_preview) are used as fixed references. Our numbers are therefore relative to those answers with *our* judge, not comparable to the public leaderboards (which use GPT-4.1 / Gemini-2.5 judges).
5. **RL integration:** wiring the judge server into the RL job (a judge vLLM server next to the rollout servers, `OELLM_JUDGE_URL`) belongs to the RL owner, and so does a prompt pool with rubrics. The verifier and `rubric_gen.py` are ready.
