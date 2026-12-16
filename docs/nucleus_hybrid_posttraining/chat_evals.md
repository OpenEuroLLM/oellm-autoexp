# Chat / reasoning evals: harness, how to run, first numbers

Written 2026-12-10. Covers plan §7.1 (chat rows of the fast panel) and §7.2 (chat / thinking release evals,
the generative part). Base few-shot evals stay with the FLAG suite (typed launcher); judged evals are only
hooked up (§5).

## 1. What the harness does

`scripts/posttrain/evals/chat_eval.py` (package `scripts/posttrain/evals/chatevals/`) evaluates one served model
over one profile of `config/eval_tasks/chat_suite_v1.yaml`.

- **Prompts are rendered by the harness**: the model's HF tokenizer + chat template (our
  `oellm_autoexp/hf_export/chat_template_oellm.jinja` for oellm exports, which predate the template being
  written into exports), with `enable_thinking` from the profile. The ids go to `/v1/completions` as a token
  list, so the server adds no second BOS and needs no chat template, reasoning parser or tool parser. Any
  OpenAI-compatible server that takes token-id prompts works: the vLLM fork (MN5, JUPITER overlay), upstream
  vLLM, an HF server.
- **Parsing is harness-side** (`chatevals/parsers.py`, `skip_special_tokens: false` keeps `<think>` (id 18),
  `</think>` (17), `<tool_call>` (11) in the text):
  - reasoning: the answer is the text after the first `</think>`. A template may prefill `<think>\n`
    (Qwen3-Thinking-2507, Qwen3.5), so a lone closing tag counts. Thinking that never closes (opened, or
    truncated with thinking on) scores 0, the standard rule.
  - tool calls: `<tool_call>{json}</tool_call>` blocks (one object or a list; a missing closing tag at the
    end, python-literal dicts, string-encoded arguments and OpenAI `function` wrappers are tolerated;
    unparsable blocks are counted as malformed).
- **Graders** (`chatevals/graders.py`), all offline:
  - math: last `\boxed{}` (else Minerva's "The final answer is"), equivalence via
    `oellm_autoexp.rl.rewards.math_verifier` (HF math_verify when installed, else the sympy fallback);
  - multiple choice (GPQA): last `Answer: X`, else `\boxed{X}`, else "answer is X";
  - MGSM: boxed or last number, numeric compare;
  - IFEval: lm-eval's instruction registry (Google's reference checks), strict + loose;
  - BFCL v3 AST (simple / multiple / parallel / parallel_multiple / irrelevance): names, no unknown
    parameters, required present, values in the allowed lists after BFCL's string normalisation, order-free
    matching for parallel calls; the score is the unweighted mean over categories as in BFCL;
  - code: LiveCodeBench v6 (stdin and functional tests, 6 s per test, stops at the first failure) and
    HumanEval+ / MBPP+ (EvalPlus' base + plus inputs) run in `oellm_autoexp.rl.sandbox` (no network,
    rlimits; the RL code verifier's nonce harness, so an early `exit(0)` fails);
  - RULER-lite: fraction of expected strings in the answer.
- **Metrics**: pass@1 = mean over samples; unbiased pass@k for the profile's ks; maj@n for math; mean
  completion tokens, truncated fraction, unclosed-thinking fraction; per-group breakdowns (MATH level, MGSM
  language, LCB difficulty, BFCL category, GPQA domain, RULER subtask).
- **Resumable**: `<out>/<task>/samples.jsonl` is appended per item; a rerun generates only what is missing.
  `--grade-only` re-grades. `--print-prompts K` shows the rendered prompts without a server.

| task | items | thinking profile | source |
|---|---|---|---|
| aime24 / aime25 | 30 / 30 | n 16, 32k, pass@1/4/16, maj@16 | HuggingFaceH4/aime_2024, math-ai/aime25 |
| math500 | 500 | n 1, 32k | HuggingFaceH4/MATH-500 |
| gpqa_diamond | 198 | n 4, 32k (choices shuffled per record, seeded) | Idavidrein/gpqa (gated) |
| livecodebench | 175 | n 2, 32k | code_generation_lite test6 = release v6, contests 2025-01..04 |
| ifeval | 541 | n 1, 16k | google/IFEval |
| humanevalplus / mbppplus | 164 / 378 | n 1, 16k | evalplus/* (HF `test` field holds base + plus inputs) |
| bfcl | 500 | n 1, 8k (100 per category, seeded) | BFCL v3 AST categories |
| mgsm | 2750 | n 1, 16k (11 languages) | juletxara/mgsm |
| ruler32k | 100 | n 1 (niah single / multikey / multivalue, variable tracking; ~31k tokens) | generated (`prepare_chat_data.py`) |

Profiles: `thinking` (T 0.6, top-p 0.95, top-k 20), `nothink` (T 0.7, top-p 0.8, top-k 20, shorter budgets),
`base` (greedy; Minerva 4-shot MATH500 / AIME (n 8 sampled), HumanEval+ completion, IFEval / BFCL / GPQA through
the chat template without thinking — pretraining had ChatML and agent data), `smoke` (few items, short budgets).

Why not lm-eval's chat tasks: they do not report pass@k over n samples, `</think>` handling differs across
versions, and the code tasks need our sandbox. lm-eval is used as a library for IFEval only.

## 2. Data

`scripts/posttrain/evals/prepare_chat_data.py --out <dir>` (needs internet and an HF token with GPQA access;
~160 MB). Staged copies (sha256 of each file printed by the script):
- JUPITER: `/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2/evals/data/chat_v1`
- MN5: `/gpfs/projects/ehpc533/users/korbip/data/chat_evals/chat_v1`

## 3. Running

**JUPITER** (aarch64, upstream vLLM 0.32 wheel + our fork's Python overlay, `jupiter_vllm_env.sh`):

```bash
cd ~/work/Projects/oellm-autoexp-hybrid        # synced with ./sync_to_jupiter.sh
J=/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2
sbatch scripts/posttrain/evals/jupiter_chat_eval.sbatch $J/models/Qwen3-30B-A3B-Thinking-2507 ref \
    qwen3_30b_a3b_thinking_2507 thinking
sbatch scripts/posttrain/evals/jupiter_chat_eval.sbatch $J/hf_exports/ambitious_v4b_fork_bg_fp8_105000 oellm \
    amb_105000 base
```

Results: `$J/evals/chat/<label>/<profile>/{summary.md,summary.json,<task>/}`. Server settings through the
environment of `serve_vllm.sh` (`VLLM_DP`, `VLLM_TP`, `VLLM_MAX_MODEL_LEN`, ...). `--time` ≤ 12 h (the QOS
rejects more); rerunning the same command resumes.

**MN5** (vLLM fork, x86, pool node; from a synced snapshot):

```bash
cd $R/autoexp_chatevals
$R/autoexp_env/bin/python scripts/evals/chat_launch.py config/evals/chat_suite_mn5.yaml \
    --set model.path=/gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_105000 \
    --set model.label=amb_105000 --set 'profiles=[base]'
```

One pool job per model (`scripts/posttrain/evals/chat_job.sh`: `setup_vllm_uv.sh` + `chat_eval_node.sh`).
Results: `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/chat_evals/<label>/<profile>/`.

**Anywhere with a running server:**
`python scripts/posttrain/evals/chat_eval.py --base-url http://HOST:PORT/v1 --tokenizer <model dir>
[--chat-template <file>] --profile thinking --data-dir <data> --out <dir> [--tasks aime24,math500] [--limit N]`.

The code sandbox must provide `net,fs` isolation by default (`--sandbox-require`); on a machine without
Landlock / namespaces pass `--sandbox-require ""` (still rlimits, a private workspace, no network only if the
backend can).

## 4. Status and results (2026-12-10)

**Plumbing checks (smoke profile, Qwen3-0.6B, 2k budgets, so the scores mean nothing):**
- JUPITER login GH200, upstream vLLM 0.32 + overlay, DP1: every task ran and graded (code tasks with
  `--sandbox-require ""`). RULER-lite skipped by design there (16k window).
- MN5 alogin2 H100 (GPU 0, ~6 min), vLLM fork via `setup_vllm_uv.sh` in the training image
  (`mn5_login_smoke.sh`): every task ran and graded, 0 grade errors; the sandbox came up as
  `rlimit` with fs / net / signal / syscalls isolation; IFEval through the image's lm_eval 0.4.13.
- Serving smokes (job 3207513, Qwen3-30B-A3B-Thinking-2507, DP4 x EP, 40k window): load 466 s, decode 185 tok/s
  for one request, 1,283 tok/s aggregate at 8.

**Submitted on JUPITER (account e-sta-openeurollm, booster, 1 node each; ≤ 11 node-h = 44 GPU-h if they use
their full time):**

| job | model | profile | --time |
|---|---|---|---|
| 3207616 | Qwen3-30B-A3B-Thinking-2507 | thinking | 4 h |
| 3207617 | Qwen3-30B-A3B-Instruct-2507 | nothink | 3 h |
| 3207618 | Qwen3.5-35B-A3B | thinking | 4 h |

Results land in `$J/evals/chat/<label>/<profile>/summary.md`. JUPITER login access ended at ~09:50 (login07
maintenance, TOTP needed), so the numbers are collected after the next login (`cat` the summaries; a job that
hit its time limit resumes with the same `sbatch` line).

**Not run yet:**
- our base model (`ambitious_v4b_fork_bg_fp8_105000`, the latest HF export; no 111,899 export exists):
  the copy to `$J/hf_exports/` stopped at ~72 % when access ended. Resume it (hpctransfer_mux, `--jobs 2`),
  check 127 files, then the serving smoke
  (`sbatch --time=00:50:00 scripts/posttrain/evals/jupiter_smoke_serve.sbatch $J/hf_exports/ambitious_v4b_fork_bg_fp8_105000:oellm`;
  untested: the fork's Triton kernels on GH200 / aarch64) and
  `jupiter_chat_eval.sbatch ... oellm amb_105000 base`. On MN5 the same run is
  `chat_launch.py ... --set model.label=amb_105000 --set 'profiles=[base]'` once a pool host is up.
- no SFT model exists yet (only the tiny random GPU-test models).

## 5. Judged evals (Arena-Hard-v2, AlpacaEval-LC style)

Implemented on 2026-12-11; details are in `judge_harness.md`.
- **Tasks:** `arenahard_v2` (750 prompts; baselines o3-mini, and gemini-2.0-flash for creative writing) and `alpacaeval` (805 prompts; baseline gpt4_1106_preview).
- **Profiles:** `judged_nothink` / `judged_thinking`. Data: `prepare_chat_data.py --only judged`.
- **Judge:** `--judge-url` (+ `--judge-model`, `--judge-template` [pairwise_arenahard_v2], `--judge-no-think`, `--judge-mode average|consistent`). Every sample is judged against the baseline in both orders.
- **Reported:** win rate (+ CI), Arena-Hard battle win rate, AlpacaEval-LC-style and style-controlled win rates, swap consistency.
- **Without a judge:** the items stay pending. `--grade-only --judge-url ...` judges them later.

## 6. Serving-side parsers (for the vLLM owner)

Our tokenizer has `<think>`, `</think>`, `<tool_call>`, `</tool_call>` as single special tokens (18, 17, 11, 12),
the layout Qwen3 uses. The stock parsers should therefore work without code:
`--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes` (to be verified on the 84B
server; the harness does not need them).

## 7. Grader validation against published numbers (D1, 2026-12-11/12)

**Setup:**
- Qwen3-1.7B on one alogin2 H100 (vLLM fork, `scripts/posttrain/evals/mn5_login_loop.sh`).
- Profiles `qwen3report_nothink` / `qwen3report_thinking`: the Qwen3 tech report's sampling (arXiv 2505.09388 §4.6; non-thinking with presence penalty 1.5; AIME budget 38,912), with fewer samples:
  - AIME n 8 (report: 64);
  - GPQA n 4 (no think) / 2 (think) (report: 10).

**Restartable runs on the login GPUs** (the 300 s CPU limit kills the server every few minutes):
- `--chunk-tokens 4096`: each sample is generated in resumable segments, continued from the returned token ids;
- `partial.jsonl` holds the segments; on a lost server `chat_eval.py` exits 75;
- per-task `COMPLETE` markers;
- the loop holds the GPU lock for the whole profile.

Results (after the grader fixes below, re-graded). The 95 % CIs are binomial over items, and cover only the item-sampling error:

| Qwen3-1.7B | ours | 95 % CI | report | gap explained? |
|---|---|---|---|---|
| no-think MATH-500 | 76.0 | ±3.7 | 73.0 | within CI |
| no-think AIME24 (n 8) | 13.3 (maj@8 23.3) | ±~10 | 13.4 | yes |
| no-think AIME25 (n 8) | 12.9 | ±~10 | 9.8 | within CI |
| no-think GPQA-D (n 4) | 30.7 | ±~5 | 28.6 | within CI |
| no-think IFEval strict-prompt | 67.1 (loose 71.5) | ±4.0 | 68.2 | yes |
| no-think LiveCodeBench | 14.3 | ±5.2 | 11.6 (v5) | different window (our v6 2025-01..04 vs v5 2024-10..2025-02) |
| thinking MATH-500 | 92.0 (91.4 before the fix) | ±2.4 | 93.4 | within CI |
| thinking AIME24 (n 8) | 50.4 (pass@8 80.0) | ±~13 | 48.3 | yes |
| thinking GPQA-D (n 2) | 39.6 (39.1 before fix 2) | ±~6 | 40.1 | yes |
| thinking IFEval | 71.2 (loose 74.1) | ±3.8 | 72.5 | yes |
| thinking AIME25 (n 8) | 38.3 (pass@8 63.3, maj@8 43.3) | ±~13 | 36.8 | yes |
| thinking LiveCodeBench | 32.6 (easy 83.7, medium 30.8, hard 6.2) | ±6.9 | 33.2 (v5) | yes (window differs, see no-think row) |

Thinking AIME25 / LiveCodeBench: 18.3k / 14.5k completion tokens on average, 2.9 % / 1.1 % truncated at the budget.
All Qwen3-1.7B MATH-500 / GPQA / AIME rows were re-graded on 2026-12-13 with the fixed graders (snapshot
`autoexp_smallfix`, commit 332a4cda; `metrics.json.pre_smallfix` keeps the old files): only thinking MATH-500
(91.4 -> 92.0), thinking GPQA (39.1 -> 39.6) and no-think GPQA (30.6 -> 30.7) changed.

**Qwen3-1.7B: all 12 rows match the report within the item-sampling CI** (largest gap: no-think AIME25 +3.1 and
no-think MATH-500 +3.0, both inside). Results: `$W/Qwen3-1.7B/<profile>/<task>/metrics.json`,
`W=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/chat_evals/d1`. Scripts: `bin2/d1_chain.sh` (1.7B) and
`bin2/d1_chain_4b.sh` (4B, against the `autoexp_smallfix` snapshot) under `/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/judges/`.

**Qwen3-4B** (same profiles and reduced sample counts; graded with the fixed graders, snapshot `autoexp_smallfix`):

| Qwen3-4B | ours | 95 % CI | report | gap explained? |
|---|---|---|---|---|
| no-think MATH-500 | 85.0 | ±3.1 | 84.8 | yes |
| no-think AIME24 (n 8) | 25.0 (pass@8 53.3, maj@8 40.0) | ±~13 | 25.0 | yes |
| no-think AIME25 (n 8) | 21.2 (pass@8 33.3) | ±~12 | 19.1 | within CI |
| no-think GPQA-D (n 4) | 44.4 (pass@4 66.7) | ±~5 | 41.7 | within CI |
| no-think IFEval strict-prompt | 80.6 (loose 83.5) | ±3.3 | 81.2 | yes |
| no-think LiveCodeBench | 26.9 (easy 79.1, medium 17.3, hard 5.0) | ±6.6 | 21.3 (v5) | within CI; different window (as for 1.7B) |
| thinking MATH-500 | 96.6 | ±1.6 | 97.0 | yes |
| thinking AIME24 (n 8) | 72.1 (pass@8 83.3, maj@8 80.0) | ±~13 | 73.8 | yes |
| thinking GPQA-D (n 2) | 53.3 (pass@2 64.1) | ±~6 | 55.9 | within CI |
| thinking IFEval | 83.7 (loose 86.3) | ±3.1 | 81.9 | within CI |
| thinking AIME25 (n 8) | 66.2 (pass@8 73.3, maj@8 73.3) | ±~14 | 65.6 | yes |
| thinking LiveCodeBench | 49.1 (easy 95.3, medium 53.8, hard 21.2) | ±7.4 | 54.2 (v5) | within CI; different window, 3.4 % truncated at 32k |

**Qwen3-4B: all 12 rows within the item-sampling CI of the report** (run 2026-12-13 03:55-10:36 on alogin2 GPU 2:
no-think 55 min, thinking 5 h 45 min). The largest gaps are thinking LiveCodeBench −5.1 (inside ±7.4; our v6 window
2025-01..04 is not the report's v5 2024-10..2025-02, and the no-think row moves the other way, +5.6) and no-think
GPQA +2.7 / thinking GPQA −2.6 (inside ±~6; n 4 / 2 instead of 10). No systematic offset in either direction across
24 rows of the two models, so the graders, prompts and sampling settings reproduce the published numbers; the
remaining differences are sample-count noise and the LiveCodeBench window.

**Login-GPU sharing:** processes that do not take the flock (the Q1 quant probe's CUDA-IPC owners, 42-46 GB per GPU)
made the first four 4B rounds fail with vLLM's free-memory check. `mn5_login_loop.sh` now waits before each round
until the GPU has `VLLM_GPU_MEM` free (commit 9b337e6a).

**Grader bugs found and fixed** (`audit_grades.py RUN TASK --data-dir DATA` lists the failures and flags suspicious ones):
1. **GPQA letter extraction** used case-insensitive letters, so "the answer is a bit ..." extracted `A`. Option letters are now upper case only; a lower-case letter is accepted only alone on an `Answer:` line.
2. **GPQA "Answer: <option text>"** (e.g. `Answer: C2v`, with no letter) scored 0. It now maps to the letter of the one option with that text.
3. **MATH answers in several boxes:** `\boxed{3}, \boxed{5}, \boxed{7}` and `\boxed{-2} \quad\text{and}\quad \boxed{1}` were graded on the last box only. They are now compared as one tuple. A gold `a \pm b` also matches `a+b, a-b`. This affected 3 of 500 Qwen3-1.7B thinking answers (+0.6 points).

**Checked, no bug:**
- the remaining MATH failures are wrong values; `math_verify` 0.9 is used on MN5 (`pylibs_flag`);
- IFEval strict vs loose behaves as in lm-eval: the gap is 3–4 points, and the most failed instructions are no_comma, forbidden_words and number_words;
- LiveCodeBench failures are wrong answers (119), runtime errors and time limits, with no sandbox or harness errors.

## 8. Capability eval (capeval) on top of this harness

See [`blind_spots.md`](blind_spots.md) (2026-12-16). It adds:
- **Suite and conditions:** suite `config/eval_tasks/capeval_v1.yaml` with the conditions base, chat, think-prefill and nothink.
- **New tasks:** GSM8K, MGSM few-shot, IFBench, Multi-IF, SQuAD v2, CoQA, XSTest, modeflag, BFCL multi-turn, our held-out tool environments, planning and pi_coding.
- **Renderer options:** prefill, mode flag and template kwargs. A template that opens `<think>` itself is parsed as a prefill.
- **Per-sample hygiene:** Rep24 loops, and the answer and reasoning language.
- **Pool driver:** `capeval_run.py`, with synthgen's guard and yield, one node, priority 5.
- **Launch:** `chat_launch.py config/evals/capeval_mn5.yaml` (`runner: capeval`).
