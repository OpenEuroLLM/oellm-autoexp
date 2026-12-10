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

## 5. Judged evals (Arena-Hard-v2, AlpacaEval-LC style): hooks only

Not run. The judge choice is part of `judges.md`. Planned hook: a `judge` task kind whose grader sends
(question, answer[, reference / baseline answer]) to a second OpenAI-compatible server (the self-hosted judge
served with `serve_vllm.sh` on its own node, `--judge-url`), with the judge prompt and the
pairwise / single-score parsing per benchmark. Teachers / judge candidates live under `$J/models/` (JUPITER)
and `/gpfs/projects/ehpc533/users/korbip/models` (MN5).

## 6. Serving-side parsers (for the vLLM owner)

Our tokenizer has `<think>`, `</think>`, `<tool_call>`, `</tool_call>` as single special tokens (18, 17, 11, 12),
the layout Qwen3 uses. The stock parsers should therefore work without code:
`--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes` (to be verified on the 84B
server; the harness does not need them).
