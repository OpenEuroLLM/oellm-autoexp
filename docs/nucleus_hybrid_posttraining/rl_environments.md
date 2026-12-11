# RL environments (Stage R, §6 of the post-training plan)

Status 2026-12-10: implemented and tested on CPU (`oellm_autoexp/rl/`, `tests/unit/rl/`). Not run
on MN5 yet. Labels: [V] verified locally, [est.] estimate, [open] undecided.

## 1. Where this plugs in

Megatron-RL drives training (`train_rl.py`, `megatron/rl`). Its agent layer asks environments for
grouped rollouts (`GroupedRolloutGenerator.get_grouped_rollouts`). Each environment is an agent
class, allowlisted in `megatron/rl/agent/registry.py` and configured by a yaml list
(`--langrl-env-config`, `WeightedMultiTask.from_config`). Rollouts come from remote vLLM servers
behind an `InferenceInterface` (route B in §6.3; the backend is written separately). This package
supplies the environments:

```
config/posttrain/rl_envs/*.yaml ──> WeightedMultiTask ──> Oellm*Agent (oellm_autoexp/rl/agents.py)
                                                            │ tasks: local jsonl (rl/tasks.py)
                                                            ▼
            InferenceInterface.agenerate  <──  EpisodeRunner (rl/episode.py): parse <tool_call>,
            (vLLM, given)                       run tools, append <tool_response> turns
                                                            │
                         ┌──────────────────────────────────┼─────────────────────────────┐
                         ▼                                  ▼                             ▼
            fs tools (in-process,         bash/python ──> Sandbox (rl/sandbox.py)   web_search/web_fetch
            confined to /workspace)       bwrap | apptainer | rlimit+Landlock       ──> offline web service
                                                                                      (rl/web/, SQLite FTS5)
                                                            ▼
                                   rewards (rl/rewards/): math, code, ifeval, qa, answer,
                                   fs_state, command (hidden tests), calls (mock APIs), composite
```

| agent (registry name) | turns | reward from |
|---|---|---|
| `OellmMathAgent` | 1 | boxed answer, `math_verify` if installed, else sympy fallback |
| `OellmVerifiableAgent` | 1 | the task's `verifier`: code (sandbox), ifeval, qa, answer, math |
| `OellmToolUseAgent` | many | end state: workspace files, hidden tests, call log + final answer |

Configs: `math.yaml`, `tool_use.yaml` (fs / search-QA / mock-API envs), `tool_envs.yaml`
(generated multi-hop web QA / data analysis / repo bug-fix, see
[`tool_environments.md`](tool_environments.md)), `mix_v0.yaml` (first R1 mix). Paths use `${OELLM_RL_DATA}`. The repo root must be on `PYTHONPATH` of the trainer so
that `oellm_autoexp.rl.agents` imports.

## 2. Rollout contract with Megatron-RL [V]

Checked against `rl_utils.py` (`compute_group_stats`, `prepare_trajectories`,
`align_unpacked_inference_logprobs`, `calculate_grpo_advantages`); the end-to-end test drives
these functions with our rollouts.

- **Every turn is one training row.** `TokenRollout.trajectory[k]` = all tokens the engine saw
  for turn k: the prompt including the whole history, then that turn's generation.
- `generation_mask[k][i] = i >= prompt_length_k`, so only turn k's generated tokens are trained.
  Tool responses and template tokens belong to the next turn's prompt and are never trained.
- `logprobs[k]` holds one inference logprob per generated token of turn k. Megatron places them
  contiguously from the first masked position.
- `policy_epoch[k]`, `kv_cache_epoch[k]`, `num_evictions[k]` are per turn and copied from the
  response.
- Every row of an episode gets the episode reward. GRPO advantages are computed per group and
  repeated per turn (`calculate_grpo_advantages`).
- This is exactly `RewardOnlyAgent._rollout_from_episode`; `rl/episode.py:rollout_fields` builds it.
- **`rollout_mode: merged`** (opt-in) emits one row per episode:
  - the final turn's tokens, with the mask True on every turn's generated span;
  - logprobs from the first generated position to the end, 0.0 at masked positions;
  - each token is trained once instead of re-encoding the history every turn (O(T) instead of
    O(T²) trainer tokens for long tool episodes).
  - It needs (a) an append-only history and (b) `tokenizer.eod` different from the turn-end
    token, because Megatron asserts at most one eod per row. Both are checked; on failure it
    falls back to per-turn rows.
  - For `tokenizer-256k-agent`, (a) holds at token level [V, `test_chat_format.py`], and eod =
    `<eos>` (id 2) ≠ `<|im_end|>` (id 20), so (b) holds.
- Requirements on the inference backend:
  - `token_ids` = prompt + generation, with `prompt_length` set;
  - `logprobs` for the generated tokens only (a prompt+generation list is also accepted);
  - `finish_reason == "length"` on truncation;
  - `response.content` = the raw generation, `<think>` included (otherwise the template inserts
    an empty think block into the history);
  - sequences no longer than `--seq-length`.
- `megatron/rl/inference/vllm_remote.py` (the parallel backend) meets these requirements:
  - it renders the same template, so the system-turn `<tools>` block equals its `tools=`
    rendering [V];
  - it returns the raw decoded generation as content;
  - it stops on `<|im_end|>` / `<eos>`.
- **Exact budgets.** vLLM rejects a request whose prompt + `max_tokens` exceeds
  `max_model_len`, and a failed request kills the episode. Set `tokenizer_path`
  (`${OELLM_RL_TOKENIZER}` = `--rl-vllm-tokenizer`) so the runner counts exactly; otherwise it
  estimates 2.5 characters per token (conservative).
- **[open] single-turn eod:** `compute_group_stats` requires a single-turn rollout to end in
  `tokenizer.eod`. That is `<eos>` (id 2), the SFT tokenizer's `eos_token_id`, but a ChatML
  generation stops at `<|im_end|>` (id 20). Options:
  - the backend appends `<eos>` after `<|im_end|>` (match what the SFT data does at the end of
    an assistant turn);
  - the RL tokenizer's `eod` is `<|im_end|>`, and then `merged` mode must stay off.
  Multi-turn rows are exempt. Decide this together with the inference backend.

## 3. Chat and tool format [V]

Identical to `oellm_autoexp/hf_export/chat_template_oellm.jinja` (= Megatron SFT chatml = the
pretraining agent data). `test_chat_format.py` renders our messages through the real template.

- The `<tools>` block is appended to the system turn: one JSON schema per line, no preamble.
- The model emits `<tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>` after `</think>`.
  Calls inside `<think>` are ignored.
- Each result is its own `tool` turn: `<tool_response>\n...\n</tool_response>`.
  `episode.tool_role: user` merges the results into one user turn instead (Qwen layout).
- Malformed calls never end an episode. Bad JSON, a missing name, unknown tools, bad arguments,
  an unterminated call or too many calls in one turn each become an error inside the
  `<tool_response>`.
- The parser is lenient about trailing commas, Python-literal dicts, code fences and
  string-encoded arguments, so the policy gets signal early. `invalid_call_penalty` (0.05 per
  call, capped at 0.5) pushes it towards clean calls.
- An episode ends on:
  - a turn without a tool call (the final answer);
  - `max_turns`;
  - the context budget (`max_context_tokens`, which must be ≤ seq_length; exact lengths come
    from the engine's token counts, appended text is estimated conservatively, or counted with
    `tokenizer_path`);
  - a truncated generation;
  - a fatal tool error (e.g. workspace over quota).

## 4. Sandbox (`rl/sandbox.py`)

Model-issued `bash` and `python` run per episode in a private workspace, shown to the model as
`/workspace`. Each call is a fresh process in its own session. Limits: wall time, CPU time,
address space, file size, open files, captured output (head kept, the rest counted), and a
workspace quota checked after each call. On timeout the process group is SIGKILLed; with a pid
namespace the whole namespace dies. Without one, strays that escaped via `setsid` are found by a
per-run environment token and killed [V]. The concurrency limit is an asyncio semaphore shared by
all agents of a process (`shared_sandbox`).

| backend | network | file system | pids | needs |
|---|---|---|---|---|
| `bwrap` | `--unshare-all` | system dirs + Python prefix read-only, `/` remounted read-only, workspace bind | own pid ns | unprivileged user namespaces |
| `apptainer` | `--net --network none` | `--containall --no-home`, workspace bind | `--containall` | a SIF; limits via `ulimit` inside |
| `rlimit` | `unshare -rn`, else Landlock ABI ≥ 4 (TCP only) | Landlock: read-only allowlist, read-write workspace, nothing else readable | `unshare --pid --fork --kill-child` | Linux ≥ 5.13 for Landlock |

- `auto` picks bwrap, then apptainer (if an image is set), then rlimit.
- `require` (default net, fs, pid) refuses to start rather than run unconfined.
- Locally all three properties hold for bwrap and rlimit [V]. Tests cover: no network (socket
  connect fails), writes outside fail, host files unreadable, time/CPU/memory limits, output cap,
  background children reaped, scrubbed environment.
- **MN5 compute nodes [open]:** run `python -m oellm_autoexp.rl.sandbox --probe` on a compute
  node, inside the training container.
  - If user namespaces are off, use `rlimit` with Landlock. RHEL 9 kernels have Landlock, but
    the ABI is not known.
  - Without a pid namespace, set `require: [net, fs]`. The token kill and the read-only file
    system still contain the code, but `kill -9 -1` could reach the trainer. Landlock ABI 6
    signal scoping would fix that.
  - Nested apptainer inside the training container is untested.
- Reward-hacking defences:
  - Tests and hidden files are copied in only after the episode; `clean` removes planted copies.
  - The code harness reads its success nonce from stdin, so an early `sys.exit(0)` or
    `os._exit(0)` fails.
  - Solutions that introspect frames or the garbage collector score 0.
  - The task jsonl and other episodes' workspaces are unreadable from inside the sandbox.

## 5. Offline web (`rl/web/`)

Compute nodes have no internet, and RL must be deterministic. So `web_search` and `web_fetch`
are served from a recorded corpus:

1. **Page cache + index**: one SQLite file (`store.py`).
   - `pages` are keyed by normalized URL: scheme-less, lower-case host, no `www.`, no tracking
     params, sorted query, no fragment or trailing slash. A row holds title, extracted text,
     zlib HTML, status and source. Redirect aliases are kept too.
   - The FTS5 index is `porter unicode61`, BM25 with title weight 3.
   - `serps` stores the recorded search-engine result list per normalized query. A recorded
     query is replayed verbatim (only results whose page is cached); other queries fall back to
     BM25.
   - Local dumps (Wikipedia via WikiExtractor, our corpus) are ingested as `{url, title, text}`
     jsonl(.gz/.zst): `service.py ingest`. Wikipedia dumps (HF parquet text, Enterprise HTML):
     `wiki.py`. Seed URLs from training data: `urls.py` (see `network_emulation.md`).
2. **Service** (`service.py serve`): stdlib `ThreadingHTTPServer`, `/search`, `/fetch`, `/health`.
   - One per node, started by the first agent under a file lock (`web_autostart`), or by the
     step script.
   - It opens the store read-only and immutable, from node-local disk (stage it there; do not
     serve SQLite from GPFS).
   - Run `finalize` before copying: it checkpoints the WAL, sets journal_mode=DELETE, optimizes
     FTS and vacuums.
3. **Replay proxy** (`serve --proxy [--ca-dir]`): HTTP proxy requests (`http_proxy=`) and, with
   the offline CA, HTTPS via `CONNECT` (`https_proxy=`; TLS terminated with per-host leaf
   certificates) are served from the cache. Recorded redirects replay as 3xx, and everything
   else gets a deterministic "not cached" 404 [V]. Sandboxed processes reach it through
   `allow_connect_ports` plus the proxy / CA environment. See
   [`network_emulation.md`](network_emulation.md).
4. **Recorder** (`recorder.py`, on the workstation with internet):
   - Input: seeds (`{"query"}` / `{"url"}`, or the `web_seeds` of task files).
   - Searches through a backend (SearXNG self-hosted, the Brave API, or static curated SERPs),
     fetches every result, and optionally follows N outgoing links per page (one hop, for
     browse tasks).
   - Honours robots.txt, waits ≥ 1 s between requests to a host, caps pages at 2 MB, keeps text
     types only.
   - Real 404s are stored as 404s, so they replay faithfully.
   - **Record-through** (`serve --record`): misses are fetched live and stored. Run an agent or
     eval against it to capture the pages that tasks with arbitrary URLs actually need, then
     replay offline.
5. Workflow:
   - record on the workstation;
   - `finalize`;
   - `stats`, plus a spot check that each task's evidence pages are cached;
   - copy to MN5 (JUPITER login + hpctransfer, as for model downloads);
   - stage to node-local `/tmp`;
   - serve read-only.

### Tunnelling: for recording and evaluation only

The workstation's record-through service can be exposed to MN5 with an SSH reverse tunnel:
`ssh -N -R 127.0.0.1:18080:127.0.0.1:8080 <mn5-login>` from the workstation. On the login node
the port binds to loopback only (`GatewayPorts` is not user-settable). Compute nodes therefore
need a second hop, `ssh -N -L 18080:127.0.0.1:18080 <login>`, if compute-to-login SSH is
allowed. This is fine for recording (agents on MN5 write into the cache) and for small live-web
evaluations. It is not suitable for RL at scale:

- **Non-determinism.** Pages and search rankings change between samples of the same group and
  between steps. Rewards for identical behaviour differ, GRPO comparisons get noisy, and runs
  cannot be reproduced.
- **Rate limits and cost.** 512 prompts × 8 samples × ~10 calls ≈ 40k requests per step [est.].
  Search APIs allow ~1-50 QPS and charge per query, and sites throttle or ban.
- **Reward hacking and contamination.** The live web holds answer keys (benchmark mirrors,
  dataset viewers), so the policy learns to look answers up rather than reason. A recorded
  corpus can be filtered against them. Live access also lets the policy cause side effects
  (form posts, logins) and exfiltrate data.
- **Login-node limits.** All traffic passes through `ssh` processes on the login node. That node
  SIGKILLs processes after 300 s CPU, and a login-node loss kills the tunnel (both have happened
  to our monitors). It is a single bottleneck and single point of failure for every rollout
  worker.
- **Policy.** Tunnelling outbound traffic from compute nodes needs BSC's agreement.

## 6. Environments and task sources

All tasks are jsonl, prepared offline (`rl/tasks.py` documents the fields); nothing is downloaded
at runtime.

1. **Synthetic file-system tasks** (`rl/synth_fs.py`, ready).
   - Ten procedural families: count log lines, move a file, edit a config value, sum a CSV
     column, sort/unique, find a definition, rename an identifier across files, fix a bug
     (hidden test), update JSON, concatenate parts.
   - Exact end-state checks. The untouched workspace scores 0 and reference solutions score 1
     [V].
   - `python -m oellm_autoexp.rl.synth_fs --n 20000 --seed 0 --out synth_fs_train.jsonl`.
   - Extend with multi-step families (data cleaning, multi-file refactors, log forensics, git
     operations) before the first run.
2. **SWE-style repo tasks** (Apptainer).
   - Per task: `workspace.archive` (the repo at its base commit), `workspace.image` (a SIF), and
     a `command` verifier with hidden tests (`files` + `clean`).
   - Images are built on a machine with internet: `apptainer build task.sif docker://<image>`, or
     `docker save` then `apptainer build task.sif docker-archive://...`.
   - Sources: SWE-Gym, SWE-smith, R2E-Gym (they ship Docker images). Size matters: ~1-3 GB per
     image [est.], and the MN5 scratch quota is tight, so start with 200-500 tasks or images
     shared per repo.
3. **Search / browse QA** (offline web).
   - Multi-hop QA whose evidence is in the corpus: HotpotQA, 2WikiMultiHopQA and MuSiQue train
     splits over a local Wikipedia dump (exact match, F1, or a `contains` answer).
   - Web-recorded sets: the recorder seeds are the questions plus the gold evidence URLs. Keep a
     task only if its evidence pages are cached and the answer is not in the question.
   - Add `qa`-style abstention for unanswerable items.
4. **Function calling with mocked APIs** (`tools/mock_api.py`, DeepSeek-V4.1-style "mocked
   tools").
   - Per task: tool schemas plus a deterministic response table, with stateful flows via
     `when_state` / `set_state`. A `calls` verifier checks the required calls, order, forbidden
     calls and final state, combined with an `answer` check.
   - Sources: convert APIGen-MT / xLAM, ToolACE and Hermes function-calling sets (their recorded
     calls and results become the tables).
   - Synthesize more offline with a strong LLM (schemas, consistent tables, tasks). Keep a task
     only if a strong model solves it and a no-tool baseline cannot.
5. **Single turn** (§6.2 order):
   - math (DAPO-Math, Big-Math, DeepScaleR, Skywork-OR1, AceReason);
   - code (KodCode, TACO/APPS/CodeContests in `io` mode), keeping only tasks whose reference
     solution passes in our sandbox;
   - instruction following (Tulu-3 RLVR-IF constraints mapped to our checkers);
   - reading QA (SQuAD 2.0 / TyDi QA train, ~1/3 unanswerable).

## 7. Verifiers (`rl/rewards/`)

| type | spec | notes |
|---|---|---|
| `math` | `answer` | last `\boxed{}` (or `<answer>`, or "answer is"); 0 if truncated or thinking unclosed |
| `code` | `mode: assert \| functions \| io`, `tests` / `cases` | sandbox; nonce harness; `partial` for io |
| `ifeval` | `constraints: [{type, ...}]`, `mode: all \| mean` | 24 checkers (word/sentence/paragraph counts, keywords, case, JSON, bullets, sections, ...) |
| `qa` | `answers` (empty = unanswerable), `metric` | SQuAD F1/EM; rewards for correct abstention, false abstention and hallucination are configurable |
| `answer` | `exact` / `f1` / `math` / `contains` | final answer of tool tasks (`<answer>` tags preferred) |
| `fs_state` | `files: {path: check}`, `absent`, `no_other_files`, `partial` | check = exact text, or contains / not_contains / regex / json / lines / exists / sha256 |
| `command` | `command`, hidden `files`, `clean` | run in the episode workspace after the episode |
| `calls` | `required`, `ordered`, `forbidden`, `final_state`, `max_calls` | mock-API call log |
| `composite` | `parts` (weights), `require_all` | weighted mean |
| `short_answer` | `answers` (aliases), `match: exact \| contains`, `max_extra_tokens`, `kind: set` | registered via `register_verifier` (`env_answers.py`) |
| `numeric` | `value`, `abs_tol` / `rel_tol` | exactly one number in the answer |

## 8. Data to gather (todo)

1. Offline wheels for MN5: `math-verify` (+ `latex2sympy2_extended`, `antlr4-python3-runtime`);
   optional `zstandard`. Everything else here is stdlib or already installed.
2. Math, code, IF and QA prompt sets → jsonl in our format, deduplicated and decontaminated
   against the eval suites (AIME, MATH-500, LiveCodeBench, IFEval/IFBench, SQuAD dev, BFCL,
   tau-bench, SWE-bench Verified, BrowseComp, HotpotQA dev). Filter by R0 pass rate (0 < p < 1).
3. Code: run every reference solution through our sandbox; drop failures and flaky tests.
4. Synthetic fs tasks: 20-50k from the generator, plus new multi-step families; pass-rate filter
   with the SFT model.
5. SWE: choose 200-500 tasks; build SIFs on the workstation; repo archives + hidden tests;
   verify the gold patch passes and the base commit fails inside our apptainer backend.
6. Wikipedia dump (en + main EU languages) → WikiExtractor jsonl → `ingest` (node-local copy:
   ~20-40 GB with the index for en [est.]). Multi-hop QA train sets mapped to it.
7. Web recording: seed queries/URLs from the browse-QA tasks; SearXNG on the workstation; record
   with `--follow-links`; finalize; transfer; check evidence coverage per task.
8. Mock-API tasks: convert APIGen-MT / ToolACE / Hermes; LLM-synthesize more; solvability filter.
9. Multilingual: translated math/IF prompts (EU languages), verifiers unchanged.
10. On MN5: sandbox probe on compute nodes (inside the training container); decide backend and
    `require`; node-local paths for workspaces and the web store.

## 9. Tests and commands

```
~/.miniconda3/envs/oellm/bin/python -m pytest tests/unit/rl --no-cov -q
python -m oellm_autoexp.rl.sandbox --probe [--backend rlimit|bwrap|apptainer --image X.sif]
python -m oellm_autoexp.rl.web.recorder --store web.sqlite --seeds seeds.jsonl --search-backend searxng:http://127.0.0.1:8888
python -m oellm_autoexp.rl.web.service finalize --store web.sqlite
python -m oellm_autoexp.rl.web.service serve --store /tmp/web.sqlite --readonly [--proxy]
```

`test_agents.py` runs the agents through Megatron-RL on CPU: registry, then
`WeightedMultiTask.from_config` on the yaml configs, then `get_grouped_rollouts` with a fake ChatML
interface. The rollouts then go through Megatron's `compute_group_stats`, `prepare_trajectories`
and `align_unpacked_inference_logprobs`. Importing `rl_utils` needs `openai`, which the test stubs
when it is absent.
