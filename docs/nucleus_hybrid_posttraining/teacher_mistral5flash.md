# Mistral 5 Flash Preview: second teacher and cross-family judge

> **NOT USED (licence), superseded by [`teacher_inkling2small.md`](teacher_inkling2small.md).** The user dropped
> Mistral 5 Flash on 2026-12-18 because of the licence's US$1B revenue / "derivative works" clause (§2). The code paths
> (`traces/mistral.py`, `message_format: mistral`, `setup_vllm_mistral.sh`, `wheels_mistral`, the `mistral5flash*`
> entries and pool configs) are kept but are no defaults; Inkling 2 Small is the second teacher and the default
> cross-family judge. The weights stay on MN5 (`models/NemoChonk-Flash-422B-A24B-Preview`, 258 GB) until the user
> decides.

Written 2026-12-18. Track: onboard `mistralai/NemoChonk-Flash-422B-A24B-Preview` ("Mistral 5 Flash Preview",
released 2026-12-17) as a **second generation teacher** next to DeepSeek V4.1 Flash, and as the **cross-family
judge** for DeepSeek-generated data. Snapshot: `autoexp_mistral`.

Markers: **[V]** = verified (read from the source, or measured); **[est.]** = estimate.

## 1. The model [V, HF API + repo files, 2026-12-18]

| | |
|---|---|
| repo / revision | `mistralai/NemoChonk-Flash-422B-A24B-Preview` @ `418b84aa0a1f4c912fe220f544f515a44b259389` (not gated) |
| files | Mistral consolidated format: 13 × `consolidated-000NN-of-00013.safetensors`, `consolidated.safetensors.index.json`, `params.json`, `tekken.json` (no HF `config.json`) |
| size | **258.3 GB** (240.6 GiB), 19 files |
| params | 422.1B total / 24.1B active |
| architecture | 92 sublayers: 40 GDP linear-attention (`M`), 12 sparse MQA attention (`*`, DSA top-2048 with an FP8 indexer), 36 MoE + 4 dense MLP; 512 routed experts top-10 + 1 shared ("shortcut MoE", latent dim 1536); wide residual (3 streams); squared-ReLU; Pixtral vision encoder (30 layers) |
| precision | BF16 trunk + **MXFP4 routed experts** (`mistral_bf16_mxfp4_mxfp8_routed_experts`, auto-detected); the card's "MXFP8" is the training precision |
| MTP | yes: 1 MTP layer, depth 3; the card's serve command uses `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` |
| context | 1,048,576 |
| tokenizer | tekken v15, 262,144 vocab; `[THINK]`/`[/THINK]`, `[TOOL_CALLS]`, `[ARGS]`, `[CALL_ID]`, `[MODEL_SETTINGS]` |
| reasoning effort | `low` / `high` (card default) / `max` only (`tekken.json` `model_settings_builder`); the fork's README: **`low` when omitted**. No thinking-off value (mistral-common has `none`, but this tokenizer does not accept it). |
| sampling (card) | temperature 1.0, top_p 1.0, **min_p 0.005**; "lower top_p values such as 0.95 increase the chance of endless generations" |
| benchmarks (card) | AA Intelligence Index 40.4 (DS V4.1 Flash 1214: 40.6); Coding Agent Index 43.1 (DS 49.0); AA-Omniscience non-hallucination 54.9 (DS 35.8) |

## 2. Licence [V, LICENSE.md at the pinned revision]

"Mistral 5 Ecosystem Open-Weight License", a modified MIT licence. Quotes:

- **(a) Outputs to train other models.** The licence has **no clause on outputs**. Outputs appear only in the
  warranty disclaimer: "THE MODEL AND ANY OUTPUT THEREFROM ARE PROVIDED "AS IS"". The grant covers the Model
  ("the model weights, parameters, configuration files, and associated documentation"): "to deal in the Model
  without restriction, including without limitation the rights to (a) use, copy, modify, merge, publish,
  distribute, sublicense, and/or sell copies of the Model; (b) run, deploy, further train or otherwise modify the
  Model and create derivative works from it". No distillation ban.
- **(b) Attribution / display.** "**Attribution notice:** 2026 - Mistral" and condition 1: "The above copyright
  notice and this permission notice shall be included in all copies or substantial portions of the Model." This
  binds copies of the Model, not outputs. There is no display / naming clause.
- **(c) Revenue threshold.** Condition 2: "If (i) the Licensee or any of its affiliates operates a Model as a
  Service business, or (ii) the aggregate revenue of the Licensee and its affiliates exceeds 1 billion US dollars
  ... in total over any consecutive 12 months, then the Licensee must enter into a separate commercial license
  with Mistral before using the Model **or its derivative works** for any purpose." MaaS = "giving a third party
  access to the Model or its derivative works for inference or post-training ... in a manner that allows such
  third party to exercise meaningful control over the inputs, parameters, or training data". Condition 3 exempts
  "(a) internal use ... on a temporary basis and solely to test, evaluate or benchmark".
- **(d) Acceptable use.** No acceptable-use policy in the licence. The model card adds: "You must not use this
  model in a manner that infringes, misappropriates, or otherwise violates any third party's rights" and "not
  designed for medical diagnosis, legal advice, or other high-stakes decisions without human review" (intended use,
  not a licence condition).

**Classification: `ok_attribution`, with one legal question.**
- Us: a research consortium below US$1B revenue, self-hosted, no MaaS. We may run the model and use its outputs.
- Our openly released student: the licence does not say that a model trained on outputs is a "derivative work"
  (it never mentions outputs beyond the disclaimer). Distillation copies no weights.
- **Open (legal):** if a court read "derivative works" to include a model trained on its outputs, condition 2 would
  reach > US$1B users of our model. That would be a field-of-use restriction, which our FOSS release
  (`docs/aiact/copyright_policy.md` §4) cannot carry. Same shape as the Kimi question, with a lower threshold
  (US$1B instead of > 100M MAU / US$20M per month).
- Mitigation that already exists: every record carries `meta.teacher` (§6), so Mistral-written rows can be dropped
  without regenerating (`traces.py convert --exclude-teachers mistral5flash`, or a filter on `meta.teacher`).
- Using it as a **judge only** (filter / verifier decisions, no text trained on) is the lower-risk use.

## 3. Serving: size, layout, engine

**Engine** [V]: Mistral's vLLM fork `github.com/mistral/Mistral5-NemoChonk-Preview` @ `16916ca8d` (one commit,
2026-12-17, Apache-2.0). The README's Hopper path is a "precompiled" install: the fork's Python + the kernels of the
upstream nightly wheel of base commit `5443de9e9` (vLLM 0.35.0rc1.dev1031, cp311-abi3 manylinux_2_28 x86_64, 217 MB).
Hopper runs the MXFP4 experts through **Humming** kernels, sparse MQA through Triton, GDP through FLA. Stack: torch
2.14.0, flashinfer 0.7.6.post1, `mistral_common[image]>=2.0.0rc1` — the same torch / flashinfer as our 0.35
teacher env. **Known limitation (README): "Tensor parallelism only: decode-context, data, and expert parallelism
have not been validated with these models yet."**

**Memory** (258.3 GB of weights; KV is small: 12 MQA layers × (256 + indexer 128 + scales) ≈ 4.8 KB/token in fp8,
per TP rank since MQA has one KV head; GDP state ≈ 52 MB per sequence, sharded by heads):

| system | layout | weights / GPU | left for KV + activations | verdict |
|---|---|---|---|---|
| MN5 1 node (4 × H100 64 GB) | TP4 | 64.6 GB | negative | **does not fit** |
| **MN5 2 nodes** | **TP8** (the README's 8 × H100) | 32.3 GB | ~25 GB/GPU at util 0.90 → ~5M KV tokens/GPU | **default** (`teachers.yaml` `mistral5flash.serve`) |
| MN5 2 nodes | TP4 × PP2 (`--layout tppp`) | 32.3 GB | same | fallback if cross-node TP is slow; no MTP with PP |
| MN5 3 nodes | – | – | – | not needed; TP12 does not divide 32 heads / 512 experts |
| JUPITER 1 node (4 × GH200 96 GB) | TP4 | 64.6 GB | ~20 GB/GPU | fits (like the README's 4 × H200) |

`teachers.yaml` `mistral5flash.serve`: `engine: mistral`, `spec: mtp3`, `layout {tensor_parallel_size: 8}`, args
`--tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral
--tool-call-parser mistral --enable-auto-tool-choice --max-model-len 65536
--gpu-memory-utilization 0.90`. KV cache defaults to `fp8_ds_mla`. Throughput is **not measured** yet
(`est_tok_s_per_node: 2000` is a guess); DS decodes 16B active, Mistral 24.1B with 3-token MTP.

**Env on MN5** [V, 2026-12-18]:
- `scripts/korbi/vllm/fetch_mistral_wheels.sh` (workstation): builds the fork wheel without compiling (precompiled
  kernels; setup.py only needs `torch.version.cuda`, faked on a CPU torch), resolves the env with `uv pip compile`
  constrained to MN5's `wheels_vllm035` versions, downloads the missing wheels, stages them.
- `/gpfs/projects/ehpc533/users/korbip/hybrid_v019/wheels_mistral`: **209 wheels, 4.2 GB, sha256 checked**: hard
  links of the 202 `wheels_vllm035` files + 7 new (`vllm-0.1.dev1+g16916ca8d.precompiled` sha256 `7f2f3f26…`,
  `mistral_common-2.0.0rc1`, `huggingface_hub-2.8.0`, `humanize`, `meteorjson`, `pynvvideocodec-3.0.0`,
  `runai_model_streamer-0.18.1`) + the pinned `requirements_mistral5.txt` (201 packages).
- `source scripts/korbi/vllm/setup_vllm_mistral.sh` inside the training image → node-local venv
  `/tmp/oellm_vllm_mistral5_<hash>`, `$MISTRAL_PY`. `pool_teacher.py` knows `--engine mistral` and `--spec mtp3`.
- **Install checked on alogin2 (CPU only, 12-18):** the offline install resolves; `import vllm` → `0.1.dev1+g16916ca8d`,
  torch `2.14.0+cu130` (CUDA 13.0), mistral_common `2.0.0rc1`; the fork's Mistral tool / reasoning parsers import;
  the model's tokenizer from the MN5 copy renders `<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hi[/INST]`
  (16 tokens). Not run: any GPU kernel (Humming MXFP4, Triton sparse MQA, FLA GDP) — that is the pool smoke.

## 4. Weights: download and transfer

JUPITER was locked (TOTP) and in maintenance on 12-18; the user opened **LUMI** as the route
(`ssh lumi`, key-based, internet on the login nodes).
- `scripts/korbi/models/fetch_model_lumi.sh download` → `/scratch/project_465002530/poppelko_models/NemoChonk-Flash-422B-A24B-Preview`
  (+ `<name>.manifest.json` with every file's size and HF LFS sha256): **241 GiB in 167 s** [V].
- Transfer: `hpctransfer.py lumi:<src>/ marenostrum_new:/gpfs/projects/ehpc533/users/korbip/models/NemoChonk-Flash-422B-A24B-Preview/
  --mkpath --exclude .cache --jobs 16 --split-size 4G --no-perms` (hpctransfer knows `lumi-uan*` → BSC transfer1-4),
  ~250 MiB/s for the first 90 % of the bytes, then a slow tail (single parts at 2-50 MiB/s): **36 min for
  240.6 GiB** plus ~10 min of part reassembly + ranged-hash verification by hpctransfer (rc 0) [V].
- `fetch_model_lumi.sh verify` (per-file sha256 on a BSC data mover against the manifest → `.VERIFIED`), then
  `cleanup` deletes the LUMI copy (the shared scratch was 99.1 % full) — only when `.VERIFIED` exists.
- MN5 quota before: gpfs_projects 325.0 / 341.8 TB (16.8 TB free).
- **Done 2026-12-18 [V]:** `/gpfs/projects/ehpc533/users/korbip/models/NemoChonk-Flash-422B-A24B-Preview`, 19 files,
  258,306,156,645 bytes; `verify`: **19 ok** (size + sha256 of every LFS file against the HF API manifest, on
  transfer1) → `.VERIFIED`, `.manifest.json`. The LUMI copy is deleted (`cleanup`); only the 70 MB download venv,
  the manifest and the logs stay in `/scratch/project_465002530/poppelko_models` (with a README).

## 5. Teacher entry and conversions

**Request rules of the fork** (mistral-common validator, read in the fork + mistral-common 2.0.0rc1) and what
`oellm_autoexp/traces/mistral.py` does about them (`OpenAIClient(message_format="mistral")`, set per teacher by
`TeacherConfig.message_format`):

| rule | conversion |
|---|---|
| `chat_template` / `chat_template_kwargs` → HTTP 400 | dropped from the body |
| `reasoning_effort` ∈ {low, high, max}; omitted = low | our levels mapped: low → low, **medium → high**, high → max; DeepSeek numeric efforts by thirds; think-off (`thinking: false`, `thinking_mode: chat`) → low |
| tool-call ids must match `^[a-zA-Z0-9]{9}$` (only longer ids are truncated by the server) | every id mapped to a stable 9-char id (sha256), the same in the assistant turn and its tool message; our flat `{name, arguments}` calls → OpenAI form, arguments as a JSON string |
| no field for earlier reasoning | `reasoning_content` dropped; the entries set `send_reasoning: false` |
| replies: `message.reasoning` (reasoning parser) and `message.tool_calls` (tool parser) | read as before; raw `[THINK]…[/THINK]` and `[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}` (and the legacy `[TOOL_CALLS][{…}]`) left in the content are split (`split_raw`), unclosed `[THINK]` → `think_unclosed` |

Downstream nothing changes: `convert.normalize_assistant` turns the parsed calls into our canonical
`{"type": "function", "function": {name, arguments}}` (rendered as `<tool_call>` by the SFT renderer), and
`Mistral AI` / `NemoChonk` count as identity leaks.

Entries:
- `config/posttrain/traces/teachers.yaml` `mistral5flash` (generation + `serve:` block, licence line).
- `config/posttrain/traces/synth_v0.yaml`: `mistral5flash` (effort medium = Mistral high), `mistral5flash_nothink`
  (low effort; the reasoning is dropped from no-think rows by `mode: nothink` — **the model always thinks**, so its
  no-think rows are answers written after a short hidden reasoning), `mistral5flash_judge` and `ds41flash_judge`
  (temperature 0).

## 6. Teacher mix in a plan (user 2026-12-18: "be more generous on compute for data generation")

`PlanConfig.teacher_mix` (`oellm_autoexp/synthgen/config.py`; empty = the old behaviour, bit-identical shard
assignment):

```yaml
teacher_mix:
  fleet: {ds41flash: 0.75, mistral5flash: 0.25}      # share of the shard parts = of the fleet's servers
  shares: {}                                          # default item shares (empty = the fleet shares)
  tasks: {nothink: {ds41flash: 0.5, mistral5flash: 0.5}}   # per-task item shares
  both: [premise]                                     # every item by every fleet teacher (one record each)
```

- Parts S00..S(n-1) go to teachers in contiguous blocks (largest remainder); `plan.part_teacher(part)` names the
  teacher a part's server runs, and `synthgen_run.py` (with `--teacher/--engine/--spec/--extra-args` left at
  `auto`) serves it with that teacher's `serve.engine` / `serve.spec` (DeepSeek keeps fork / dspark5 / the DSpark
  memory budget exactly).
- Items of a sharded task: a hash of (task, item id) against the task's shares picks the teacher, then
  `item_shard` picks one of that teacher's parts. Source-less tasks: the target is split by share. A shard's
  generator runs with its part's teacher (and `<teacher>_nothink` as aux).
- Every record carries `meta.teacher` / `meta.aux_teacher` / `meta.judge` (`synthgen.teacher.stamp_teacher`, in
  `run_task`) for per-teacher ablations.
- Validation: fleet teachers must be in the client config and each get ≥ 1 part; shares only over fleet
  teachers; `tasks` / `both` name sharded tasks; no pre-sharded sources with a mix.
- Not done: a selection step for `both` tasks (the merged file then has one record per teacher and item);
  `user_teacher` / `tool_teacher` of tool generators are not switched per part.

## 7. Cross-family judging (user 2026-12-18: "use this cross model for verification also")

Typed entries in `config/judges/endpoints/registry.yaml` (`oellm_autoexp/judges/endpoints.py`):
- endpoints `mistral5flash` (family mistral, `$OELLM_JUDGE_URL_MISTRAL`, `reasoning_effort: low`, temperature 0,
  seed 0, max_tokens 8192 — the endpoint sampling overrides the templates' no-think budgets) and `ds41flash`
  (family deepseek, `$OELLM_JUDGE_URL_DEEPSEEK`, `thinking_mode: chat`);
- uses: `safety`, `premise_verify`, `goal_completion`, `rubric`, `pairwise`, `answer_crosscheck` (Mistral; effort
  high for the cross-check) and `safety_for_mistral`, `answer_crosscheck_for_mistral` (DeepSeek);
- `check_cross_family(teacher, use)` raises when a judge would judge its own family's data.

Where it plugs in:

| job | how |
|---|---|
| safety filter | `SafetyJudgeStep` `judge: safety`, `judge_for: {mistral: safety_for_mistral}`: records are grouped by `meta.teacher` family, one client per judge |
| true / false premise verification | generator option `judge: premise_verify` (`GeneratorConfig.judge` / `judge_for`): `run_task` builds `ctx.judge` from the endpoint's `client_teacher` (`mistral5flash_judge`), the premise generator asks it instead of the aux teacher; `synthgen.py run-task --judge-url` or the env var gives the URL |
| goal completion of function-calling / scenario sessions | tool generators with `judge: goal_completion` pass `--judge-endpoint goal_completion` to `tool_traces.py` (GoalJudge on the typed client) |
| rubric / judged chat | `judge.endpoint: rubric` in a `rubric_judge` reward spec (`judges/reward.py`); `judge_client("pairwise")` for pairwise |
| answer cross-check of non-programmatic tasks | new records step `CrossJudgeStep` (`answer_crosscheck_v1`: verdict correct / minor_issues / wrong, hallucination, instructions, score 1-5; drops `wrong` / hallucination / ignored instructions by default, `on_error: keep`) |

**API other code builds on** (the critique→revise / preference-pair work, `synthgen/revise.py`, `pairs.py`, uses
it; change only with a note here): `judges.endpoints.{resolve, judge_client, endpoint_url, request_settings,
family_of, check_cross_family}`; `synthgen.steps._judge_by_family(todo, cfg, run)` (todo items start with the
Record; cfg has `judge`, `judge_for`, `url`, `cache`, `concurrency`); `CrossJudgeStep` config fields and the
`rec.meta.crosscheck` / `crosscheck_flags` layout; records' `meta.teacher` / `aux_teacher` / `judge`.

## 8. Status and how to run (2026-12-18)

Done:
- Licence read and classified (§2); docs: `teacher_traces.md` §1.1/1.2, `teacher_serving.md`, `judges.md` §2.1,
  `datasets.md` §1 generator rule, `docs/aiact/copyright_policy.md` §4, `docs/aiact/open_questions.md` Q12.
- Wheels built, resolved and staged on MN5; the env installs and imports on alogin2 (§3).
- Weights on MN5, sha256-verified; LUMI copy deleted (§4).
- Code + configs (§5-7). **Tests (CPU, local):** `tests/unit/traces/test_mistral.py` (12: conversions on
  handwritten Mistral-format replies, a fake server that enforces the fork's request rules, the Teacher, the
  teachers.yaml entry, pool_teacher argv, convert.py, judge registry, both judge steps, the smoke script),
  `tests/unit/synthgen/test_teacher_mix.py` (7), plus the existing synthgen / traces / judges suites.

Not run: the GPU smoke. On 12-18 `mn5_pool_e264` had **no running host** (host001-003 ended, host004-022 pending /
parked, monitor not ticking), so nothing was enqueued. Ready to run (pool, priority 3, excluded nodes only,
placement guard + yield; snapshot `autoexp_mistral` synced at 74ad9b5a):

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_mistral
# 1. serve smoke + request checks + judge probe + bench (2 nodes, ~1.5 h)
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $S/config --config-name experiments/korbi/posttrain/teacher_smoke_mistral5flash_mn5 --yes
#    arms: aux.layout=tppp (TP4 x PP2, no MTP), aux.spec='' (no MTP)
# 2. throughput sweep only: --config-name experiments/korbi/posttrain/teacher_bench_mistral5flash_mn5
# 3. judge agreement vs DeepSeek on the same probe rows (the DS side against any DS server, e.g. a fleet server):
python scripts/posttrain/traces/mistral_smoke.py judge --url http://<ds-head>:8200 --use safety_for_mistral \
  --out <work>/judge_safety_ds.jsonl
python scripts/posttrain/traces/mistral_smoke.py agree <work>/judge_safety_mistral.jsonl <work>/judge_safety_ds.jsonl
```

Outputs: `<work>/smoke_report.json` (server start time, per-effort completion tokens, think-off, tool round trip,
judge parse rates and agreement with the expected labels), `<work>/<tag>.bench.json` (bench_client), the judge
verdict files.

Open:
1. **Legal:** the "derivative works" reading of condition 2 (§2) before Mistral-written rows enter the release mix.
2. The first real load, the throughput (vs DS ~2,500 tok/s/node [est.]), and whether cross-node TP8 or TP4 × PP2 is
   faster on MN5; DP / EP are not validated by Mistral.
3. The judge agreement with DeepSeek on real rows (the probe has 8 handwritten rows; a calibration set is judges.md
   §4).
4. A selection step for `both` tasks; tool generators' user / tool simulators per teacher.
