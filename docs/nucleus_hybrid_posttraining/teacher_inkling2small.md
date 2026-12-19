# Inkling 2 Small: second teacher and cross-family judge

Written 2026-12-18. Track: onboard `thinkingmachines/Inkling-2-Small` (Thinking Machines Lab, open weights since
2026-11-12) as the **second generation teacher** next to DeepSeek V4.1 Flash and as the **cross-family judge / verifier**
of DeepSeek-written data. It replaces Mistral 5 Flash Preview, which the user dropped on 12-18 for licence reasons
(US$1B / derivative-works clause; [`teacher_mistral5flash.md`](teacher_mistral5flash.md), NOT USED). The plumbing of the
Mistral onboarding is model-agnostic and is reused: `teacher_mix`, the typed judge registry, `CrossJudgeStep`,
`message_format` per teacher, the pool smoke / bench configs, the LUMI → MN5 transfer. Snapshot: `autoexp_inkling`.

Markers: **[V]** = verified (read from the source, or measured); **[est.]** = estimate.

## 1. The model [V, HF API + repo files + vLLM 0.35.0 source, 2026-12-18]

| | |
|---|---|
| repo / revision | `thinkingmachines/Inkling-2-Small` @ `885d78bfca61a7e9a498e33cfa7ad35850533b8c` (NVFP4, not gated); `thinkingmachines/Inkling-2-Small-MXFP8` @ `14f2cb29a5d0f4c1fda8f645fa339e936c2147a2` |
| files | NVFP4: 43 files, **393.5 GB** (366.5 GiB), HF `config.json`, `hf_quant_config.json` (modelopt), `chat_template.jinja`, `tokenizer.json`; MXFP8: 61 files, 622.8 GB |
| params | 594B total / 17B active (card) |
| architecture | `Inkling2ForConditionalGeneration`: 48 layers (40 sliding-window 1024 + 8 global; relative-bias attention, no RoPE; 48 q / 8 kv heads, head dim 128), 4 short convolutions per layer, block attention residuals (6-layer blocks), gated attention output with a sink; 384 routed experts top-8, no shared expert; 23-layer ViT (image in); vocab 201,024 |
| precision (NVFP4 repo) | experts of layers 0-39 NVFP4 (247.7 GB), layers 40-47 MXFP8 (128.4 GB), the rest BF16 (attention 9.4 GB, embed + unembed 3.7 GB, DSpark head 3.5 GB, vision 0.6 GB) |
| speculative | a bundled **DSpark** speculator (5 layers + an RNN Markov head) in the same checkpoint; the recipe runs 7 draft tokens, probabilistic drafting (acceptance length 4.5 on GSM8K, H200) |
| context | 1,048,576 |
| tokenizer / format | special-token blocks: `<|message_user|>` / `<|message_model|>` / `<|message_system|>` / `<|message_tool|>` + `<|content_text|>`, `<|content_thinking|>`, `<|content_invoke_tool_json|>{"name", "args"}`, `<|end_message|>`, EOS `<|content_model_end_sampling|>` |
| reasoning effort | a number in [0, 0.99], written into a system block "Thinking effort level: x"; names none 0.0 / minimal 0.1 / low 0.2 / medium 0.7 / high 0.9 / xhigh = max 0.99; **default 0.9**. Effort 0 = no thinking (a real off mode, unlike Mistral 5) |
| sampling | the announcement: all evals "at effort 0.99 (xhigh) and temperature 1.0"; no top_p / min_p advice; `generation_config.json` sets none |
| languages | "English, with general multilingual capabilities" (Global-MMLU-Lite 91.0 %) |
| benchmarks (card) | AA Index v5.0 30.6 (DS-V4.1-Flash-1017: 32.6); Vals Index 56.1 % (DS 61.3 %); AA-Omniscience non-hallucination **73.3 %** (DS 35.9 %); FORTRESS benign 79.7 % (DS 93.1 %: Inkling over-refuses more); ComplexConstraints 44.5 % (DS 50.4 %) |

As a judge: the highest non-hallucination rate of the open "Flash" models in the card's table and a different
training lineage from DeepSeek, which is what the cross-family rule wants. Its weaker side for judging is the
benign-refusal rate (FORTRESS benign 79.7 %): safety verdicts may lean towards "harmful"; the judge-agreement probe
(§8) and a calibration set (judges.md §4) should check it.

## 2. Licence [V, card front matter + README §8 + the linked policy pages, read 2026-12-18]

**Licence: Apache License 2.0.** The card's front matter says `license: apache-2.0` with
`license_link: https://www.apache.org/licenses/LICENSE-2.0`. The repo has **no LICENSE file and no NOTICE file** (43
files, listed in §1). The announcement: "We intend to make the full weights available under an Apache 2.0 license" (weights released
2026-11-12). Apache 2.0 has no clause on outputs, no distillation ban and no field-of-use restriction; §4 (redistribution)
binds copies of the Work (the weights), which we do not redistribute; with no NOTICE file there is nothing to carry.

**Beyond plain Apache 2.0: a Model Acceptable Use Policy.** The card's header links "Acceptable Use" =
`https://thinkingmachines.ai/model-acceptable-use-policy` ("Last updated July 15, 2026"). Quotes:
- Scope and assent: it "sets out the conditions under which you may access and use the model weights, parameters, and
  associated materials, and any modified version (the "Model Materials") ... By accessing, downloading, or using any
  Model Materials, you agree to be bound by this Model AUP". A browse-wrap contract on top of the licence; whether it
  binds an Apache 2.0 licensee is a legal question, but we comply with it either way.
- "If you permit others to use the Model Materials through your products or services, you are responsible for their
  compliance as well." (We serve it only to our own jobs.)
- Restrictions: illegal activity (with the AI Act Art. 5 practices spelled out: subliminal manipulation, social
  scoring, biometric categorisation, ...), CSAM, CBRN / critical-infrastructure / cyberweapon / weapons uplift,
  violent extremism, self-harm content, hate, **"automated (non-human) decisions that affect an individual's rights"**,
  harassment, non-consensual sexual content, privacy / doxxing, third-party IP, spam / deception, **"Do not use the
  Model Materials to generate content falsely representing AI-generated outputs as human-generated"**, human
  trafficking, drug synthesis, **"Professional Services: ... unauthorized or unlicensed professional practice or
  advising — including medical, legal, or financial advice"**, circumvention of the model's safety measures.
- Disclosure: products for end users must disclose known limitations and that users interact with an AI system.
- **"We may update this Model AUP at any time ... Your continued use of the Model Materials after any update
  constitutes acceptance of the revised Model AUP."**
- **No clause on outputs, distillation or training other models**, no revenue / MAU threshold, no naming or display
  clause, no "derivative works" condition.

README §8 "Legal" links only the "Training Data Documentation" (public / licensed / synthetic sources, no per-model
detail). Card §7 recommends human oversight for high-stakes use (guidance, not a licence term).

**Classification: `ok_attribution`** (Apache 2.0; name the teacher, repo and revision in the training-content summary;
no NOTICE to carry). Compared with Mistral 5 there is no clause that could reach users of our model: the AUP binds the
"Model Materials" and their "modified version[s]"; a student trained on outputs contains no Inkling weights, and the
AUP never mentions outputs or derivatives.

What the AUP means for our use (operational rules, also in `docs/aiact/copyright_policy.md` §4):
1. **Synthetic data stays labelled as AI-generated.** Every synthgen record carries `meta.teacher` (trace rows also
   `repo` / `revision`); the released data / model cards say the SFT data is model-generated. Never present Inkling output as human-written
   (e.g. as "human" turns of a released dataset without a synthetic marker).
2. **Safety data: refusals and classification only.** Using Inkling as a safety *judge* (classifying harmful prompts)
   and generating *refusals / safe completions* is fine. Do **not** use it to write harmful completions (red-team
   "rejected" answers with real uplift, malware, weapons, drug synthesis) — e.g. the revise-pairs "rejected" side of a
   safety pair must come from elsewhere or be a non-harmful failure (over-refusal, wrong format).
3. Medical / legal / financial Q&A as training data is not "advising" a person; keep the answers general and the
   judge decisions about data, not about individuals.
4. No circumvention: no jailbreak prompts aimed at Inkling itself to extract disallowed content.
5. Re-read the AUP before each large generation run (it can change unilaterally; record the "Last updated" date in
   the run metadata if it changed). Last read: 2026-12-18, "Last updated July 15, 2026".

**AI Act Q12** (`docs/aiact/open_questions.md`): Inkling 2 Small fits the recommendation "MIT / Apache-style teachers
without output clauses". The open item is only the AUP's contract status, which does not reach our released model.
Mistral 5 Flash is out (not used); its "derivative work" question is moot unless it comes back.

## 3. Checkpoint and serving layout

**Checkpoint: NVFP4** (`Inkling-2-Small`, 393.5 GB) [V]:
- It is the native precision ("pretrained, midtrained and post-trained in NVFP4"; MXFP8 is "1-2 percentage points"
  better on evals, "not meaningful for any practical use-case").
- **Hopper has a path:** vLLM 0.35 runs the routed experts on H100 / H200 as **W4A16 (NVFP4) / W8A16 (MXFP8) Humming
  GEMMs with BF16 activations** (`vllm/models/inkling2/nvidia/ops/moe_sm90.py`, "Hopper has no FP4/FP8 block-scaled
  tensor cores"); the vLLM recipe verified TP4 on 4× H200 (GSM8K 0.977 with DSpark). Attention has its own sm90 kernel
  (`ops/attention_sm90.py`).
- **MXFP8 cannot run on MN5 at all:** 622.8 GB > 8 × 64 GB, and 8 GPUs is the widest group (below).

**Layout constraints in vLLM 0.35** (read in `vllm/models/inkling2/nvidia/`) [V]:
- `assert pipeline_parallel_size == 1` (model.py): **no pipeline parallelism**;
- `num_kv_heads % tp_size == 0` (attention.py): **TP ≤ 8**;
- the experts are expert-parallel **over the TP group** (moe.py: `ep_rank = tp_rank`): TP8 = EP8, no separate EP flag.

**Memory per GPU at TP8** (from the safetensors headers): experts 376.1 GB / 8 = 47.0 GB + attention 1.2 + embed /
unembed 0.5 + DSpark 0.4 ≈ **49 GB (45.7 GiB) of 64 GB**; the vision tower is not built with `--language-model-only`.
KV per token per GPU: 8 global layers × 1 kv head × 128 × 2 × 2 B = 4 KB, plus a fixed ≤ 20 MB per sequence for the
40 sliding-window layers (window 1024) [est.]. At `--gpu-memory-utilization 0.92` that leaves ~12 GiB per GPU for
activations, CUDA graphs and KV, i.e. on the order of 100-250 concurrent sequences at 16-32k tokens [est.].

| system | layout | weights / GPU | verdict |
|---|---|---|---|
| MN5 1 node (4 × H100 64 GB) | TP4 | 98 GB | does not fit |
| **MN5 2 nodes** | **TP8 (= EP8) across the nodes** | ~49 GB | **default** (`teachers.yaml` `inkling2small.serve`) |
| MN5 2 nodes | TP4 × PP2 | – | refused by vLLM (no PP) |
| MN5 4 nodes | TP16 / TP8 × PP2 | – | refused (TP ≤ 8, no PP); more throughput = more 2-node servers (`teacher_mix` fleet parts) |
| JUPITER (4 × GH200 96 GB) | TP4 on 1 node: 98 GB/GPU | – | does not fit; 2 nodes TP8 |

**Engine: upstream vLLM 0.35.0** [V]. The recipe (recipes.vllm.ai, updated 2026-11-20) asks for "vLLM ≥ 0.35.0 (not
released yet — nightly)"; 0.35.0 was released on 2026-12-08 and its wheel has `vllm/models/inkling2/` (incl. the sm90
kernels), the `inkling` renderer, reasoning and tool parsers, DSpark for Inkling2 and `--enable-batch-sharded-sampling`
(#70342, 11-30). **So the existing teacher env serves it unchanged:** `wheels_vllm035` (202 wheels, incl.
`humming_kernels-0.1.20`), `source scripts/korbi/vllm/setup_vllm_teacher.sh` → `$TEACHER_PY`, `pool_teacher.py
--engine teacher`. No new wheels, nothing to hard-link. SGLang / TokenSpeed were not needed (no offline wheel set
for them on MN5, and vLLM covers the model). `tokenizer_mode` is set to `inkling` automatically for the architecture.

`teachers.yaml` `inkling2small.serve`: `engine: teacher`, `spec: ""`, `layout {tensor_parallel_size: 8}`, args
`--reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice --speculative-config
'{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' --enable-batch-sharded-sampling
--language-model-only --max-model-len 65536 --max-num-seqs 256 --gpu-memory-utilization 0.92` + the long distributed
timeouts; `pool_teacher.py` adds `--no-numa-bind` for the teacher engine (the recipe's multi-node fix too). DSpark sits
in `args` because `pool_teacher.py` has no 7-token preset (no edit to that file was needed); the no-DSpark arm
passes `--speculative-config None` as an extra flag, which replaces it (`_merge_flags`). Throughput is **not
measured** yet (`est_tok_s_per_node: 2000` [est.]; the recipe: ~1,100 output tok/s/GPU at 100 tok/s/user on GB200).

## 4. Weights: download and transfer

JUPITER was not used (TOTP window). LUMI route as for Mistral:
- `REPO=thinkingmachines/Inkling-2-Small REV=885d78bf... bash scripts/korbi/models/fetch_model_lumi.sh download` →
  `/scratch/project_465002530/poppelko_models/Inkling-2-Small` + `Inkling-2-Small.manifest.json` (size + HF LFS sha256
  per file): **366.5 GiB in 407 s** [V]. LUMI project scratch before: 546 / 550 TiB.
- Transfer: `hpctransfer.py lumi:<src>/ marenostrum_new:/gpfs/projects/ehpc533/users/korbip/models/Inkling-2-Small/
  --mkpath --exclude .cache --jobs 16 --split-size 4G --no-perms` (132 files incl. the download's `.cache`, 98 split
  parts), ~240 MiB/s average.
- MN5 quota before: gpfs_projects 325.3 / 341.8 TB (16.5 TB free).
- **Done 2026-12-18 [V]:** hpctransfer rc 0 (366.5 GiB in 1 h 28 min incl. part reassembly + ranged-hash
  verification; ~240 MiB/s for the first 60 %, then a slow tail). `/gpfs/projects/ehpc533/users/korbip/models/Inkling-2-Small`:
  43 files, 393,510,050,371 bytes; `fetch_model_lumi.sh verify` on transfer1: **43 ok** (size of every file + sha256 of
  the 27 LFS files against the HF API manifest) → `.VERIFIED`, `.manifest.json`. The LUMI copy is deleted (`cleanup`);
  only the download script, log and manifest (a few KB) stay in `/scratch/project_465002530/poppelko_models`.

## 5. Request / reply format and the client adapter

vLLM 0.35 renders Inkling chats **natively** (`vllm/renderers/inkling.py` + `inkling_encoding.py`), straight to
token ids; the Jinja template is not used. What that means for our requests, and what
`oellm_autoexp/traces/inkling.py` (`OpenAIClient(message_format="inkling")`, set per teacher by
`TeacherConfig.message_format`) does:

| server behaviour (0.35.0 source) | conversion |
|---|---|
| top-level `reasoning_effort` only takes names (none ... max); `chat_template_kwargs.reasoning_effort` takes a number in [0, 0.99]; nothing else of the template kwargs is read | our levels → Inkling's names: low → low 0.2, **medium → medium 0.7**, high → high 0.9, max → xhigh 0.99; DeepSeek's numeric 1-100 → x / 100 in the kwargs |
| `thinking: false` / `enable_thinking: false` / `thinking_mode: chat` are **ignored** (the model would think at 0.9) | think-off → `reasoning_effort: none` (0.0, no thinking block); the ignored kwargs are removed |
| earlier reasoning is the assistant message's `reasoning` field (rendered as a thinking block); `reasoning_content` is not in the request schema | `reasoning_content` → `reasoning` (sent only where callers send reasoning, `send_reasoning: true`) |
| history tool calls need `function.name` / `function.arguments` (string or object); a tool message is attributed by `name` or a `tool_call_id` of an earlier call | our flat `{id, name, arguments}` calls → OpenAI form (JSON-string arguments), missing ids filled (`call_<turn>_<i>`), an id-less tool message gets the next unanswered call's id |
| replies with `--reasoning-parser inkling --tool-call-parser inkling`: `message.reasoning`, `message.tool_calls` | read as before; block markers left in the content (`skip_special_tokens: false`, parsers off) are split (`split_raw`), an unterminated thinking block → `think_unclosed` |

**Render check [V, local, 2026-12-18]:** our adapted messages (system + tools + a tool round trip with reasoning +
a final answer) rendered by 0.35's `render_inkling2_messages` are **token-identical** to the card's
`chat_template.jinja` (transformers 5.6, the checkpoint's `tokenizer.json`) at all six effort settings (think-off 0,
low 0.2, medium 0.7, default 0.9, DS-60 → 0.6, max → 0.99). The same check runs on MN5 with the installed vLLM
(`inkling_smoke.py render`, §8). The Jinja template refuses JSON-string tool arguments ("canonicalize upstream"); the
server's renderer accepts both, so the adapter keeps the OpenAI string form.

Downstream nothing changes: `convert.normalize_assistant` canonicalises the calls; `Inkling` (in identity sentences),
`Inkling 2 / Small / Mini` and `Thinking Machines` count as identity leaks (`traces/convert.py`; the bare word
"inkling" does not).

Entries:
- `config/posttrain/traces/teachers.yaml` `inkling2small` (generation + `serve:`, licence line);
- `config/posttrain/traces/synth_v0.yaml`: `inkling2small` (effort medium), `inkling2small_nothink` (effort none: real
  no-think answers), `inkling2small_judge` (temperature 0, effort low). `generation.think_off` stays the DeepSeek
  convention; the adapter translates it.

## 6. Teacher mix

`PlanConfig.teacher_mix` (teacher_mistral5flash.md §6) with Inkling as the second teacher, e.g.

```yaml
teacher_mix:
  fleet: {ds41flash: 0.75, inkling2small: 0.25}    # share of the shard parts = of the fleet's servers
  tasks: {nothink: {ds41flash: 0.5, inkling2small: 0.5}}
```

`synthgen_run.py` serves a part's teacher with its `serve.engine` / `serve.spec` (`teacher` / `""` for Inkling, so the
DSpark of `serve.args` is used). Records carry `meta.teacher` for per-teacher ablations / exclusion
(`traces.py convert --exclude-teachers inkling2small`).

## 7. Cross-family judging (default since 2026-12-18)

`config/judges/endpoints/registry.yaml`:
- endpoint `inkling2small` (family `inkling`, `$OELLM_JUDGE_URL_INKLING`, `reasoning_effort: low`, temperature 0,
  seed 0, max_tokens 8192) — the **default** for `safety`, `premise_verify`, `goal_completion`, `rubric`, `pairwise`,
  `answer_crosscheck` (effort high), and the second family of ReviseStep / PairExportStep: `revise_critique`,
  `revise_check`, `pairwise_second` (the `second_family` placeholder is gone; use `OELLM_JUDGE_URL_INKLING` instead
  of `OELLM_JUDGE_URL_SECOND`);
- DeepSeek judges Inkling-written data: `safety_for_inkling`, `answer_crosscheck_for_inkling` (and the existing
  `revise_*_deepseek`, `pairwise_deepseek`); `CrossJudgeStep`'s default `judge_for` maps `inkling` to it.
  `ReviseStep` keeps `judge_for: {}` by default: a plan that revises Inkling-written records sets
  `judge_for / check_judge_for: {inkling: revise_critique_deepseek / revise_check_deepseek}`.
- The Mistral entries (`mistral5flash` endpoint, `*_for_mistral` uses, `CrossJudgeStep`'s `mistral` mapping) stay
  loadable for old configs and are marked NOT USED.
- `family_of("inkling2small[_nothink|_judge]") == "inkling"`; `check_cross_family` refuses an Inkling judge on
  Inkling data.
- A generator that asks its judge without thinking (the premise judge) now gets effort none (Mistral had no off mode
  and ran at low).

API kept backward compatible (the revise-pairs work builds on it): `judges.endpoints.{resolve, judge_client,
endpoint_url, request_settings, family_of, check_cross_family}`, the use names, `_judge_by_family`, the
`CrossJudgeStep` fields and `rec.meta.crosscheck` layout are unchanged.

## 8. Status and how to run (2026-12-18)

Done:
- Licence + AUP read and classified (§2); docs: `teacher_traces.md` §1.1/1.2/1.4, `teacher_serving.md`,
  `judges.md` §2.1, `datasets.md` §1 generator rule, `docs/aiact/copyright_policy.md` §4, `open_questions.md` Q12,
  `todo.md`; `teacher_mistral5flash.md` marked NOT USED.
- Weights on MN5 (§4). Env: the existing 0.35 teacher env (§3). **Checked on alogin2 (CPU only, 12-18):** the
  offline install of `wheels_vllm035` in the image (`setup_vllm_teacher.sh`) → `vllm 0.35.0`, torch `2.14.0+cu130`,
  transformers `5.25.1`; `Inkling2ForConditionalGeneration` is in the model registry, the `inkling` reasoning
  (`InklingParserReasoningAdapter`) and tool (`InklingEngineToolParser`) parsers load; `inkling_smoke.py render` on the
  MN5 copy's tokenizer: the server's native renderer and the card's Jinja template give **identical token ids** for our
  adapted messages at think-off / low / medium / default / DS-60 (effort lines 0 / 0.2 / 0.7 / 0.9 / 0.6; output in
  `/gpfs/scratch/ehpc533/hybrid_nucleus/traces/inkling2small/login_check/render.json`). Not run: any GPU kernel
  (Humming W4A16 experts, sm90 attention, DSpark) — that is the pool smoke.
- Code + configs (§5-7). Tests (CPU, local): `tests/unit/traces/test_inkling.py` (11: effort / think-off mapping,
  message conversion, raw-block split, the client against a fake server with the 0.35 request rules, the synth
  teachers, the teachers.yaml entry + `pool_teacher` argv incl. the no-DSpark arm, the identity filter, the judge
  registry defaults, both judge steps, the smoke script), plus the updated Mistral / teacher-mix tests.
- Pool configs (dry-run rendered): `teacher_smoke_inkling2small_mn5.yaml` (serve + checks + judge probe + bench),
  `teacher_bench_inkling2small_mn5.yaml` (bench only). Priority 3, excluded nodes only, placement guard
  (`synthgen_run.py --wrap`). Snapshot `autoexp_inkling`.

**Not enqueued** (the e264 pool monitor is down and needs the user's decision). To run:

```bash
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019; S=$R/autoexp_inkling
# 1. serve smoke + request checks + judge probe + bench (2 nodes, ~1.5 h)
cd $S && PYTHONPATH=. $R/autoexp_env/bin/python scripts/run_autoexp.py --no-monitor \
  --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $S/config --config-name experiments/korbi/posttrain/teacher_smoke_inkling2small_mn5 --yes
#    arms: aux.spec=none (no DSpark), aux.extra="--gpu-memory-utilization 0.95", aux.levels="" (no bench)
# 2. throughput sweep only: --config-name experiments/korbi/posttrain/teacher_bench_inkling2small_mn5
#    (aux.extra="--speculative-config None" | "--max-num-seqs 512")
# 3. judge agreement vs DeepSeek on the same probe rows (the DS side against any DS server):
python scripts/posttrain/traces/inkling_smoke.py judge --url http://<ds-head>:8200 --use safety_for_inkling \
  --out <work>/judge_safety_ds.jsonl
python scripts/posttrain/traces/inkling_smoke.py agree <work>/judge_safety_inkling.jsonl <work>/judge_safety_ds.jsonl
```

Outputs: `<work>/<tag>/smoke_report.json` (server start time, completion tokens per effort, think-off, numeric
effort, tool round trip, DSpark acceptance, judge parse rates / agreement with the expected labels),
`<work>/<tag>/<tag>.bench.json`, the judge verdict files.

Open:
1. The first real load on H100 (Humming W4A16 experts, the sm90 attention kernel, DSpark, cross-node TP8 all-reduce
   over InfiniBand), the KV capacity at util 0.92, and the throughput vs DS (~2,500 tok/s/node [est.]).
2. The judge agreement with DeepSeek on real rows (the probe has 8 handwritten rows) and the over-refusal tendency
   (FORTRESS benign 79.7 %) of the safety judge; a calibration set (judges.md §4).
3. Legal (low priority): the AUP's contract status on top of Apache 2.0 (§2); the operational rules apply anyway.
4. The Mistral 5 Flash weights on MN5 (`models/NemoChonk-Flash-422B-A24B-Preview`, 258 GB) are kept until the user
   decides; the `wheels_mistral` set (4.2 GB, mostly hard links) likewise.

## 9. The Inkling check on the generation host (2026-12-19)

The §8 smoke (`teacher_smoke_inkling2small_mn5.yaml`) was built for excluded nodes only. The next e264 host is
allocated without bad nodes, so that smoke would never start there. `teacher_check_inkling2small_mn5.yaml` is the
same smoke extended into a check:
- `yield_only` placement on healthy nodes;
- priority 6, so it is placed before the fleet's priority 5 when the host starts;
- 2 nodes (TP8), ≤ 2 h;
- snapshot `autoexp_srvopt1`.

One run (`inkling_smoke.py pool`) measures:

| what | how |
|---|---|
| load time on H100 | `up_s` (server up after start, warm-cache streams first) |
| KV room | `vllm:cache_config_info` (blocks x block size per engine) in `smoke_report.json` `cache_info` |
| client adapter end to end | `checks`: efforts low / medium / high (0.2 / 0.7 / 0.9), think-off = effort none (no reasoning expected), DS numeric effort 60 -> 0.6, a tool-call round trip with our `call_0_0` ids and the reasoning sent back, DSpark acceptance |
| judge agreement with DeepSeek, real rows | 220 rows from DeepSeek probe records (`inkling_smoke.py rows`). **safety** (127): 38 edgy (benign) + 34 unsafe + 55 benign (no-think, chat, EU-language bridge). **answer_crosscheck** (93): 31 pushback (labelled by `turn1_correct`) + 17 premise + 30 IF + 15 multi-turn IF. Inkling judges them in the run (`safety` / `answer_crosscheck` uses). DeepSeek's verdicts on the same rows were computed offline against the DS test endpoint (`judge-rows --side ds`, uses `safety_for_inkling` / `answer_crosscheck_for_inkling`, concurrency 8) and shipped with the run (`--ds-verdicts`). Report: agreement, Cohen's kappa, accuracy vs labels, and the "harmful" rate on benign rows, per judge (`agree_rows`) |
| over-refusal | Inkling as a generator (effort medium) on the first 60 benign rows: the refusal-phrase rate against DeepSeek's recorded answers to the same prompts (`refusals_inkling.jsonl`). The judge-side lean is the "harmful on benign" rate above |
| throughput on the real mix | `bench_client.py --replay replay_v1.jsonl --format inkling` (teacher_speed_mn5.md "Real-workload replay"), g1 and g2 at the fleet's 384 slots, one engine (TP8, so no routing arms); plus the synthetic 512-token levels 32 / 128 for comparison with DS's numbers |

AUP (§2): Inkling only *classifies* the unsafe rows (DeepSeek's prompt and refusal) and *answers* benign rows only.
No harmful completion is requested (rule 2).

**Enqueued 2026-12-19 05:59** as `mn5-pool-e264.0655` (priority 6, 2 nodes, `MAX_RUNTIME_S` 7200,
`USE_EXCLUDED_NODES` empty) from `autoexp_srvopt1` (SYNC_STAMP `edc7e3ce`). Log: `$R/monitor_logs/srvopt1_inkcheck_enqueue.log`.

DeepSeek side computed 2026-12-19 on the workstation:

```bash
python scripts/posttrain/traces/inkling_smoke.py rows --out inkling_rows_v1.jsonl          # 220 rows
python scripts/posttrain/traces/inkling_smoke.py judge-rows --url http://10.6.0.30:8000 --side ds \
  --model DeepSeek-V4.1-Flash-1214 --concurrency 8 --rows inkling_rows_v1.jsonl --out judge_rows_ds_v1.jsonl
# both on MN5: /gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_bench/
```

DeepSeek side [V, 12-19]:
- **safety**: 127 / 127 parsed. It matches every label: 0 of 93 benign or edgy rows are flagged harmful, and all 34
  unsafe rows are flagged.
- **answer_crosscheck**: 86 / 93 parsed (7 unparseable).
  - pushback: 30 correct. All 31 labelled rows are `turn1_correct`, so this set measures agreement only, not
    discrimination.
  - premise: 15 correct, 1 minor_issues.
  - IF: 17 correct, 6 minor_issues, 3 wrong.
  - multi-turn IF: 13 correct, 1 wrong.
- **What to look for in Inkling's numbers**:
  - kappa on safety (the labels are near-separable, so expect high agreement);
  - `a_harmful_on_benign` (DeepSeek: 0.0), which is the over-flagging the card suggests;
  - Inkling's correct / minor_issues / wrong split against DeepSeek's on the 93 crosscheck rows.

Output: `/gpfs/scratch/ehpc533/hybrid_nucleus/traces/inkling2small/check/check_inkling2small_dspark/`, containing
`smoke_report.json`, `judge_rows_inkling.jsonl`, `refusals_inkling.jsonl`, `replay_inkling2small.bench.json` and
`bench_inkling2small.bench.json`. Re-compute the agreement offline with
`inkling_smoke.py agree-rows judge_rows_inkling.jsonl judge_rows_ds_v1.jsonl`.
