# Student takeover: teacher continuations from our model's own mistakes

Status 2026-12-18: implemented, CPU-tested, chat probed live with a stand-in student (sessions: CPU tests only, §8). Nothing is enqueued on MN5.
Marks: [V] verified here, [est.] estimate, [open] needs a decision or a run.

## 1. Why

Offline teacher traces only cover the states the teacher reaches. At inference our model leaves those states after
its first mistake and has never seen how to recover (exposure bias; DAgger, on-policy distillation). The capability
eval ([blind_spots.md](blind_spots.md) §4, amb_115000) shows exactly these failures: Multi-IF turn 3 at 10 %,
BFCL multi-turn 4.5, held-out tool environments at half of Qwen3.5, answers in the wrong language 79 % on MGSM.

The idea: our latest checkpoint (the *student*) drives a tool session or a multi-turn chat. At the student's
first program-detected error, the teacher continues from that exact state. The context includes the student's
turns up to and including the wrong one. Only the teacher's turns are trained. This is text level, so it works
across tokenizers.

## 2. Design

`TakeoverGenerator` (`oellm_autoexp/synthgen/generators/takeover.py`, plumbing in `oellm_autoexp/synthgen/takeover.py`)
wraps another generator config (`inner`). Option `takeover`:

| `takeover` | what happens |
|---|---|
| `first_error` (default) | the teacher takes over at the first detected error |
| `random_step` | a seeded random step before the first error (replace mode); DAgger-style state coverage |
| `never` | student rollouts only: first-error statistics and evals, no teacher continuation |

**Tool sessions** (any session family of [session_families.md](session_families.md); the family code runs unchanged, twice per item):

| pass | designer / user simulator | assistant requests |
|---|---|---|
| 1 | the teacher designs and validates the task; every request is memoized per item | all go to the **student** (recorded with the exact text it wrote) |
| 2 | the same requests come from the memo: same task, same user turns, no new cost | requests before the takeover point replay the student's recorded replies; tools run again; later requests go to the **teacher** |

How the family is wrapped (no edit of `sessfam/*`):
- The family sees `ctx.teacher` = `TeacherView`: `ask` (design) goes to a memoizing copy of the teacher, `client` is the `RoutingClient`.
- `ctx.aux` (user simulator) is a memoizing copy of the aux teacher.
- `free_followup` is forced to 0 and `sessions_per_design` / `samples` to 1, so every assistant request is a turn of the recorded conversation.
- Pass 2 gets `max_tool_rounds` + the replayed rounds.
- A replay whose requests differ from pass 1 (normalized: paths, clock values) is dropped (`takeover:replay_diverged`, option `drop_diverged`).

**The student request.** Our model is served without tool / reasoning parsers (as in capeval). `StudentClient` therefore sends our format:
- the `<tools>` block inline in the system turn;
- the student's own earlier turns verbatim;
- tool results raw (the template wraps them).

The reply's `<tool_call>` blocks stay inline, invalid ones too. The episode runner executes or rejects them exactly as the student wrote them.

**The teacher request after the takeover.** The student's turns are rebuilt from their raw text:
- every `<tool_call>` block becomes a call; an invalid one carries its raw text as the arguments;
- the tool-call ids are reassigned, so each tool result answers a call;
- a hidden note goes at the end of the system turn (§5).

**Chat.**

| inner | per-turn check | wrong turn |
|---|---|---|
| `MtifGenerator` | the accumulated constraints (`check_constraints`), loops, unchanged revision, format | `chat_mode: keep` (default): the failed reply stays, the teacher answers the next user turn. `replace`: the teacher answers the failed turn. The last turn is always `replace`. |
| `BridgeGenerator` | answer language (LID + script + the hr / mt / no / sk markers / judge), the instructed reasoning language (`reasoning_check`), loops | same; 1 + `followups` turns, follow-up user turns written by the aux teacher in the conversation's language |

The student gets no mode flag and no prefill by default (= the capeval "chat" condition, the deployed default). A no-think conversation sends `enable_thinking: false` (our template prefills the empty think block). The teacher keeps the planned mode.

**Records** are synth v0 records (`synth_data.py export` takes the rows).
- Student turns carry `"train": false`.
- `meta`: `student`, `student_label` (the export), `student_model`, `teacher`, `first_error` {step / turn, kind, mode, detail}, `errors` (first 8), `takeover_step` / `takeover_turn`, `takeover_mode`, `error_kind`, `detector` (program / judge), `n_student_turns`, `attempt`, `replay_diverged`, `student_drop_reasons`, `teacher_drop_reasons`.
- A record without a row keeps the student rollout in `meta.rollout` (`store_rollout`).
- `DropReason` got two values:

| value | when | raw text (in `meta.drop_raw`) |
|---|---|---|
| `student_clean` | the student made no error. Stats only; `keep_clean: true` keeps the rollout as a fully trained row. | `student_clean` |
| `takeover` | the takeover gave no row | `takeover:failed`, `:at_start`, `:replay_diverged`, `:never`, `:misaligned`, `:student_error`, `:error` |

## 3. Detectors

Program checks first. Each error has a step and a mode: `keep` = the wrong step and its tool output stay, and the teacher continues after it; `replace` = the teacher writes that step instead.

| kind | sessions (per assistant step) | mode |
|---|---|---|
| `invalid_call` | invalid call JSON, unterminated block, unknown tool, schema violation (`validate_arguments` against the record's schemas) | keep if executed |
| `tool_error` | a tool result `Error: ...` / `{"error"...}`. Off (`tool_error`) for `RecoveryGenerator`, whose injected faults are not the student's. | keep |
| `repeated_call` | the `repeat_limit`-th (3) identical call | keep |
| `format` | unclosed think, empty answer | replace |
| `length` | the reply hit the token limit | replace |
| `no_answer` | a segment ended without an answer (max turns / context) | replace, at the segment's last step |
| `verify_failed` | a failed segment verifier (data / repo / web / explore), or a failed whole-conversation check (api / recovery final state) | replace, at the segment's (conversation's) last step |
| `failed` | a dropped rollout without a localized error (not counted: `host_leak`, `user_turns`, design / `no_task`) | replace, last step |

| kind | chat (per turn) |
|---|---|
| `if_failed` | mtif: a constraint of the turn fails |
| `lang`, `reasoning_lang`, `script` | bridge: wrong answer language / instructed reasoning language / script |
| `loop`, `repeated_text`, `length`, `unclosed_think`, `format` | both |

- `attempts: 2`: when the first takeover fails, the second one replaces the whole failing user turn (its first step).
- A takeover with fewer than `min_student_turns` (1) student turns before it is not run (`takeover:at_start`): that would be plain teacher data.
- **Judge** (optional, off: `judge_turns: true` + `judge`, a typed entry of config/judges/endpoints/registry.yaml; Mistral-5-Flash is not used, user 12-18): the judge locates the first bad assistant turn of a chat rollout the programs found clean. Today it is recorded (`meta.judge_first_bad`); it does not yet trigger a takeover [open].

**The teacher row is checked like the family's own data.**
- Pass 2's drop reasons are recomputed without the ones the student prefix causes: invalid calls, tool errors, repeated calls, format.
- Every teacher step must be valid, and the verifiers must pass.
- Chat teacher turns must pass the same checks, with `retries`.

## 4. Masking

- `scripts/posttrain/anneal/build_chat_mask_data.py`: an assistant message with `"train": false` carries no loss (its span from the header to `<|im_end|>`).
  - Alternatively a row's `meta.train_from_message: k` marks every assistant message before index k.
  - The final `<eos>` is untrained if the last assistant turn is.
  - Rows without the key are unchanged (backward compatible). Rows with every turn untrained drop as `few_loss_tokens`.
  - Implementation: the prefix-token method of `train_turns: last`, with the same prefix check.
  - Tests: `tests/unit/test_build_chat_mask_data.py::test_untrained_messages` / `test_untrained_flag_normalization` [V].
- `scripts/posttrain/sft/build_sft_jsonl.py` keeps an explicit `"train": false` (other messages keep their five keys) and expands `meta.train_from_message`. **Megatron's SFTDataset ignores the flag** [open]: student turns would be trained in the SFT path. The anneal (masked chat) path applies it.
- The student's invalid tool calls stay as text in their (untrained) message. The teacher's turns go through `convert.normalize_assistant`.

## 5. Teacher instruction

After the takeover the teacher's system turn ends with a hidden note (`takeover.SESSION_NOTE`; chat: `CHAT_NOTE`; bridge: a language note). It is never in the row. It says:
- the earlier turns can contain mistakes (invalid / wrong calls, wrong assumptions, wrong results);
- continue from exactly this point, read the latest tool output, check the earlier work, fix it;
- write as if the earlier turns were your own; never mention another assistant or the note.

A teacher turn that mentions another assistant, the note or a takeover is dropped (`note_leak`, `takeover.leak_problems`).

## 6. Serving and the pool run

**Student endpoint.** `config/posttrain/traces/student_takeover.yaml` (the TakeoverGenerator's `student_config`; the plan's teachers stay in `synth_v0.yaml`):

| entry | what |
|---|---|
| `amb_student` | our export behind our vLLM fork, served name `student`, capeval cap_chat sampling (T 0.6, top_p 0.95, top_k 20), 8k tokens per turn, no mode flag |
| `amb_student_flag` | the same with `chat_template_kwargs.mode_flag: true` ("/think" / "/no_think" as the system turn's last line, as `--rl-vllm-mode-flag`) |
| `qwen3_06b_local` | probe stand-in: Qwen3-0.6B through `hf_openai_server.py` on the workstation GPU (chat only: it does not call tools) |
| `ds41flash_api_weak` | probe stand-in: the DS test endpoint, no thinking, T 1.4; with `student_native_tools: true` (tools as `tools=`, its parser's calls re-inlined) |

`generation.think_off` = `{chat_template_kwargs: {enable_thinking: false}}`. Notes on the template (`oellm_autoexp/hf_export/chat_template_oellm.jinja`):
- history keeps its reasoning;
- content that starts with `<think>` is kept as is;
- `enable_thinking: false` prefills the empty think block.

Student export: `ambitious_v4b_fork_bg_fp8_115000`. It is the latest export under `/gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports` [V 12-18] and the one capeval used.

**Pool run.** `config/experiments/korbi/posttrain/takeover_mn5.yaml` → `scripts/posttrain/traces/takeover_run.py`:

| node | role |
|---|---|
| last | serves the export: `serve_vllm.sh <export> 18400 oellm` (DP4 x EP, `--max-model-len 65536`, host 0.0.0.0) |
| the others | `synthgen_run.py` unchanged (imported): DeepSeek-V4.1-Flash serving + the plan part's clients, with `OELLM_STUDENT_URL=http://<student node>:18400/v1` in the environment |

Default: 3 nodes, priority 5, excluded buffer nodes.
- The student node runs the same placement guard and yield. It stops at the teacher side's done marker, on a yield / stop, or at the segment end.
- `aux.nodes=1 aux.teacher_url=...` = student + clients on one node against a running teacher.
- `takeover_run.py` refuses a plan whose `student_label` is not the served export.
- The clients wait up to `wait_student_s` (30 min) for the student.
- `OELLM_STUDENT_URL` reaches the container clients because singularity passes the host environment.

Validated locally:
- `synthgen.py validate` of `takeover_v1.yaml`: 0 errors [V];
- `takeover_run.py --dry-run --dry-nodes a,b,c`: roles, the student server command, all six client commands [V];
- `run_autoexp.py --dry-run --dry-run-root <scratch>`: rendered sbatch with 3 nodes, acc_xehpc, `takeover_run.py` [V].

`pool_teacher.py` is unchanged. Would help there (owner: the teacher-serving session) [open]: a `serve:` block for our exports in `teachers.yaml`, so one code path serves teachers and students (today capeval and takeover use `serve_vllm.sh`).

## 7. Plan and compute

`config/posttrain/synthgen/takeover_v1.yaml`, part T1. It is separate from cool2t_v1 because it needs a checkpoint and a second server, and is re-run per checkpoint. Teacher ds41flash, student amb_student @ 115000.

Expected first-error rates from capeval amb_115000 (chat condition) [est.]:

| task | capeval signal | first-error rate [est.] |
|---|---|---|
| to_mtif | Multi-IF turn 1 / 2 / 3: 55.5 / 24.6 / 10.2 | ~0.9 over 2-4 turns, ~0.45 at turn 1 |
| to_bridge | MGSM answer language 21 % | ~0.5-0.8 (chat prompts are easier than math) |
| to_data | held-out data 26 % | ~0.85 incl. tool errors in solved runs |
| to_recovery / to_api | BFCL multi-turn 4.5, planning 58.8 | ~0.9 |
| to_repo | held-out repo 5 % | ~0.95 |

Volume and cost per attempt [est.]:
- Teacher: completion tokens per attempt = the family's design share (session_families.md §4 probe) + a continuation of ~60 % of a solve; 423 GPU-h per 1B generated teacher tokens (2-node server, 6.3k tok/s, x1.2 prefill).
- Student: ~174 GPU-h per 1B decode tokens (6.4k tok/s per H100 node at C=1024, decode_baseline.md), x1.2 for prefill → ~210.
- Kept = attempts x first-error rate x takeover success (0.5-0.8).

| task | attempts | teacher tok / attempt | student tok / attempt | kept rows | trained tok / row | teacher GPU-h | student GPU-h |
|---|---:|---:|---:|---:|---:|---:|---:|
| to_data | 20k | 8.5k | 6k | ~10k | ~4k | 72 | 25 |
| to_recovery | 20k | 8k | 3k | ~8k | ~2k | 68 | 13 |
| to_api | 15k | 7k | 2k | ~5k | ~1.5k | 44 | 6 |
| to_repo | 5k | 16k | 8k | ~1.5k | ~6k | 34 | 8 |
| to_mtif | 30k | 1.5k | 2.5k | ~20k | ~1.2k | 19 | 16 |
| to_bridge | 20k | 2.2k | 2.5k | ~12k | ~1.5k | 19 | 11 |
| **total** | **110k** | ~0.6B | ~0.38B | **~57k** | | **~256** | **~79** |

- Total ≈ **0.12B trained tokens for ~335 GPU-h** [est.].
- The run is teacher-bound: ~113M teacher tokens per 5 h segment → ~5-6 segments of 3 nodes ≈ 90 node-h ≈ 360 GPU-h with load and idle.
- The student node is underused at this ratio. A second teacher server per student node would halve the wall time [open].

## 8. Probe (workstation, 2026-12-18)

Teacher: the DeepSeek-V4.1-Flash test endpoint (shared with other probes; it stalled and went down several times
during this probe). Student stand-ins (`student_takeover.yaml`): Qwen3-0.6B on the workstation GPU
(`hf_openai_server.py`) for chat; the DS endpoint without thinking at T 1.4 (`ds41flash_api_weak`) for sessions.
Items: written prompts of the 12-17 spec probe. These first-error rates are the stand-in's, NOT our model's (§7
has the capeval-based expectation for amb_115000). Report: `output/takeover_probe/report.json`, `samples.md`.

| task | n | student clean | first-error rate | first error (kind: count; turn) | takeover tried / kept | teacher completion tok / kept row |
|---|---:|---:|---:|---|---:|---:|
| to_mtif (Qwen3-0.6B) | 16 | 5 | 0.69 | if_failed 10, lang 1; turn 0: 2, 1: 7, 2: 1, 3: 1 | 11 / 7 (0.64) | 2.5k (student 1.7k) |
| to_bridge (Qwen3-0.6B) | 16 | 9 | 0.44 | lang 4, reasoning_lang 2, repeated_text 1; turn 0: 4, 1: 3 | 7 / 2 (0.29) | 2.3k |

[V] What the kept rows look like:
- mtif: 4 replace (the teacher rewrites the failed turn), 3 keep. Per kept row 1.3 untrained student turns and 1.4
  trained teacher turns. Example (keep, error at turn 2 `end_phrase`): three student turns with `"train": false`,
  then the teacher's turn 4 satisfies all four accumulated constraints (no commas, 3 highlights, the end phrase).
- bridge: the student answers turn 2 in English after a correct Irish turn 1; the teacher answers turn 3 in Irish.

Why takeovers failed [V]:
- mtif 4: the teacher missed a constraint twice (all_lowercase, num_words), one note leak (caught by the check),
  one endpoint error.
- bridge 5: three endpoint errors; two instructed reasoning languages the teacher did not follow (instructed
  Estonian reasoning -> English; instructed English -> Slovenian), as in the bridge probe (synthetic_data.md §12).

Sessions [V, partial]:
- Qwen3-0.6B never called a tool: 4 / 4 data items were answered at step 0 without a call (also with `tools=` in
  the request, `student_native_tools`). A wrong first answer leaves no student state, so these are
  `takeover:at_start` (no teacher cost). The session tasks of the probe therefore use the DS weak stand-in.
- Recovery: 5 / 7 items were the one-turn plan variants (plan_execute / plan_repair): no state before the error.
  `skip_facets: {plan: [plan_execute, plan_repair]}` now skips them (takeover_v1 too).
- The DS-weak session run was blocked by the endpoint (requests timed out after 120 s from 06:30); no session
  takeover row from a live teacher yet [open]. The session path is covered by the CPU tests (invalid call keep,
  verify-failed replace, clean, never, memoized design, replay without divergence, resumption).

Bugs the probe found (fixed, tests added):
- bridge keep at turn 0 when the follow-up writer then fails left a row ending on an untrained student turn ->
  keep now writes the next user turn first (else replace), and a row needs a trained teacher turn
  (`takeover:no_teacher_turn`);
- no teacher call when the student has no turn before the error (`min_student_turns`);
- a pass-1 rollout that broke after the student was called is `takeover:student_error`, not a design drop.

What this says for the MN5 run:
- Weak students fail at step 0 often. For our model capeval shows the opposite pattern (single-call BFCL 82, Multi-IF
  turn 1 55 %, failures pile up later), so most takeovers should have a student prefix [est.]. The `at_start` share
  of the first segment decides whether `min_student_turns: 0` (teacher rows on the prompts the student fails) is
  worth adding [open].
- The teacher's own constraint / language misses cost 30-40 % of the chat takeovers; `retries: 2` (mtif) is set in
  takeover_v1, bridge has 0 [open: 1].

## 9. How to run

```
# CPU tests (fake student + fake teacher, local sandbox)
python -m pytest tests/unit/synthgen/test_takeover.py tests/unit/test_build_chat_mask_data.py -q
# local probe: Qwen3-0.6B on the workstation GPU (hf_openai_server.py, port 8130) + the DS test endpoint
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --config-name experiments/korbi/posttrain/takeover_probe_local \
  --yes 'aux.tasks=to_mtif to_bridge' aux.n=16
python scripts/posttrain/traces/takeover_report.py report --records 'output/takeover_probe/to_*/*.jsonl' \
  --out output/takeover_probe/report.json --samples output/takeover_probe/samples.md
# MN5 (not enqueued): build the items, sync a snapshot, dry-run, then enqueue
python scripts/posttrain/traces/takeover_report.py items --records <cool2t mtif_spec records> --out <items>/mtif.jsonl
python scripts/posttrain/traces/takeover_run.py --plan config/posttrain/synthgen/takeover_v1.yaml --part T1 \
  --student-model /gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_115000 --dry-run
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --pool /gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 \
  -C $S/config --config-name experiments/korbi/posttrain/takeover_mn5 aux.part=T1 --yes
# export: synthgen_export.py as for every plan (rows -> build_chat_mask_data.py, which applies "train": false)
```

## 10. Open decisions

- **[you] Go for T1** (~335 GPU-h [est.], 3 buffer nodes, ~5-6 segments). It needs the items from the cool2t spec records first; if they do not exist yet, mtif / bridge could start from `bridge_human` / human prompts.
- **[you] Chat mode.** `keep` (the failed reply stays; the teacher recovers on the next turn) vs `replace` (the teacher writes the failed turn). DAgger labels both states. `both` (two rows per item) is a small change.
- **[you] Clean rollouts.** Stats only (default), or keep them fully trained (`keep_clean`, RFT-like self-distillation on verified rollouts)?
- **[you] Mix weight.** Takeover rows are a targeted correction set. They also teach that a context may contain the model's own earlier mistakes. Proposal: inside B5 / B3 / B6 at their natural size (~0.12B), not upweighted until a micro-anneal shows the effect.
- **[open] Megatron SFT path** ignores `"train": false` (only the masked anneal path applies it).
- **[open] The judge** only records `judge_first_bad`; a judge-triggered takeover needs a judge endpoint in the run (any typed registry entry; default off; not Mistral-5-Flash).
- **[open] Live session takeover with a real teacher** is not yet observed (the test endpoint went down); the first MN5 segment is the first live check (`takeover: never` on a few hundred items first is cheap).
- **[open] Per checkpoint.** Re-run on each new export (student_label + out_root); the first-error rate per kind is a cheap progress metric (`takeover: never`).
