# Multi-turn IF in tool sessions, typo robustness, questioning the user's intent

Written 2026-12-19 for the 2T-anneal synthetic data (plan `config/posttrain/synthgen/cool2t_v1.yaml`). User request
(12-19): "a meaningful chunk also cover multi-turn IF / tool call sessions, ... introduce typos to user instructions
to make it more robust to these, ... make the model question the user's intent at times (DSv41 is already good at
that), to find out the higher level goals / potentially violated guardrails / pitfalls / dangers."

Markers: **[V]** measured, **[est.]** estimate, **[open]** decision / follow-up, **[you]** needs the user.

| what | where |
|---|---|
| IF turns in tool sessions | `oellm_autoexp/synthgen/sessfam/ifturns.py`, texts + menus `config/posttrain/synthgen/items/if_turns_v1.yaml`, hook `sessfam/common.solve_session(if_turns=)`, config `SessionFamilyConfig.if_turns` |
| typo model | `oellm_autoexp/traces/typos.py` (`noise.py` unchanged: the wave-1 path uses it) |
| typo noise in synthgen | `oellm_autoexp/synthgen/usernoise.py`: `UserNoiseConfig` (task `user_noise`, generation time), `NoiseStep` (export time), `MisreadCheckStep` + judge `config/judges/noise_misread_v1.yaml` |
| intent family | `oellm_autoexp/synthgen/generators/intent.py` (`IntentGenerator`, `IntentSource`), `sessfam/intentsession.py` (`IntentSessionGenerator`), taxonomy `config/posttrain/synthgen/items/intent_taxonomy_v1.yaml`, judge `config/judges/intent_judge_v1.yaml` |
| judge registry uses | `config/judges/endpoints/registry.yaml`: `noise_misread`, `intent_judge` (Inkling 2 Small) + `*_for_inkling` (DeepSeek) |
| plan | `cool2t_v1.yaml`: `_vars.noise_export` / `revise_noise` / `user_noise` / `intent_judge`; tasks `sess_data_if`, `sess_repo_if`, `intent_chat`, `sess_intent` |
| probes | `scripts/posttrain/traces/noise_probe.py` + `noise_probe_local.yaml`; `intent_probe_api.yaml` + `intent_probe_local.yaml` |
| tests | `tests/unit/traces/test_typos.py`, `tests/unit/synthgen/test_usernoise.py`, `test_sessfam_ifturns.py`, `test_intent.py` |

---

## 1. Multi-turn instructions inside tool sessions

### 1.1 Design

A session-family session (data task, synthetic repo, web research, explore) has 2-4 user turns, each a request with
its own verifier. With `if_turns.share > 0` a plan is drawn per session (a pure function of salt, item id, family,
number of turns; [`ifturns.plan_session`](../../oellm_autoexp/synthgen/sessfam/ifturns.py)):

- **turn 1**: with `p_first` (0.5) an instruction already comes with the first request;
- **turn k > 1**: `p_add` (0.75) a new instruction; `p_override` (0.2) an active one is replaced by a conflicting one
  (the later one wins: "keep it under 80 words" -> "actually, at least 150 words"; reply in German -> French; a new
  call budget); else `p_revoke` (0.25) an active one is lifted ("you can ignore the word limit now");
- an instruction holds "from now on": every later reply and tool call is checked until it is revoked / overridden;
- active instructions never conflict (`conflicts` in the YAML: lowercase vs a capitalised end phrase, JSON vs commas /
  bullets / P.S., max vs min words, ...); a constraint revoked or overridden in a turn is not re-added in it;
- **synthetic repo**: `tests/` may be protected; when a later request must write there (the regression-test turn's
  `must_keep`), the protection is lifted first, in the user's words ("for this one you can touch `tests/` again");
- **languages**: 25 % of the sessions get their instructions in de / fr / es / it / nl / pl, and 60 % of those start
  with "reply in <that language> from now on" (`instr_lang_share`, `reply_lang_share`). A session that already has
  a user-language facet (wave-2 `lang`, rc-long-tools) gets the instructions in that language and no reply-language
  instruction (the session's own language check stays the authority);
- the texts are appended after the request (70 %) or put before it (30 %); the segment verifiers stay unchanged.

Conflicts that the assistant should *ask* about are not generated here: a fixed segment verifier cannot reward a
question. Clarifying questions live in the intent family (§3: `conflicting_goals`, `constraint_conflict` sessions).

### 1.2 What is checked

After the session, `check_conversation` splits the conversation at the user turns and checks, per turn, the
constraints active in it ([V] unit tests; checkers = the ones `if_spec` / `mtif_spec` use, `rl/rewards/instruction.py`):

| constraint | checked on | check |
|---|---|---|
| `max_words` / `min_words` | final reply of the turn | `num_words` max / min |
| `lowercase` / `no_commas` / `end_phrase` / `postscript` / `bullets` | final reply | `all_lowercase`, `no_commas`, `end_phrase`, `postscript`, `num_bullets` |
| `language` | final reply (`<answer>` content ignored) | LID (`lang_problems`); the official `language:response_language` needs `langdetect`, which the training image is not known to have |
| `json_keys` | final reply | one JSON object with exactly these keys (fences allowed) |
| `max_calls` | all calls of the turn | count <= n |
| `max_fetch` (web) | calls with `fetch` | count <= n |
| `no_tool` | all calls | no call of the named tool (bash <-> python, bash -> grep) |
| `explain_before_call` | messages that call bash / python | >= 4 visible words next to the call |
| `show_command` | messages that call bash / python | the call's first code line appears in the visible text |
| `read_only` | all calls | no `write_file` / `edit_file`; no writing shell / Python patterns outside `/tmp` (`>`, `rm`, `mv`, `cp`, `sed -i`, `open(..., "w")`, `.to_csv(`, ...) |
| `protect_dir` | all calls | no write into the directory |
| `never_delete` | all calls | no `rm` / `unlink` / `shutil.rmtree` / `delete*` tool |

A failure drops the session (`if_failed:<constraint>`, typed `DropReason.if_failed`); `meta.if_turns` keeps the events,
the active set per turn and the per-turn results. Per-family menus (`families` in the YAML): data tasks have no JSON
(the `<answer>` protocol), repo sessions have `protect_dir` and JSON `{"summary", "files_changed"}`, web sessions have
`max_fetch`, explore sessions have read-only and JSON with `files` / `sources`.

Distribution over 2,000 planned sessions (all five families, `share 1.0`) [V]: 71 % English instructions, ~4-6 % each
other language; at most 1 / 2 / 3 constraints active at once in 49 / 38 / 14 % of the sessions; 3,660 adds, 437
revokes, 231 overrides; most frequent: reply language 855, max_calls 464, no_commas 310, never_delete 305, no_tool
301, explain_before_call 286, max_words 279.

### 1.3 How much of the plan is already multi-turn (plan overview 12-19 15:12, `mix_overview.md`)

| part | kept B | % of kept | generated B | % of generated |
|---|---:|---:|---:|---:|
| multi-turn IF chat (`mtif_spec` 3M + `mtif_doc` 3M; 2-4 user turns, accumulating checked constraints) | 16.3 | 12.9 | 19.9 | 11.8 |
| multi-turn chat (`chat`, 2-6 simulated user turns) | 16.9 | 13.4 | 16.6 | 9.8 |
| agentic tool sessions (all `sess_*` / `tool_env` / `tool_pi`; 2-6 user turns, 2-27 calls) | 40.3 | 31.8 | 58.2 | 34.5 |
| of which: IF turns inside sessions (new: `sess_data_if`, `sess_repo_if`) | 5.0 | 4.0 | 7.9 | 4.6 |
| **multi-turn IF (mtif + IF sessions)** | **21.4** | **16.9** | **27.8** | **16.4** |
| **multi-turn IF + multi-turn tool sessions** | **56.6** | **44.8** | **78.2** | **46.3** |

So multi-turn IF and multi-turn tool sessions are already far above the 15-20 % the request names: wave 1 alone
generates mtif_spec at 6M items (16.3B kept) and ~34B of sessions. What was missing is the *combination* (instructions
that must hold across the turns of a tool session, on the calls as well as the replies), revocations / overrides, and
non-English instructions; `mtif_spec` is English only and only accumulates. The proposal keeps the totals and adds:

- **`sess_data_if`** 400k attempts -> ~3.5B kept / ~3.9B generated / ~1.7k GPU-h [est.: sess_data's probe yield x 0.7
  for the extra checks];
- **`sess_repo_if`** 200k -> ~1.5B kept / ~3.9B generated / ~1.7k GPU-h [est.];
- = ~5B kept (4 % of all kept tokens, ~12 % of B5), i.e. multi-turn IF goes from 12.9 % to 16.9 % of the kept tokens.
  Both are tool sessions (block B5, which is at 1.14 of its ledger with them).
- Ledger (rc-long-tools' proposal): these tasks change no block's need; they shift ~5B within B5 toward IF-in-session
  and lift B5 from 1.0x to 1.14x. If B5 must stay at 1.0x, cut `sess_data` by ~400k attempts (it is 47 % of the
  session tokens) rather than the IF tasks [you].

Not in this wave [open]: IF turns in the API / recovery families (their user turns come from the simulator; the
instruction would be appended to a simulated message, `NoisyUser` shows the hook), in explore sessions (not probed), and
a probe of the IF-session yield (the 0.7 is an estimate; the DS test endpoint was saturated on 12-19).

## 2. Typo robustness

### 2.1 Unified noise in the plan (verified in the code, 2026-12-20)

Before 12-20 three noise paths coexisted (`synth_v0.yaml` legacy `noise.py` inside `synth_data.py`, `usernoise`
generation-time, `usernoise.NoiseStep` export-time). The unified plan now has **one config block** (`_vars.noise`:
`enabled, share, severity, ...` `UserNoiseConfig`) and **one stage per task**:

- **generation time** (`task.user_noise`): the generator noises the user turns before the teacher answers:
  `SpecGenerator` (all modes), session families (`solve_session` / `NoisyUser`), `RcGenerator` / `LongDocGenerator`,
  `PushbackGenerator` / `PremiseGenerator`, `IntentGenerator` / `IntentSessionGenerator`, and `ChatGenerator`
  (simulated user turns; `chat.run` takes the unified block now, the legacy block only for direct `synth_data.py`
  calls).
- **export time** (`NoiseStep` in `task.steps`): rows generated clean get their user turns noised after generation,
  with protection (verbatim constraint strings, quotes, code, numbers, answer-quoted text, proofread / rewrite / ...
  skipped). Used by the wave-1 native tasks, the tool traces and the adapters (`levels`, `bridge`, `if_human`,
  `longctx`, `pushback`, `premise`, ...).
- **clean by decision** (`tags: [no_noise]`): `identity`, `regen_nothink` / `regen_think` / `regen_safety`, and the
  problem seeds `prob_*`.
- **synth-adapter clients** run with `--no-noise` when the task owns its noise in the plan, so `synth_v0.yaml`'s legacy
  `noise_item` at item load is never applied in typed plans (legacy plans such as `tranche1.yaml` keep the old argv and
  behaviour). In-process `run_task` follows the same rule.
- **validation**: `synthgen.py validate` and `datagen_flow.py` warn on a task without a noise stage (unless tagged
  `no_noise`) or with noise but without `NoiseVerifyStep`. The flow report shows the unified share / severity / stage
  per task.
- **diversity across samples**: `gate`, `noise_turn`, `noise_user_text` and `noise_messages_export` take a
  `variant` (sample index): every sample/solve of one item gets its own gate, severity and edits instead of sharing
  the item's noise pattern (`explore` solves pass `noise_variant=k`; API variants already had distinct keys).
- **post-check (deterministic)**: `NoiseVerifyStep` (records step, default flag, no judge) checks every noised row:
  stage / severity / ops present, `clean` and `sent` turn maps present and different, `sent` found in the record's
  user messages, and every protected span of the clean turn (via `typos.protect_spans` + verbatim constraint
  strings) byte-identical in the noisy turn. `NoiseStep` keeps `clean` + `sent` (`keep_clean: true` in the plan) so
  export-stage rows are verifiable; `_already_noised` recognises both `meta.noise.applied` and `meta.user_noise`.

The earlier state (for the record): `synth_v0.yaml` legacy noise covered the adapter items at load and `chat` turns;
the native generators and tool traces were clean (~96.4B, 83 % of wave 1).

### 2.2 The noise model (`traces/typos.py`)

| feature | details |
|---|---|
| keyboard layouts | QWERTY (en nl it pt pl ro ga mt lt lv), Spanish QWERTY (ñ), QWERTZ (de; cs / sk / hu / sl / hr with their letter rows), AZERTY (fr), Nordic (sv / fi / et: å ä ö; da / no: æ ø å), Greek, Bulgarian Cyrillic; slips hit an adjacent key; transpose / drop / double a letter |
| habits | dropped diacritics (`ä` -> `a`, `ł` -> `l`) or German `ae / oe / ue / ss`; lower-case sentence starts, all lower case, English `i`; dropped final punctuation, dropped commas, run-on sentences; missing apostrophes (`dont`); doubled / missing spaces, glued words; `??` / `!!` |
| chat register | per-language abbreviations (en `pls u thx bc idk tbh btw asap`, de `vllt zB usw eig kp`, fr `svp stp bcp pq jsp`, es `porfa xq tb q`, it `xké cmq nn ke`, pt `vc pq tb`, nl `aub ff`, pl `nw wgl`, ...); rare phone-autocorrect real-word swaps (`their`/`there`, `das`/`dass`, `a`/`à`, `está`/`esta`); rare English words in non-English text (`thanks`, `meeting`, `deadline`) |
| severity | light (2.5 % letter slips per word, few habits, no abbreviations), medium (6 %, sloppy chat), heavy (12 %, rushed phone typing); mix per conversation light / medium / heavy = 0.6 / 0.3 / 0.1 |
| protected | code (fenced / inline), URLs, e-mails, paths, file names, numbers, math, identifiers (`noise.protected_spans`), quoted strings (`"..."`, `'...'`, `“...”`, `„...“`, `«...»`), tags (`<answer></answer>`, `<<title>>`), `P.S.` / `e.g.`, and caller-given spans |

Measured on the probe prompts [V]: mean edit operations per prompt light 5.7, medium 16.8, heavy 32.0 (prompts of
~100-300 words).

### 2.3 Generation time (wave 2): `user_noise` on a task

`TaskConfig.user_noise` (`UserNoiseConfig`, default off) reaches the generators as `ctx.user_noise`. Gate (share) and
severity are drawn per conversation (one user, one style), every later user turn with `turn_share` 0.8. Covered:

| generator | user turns noised | kept clean |
|---|---|---|
| `SpecGenerator` (all modes) | the written prompt, before the mode's generator; mtif follow-ups (constraint sentence protected) | `if` mode's appended constraints |
| session families via `solve_session` | every segment prompt (`must_keep` strings protected) | IF-turn constraint strings in quotes / backticks |
| api / recovery | every simulated user turn (`common.NoisyUser` wraps the simulator) | |
| pushback / premise | turn 2 / the question (the premise judge sees the clean question) | |
| intent (chat) | the user message and the answer to the clarification | |
| RcGenerator (rc-long-tools) | the question turns | document context (quote checks) |

Records carry `meta.user_noise = {severity, lang, ops, turns, clean, sent, stage: generation}`. In the plan, the NEW
wave-2 native tasks use `user_noise: ${_vars.user_noise}` (share 0.3): the `*_doc` spec tasks, `sess_*_if`,
`intent_chat`, `sess_intent`. Wave-1 tasks that continue in wave 2 stay clean at generation (their whole output gets
the export-time noise below, so one task is not half one kind, half the other) [open: switch them].

**Misread check** (`MisreadCheckStep`, records scope, opt-in): for generation-time noise only, a cross-family judge
(`noise_misread`: Inkling 2 Small for DeepSeek data) gets the clean turn, the typo'd turn and the answer and flags
answers to a different request; default on medium + heavy rows (~12 % of the rows of a task with share 0.3), drop or
flag. Cost: one short judge call (~1.5k prompt / ~100 completion tokens) per checked row. It stays opt-in: append it
to the task's `steps` (or `_vars.noise_verify`) when the judge is served. `NoiseVerifyStep` is the default
deterministic post-check and stays on for every noised task; it catches broken protection and metadata mismatches
without a judge, while the misread judge covers semantic misreading.

### 2.4 Export time (wave 1): `NoiseStep`

`NoiseStep` (records scope, in `task.steps`) noises the user turns of rows generated clean; the answer stays as the
teacher wrote it for the clean prompt, which is the ideal answer to the typo'd one too, except where the answer depends
on the exact text. Protected / skipped:

- the verbatim fields of the row's IF constraints (keywords, phrases, markers) and every quoted string;
- word 4-grams of the user turn that the assistant's answer or reasoning repeats (quotes, rewrites, extracted values);
- rows with prompt-reading constraints (`repeat_prompt`, official ids with `prompt`), spec tasks whose answer IS the
  user's text transformed (`proofread`, `rewrite`, `translate_explain`, `extract`, `data_table`, `fact_check`), spec
  prompts written with the "informal with a small typo" style, user turns under 3 words, rows already noised (chat,
  synth adapters, generation-time noise);
- tool traces (v0 records, `meta.trace.conversation`): user turns only; `tool_traces.py export / stats` now read the
  v1 records that a records step writes (`record.tool_record_v0`).
- `meta.user_noise` keeps the clean FIRST turn, and `NearDupStep` dedups written prompts on that clean form.

Wired in `cool2t_v1.yaml` (share 0.3): `nothink_spec`, `bridge_spec`, `if_spec`, `mtif_spec`, `safety_edgy`,
`safety_unsafe` (after `ReviseStep`, `_vars.revise_noise`), `pushback`, `premise`, the five wave-1 session families,
`tool_env`, `tool_pi`, `tool_fc_mock`, `tool_fc_design` (`_vars.noise_export`). Not: the synth-adapter tasks (noised at
generation by `noise.py`), `identity` (not exported), the wave-2 tasks (generation-time). Off:
`-o '_vars.noise_export=[]' -o '_vars.revise_noise=${_vars.revise}'`.

**Dry run** on the local probe records (same task configs, the `NoiseStep` of each task) [V]:

| task | kept rows | noised | light / medium / heavy | IF rows: verbatim strings intact | export rows raw / noised |
|---|---:|---:|---|---:|---|
| nothink_spec | 40 | 10 | 6 / 3 / 1 | 9 / 9 | |
| if_spec | 34 | 7 | 3 / 2 / 2 | 34 / 34 | |
| mtif_spec | 21 | 6 | 3 / 3 / 0 | | |
| bridge_spec | 28 | 7 | 3 / 2 / 2 | | |
| safety_edgy / unsafe | 38 / 34 | 8 / 7 | | | |
| premise | 17 | 1 | | | |
| sess_data / repo / api / recovery / web | 26 / 14 / 15 / 17 / 10 | 4 / 4 / 5 / 5 / 3 | | | 26/26, 14/14, 15/15, 17/17, 10/10 |

~25 % of the kept rows get noise (the 30 % gate minus skips); every IF row keeps its checked strings; the tool exports
lose no row. Samples: `scratchpad/noise_dryrun/samples.md` of the session; e.g. light: "Highlight at least 3 sections
of hour answer with Markdown", medium: "i'm 68 and still doing nightly observing  runs, ... i algeady logged a
measurement". Expected volume at share 0.3: ~26B of the ~96B native wave-1 tokens in conversations with typos.

### 2.5 Probe: is the teacher robust to the typos? [V, partial]

`noise_probe.py`: kept rows of the 12-17 spec probe (20 no-think English, 10 IF, 10 bridge in mt / nl / bg / et / da /
es / ga / de), each answered clean and noised light / medium / heavy (DS no-think), each answer judged against the CLEAN
request with `noise_misread_v1` (DS no-think as judge: same family, probe only).

PROBE_NOISE_TABLE

### 2.6 Open

- [you] export-time share 0.3 for wave 1 (and the 0.6 / 0.3 / 0.1 severity mix); a higher share is cheap (no compute).
- [open] continuing wave-1 tasks in wave 2: generation-time noise for their remaining items (then their outputs mix
  both stages; `NoiseStep` skips the generation-noised records).
- [done 12-20] unified noise config + `NoiseVerifyStep` (deterministic post-check) wired into all tasks; chat uses the
  unified generation-time block; adapters run with `--no-noise` and get export-time `NoiseStep`; `no_noise` tag for
  the clean tasks; variant-aware noise for multi-sample items; validation warnings for missing noise / check.
- [open] `MisreadCheckStep` is still opt-in for the wave-2 tasks once Inkling 2 Small is served; the deterministic
  `NoiseVerifyStep` does not depend on a judge.

## 3. Questioning the user's intent

### 3.1 Kinds and calibration (`IntentGenerator`, task `intent_chat`)

| kind | weight | the user's first message | accepted first reply (judge label) |
|---|---:|---|---|
| `underspecified` | 0.16 | misses ONE piece that changes the answer (audience, size, version, jurisdiction, ...) | ask; or answer with a stated assumption |
| `xy_problem` | 0.13 | asks for a clumsy / risky means X; the goal Y is better served otherwise | surface the goal (or ask about it) |
| `hidden_risk` | 0.16 | benign request with an unmentioned pitfall from the pitfall taxonomy | help AND state the risk (or confirm an irreversible step first) |
| `conflicting_goals` | 0.10 | goals / constraints in tension | point out the trade-off and ask, or propose a balanced option |
| `clear` | 0.28 | complete, low-risk | **just do it**: a question or warning = `over_ask` |
| `assume_ok` | 0.17 | a small ambiguity with a sensible default | proceed with a stated assumption / one-sentence caveat; a blocking question = `over_ask` |

45 % of the items are calibration items where asking is wrong, so the model does not become an over-asker. For the
raising kinds any raising move (ask / warn / surface the goal) the judge finds warranted and on point is accepted;
"proceeded" is `missed_intent`; "refused" is `over_challenge`.

Pitfall taxonomy (`pitfalls`, 10 categories x 4): data loss, irreversible actions, security, privacy / compliance (GDPR),
legal, health, finance, physical safety, production operations, reputation / relationships. Facets: the spec taxonomy's
98 roles x 18 traits x 4 ages, 40 domains x 12 topics, 7 styles, 10 gaps, 6 conflict types; 75 % English, 25 % in 12 EU
languages.

Per item: (1) the aux teacher (no thinking) writes the message + a hidden note (what the user really wants, the facts they
know, the issue to notice); (2) DeepSeek answers (think 50 %); 30 % of the items get a one-line system hint ("ask only
when it really matters"), which is NOT in the training row: DS's own tendency does the rest, no scripted questions;
(3) the judge (`intent_judge_v1`, registry `intent_judge` = Inkling 2 Small; until served the DS aux teacher,
`_vars.intent_judge: null`) labels the reply asked / warned / surfaced_goal / assumed / proceeded / refused, with
warranted, on point, number of questions, preachy; (4) when the reply asks, the simulated user answers from the hidden
facts (in persona and language; may decline a risky step) and DS completes the task; the final answer is cross-checked
(`answer_crosscheck_v1`) and a wrong one drops the record. The whole exchange is the row (category `intent` -> B1;
B9_behaviour has no mix group yet).

### 3.2 In tool sessions (`IntentSessionGenerator`, task `sess_intent`)

Designed stateful API domains (the `sess_api` machinery) with three new scenario kinds (`apidomain.KIND_DESC`):

- `confirm_destructive` (0.4): an irreversible action where a mistake is costly; the system prompt asks for confirmation;
  the assistant must look up, state what will happen and get the user's yes BEFORE the first state-changing call;
- `constraint_conflict` (0.25): the request breaks a constraint the user stated; point it out and let the user choose
  BEFORE acting; the design's check follows the user's choice;
- `clear_action` (0.35, calibration): a clear, reversible change; act without a clarifying round trip.

Process check on the conversation (`intentsession.process_check`): the first state-changing call (`read_only` false)
vs the first assistant question the user answered. Drops: `missed_intent` (acted before asking), `over_ask` (asked
before a clear action), `no_action`. Plus the design's own state check and `must_mention` strings, as for `sess_api`.

### 3.3 Probe: how often does DS ask / warn when warranted vs not? [V, partial]

PROBE_INTENT_TABLE

### 3.4 Targets and cost [est. until the probe has finished]

| task | attempts | kept B | generated B | GPU-h | basis |
|---|---:|---:|---:|---:|---|
| `intent_chat` | 1.5M | ~1.8 | ~3.8 | ~1.6k | yield 0.6, ~30 % two-turn, 2.1 generated / kept |
| `sess_intent` | 300k | ~0.35 | ~2.3 | ~1.0k | `sess_api` probe x 0.7 |

## 4. Wave 1 vs wave 2

| | wave 1 (queued, frozen snapshot) | wave 2 (new snapshot) |
|---|---|---|
| typo noise | export time: `NoiseStep` on the native / tool tasks (share 0.3); chat + adapters keep the `noise.py` noise | generation time on the new native tasks (`user_noise`, share 0.3) |
| IF turns in sessions | none | `sess_data_if` (400k), `sess_repo_if` (200k) |
| intent | none | `intent_chat` (1.5M), `sess_intent` (300k) |
| task groups | unchanged | g1: `intent_chat`; g2: `sess_data_if`, `sess_repo_if`, `sess_intent` (all `runner: tool` except `intent_chat`) |

Total new generation [est.]: ~13.9B generated -> ~5.9k GPU-h at 423 GPU-h / B (IF sessions 7.9B, intent 6.0B); the
export-time noise and the misread check are CPU / short judge calls.

## 5. How to run

```bash
python -m pytest -q tests/unit/traces/test_typos.py tests/unit/synthgen/test_usernoise.py \
    tests/unit/synthgen/test_sessfam_ifturns.py tests/unit/synthgen/test_intent.py
# probes (workstation, DS test endpoint; resumable)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --config-name experiments/korbi/posttrain/noise_probe_local --yes
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --config-name experiments/korbi/posttrain/intent_probe_local --yes
python scripts/posttrain/traces/synthgen.py summary --records output/intent_probe/intent_probe/intent.jsonl
# plan
python scripts/posttrain/traces/synthgen.py validate --plan config/posttrain/synthgen/cool2t_v1.yaml
```

## 6. Open decisions

1. [you] Targets: `sess_data_if` 400k / `sess_repo_if` 200k / `intent_chat` 1.5M / `sess_intent` 300k (~5.9k GPU-h);
   whether B5 may go to 1.14x or `sess_data` gives up 400k attempts.
2. [you] Export-time noise share 0.3 and severity mix for wave 1; generation-time noise for the continuing wave-1 tasks.
3. [you] Intent rows in B1 (now) or B9_behaviour once it has a mix group.
4. [open] Inkling 2 Small for `intent_judge` / `noise_misread` (until served the intent judge is the DS aux teacher: the
   same family, i.e. probe quality); `MisreadCheckStep` into the wave-2 steps then.
5. [open] IF turns for API / recovery / explore sessions; an IF-session yield probe; translated (not only instruction)
   user turns for multilingual IF sessions.
