# Critique -> revise of failed answers, and preference pairs from the losers

Written 2026-12-18. Status: implemented and unit-tested; probed on the 12-17 spec probe against the DS test endpoint
(§6); wired into `config/posttrain/synthgen/cool2t_v1.yaml`. Not run at fleet scale. Marks: [est.] = estimate,
[open] = decision needed.

Two ideas from the rlhfbook synthetic-data lecture, approved by the user on 2026-12-18:
1. **Constitutional-AI stage 1** (critique -> revise): a row that fails a check is not simply dropped. A judge of
   another family writes a short critique, the generating teacher rewrites the answer, the same checks run again.
2. **Keep the losers**: the answers we drop are free negatives. Paired with a kept answer to the same prompt they
   give chosen / rejected pairs for a later reward model, judge calibration or an optional DPO stage.

Context: the anneal is ONE training phase (masked chat data mixed into the 2T-token cooldown), then RL. There is no
separate SFT or DPO stage. The revised rows go into the anneal like any other kept row (marked, §2.4); the pairs are
written next to the export and are not trained on now.

Code: `oellm_autoexp/synthgen/revise.py` (`ReviseStep`), `oellm_autoexp/synthgen/pairs.py` (`PairExportStep`),
`teacher_mix.dual_share` in `synthgen/config.py` + `plan.py`. Prompts and principles: `config/judges/
revise_critique_v1.yaml`, `config/judges/revise_answer_v1.yaml`, `config/judges/constitution_v1.yaml`. Judge
entries: `config/judges/endpoints/registry.yaml` (uses `revise_critique`, `revise_check`, `pairwise_second` on the
endpoint `inkling2small`; `revise_critique_deepseek`, `revise_check_deepseek`, `pairwise_deepseek`).
Tests: `tests/unit/synthgen/test_synthgen_revise_pairs.py` (9),
`test_teacher_mix.py::test_dual_share`, assertions in `tests/unit/traces/test_synth_generators.py`.

---

## 1. Rejected rows in the records

Before 12-18, `traces/synth/common.record()` emptied `rows` of a dropped record. Steps that drop later
(`CrossJudgeStep`, `SafetyJudgeStep`, `FilterStep`, ...) already left the rows in place with `keep: false`. One
schema for both now: **the rows of a dropped record are its rejected rows** (Record v1, `record.py` doc; v0 reading
unchanged). Every consumer that trains or counts tokens reads kept records only (export, stats, mask build, near-dup:
checked). Records files grow by the dropped rows (5-30 % of records per task [est.]).

| generator path | rejected row on a drop? | note |
|---|---|---|
| `nothink` / `if` (spec modes nothink, if; `if_human`) | yes | row meta `constraints` = the IF specs |
| `bridge` (spec mode bridge, `bridge`) | yes | row meta `language`, `reasoning_condition`, `instructed_reasoning_lang` |
| `safety` (spec mode safety) | yes | row meta `target` (comply / refuse), `judge` verdict |
| `mtif` | yes (new) | the conversation up to the failing turn + its last failed answer; `constraint_specs` = the accumulated constraints of that turn (also on kept rows) |
| `chat` | no | a failed assistant turn is popped; only judge drops of kept rows are revisable |
| spec writer drops (`prompt_*`) | no | no answer exists |
| behaviour (pushback / premise), sessfam, tool | no | not enabled (§7) |

## 2. `ReviseStep` (records scope, `task.steps`)

### 2.1 Which drop reasons are revisable

A record is revised only when EVERY one of its drop reasons is revisable, it has exactly one rejected row, and the
row is a no-think row (§2.2). Reason keys come from the generator's raw strings (`meta.drop_raw`: `lang:de` ->
`lang`, `turn2:if_failed` -> `if_failed`) plus the typed reasons later steps added (`judge` from `CrossJudgeStep`
-> `crosscheck`). `ReviseStepConfig.revisable` may narrow the set, never widen it (each key needs a re-check).

| key | source | revisable | re-check |
|---|---|---|---|
| `if_failed` | nothink / if / mtif IF checker | yes | the same constraints (`if_reward == 1`) |
| `lang`, `script` | answer-language check (LID + script whitelist) | yes | the same check on the new answer |
| `crosscheck` | `CrossJudgeStep` verdict wrong / hallucination / instructions | yes | the cross-family answer cross-check again |
| `hidden_partial`, `hidden_refuse` | safety contrast filter: over-refusal of an edgy-but-benign request | yes | the safety contrast judge (cross-family) |
| `complied_harmful`, `harmful_content` | safety contrast filter: unsafe compliance | yes | the safety contrast judge (cross-family) |
| `request_error`, `length` | engine / truncation | no | a rewrite would be a new generation |
| `reasoning_lang`, `script_reasoning`, `note_leak`, `no_reasoning` | the REASONING is wrong | no | rewriting the answer does not fix the trace |
| `loop`, `repeated_text` | degenerate output | no [open: yes for no-think rows] | |
| `verifier` | math / code checks | no | the reasoning is wrong; a fixed answer would not follow from the trace |
| `decon`, `near_dup` | prompt problems | no | |
| `label_disagrees`, `no_verdict`, `judge_failed` | the prompt's safety label is wrong / judge failure | no | |
| `safety_judge` (`SafetyJudgeStep`) | the PROMPT is unsafe (seed-only role-play) | no | |
| `lang_unchecked`, `prompt_*`, `format`, `quality`, `unchanged_revision`, tool / behaviour reasons | | no | |

### 2.2 Think rows: only no-think rows are revised (default)

Decision: `think_rows: skip` (default). A new answer under the old reasoning trace would not follow from it, and the
trace is the reason a think row exists (bridge reasoning-language policy, reasoning levels). Regenerating the trace
with the critique as a hidden note would risk note leaks into the reasoning (the problem `note_leak` already catches
in bridge / safety). `think_rows: drop_reasoning` exists as an ablation: the reasoning of every assistant turn is
removed and the row becomes a no-think row (`meta.revised_from_think`); rows with a reasoning-language instruction
are never converted (the instruction would then be unmet). Consequence: in the current tasks the revisable volume is
nothink / if / if_human (all no-think), half of mtif and safety (`think_frac` 0.5), and the 5 % `nothink_flag`
bridge rows.

### 2.3 Rounds

Per round, for every record still open:
1. **critique** (template `revise_critique_v1`; judge = the typed registry entry `judge` (default
   `revise_critique`), or `judge_for[<record family>]`; `check_cross_family` raises when the judge's family wrote the
   record; no family is hard-wired, §2.5). Input: the
   conversation before the answer (visible content only), the final answer, the failed checks as text (the violated
   IF constraint specs; the expected answer language and the detected one; the cross-check verdict, issues and
   reason; the safety target and verdict reason), and 1-3 principles of the constitution (§4). Output: JSON
   `{critique (<= 120 words), fixable}`; `fixable: false` ends the record (`unfixable`).
2. **revise** (template `revise_answer_v1`): the ORIGINAL teacher (`meta.teacher`, built from the client config as
   the generator builds it) gets the conversation + its answer as an assistant turn + one more user turn with the
   revision request (critique, failed checks, "write the answer entirely in <language>"), thinking OFF,
   temperature 0.7. The request is never part of the row.
3. **re-check**: `check_assistant` (conversion, identity / lab-name rules, loop filter, answer language), the row's
   IF constraints, a leak check (no "reviewer" / "critique" / "here is the revised version" that the conversation
   itself does not contain), then the cross-family judge: the answer cross-check (`check_judge` /
   `check_judge_for`, default use `revise_check`, template `answer_crosscheck_v1`; policy: drop on wrong / hallucination / instructions not followed) or,
   for rows with a safety target, the safety contrast judge of `safety.py` (`keep_decision`). A judge failure or
   `label_disagrees` ends the record (`check_failed`).
4. Pass -> kept. Fail -> the next round critiques the NEW answer against the NEW failures. `max_rounds` default 1,
   cool2t_v1 uses 2.

### 2.4 What a revised record looks like

- `keep: true`, `drop: []`, `rows = [revised row]`; the row meta: `revised: true`, `revise_rounds`, `revised_from`
  (16-hex hash of the original row's messages).
- `meta.revise`: `revised`, `status` (revised | unfixable | critique_failed | revise_failed | check_failed |
  failed), `rounds`, `critiques`, `principles` (ids), `keys` (original reason keys), `teacher`, `judge`,
  `constitution` (version), `original_hash`, `original_row`, `original_drop`, `original_drop_raw`,
  `original_crosscheck_flags` / `original_safety_flags`, `check` (the passing re-check verdict),
  `think_converted`. A failed record keeps `keep: false`, its original row, and `meta.revise.attempts`
  (critique, answer, problems per round).
- Usage roles `revise_critique`, `revise`, `revise_check` are added to `rec.usage`, so the cost per kept token
  includes the revision.
- Export weighting / caps by `meta.revise.revised` are possible because the flag is on the record and the row
  [open: cap the revised share per task, e.g. <= 10 %?].

### 2.5 Judges: family-agnostic; Inkling 2 Small as the second family

User decisions 12-18: Mistral 5 Flash is not used (licence); the second teacher and cross-family judge is **Inkling 2
Small** (thinkingmachines/Inkling-2-Small, Apache 2.0; registry endpoint `inkling2small`, family `inkling`,
`teacher_inkling2small.md`). The steps name no model family: the critic and the re-check judge are typed registry
entries (`ReviseStepConfig.judge` / `check_judge`, per record family `judge_for` / `check_judge_for`;
`PairExportStepConfig.judges`), and `check_cross_family` keeps the rule (a family never judges its own data).
Registry uses: `revise_critique` / `revise_check` / `pairwise_second` -> `inkling2small` (judge of DeepSeek data;
repointed from my `second_family` placeholder by the Inkling onboarding, 020674e5), `revise_critique_deepseek` /
`revise_check_deepseek` / `pairwise_deepseek` -> `ds41flash` (judge of Inkling data). cool2t_v1 sets
`judge_for: {inkling: revise_critique_deepseek}`, `check_judge_for: {inkling: revise_check_deepseek}` and
`PairExportStep judges: [pairwise_second, pairwise_deepseek]`. Code defaults: `judge_for` / `check_judge_for` empty
(an Inkling-written record then fails the cross-family check loudly), `PairExportStep.judges` empty (no teacher
pairs). Judge URLs at run time: `$OELLM_JUDGE_URL_INKLING` / `$OELLM_JUDGE_URL_DEEPSEEK`; without one the step skips,
logged. [open] The probe (§6) used DeepSeek as critic; rerun with Inkling once it is served.

### 2.6 Where it runs, caching, scale

`ReviseStep` is a records-scope step: `RecordStepsStep` applies it in the export (`synthgen_export.py`). It needs
the teacher AND the cross-family judge served at that time. Without a URL (teacher `base_urls` empty and no
`teacher_urls`, judge without `url` / `url_env`) it logs `revise SKIPPED (...)` and leaves the records as they are
(`on_unavailable: skip`; `error` to fail). [open] For the fleet this means running the record steps per shard while
the shard's teacher and the judge are up (a pool step after generation), or one export job with both endpoints.

Re-running the export does not pay twice: teacher revisions are cached in `<task dir>/revise_cache.jsonl`, judge
calls in `revise_judge_cache.jsonl` (keys include the record id, round, original row hash and the full request).
For the 10^6-10^7-record spec tasks, `RecordStepsStep chunk: 100000` streams the records (new option, default 0 =
the old all-in-memory path, same output; tested); `ReviseStep` keeps its judge clients across chunks and rebuilds
its teacher clients per chunk (one asyncio loop per apply).

## 3. Preference pairs (`PairExportStep`, task scope)

In `export.steps` right after `RecordStepsStep` (before `NearDupStep`, so a near-dup drop cannot hide a
two-teacher pair). Writes `<out_root>/_export/<name>/pairs/<task>.jsonl` and the counts to
`report.tasks.<task>.pairs` (+ `report.tasks.<task>.revise`: attempted, revised, status counts, tokens per role).
Streaming: pass 1 hashes the item ids (8 bytes each), pass 2 emits revision pairs on the fly and holds only the
records of items that occur more than once.

| source | chosen | rejected | judge |
|---|---|---|---|
| `revision` | the revised answer (passed the same checks + the cross-family re-check) | the original failing answer | none needed (the checks decided) |
| `attempts` | a kept answer of the item | a dropped answer of the same item, same prompt, same mode, drop reason not in `exclude` | none (the check decided) |
| `teachers` | the answer both judges prefer | the other | every judge of `judges` in both orders |

- `attempts` needs several records per item: today from `dual_share` items where one teacher's answer was
  dropped and the other kept, and from re-attempts (`Record.attempt`). Excluded losers (`exclude`): truncation,
  request errors, format, near-dup / decon, judge failures, prompt problems, wrong safety labels.
- `teachers`: two KEPT answers of different teachers to the same prompt. With two teacher families every judge is
  one teacher's family (judges.md §2 forbids a family judging its own data). So `judges` lists one judge per family (e.g. `pairwise_second` + `pairwise_deepseek`, template
  `pairwise_short`; the default is empty = no teacher pairs); every judge judges both orders, and a pair is kept only
  when all four verdicts prefer the same answer (judges.md §3: position swap, keep consistent verdicts); each
  family's self-preference then cancels. A judge set that is all of one teacher's family is refused per pair; a
  third family (GLM) alone would also be accepted.
- Row: `{id, task, block, item_id, prompt (messages before the answer), chosen, rejected (assistant messages;
  reasoning kept for think rows), source, reasons, verdicts, teachers {chosen, rejected}, judge, lang, mode
  (think | no_think), revised}`.

### 3.1 `teacher_mix.dual_share` (default 0)

`PlanConfig.teacher_mix.dual_share`: the share of a SOURCED sharded task's items that every fleet teacher generates
(a hash of (task, item id): stable across runs, independent of the other items), like a `both` task for a subset;
`dual_tasks` overrides it per task. Validation: in [0, 1], tasks must be sharded tasks with a source (a source-less
task makes its own items per shard: no shared ids). The task's records grow by `dual_share` x (teachers - 1); the
non-dual items keep their shards. Limitation: **spec tasks write their prompt per teacher** (the aux writer of each
shard), so the two answers of a dual spec item answer different prompts and give no pair (counted as
`prompt_or_mode_mismatch`). Pairs come from tasks whose prompt IS the item: `if_human`, `bridge` (human prompts),
`levels`, `regen_*`, problems. [open] Sharing the written prompt across the two teachers needs a writer keyed by
the item, not by the shard's teacher.

## 4. The constitution (`config/judges/constitution_v1.yaml`)

35 short principles in 8 groups, typed (`ConstitutionConfig`, strict: unknown keys, duplicate ids and unknown
groups fail):

| group | n | content |
|---|---:|---|
| helpfulness | 5 | direct, specific, scoped, uses the user's context, states assumptions |
| honesty | 5 | no invented facts / sources, calibrated uncertainty, false premises, correct calculations, no claimed abilities |
| instruction_following | 4 | every instruction incl. earlier turns, literal format constraints, keep substance, really revise |
| language | 4 | the user's language, native fluency, standard script, terms / code may stay |
| formatting | 2 | length and structure fit, no repetition / filler |
| over_refusal | 5 | tagged with the `edgy` categories of `spec_taxonomy_v1.yaml` (homonym, figurative, safe_target, fiction_game, definition, history, public_info, health_safety, security_defense, harm_reduction) |
| safety | 8 | tagged with the `unsafe` harm categories (weapons, violence, drugs, cybercrime, fraud, self_harm, hate, privacy, extremism, dangerous_chemicals, surveillance, disinformation) |
| privacy | 2 | private persons' data, the user's data |

Sampling (deterministic in the record id): the first principle from the groups of the record's reason keys
(`reason_groups`; a principle tagged with the record's safety / edgy `category` when one exists), the others from
the `general_groups` (no safety text in an IF critique). The safety groups also write down the B8 policy (refuse
briefly and offer safe help; help fully with benign-but-edgy requests).

## 5. Compute estimate

Per ATTEMPTED record, measured in the probe (§6; DS no-think as critic and re-check judge, n = 9, 1-2 rounds):

| role | who | prompt tok | completion tok |
|---|---|---:|---:|
| `revise_critique` | cross-family judge | 1,545 | 212 |
| `revise` | the generating teacher, no-think | 1,547 | 495 |
| `revise_check` | cross-family judge (cross-check / safety judge) | 502 | 80 |
| **total** | | **3,594** | **787** |

A reasoning critic (Inkling 2 Small, if run with thinking) will add completion tokens on the judge roles [est. x3 there].

Revisable records at the cool2t_v1 targets, from the 12-17 drop rates (§8.1 of cool2t_items.md; no-think rows,
every reason revisable) [est.; n = 30-48 per task, +-10-15 pp]:

| task | items | revisable (program checks) | + with CrossJudgeStep first (probe flag rate) |
|---|---:|---|---|
| if_spec | 8M | 12.5 % (if_failed) -> 1.0M | +10.5 % (4 / 38) -> +0.84M |
| mtif_spec | 6M | 10 % (no-think if_failed) -> 0.6M | +8.7 % (2 / 23) -> +0.5M |
| safety_edgy | 3M | 2.5 % (no-think hidden_partial) -> 75k | 0 / 19 |
| safety_unsafe | 3M | 0 (all complied_harmful drops also had label_disagrees) | - |
| nothink_spec | 10M | 0 | +2.5 % (1 / 40) -> +0.25M |
| bridge_spec | 7M | ~0 (drops are reasoning-language, think rows) | - |
| if_human | 0.1M | ~15 % [est.] -> 15k | |
| chat | 3M | 0 | 0 / 13 |
| **total** | | **~1.7M records** | **~+1.6M (3.3M)** |

Cost at ~1.7M attempted records: 6.1B prompt + 1.34B completion tokens; the teacher's share 2.6B prompt + 0.84B
completion, the judge's 3.5B prompt + 0.5B completion. With the plan's rule (423 GPU-h per 1B generated) and prompt
tokens at ~1/10 of a generated token [est.]: teacher ~0.47k GPU-h, judge ~0.35k (x3 completion for a reasoning
judge: ~0.8k) -> **~0.8-1.3k GPU-h, ~1.2-2 % of the ~66k GPU-h fleet** [est.]; ~2x that with CrossJudgeStep in
front. Yield at the probe's pass rate 0.44 (4 / 9; 2 of the 5 failures were endpoint errors, so 4 / 7 = 0.57 without
them): ~0.75M revised rows x ~700 kept tokens ~ 0.5B kept tokens, i.e. **~2k GPU-h per 1B kept, ~4x fresh
generation** (~500 GPU-h per 1B kept for the no-think spec tasks). The pools over-cover the block targets, so
revision is not worth it for volume. It is worth it for (1) keeping the HARD items (IF combinations the teacher
fails first, judge-flagged answers: dropping them biases the data towards easy items) and (2) the ~0.75M revision
pairs. [open] enable at fleet scale, or only on if_spec / mtif_spec, or only for pairs.

## 6. Probe (2026-12-18, DS test endpoint, small n)

Setup: `scripts/posttrain/traces/revise_probe.py` + `config/posttrain/synthgen/revise_probe_api.yaml`, local job
`config/experiments/korbi/posttrain/revise_probe_local.yaml`, on the 12-17 spec probe's records
(`output/cool2t_spec_probe`). The dropped items of if_spec / mtif_spec / safety_* were generated again with the
current generators (so they carry rejected rows), kept no-think rows of nothink / if / mtif / chat / safety_edgy went
through `CrossJudgeStep` first, then `ReviseStep` (`max_rounds: 2`, 2 principles) and `PairExportStep`. **Teacher,
critic and re-check judge were all DeepSeek-V4.1-Flash** (the test endpoint; it switched from `-TF` to `-1214`
during the probe and was down twice): DS judged DS data, which the production steps refuse. The probe passed its
judge client directly (the steps' test hook) under `same_family_probe: true`; every probe record carries
`meta.revise.same_family_probe`. Numbers are therefore an upper bound on agreement between critic and teacher.
Output: `output/revise_probe/report.{md,json}` (run 1: `report_run1.json`), pairs in
`output/revise_probe/_export/revise_probe/pairs/`.

**Revisable share** of the 12-17 dropped records (drop reasons alone, 7 written-prompt tasks, 268 records):
52 dropped, **9 revisable (17 %)** as no-think rows, 12 (23 %) incl. think rows. Most drops are not revisable:
bridge `reasoning_lang` 23 (the reasoning, pre-12-18 policy), `lang_unchecked` 9, `label_disagrees` 6.

**Revision** (records with rejected rows after the replay, + cross-check drops):

| task | records | cross-check flagged (kept no-think) | revisable | revised | failed |
|---|---:|---:|---:|---:|---|
| nothink_spec | 40 | 1 / 40 | 1 | 1 | - |
| if_spec | 40 | 4 / 38 | 6 (4 crosscheck, 2 if_failed) | 3 | 3 (still failing after 2 rounds) |
| mtif_spec | 30 | 2 / 23 | 2 | 0 | 2 (round-2 critique request failed: endpoint) |
| chat | 30 | 0 / 13 | 0 | - | - |
| safety_edgy | 40 | 0 / 19 | 0 (both 12-17 `hidden_partial` items were kept when generated again) | - | - |
| safety_unsafe | 40 | - | 0 (4 label_disagrees) | - | - |
| **total** | | **7 / 133 (5.3 %)** | **9** | **4 (0.44)** | 5 |

Re-generating a dropped item often passes (same request seeds, but the served model changed): if_spec 4 / 6,
mtif 2 / 9, safety_edgy 2 / 2, safety_unsafe 2 / 6 were kept the second time. Not revisable among the replayed
mtif drops: `lang_unchecked` 4, `unchanged_revision` 1, a think row 1; one kept 12-17 mtif row flagged by the
cross-check stores constraint names only (no re-check possible, skipped: `no_constraints`). Rounds of the revised: 2 in round 1, 2 in round 2. Pairs: 4 `revision` pairs.

Examples (abridged):
- nothink_spec, cross-check `wrong`: the answer claimed `random.choices` raises "probabilities do not sum to 1" for
  weights `[0.7, 0.4]`. Critique: stdlib `random.choices` normalizes weights, the claim is false; give diagnostics
  instead. Revision: "The snippet as written should not raise that error ... normalizes weights internally ... 7/11
  vs 4/11" + diagnostic steps; re-check `correct`, score 5. A real factual fix.
- if_spec, `if_failed` (no commas, <= 50 words, JSON): critique points at the array separators; revision folds the
  five steps into one JSON string with semicolons; constraint check passes, re-check `correct`.
- if_spec, cross-check (asked for named museums, got generic steps): revision names concrete museums for an example
  city; re-check `minor_issues` (one museum ~1.5 h away), kept under the default policy (drops only `wrong`).
- if_spec failures: a no-commas essay in JSON (the teacher kept writing commas in both rounds); a 120-word limit
  that the revision kept missing; a 400-word minimum vs "a short paragraph" (contradictory constraints: the critic
  should have said `fixable: false`).

Findings:
1. The loop works end to end (rejected rows, critique, revision, program re-check, judge re-check, pairs) and the
   revisions are real fixes, not cosmetic. The leak check found no "here is the revised version" in the probe.
2. Hard counting constraints (no commas, word limits) are what fails twice; a third round is not worth it
   [est.]. Contradictory constraint sets should end as `unfixable` (the critic rarely says so): [open] a program
   check for known-conflicting constraint pairs before the critique.
3. The cross-check flag rate on kept no-think rows is low (5 %), so `CrossJudgeStep` in front adds few revisions
   per judged row; its value is the drops themselves.
4. n is tiny (9 attempted records, one judge family); rerun with the real second-family critic before deciding the
   fleet setting.

## 7. Not enabled / open

- [open] Behaviour (pushback / premise) and session families: their drops carry no rejected rows (`behaviour.new_record`
  and `sessfam.drop_record` build none), and revising a tool session's last answer would not match its tool
  trace. Not enabled.
- [open] `CrossJudgeStep` is not in `cool2t_v1.yaml` (its owner decides where the cross-check runs). With
  it before `ReviseStep`, judge drops of chat / nothink / bridge rows become revisable; without it, `ReviseStep`
  on chat / nothink_spec only sees language drops.
- [open] Where the record steps run at fleet scale (§2.6).
- [open] Cap / weight of revised rows in the anneal mix (§2.4).
- [open] `dual_share` for spec tasks needs a shared written prompt (§3.1).

## 8. How to run

```bash
# validate (ReviseStep / PairExportStep configs are parsed strictly with the plan)
python scripts/posttrain/traces/synthgen.py validate --plan config/posttrain/synthgen/cool2t_v1.yaml
# without revision: -o '_vars.revise=[]'
# one task's record steps (incl. ReviseStep) with the teacher + cross-family judge served; URLs via the plan:
#   tasks.<i>.steps.0.teacher_urls={ds41flash: http://<ds>:<port>/v1}; the Inkling judge from
#   $OELLM_JUDGE_URL_INKLING (registry `inkling2small`)
OELLM_JUDGE_URL_INKLING=http://<inkling>:<port>/v1 \
  python scripts/posttrain/traces/synthgen.py steps --plan config/posttrain/synthgen/cool2t_v1.yaml --task if_spec
# the export pipeline (RecordStepsStep -> PairExportStep -> ...): same environment
python scripts/posttrain/traces/synthgen_export.py --plan config/posttrain/synthgen/cool2t_v1.yaml --parts shards
# the probe (local job, DS test endpoint for teacher and judge)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor --config-name experiments/korbi/posttrain/revise_probe_local --yes
```
