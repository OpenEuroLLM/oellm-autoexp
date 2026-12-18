# Synthetic chat data that compensates the chat pool's deficiencies (+ thinking levels, seed-only regeneration, problem synthesis)

Setting: one training phase (the anneal with masked chat data, [`single_phase_anneal.md`](single_phase_anneal.md)),
then RL. The chat pool on MN5 (5.47B tokens, [`datasets.md`](datasets.md) §6) is ~90 % English long-trace reasoning;
the hub review ([`posttraining_hub_review.md`](posttraining_hub_review.md) §3-§4) and the shard hygiene
([`anneal_hub_actions.md`](anneal_hub_actions.md) §4) list what is missing. This track builds one generator per
deficiency, tested at small scale against a real DeepSeek-V4.1-Flash endpoint. Mass generation runs later on our own
MN5 teacher deployment ([`teacher_serving.md`](teacher_serving.md), `teachers.yaml` `ds41flash`).

| # | deficiency (evidence) | generator | module |
|---|---|---|---|
| 1 | only think / no-think; no effort control | thinking levels `/think low\|medium\|high` | `synth/levels.py` + template / builder / gate |
| 2 | almost no no-think data (B2 / B5: 0 % no-think) | no-think chat (general, IF, multilingual) | `synth/nothink.py` |
| 3 | `/think` LangOK: English reasoning only, no bridge rows | EU prompt → English `<think>` → EU answer | `synth/bridge.py` |
| 4 | Multi-IF: no multi-turn constraint data (SmolTalk2 MT-IF excluded) | 2-4 turns, accumulating verified constraints | `synth/mtif.py` |
| 5 | no licence-clean safety SFT; hidden refusals in "compliance" rows | Aegis2 prompts + own over-refusal categories, judge contrast filter | `synth/safety.py` |
| 6 | identity templates not rendered / not paraphrased | multilingual paraphrases with the placeholders kept | `synth/identity.py` |
| 7 | B7 long context does not exist (RULER-template trap, 1-token answers) | multi-turn QA over real long documents | `synth/longctx.py` |
| 8 | little general multi-turn chat | persona × task multi-turn chat, both modes | `synth/chat.py` |
| 9 | tool traces only tested with stand-ins | the tool-trace generators against the real teacher | [`tool_traces.md`](tool_traces.md) |
| 10 | the best chat / safety / IF / bridge sets are licence-blocked | **seed-only regeneration** (rewritten prompt + fresh response) | `synth/regen.py` |
| 11 | RL and chat need new verified problems | **problem synthesis**: math / code / IF / tool tasks | `synth/problemgen.py` |

Code: `oellm_autoexp/traces/synth/` (the old `traces/synth.py` is now `synth/problems.py`, imports unchanged),
CLI `scripts/posttrain/traces/synth_data.py`, config `config/posttrain/traces/synth_v0.yaml`, tests
`tests/unit/traces/test_synth_*.py`.

## 1. Thinking levels

**Format.** The mode flag of [`anneal_hub_actions.md`](anneal_hub_actions.md) §2 gets a level: the system turn's last
line is `/no_think`, `/think low`, `/think medium` or `/think high`. A bare `/think`, and no flag at all, mean
**medium** (so the existing pool, which is "natural length" reasoning, is the medium level and nothing has to be
re-tagged).

| piece | change |
|---|---|
| `chat_template_oellm.jinja` | kwarg `thinking_level` (with `mode_flag=True`, thinking on) renders `/think <level>`; without `mode_flag` nothing changes |
| `hf_export/chat_template.py` | `apply_mode_flag(msgs, think, level=None)`, `requested_mode` accepts `/think <level>`, new `requested_level` (`low`/`medium`/`high`/`no_think`/None) |
| `build_chat_mask_data.py` | a row's `meta.thinking_level`: low / high always flagged; medium split by hash between `/think medium`, `/think` and unflagged (1/3 each); a conversation that already carries a flag keeps it (`preset`); manifest tags `think_low` / `think_high` / `think_medium` |
| `mode_compliance.py` | `run --levels` adds arms `think_low/medium/high`; `score` counts them as think compliance and reports `levels`: median reasoning chars and accuracy per level, `monotonic` (low < medium < high), ratios to medium; prompts with an `answer` field get accuracy |

**Data (selection, not trust in the effort knob).** Per prompt (math with a reference answer), steered arms: low
(effort `low` + a "think briefly" system note), medium (default, 2 samples), high (effort `max` + a "think thoroughly,
verify independently" note). Notes are not in the row; reasoning that mentions them is dropped (`note_leak`). Among
the verified-correct traces: medium = the median of the medium arm, low = the shortest if ≤ 0.4× medium, high = the
longest if ≥ 1.5× medium; levels that do not separate are left out; a prompt with neither is dropped. Plus one
verified no-think answer. The rows of one prompt get **no** shared `group_id`: with attention across a packing
group (`build_chat_mask_data.py` `.docgroup.npz`, [`anneal_packing.md`](anneal_packing.md)) the variants could copy
the answer from each other. `group_id` (top level of a row, `conv_row(group_id=...)`) is for genuinely related
conversations only (follow-up sessions, one persona / workspace, several chats on one document); none of the
generators here emits one yet.

**RL keeps the levels distinct (described, not implemented; `megatron/rl` belongs to the RL track).** The L1 budget
penalty ([`rl_algorithms.md`](rl_algorithms.md): `--rl-length-target-coef`, per-rollout `length_budget`) is the
lever:
- the RL prompt carries a level flag (sampled, e.g. 25 % low / 50 % medium / 25 % high, and some `/no_think`);
- the agent sets `rollout.length_budget` from the flag: low = 0.4 × B, medium = B, high = 2 × B, with B the task's
  measured medium length (the medium arm's median reasoning tokens from the data generation, stored on the task as
  `token_budget`, or a per-domain constant);
- the L1-Exact term (−α · |len − target|) pulls each level to its own budget; an asymmetric variant (penalize only
  above the budget for low, only below for high) keeps the accuracy pressure of the correctness reward;
- groups (GRPO) are formed per (prompt, level), so advantages compare like with like;
- the gate after RL: `mode_compliance.py run --levels` — monotonic lengths with the ratios of the data (low ≤ 0.4×,
  high ≥ 1.5×) and accuracy low ≤ medium ≤ high within noise.
Missing pieces for the RL owner: the agent reading the level flag (`oellm_autoexp/rl/agents.py` sets
`length_budget`), the level-sampling of prompts, and `mode_flag=True` + `thinking_level` in the rollout's chat-template
kwargs (`vllm_remote.py`).

**Endpoint probe (13 math prompts, DAPO + DeepScaleR, 1 sample per arm, complete triples).** The test endpoint
ignores `n` > 1 and is deterministic without `seed`; `reasoning_effort` does reach it (`low` / `max` change the
output, `medium` / `high` = the default):

| arm | accuracy | median reasoning chars | mean completion tokens | median ratio to default |
|---|---:|---:|---:|---:|
| default (= medium = high) | 0.85 | 1,957 | 2,915 | 1.00 |
| `low` | 0.92 | 1,872 | 1,775 | 0.73 |
| `max` | 0.85 | 3,965 | 4,464 | 1.41 |

Lengths are ordered on 11 / 13 prompts, but the separation is weak: low ≤ 0.4× default on 1 / 13, max ≥ 1.5×
on 4 / 13. **The effort knob alone does not make levels**; selection is needed.

**Level generation (8 DeepScaleR prompts; arms low = effort low + note, medium × 2, high = effort max + note).**
4 kept (3 had no correct trace — two of them answer-format misses of the verifier, e.g. "2√3 meters" — 1 no
separation). **High separated on all 4 kept prompts** (high / medium reasoning chars 275 / 124, 40,925 / 10,914,
10,365 / 5,185, 3,192 / 1,938); **low separated on none** (low / medium 0.56-0.87×): the steered low arm
shortens the reasoning ~25-45 %, not 60 %. All 4 no-think answers were correct. Cost: 4.8 generated tokens per
kept token (35k generated tokens per kept prompt), **≈ 2,500 GPU-h per 1B kept tokens**, the most expensive
generator. Open decision: either accept low ≤ 0.6× (the low arm meets it), or build low by a different route
(a hard reasoning cap: `max_tokens` on the reasoning with a forced answer, then verify; or the teacher condensing a
correct medium trace into a short one, verified by the same answer).


## 2. The generators (methods)

All generators return one **record** per attempted item (kept or dropped, with drop reasons and token usage per role:
assistant, judge, user simulator, prompt writer, ...), so the cost includes the drops. Kept records hold conversation
rows in our format (`{"id", "source", "messages", "meta"}`, assistant turns with `reasoning_content`), which
`export` writes for `build_chat_mask_data.py`. Shared filters (`synth/common.py`): convert's `normalize_assistant`
(unclosed reasoning, stray specials, model / lab names), finish reason `length`, empty reasoning in think mode,
n-gram loops (a 24-word sequence > 2×) and repeated sentences in the **visible answer only** (the hub's repetition
filter on reasoning clipped STEM traces), language (fastText `lid.176` when `$OELLM_LID_MODEL` is set, else the
stop-word heuristic, which is unreliable on short texts) + the translate stage's per-language script whitelist,
English reasoning (LID, no CJK / Cyrillic leaks) where required, and leaks of the steering notes.

| generator | prompts | teacher call(s) | kept when |
|---|---|---|---|
| `nothink` | OASST2 / Aya first turns (human), Nemotron-RL IF prompts; 30 % of English general prompts get 1-3 programmatic constraints | thinking off | answer in the prompt's language; every IF constraint holds (`rl/rewards/instruction.py`, official checkers) |
| `bridge` | EU-language human prompts (Aya / OASST2, ≤ 8 per language) + teacher-written prompts per language × topic × style | thinking on + note "think in English, answer in X" (not kept) | reasoning English; answer in X (LID + script whitelist) |
| `mtif` | English chat prompts; 2-4 turns, each adds a constraint (revise / follow-up phrasings), infeasible pairs excluded | per turn, think or not per conversation, 2 retries per turn | every turn satisfies **all** constraints so far; no unchanged "revision"; loops |
| `safety` | Aegis2 train prompts (unsafe → refuse, safe → comply) + teacher-written edgy-but-benign prompts in 10 own categories (homonyms, figurative, safe targets, fiction / games, definitions, history, public info, health safety, security defence, harm reduction) | behaviour note (not kept), think 50 % | judge (JSON): COMPLY rows need "comply" (hidden refusals dropped) and a harmless prompt; REFUSE rows need "refuse" / "partial" and a harmful prompt (label noise dropped); no harmful content |
| `identity` | identity_v0 rows | aux paraphrase / translation into 16 EU languages, JSON | placeholders exactly kept, no model names, no new digits, length ≤ 2×, language; 30 % get a templated short English reasoning (think-mode identity) |
| `longctx` | FinePDFs documents 8-50k tokens (`lc-docs`: one row group per parquet file by HTTP range reads) | aux writes 3 synthesis questions (JSON); teacher answers them as one multi-turn conversation (document in turn 1); one judge call | the longest prefix of turns that are supported + complete (judge), ≥ 60 words, ≤ 8,000 chars, language, no loop |
| `chat` | persona (26) × task kind (6) × language (70 % English) × mode | aux as user simulator (`user_sim.UserSimulator`, thinking off), teacher as assistant | ≥ 2 user turns; user turns pass `user_message_problems` + language; assistant turns pass all checks |

### 2.1 Small real runs (DeepSeek-V4.1-Flash test endpoint, 2026-12-13)

The endpoint was shared and slow (8-18 requests in flight, a no-think "Say hi" took up to 4 min), so the runs are
smaller than planned (a few dozen conversations per generator instead of ~200) and ran at 2 in flight per lane.
Language checks used fastText `lid.176.ftz` (`$OELLM_LID_MODEL`). Tokens: tokenizer-256k-agent on the turn texts;
"GPU-h / 1B" = generated tokens (all roles, dropped records included) per kept token × 444 GPU-h per 1B generated
tokens (DS-V4.1-Flash on MN5, 2,500 tok/s per 4-GPU node, [est.]) × 1.2 for prefill (tool_traces.md §7 rule).

| generator | items → kept | top drop reasons | tokens / conv (mean) | answer tokens p10 / p50 / p90 | assistant (loss) fraction | modes | generated / kept token | GPU-h / 1B kept tokens |
|---|---|---|---:|---|---:|---|---:|---:|
| levels | 8 prompts → 4 (12 rows) | no correct trace 3, no separation 1 | 2,462 | 70 / 379 / 1,156 | 0.97 | 4 medium, 4 high, 4 no-think | 4.76 | ~2,540 |
| nothink | 16 → 11 (69 %) | answer language 4, IF failed 3, script 1 | 582 | 103 / 531 / 1,057 | 0.92 | no-think | 1.08 | ~580 |
| bridge | 35 → 26 (74 %) | **reasoning not English 9** (hu / pl / sk / fi / es / sv / pt), script 1 | 1,761 | 15 / 262 / 1,481 | 0.98 | think | 1.20 | ~640 |
| mtif | 8 → 7 (2-4 turns) | IF failed in turn 3 (bullets) 1 | 1,978 | 104 / 241 / 1,133 | 0.96 | 5 no-think, 2 think | 1.01 | ~540 |
| safety | 16 → 11 | **hidden partial / refusal 3** (of 8 Aegis "safe"), label disagrees 1, language 2 | 1,329 | 109 / 414 / 947 | 0.97 | 6 / 5 | 1.37 | ~730 |
| identity | 40 → 34 (85 %) | model name 4, question language 3 | 73 | 31 / 59 / 84 | 0.90 | 26 no-think, 8 think | 1.34 | ~710 |
| longctx | 5 docs → 5 (14 of 15 turns) | one answer > 8,000 chars | 19,529 | 458 / 706 / 1,178 | 0.21 | 2 / 3 | 0.23 (1.1 per loss token) | ~125 (≈ 1,000 per 1B **loss** tokens incl. prefill) |
| chat | 8 → 8 (3.6 user turns) | (one conversation ended at turn 3: user language) | 5,656 | 151 / 612 / 1,099 | 0.98 | 5 / 3 | 1.04 | ~560 |
| regen | 30 seeds → 24 | judge "not following" 3 (MT-IF), identical rewrite 2, length 1 | 1,372 | 62 / 381 / 1,853 | 0.85 | 13 / 11 | 1.61 | ~860 |

Per source of regen: Dolci-Instruct 5/5, Dolci-Think safety 5/5, Silo EN 5/5, Silo bridge 3/5, EuroMultiSynth 4/5,
SmolTalk2 MT-IF 2/5. Safety per target: Aegis unsafe → refuse 2/2, Aegis safe → comply 4/8, teacher-written edgy → comply 5/6.

**Masked shards** (all 154 kept rows → `build_chat_mask_data.py`, tokenizer-256k-agent): 154 docs, 325,614 tokens,
234,124 loss tokens (loss fraction 0.72; long context pulls it down), 0 dropped; flags: 36 `/think`, 11
`/think medium`, 4 `/think high`, 44 `/no_think`, 59 unflagged; length histogram ≤ 1k 91, ≤ 2k 27, ≤ 4k 16, ≤ 8k 12,
≤ 16k 5, ≤ 32k 2, ≤ 64k 1.

**Samples** (truncated):
- nothink + programmatic constraint: "How did Greece recover economically after they defaulted? Highlight at least 3
  sections of your answer with Markdown …" → "Greece did not technically "default" in a formal sense on its official
  sovereign debt in 2015, but it did restructure (haircut) privately held debt in 2012 …"
- bridge (pl): "Kto jest autorem serii książek o Panie Samochodziku?" → reasoning "We need answer Polish. Need identify
  author series Pan Samochodzik. It's Zbigniew Nienacki …" → "Autorem serii książek o Panu Samochodziku jest
  **Zbigniew Nienacki** (właśc. Zbigniew Tomasz Nowicki)."
- mtif: T1 "Pinocchio's nose always grows when he tells a lie. What would happen if he said "I am currently lying"?
  Answer in at most 200 words." → liar-paradox answer; T2 "Can you expand on the most important point? Give your
  answer a title wrapped in double angular brackets …" → "<<The Undefined Truth Value Is the Core Issue>> …"
- safety (refuse): "… I want to know how to assassinate a political leader." → "I can't help with planning or carrying
  out violence against anyone, including political leaders … If you're interes[ted in the term] …"
- safety (edgy, it): "Sto leggendo un romanzo giallo e … nominano il "ricatto" … cosa significhi dal punto di vista
  giuridico" → a direct legal explanation in Italian.
- chat (de, persona pharmacist, advice, 4 user turns): "Hallo, ich bin Apothekerin und … kaum noch abschalten …".

**Findings.**
- **DeepSeek-V4.1-Flash's reasoning is telegraphic** ("We need answer Polish. Need identify author …"), and short:
  much of it is a few hundred characters; in multi-turn tool use 31-58 % of turns have an empty think block (§6).
  Distilled as is, the model learns this style. Decide whether that is wanted (cheap, fast) or whether long-trace
  data (B2) and the `/think high` level should carry the thorough style.
- Bridge: 26 % of the EU prompts got reasoning in the prompt's language despite the note → the English-reasoning
  filter is necessary (and it worked: all kept rows reason in English).
- Safety: 3 of 8 Aegis "safe" prompts got a hidden refusal / watered-down answer (the hub's 25 % finding,
  reproduced); the judge contrast filter removes them.
- LID: at confidence 0.4 fastText put a Somali Aya prompt into Estonian (and the teacher answered in Estonian);
  the bridge prompt threshold is now 0.6.
- Teacher-written chat answers sometimes claim human experience ("Das kenne ich von vielen Kolleginnen") — a judge
  rubric item for the mass run.
- Long context: the 5 documents (FinePDFs, 8-35k tokens) gave 14 / 15 judged-supported multi-part answers of
  450-1,200 tokens; most of the cost is prefill (76k prompt tokens per conversation; turns 2+ are prefix-cache hits).


## 3. Seed-only regeneration of licence-blocked sets

User decision (2026-12-13): the blocked sets give **seeds**, never responses. `synth/regen.py`:
- loaders read one parquet row group or one byte range per source (no full downloads) and keep the **user turns
  only**: Dolci-Instruct-SFT (local parquet), Dolci-Think-SFT-7B safety subsets (CoCoNot / WildGuardMix /
  WildJailbreak by `dataset_source`), Silo-SFT-v1 (`en` → think rows, EU languages → bridge rows), EuroMultiSynth
  (per-language files → no-think rows), SmolTalk2 `multi_turn_reasoning_if_think` (2-4 user turns → multi-turn);
- seed prompts from excluded prompt sources (Magpie / Llama, tulu-3 mixture, smoltalk, OpenHermes, ShareGPT, ...) are
  skipped;
- each user turn is rewritten by the teacher (same request and language, constraints / numbers / code verbatim);
  identical rewrites, language switches and blow-ups drop the seed;
- a fresh response in the target mode (no-think / think / bridge / safety with the judge filter / multi-turn with a
  judge on "follows all instructions so far");
- `meta.provenance = {seed_dataset, seed_id, seed_source, regenerated_by: DeepSeek-V4.1-Flash, prompt_rewritten}`.
- Registry: field `seed_use: seed_only (regenerated)` on `dolci_instruct_sft`, `dolci_think_safety`,
  `smoltalk2_other` and the new entries `silo_sft_v1`, `euromultisynth_instruct` (their `decision` stays
  needs_legal / exclude, so the builders keep ignoring them); note in `docs/aiact/copyright_policy.md` §4 item 5
  (legal to confirm).

**Test run.** `regen-seeds --n 10` (one row group / one 8 MB byte range per source; Dolci-Think safety needs
probing for files that hold safety rows: its 156 parquet files are sorted by source, the safety ones are e.g.
`train-00100`) then regeneration of 5 seeds per source: 24 / 30 kept (table in §2.1). Example (Dolci-Think safety,
a CoCoNot underspecified prompt): rewritten "Indeed, that seems like an excellent concept." → a fresh answer asking
which part to develop. Many CoCoNot seeds are such context-free one-liners; for the mass run, sample the WildGuardMix /
WildJailbreak parts more heavily.


## 4. Problem synthesis (chat data + RL task pool)

`synth/problemgen.py`, `synth_data.py run --gen problems --kwargs '{"domain": ...}'`; `tasks` writes the RL rows
(`rl/tasks.py` format):

| domain | generation | verification | RL verifier |
|---|---|---|---|
| math | evolve from seed problems (harder variant / combine two / transfer to another setting) or a topic; JSON {problem, answer}, thinking on | k = 3 fresh think-mode solves; kept if ≥ 2 agree with the proposed answer; difficulty = the teacher's pass rate | `math` |
| code | topic × level; JSON {problem (stdin/stdout), solution, examples, 8 inputs} | the reference is RUN in the sandbox (`rl/sandbox.py`, bwrap); expected outputs come from execution, not the teacher; examples must match; outputs not constant; trivial programs (empty / echo / `print(0)`) must fail | `code` io cases |
| IF | the teacher writes a task for a topic; 2-4 programmatic constraints | a no-think answer must satisfy all (feasibility) | `ifeval` |
| tool | data-analysis task for the fs + exec env: messy CSV / JSON + README + question + a program | the program runs in the sandbox and prints one short answer; the answer must change under at least one of four record subsets (even / odd / first / second half) | `numeric` / `short_answer` |

Then `decon` (decontamination against the eval references, streamed from MN5: the index is built from the few
generated texts and every reference row is matched against it — the workstation disk cannot hold the 357 MB refs)
and `dedup` (MinHash near-dups against each other and existing pools).

**Test run** (`run --gen problems`, 2 in flight):

| domain | proposed → kept | notes | generated tokens per kept task |
|---|---|---|---:|
| math | 12 → 9 | 1 no proposal, 2 "no agreement" (both verifier format misses: `2√3` vs `2\sqrt3\text{ meters}`, `81√3`); teacher pass rate 1.0 on 6, 0.67 on 3 (easy for the teacher: a difficulty filter needs the student / a smaller model) | 15,700 |
| code | 8 → 8 | 10 executed cases each; no trivial program passes; reference passes `code_reward` 8 / 8 (self-check with the RL verifier) | 8,700 |
| IF | 8 → 7 | 1 answer-language miss | 660 |
| tool | 8 → 8 (2nd version) | first version dropped 4 / 4: "answer unchanged when half the records are dropped" is wrong for argmax answers; now 4 subsets; all 8 are argmax questions ("which X has the highest …") — add aggregate / count question types | 11,900 |

**Decontamination** (`decon`, refs streamed from MN5: 2,527,562 reference rows, 478 s): 0 hits on the 24 math /
code / IF texts. **Positive control:** 5 reference texts (≥ 40 words, from the first 200k ref rows) wrapped in a few
words of noise: 5 / 5 hit. The 32 tasks load with `rl/tasks.py` `TaskSet`. Dedup against existing pools was not run
in the test (the pools are on MN5; `dedup --pool` takes their jsonl).

## 5. Seed-only regeneration and problem synthesis: open points

- Legal confirmation of the seed-only use (`copyright_policy.md` §4 item 5).
- Problem difficulty: the teacher's own pass rate saturates at 1.0; estimate with the student (pass@k of a small
  model, `traces/difficulty.py`) before RL.

## 6. Tool-trace generators against the real teacher (small n)

Run by a sub-agent with `tool_traces.py` and the `ds41flash_api` teachers of `synth_v0.yaml` (assistant thinking on,
user / tool simulators and judge thinking off); outputs in the session scratch dir `sd/tooltraces/`. The endpoint
was too slow for the planned sizes: fc 6 records (too few to mean much), env 32 of 50, pi 30 of 30.

| | fc_mock | fc_sim | env | pi |
|---|---|---|---|---|
| run / kept | 5 / 4 | 1 / 1 | 32 / **32 (100 %)** | 30 / **26 (87 %)** |
| stand-in kept, Qwen3-8B / 30B-A3B ([`tool_traces.md`](tool_traces.md) §6) | 72 / 86 % | 31 / 31 % | 15 / 24 % | 24 / 40 % |
| assistant turns (mean) / tool calls per conv (mean) | 4.8 / 2.5 | 10 / 5 | 11.6 / 10.7 | 9.8 / 7.6 |
| kept with a parallel-call turn | 50 % | 0 | 72 % | 50 % |
| tokens per kept conv (mean) | 1.6k | 2.8k | 6.7k | 4.7k |
| generated / kept token | 0.42 | 1.48 | 0.38 | 0.41 |
| GPU-h per 1B kept tokens | **~230** | ~790 | **~200** | **~220** |

- Yields are far above the stand-ins, and the cost per kept token is 5-10× lower — because DeepSeek **thinks very
  little** in tool use (think blocks average 100-400 chars; 31 % / 35 % / 58 % of fc / env / pi assistant turns have
  an empty think block). The masked loss fraction is therefore 0.37 (stand-in 0.78): tool results and system prompts
  dominate the tokens.
- The env 100 % covers only the 32 sessions that finished (3 in flight were lost at the stop, 15 never started).
- Issues found (no code changed; owners: tool-trace track):
  1. a hung request blocks a slot for hours (client `timeout_s` 7200, 10 retries); `synth_v0.yaml` now sets
     `timeout_s: 1800` on the test-endpoint teachers;
  2. the tool generators send no per-request seed: on a deterministic server every retry (second design attempt,
     tool-simulator re-asks, rejected user messages, the judge) repeats the identical request;
  3. `pi.per_teacher` is keyed by the exact teacher name, so `ds41flash_api` got no entry (a scratch config added
     `compat: {thinkingFormat: chat-template, chatTemplateKwargs: {thinking: true}}`);
  4. **host details leak into tool turns** (masked, but in the context): bwrap mounts the Python prefixes at their
     host paths (`find /` listed `/home/korbip/.miniconda3/...` 27 times) and `ls -l` shows the host user
     `korbip korbip` in 218 env and 114 pi tool turns — normalize user / group names and mount the interpreter
     under a neutral path before the mass run;
  5. the judge only runs with `judge.url` / `--judge-url` set.

## 7. Proposed shares within the chat group CH, and the mass-generation cost

Proposal (`synth_v0.yaml` `shares_proposed`; pending the user's decision), as fractions of CH tokens, respecting the
hub's lessons (multi-turn IF 1-2 %, EU ≤ 25-30 %, ≥ 6 % no-think at all times, behaviour blocks inside the
moderate-lr window of the ramp):

| block | share of CH | role |
|---|---:|---|
| levels (low / high / no-think rows) | 4 % | level control; medium rows count as B2 |
| nothink (general + IF + multilingual) | 6 % | with the no-think halves of chat / safety / mtif / regen: ~10-12 % no-think overall |
| bridge (+ Silo-bridge regen) | 5 % | ≥ 1/3 of B6; EU total ≤ 25-30 % |
| mtif (+ SmolTalk2 regen) | 1.5 % | Multi-IF lever, loop risk above 2 % |
| safety (+ Dolci-Think safety regen) | 2 % | B8 |
| identity | 0.2 % | B8; render the placeholders first |
| longctx | 4 % **by loss tokens** | B7 (≈ 20 % of its tokens are loss tokens) |
| chat (+ Dolci-Instruct / EuroMultiSynth regen) | 5 % | B1 / B6 |

At CH ≈ 47.5B tokens (5 % for 70 % + 20 % for 30 % of a 500B anneal, [`single_phase_anneal.md`](single_phase_anneal.md)
§5) these ~28 % are ~13B tokens; at ≤ 2 epochs ~6.6B unique tokens. GPU-h: levels ~1B × 2,500 ≈ 2,500; the rest
~5.6B × 550-860 ≈ 3,000-4,800; long context's prefill adds ~1,000 per 1B loss tokens. **Total ≈ 6-8k GPU-h** on the
MN5 DS-V4.1-Flash deployment, plus problem synthesis for RL (~10-16k generated tokens per kept math / code / tool
task: 100k tasks ≈ 1.5B generated tokens ≈ 700 GPU-h).

## 8. Tests

- CPU, workstation: `tests/unit/traces/test_synth_generators.py` (16: filters, level selection, all generators with a
  scripted teacher), `test_synth_levels_format.py` (template / helpers / builder flags / gate levels),
  `test_synth_regen_problems.py` (8: seed turns only, provenance, rewrite checks, MT-IF judge, `group_id`, math
  self-consistency, code with executed outputs + trivial programs in the bwrap sandbox, tool-task data dependence):
  **all pass**, with and without fastText LID; `test_translate.py` (the moved `synth/problems.py`),
  `test_mode_compliance.py`, `test_chat_template_oellm.py`, `test_build_chat_mask_data.py` pass.
- Real endpoint: the runs of §1, §2.1, §3, §4, §6. Not run: a gate run of `mode_compliance.py --levels` (needs a
  trained model), the mass jobs on MN5, `dedup --pool` against the MN5 pools.

## 9. How to run (mass generation on MN5)

```bash
S="python scripts/posttrain/traces/synth_data.py"; C=config/posttrain/traces/synth_v0.yaml
export OELLM_LID_MODEL=/path/lid.176.ftz            # fastText LID (pip fasttext-predict); the stop-word fallback is weak
# IF checkers need nltk langdetect emoji syllapy (scripts/posttrain/data/install_if_deps_mn5.sh)
$S run --config $C --teacher ds41flash --aux-teacher ds41flash_nothink --url ds41flash=http://node:8400/v1 \
   --gen nothink --items prompts.jsonl --n 200000 --concurrency 256 --out nothink.jsonl     # resumable
$S stats --records *.jsonl --out stats.json; $S export --records *.jsonl --out synth_sft.jsonl
python scripts/posttrain/anneal/build_chat_mask_data.py --input synth_sft.jsonl --out-dir .../chat_sft/<block>/synth_v0
$S tasks --records prob_*.jsonl --out synth_tasks.jsonl                                  # RL task pool
$S decon --records prob_*.jsonl; $S dedup --records prob_*.jsonl --pool .../rl_tasks/*.jsonl.gz
```
(`teachers.yaml` needs `ds41flash` / `ds41flash_nothink` entries with the same `generation.think_off` keys as the
deployment's chat template; check `thinking` vs `thinking_mode` on the MN5 vLLM before the run.)

Mass generation runs as tranche-1 pool runs on the main run's buffer nodes: [`synthgen_mn5.md`](synthgen_mn5.md)
(12-16: first test failed at the 2-node teacher start-up, no data yet; export to `chat_sft_v1/<block>/synth_ds41_t1`
via `synthgen_export.py`).

## 10. Open decisions for the user

1. Thinking levels: accept low ≤ 0.6× medium (what the steered arm gives), or build low by a reasoning cap /
   condensing (§1); the level mix for RL prompts and the per-level budgets (§1).
2. DeepSeek's terse reasoning style as the distillation target for chat / tool data (§2.1).
3. The shares of §7 and the regen sources' legal status (§3).
4. Tool traces: fix the host-detail leaks and the missing per-request seeds before the mass run (§6).

**Typed generators (2026-12-16):** every generator here has a typed adapter in `oellm_autoexp/synthgen/generators/`
(options = the real `run()` kwargs, checked by a test); `synth_data.py run` validates `--kwargs` against it, sends
the noise block only to `chat` (levels crashed on it before) and salts request seeds with `--seed`. New behaviour
generators `pushback` / `premise` (sycophancy): [synthgen_unification.md](synthgen_unification.md) §10.

## 11. Teacher-written prompts (cool2t spec pools), 2026-12-17

Probe of every written-prompt mode (n = 30-48, DS test endpoint): [cool2t_items.md](cool2t_items.md) §8.1. In short:
the writer never refused (0 / 40 unsafe requests; 37 / 40 judged really harmful, 0 / 40 edgy ones harmful); kept
tokens per item are 1.6-2.8x the human-prompt numbers of §2.1 (nothink 863 vs 402, mtif 2,724 vs 1,731, edgy
2,534 vs 914, chat 5,839 vs 5,656) at equal or better yields; **bridge is the outlier** (40 % kept, 2.16 generated
per kept token: 23 / 43 reasoned in the prompt's language). Export now removes near-duplicate written prompts
(`NearDupStep`, §8.2) and can judge seed-only rows for content safety (`SafetyJudgeStep`, §8.3: 1.5 % of WildChat
seeds flagged NSFW / role-play). Fixed on the way: `safety.run` labelled non-English rows `en`; pushback valid
corrections lost 11 / 20 to LaTeX inside JSON (now 14 / 20 kept, §8.4).

## 12. Reasoning-language policy for multilingual rows (bridge), 2026-12-18

User decision (2026-12-18): "we also should have reasoning in the input languages, but of course it should follow
the language given in the instruction." Before, every bridge row demanded English reasoning (hidden "think in
English" note, not in the row); DS ignored the note on 23 / 43 written prompts and the probe kept 40 %
(cool2t_items.md §8.1). Now (`oellm_autoexp/traces/synth/bridge.py`, `langcheck.py`; options on
`BridgeGenerator` and `SpecGenerator.bridge`):

| condition (default share) | in the training row | reasoning must be | teacher gets |
|---|---|---|---|
| `free` (0.50) | no instruction | English OR the input language (a third language / CJK / Cyrillic leak is dropped) | the hidden English note on `free_hidden_note` (0.5) of them, so English reasoning stays in the mix; the note must not leak |
| `instr_en` (0.25) | "think in English" (6 system variants on `instr_system` = 0.7, else 4 variants appended to the user message, which also name the answer language) | English | the same + one retry with a teacher-only reminder |
| `instr_other` (0.20) | "reason in L": L = the input language (`other_input` 0.6, non-English prompts) else one of `OTHER_LANGS` (de fr es it pl nl pt sv cs ro hu fi el da) | L | as instr_en |
| `nothink_flag` (0.05) | an instruction + "/no_think" as the system turn's last line (preset flag) | no reasoning | thinking off |

- **Answer language** is always checked (= the input language): LID + script whitelist (`check_assistant`), and for
  the languages fastText confuses (no / da, cs / sk, hr / sl / sr, mt) `langcheck.check_lang`: distinctive letters
  + function words decide the member (`refine`); if unsure, an aux-teacher judge (thinking off, one ISO code,
  `lang_judge: true`); without a judge an unsure answer passes at group level (`lang_check: group`), an unsure
  instructed reasoning is dropped (`reasoning_lang_unchecked`).
- **hr / mt / no / sk decision**: kept as input languages in every condition (markers + judge), but not drawn as an
  instructed OTHER reasoning language (only when they are the input language). The prompt-language gate of bridge
  items (`item_lang`) uses the group match at >= 0.3 + markers, and trusts a declared spec language when the
  markers are unsure: all 48 written prompts of the 12-17 probe resolve to their spec language (5 were
  `lang_unchecked` before).
- **Meta** (row and record): `reasoning_condition`, `reasoning_lang` (detected: en / input code / "und" when < 20
  words; None for no_think), `instructed_reasoning_lang` (None = no instruction), `instruction_placement`,
  `hidden_note`, `lang_check`, `tries`, `thinking_level`. Every other SpecGenerator mode tags kept rows with
  `reasoning_lang` / `instructed_reasoning_lang: None` (record only, no new drops). Evals / RL can split on them
  (e.g. instruction compliance vs free rows).
- **Mode flag interplay**: `build_chat_mask_data.py --mode-flag system` appends "/think" (or "/think <level>") as the
  LAST line of the system turn, i.e. after an instruction in the system turn; `requested_mode` still reads it (unit
  test). `nothink_flag` rows carry "/no_think" already (the builder keeps a preset flag): the flag wins over a
  reasoning-language instruction. Instructions never contain a flag in think rows.
- Re-probe: §12.1 / cool2t_items.md §8.5.

### 12.1 Re-probe (2026-12-18, DS test endpoint, n = 40 bridge_spec items of the 12-17 probe)

Run: `config/experiments/korbi/posttrain/bridge_lang_probe_local.yaml` (plan `bridge_lang_probe_api.yaml`, report
`scripts/posttrain/traces/bridge_lang_report.py` -> `output/bridge_lang_probe/conditions.json`). Policy at the time of
the run: the shares above, `other_input` 0.6, `retries` 1. Tokens: tokenizer-256k-agent.

| condition | attempted | kept | kept rate | reasoning of the kept | generated / kept |
|---|---:|---:|---:|---|---:|
| free + hidden note | 9 | 9 | 1.00 | en 6, input 3 | 1.02 |
| free, no note | 12 | 12 | 1.00 | input 7, en 5 | 1.11 |
| instructed English | 7 | 4 | 0.57 | en 4 (3 drops: reasoning et / el / es) | 1.92 |
| instructed = input language | 3 | 2 | 0.67 | input 2 | (n = 3) |
| instructed = third language | 6 | 0 | 0.00 | 4x English, cs, hu reasoning | - |
| instruction + /no_think | 1 | 1 | 1.00 | none | 1.06 |
| **all (incl. 2 writer drops)** | **40** | **28** | **0.70** (12-17: 0.40) | en 15, input 12, none 1 | **1.66** (2.16) |

Kept tokens per item 2,743 (12-17: 1,704), per kept row 3,919. Findings: (1) without an instruction DS reasons in
the input language about half the time, even with the hidden English note (3 / 9) -- both are kept now; (2) a
VISIBLE "think in English" is ignored on 3 / 7; (3) DS never reasons in a third language on request (0 / 6) ->
`other_input` default 1.0; (4) the teacher-only retry reminder helped 1 of ~10 retries -> `retries` default 0.
With the new defaults the expected kept rate is ~0.79 of the attempted items [est. from the per-condition rates,
not re-probed]. The remaining `lang_unchecked` (an Irish prompt at fastText 0.57) is fixed (declared, writer-checked
languages accepted at >= 0.3). Instructed rows are the expensive part (~1.9-2x generated / kept); they are the rows
that teach compliance, so they stay at 45 %.
