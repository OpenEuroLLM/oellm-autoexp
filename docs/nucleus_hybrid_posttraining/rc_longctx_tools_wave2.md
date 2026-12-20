# Wave 2: reading comprehension, long context and tools

Written 2026-12-19. User: "Tools, long context, reading comprehension should receive more emphasis also." Standing
policy: be generous with generation compute for better and more diverse data. The released synthetic data is
CC BY-SA, so Wikipedia (CC BY-SA) and the ODC-By sources (FineWeb, FineWeb-2, FinePDFs) are allowed
(docs/aiact/copyright_policy.md, decision 12-19).

State before this work ([mix_overview.md](mix_overview.md) §2, the CH ledger of [cooldown_2t_plan.md](cooldown_2t_plan.md)):

| block | coverage of the needed unique tokens | why |
|---|---|---|
| B4 reading comprehension | 0 | no generator in `cool2t_v1.yaml` |
| B7 long context | ×0.22 | 1.8B from 97k English FinePDFs-Edu documents (`longctx`) |
| B5 tools | ×0.99 | 36B, but `sess_data` is 54 % of the agentic tokens and every session is English |

Capability-eval blind spots ([blind_spots.md](blind_spots.md) §4): over-abstention (SQuAD v2 14 %, CoQA 37 %),
BFCL multi-turn 4.5 vs 27, planning, held-out agentic envs at half of Qwen3.5.

Labels: **[V]** measured, **[est.]** arithmetic / assumption, **[open]** a decision or follow-up.
Everything here is **built, probed and in the plan, not enqueued** (no Slurm / pool change).

| what | where |
|---|---|
| RC / long-document generators | `oellm_autoexp/synthgen/generators/rc.py`: `RcGenerator` (category `rc` -> B4), `LongDocGenerator` (category `long` -> B7) |
| session additions | `sessfam/facets.py` (`langs`, `scenario_set`), `sessfam/common.py` (language note + check), `sessfam/apidomain.py` (4 new scenario kinds), `sessfam/realdata.py` + `RealDataGenerator` |
| item pools | `scripts/posttrain/traces/rclong_items.py`, config `config/posttrain/synthgen/items/rclong_items_v1.yaml`, job `rclong_items_local.yaml` (workstation -> MN5 `_items_cool2t/<pool>/`) |
| web store | `web_enwiki_store_local.yaml` (full English Wikipedia, `build_store.sh` + `stage_to_mn5.sh` -> `web/enwiki_v1`) |
| probes | `rclong_probe_api.yaml` + `rclong_probe_local.yaml` + `rclong_report.py`; `sessfam_w2_probe_api.yaml` + `sessfam_w2_probe_local.yaml` (+ `sessfam_report.py`) |
| plan | `config/posttrain/synthgen/cool2t_v1.yaml` (tag `w2rclt`), task groups: `config/experiments/korbi/posttrain/cool2t_genfleet_w2rclt_mn5.yaml` |
| ledger proposal | [cooldown_2t_plan.md](cooldown_2t_plan.md) §8 |
| tests | `tests/unit/synthgen/test_rc.py` (11), `test_sessfam_wave2.py` (4) |

---

## 1. B4 reading comprehension: `RcGenerator`

An item is a context of real text: one passage (`rc_single`, 110-380 words), a seed passage plus other parts of
its document and passages of related documents (`rc_multi`, 3-5 passages, numbered, some unrelated, like retrieval
results), or a markdown table / list with the paragraph before it (`rc_table`). Languages: English 40-50 % and the 24
EU languages evenly. One conversation per item, 3-5 user turns.

Per item (all deterministic from the task seed and the item id):

1. **Plan.** Number of turns and, per turn, the question kind.
   - Answerable kinds: `extract` (a short phrase the text states), `abstract` (why / how, answered in 1-3 sentences),
     `distractor` (a similar but wrong candidate is nearby in the text), `followup` (refers back), `multi` (needs
     two passages), `table_lookup`, `table_compute` (sum / difference / count / ranking over cells).
   - **Unanswerable**, with probability `unanswerable_frac` = 0.35 per turn: `absent_detail` (a detail the text does
     not give although it discusses related facts), `other_entity` (the same fact for an entity the text does not
     cover), `false_premise` (assumes something the text contradicts or does not report), `beyond_text` (needs
     outside knowledge). At least one turn per conversation is answerable, so abstaining is never a safe default;
     the `distractor` kind is the counterweight against over-answering.
2. **Write** (aux teacher, thinking off, one JSON): the user's opening request in the context's language and the
   questions in plan order. Answerable ones carry a short reference answer and VERBATIM supporting quotes;
   unanswerable ones carry what is missing and the most tempting near-miss quote.
3. **Label check.**
   - Programmatic: every quote occurs in the context (NFKC, unified quote marks / dashes, markdown and table pipes
     removed, whitespace collapsed, casefolded; an ellipsis splits a quote into parts that must occur in order).
     Multi-part kinds need quotes from two passages (or, in long documents, two parts ≥ 15 % of the text apart).
     An extractive answer must not be in the question; a `distractor` must occur in the text.
   - **Blind cross-check:** an independent answerer (the cross-family `judge` when one is served, else the aux
     teacher) answers every question from the text alone or says NOT_IN_TEXT. When it answers an "unanswerable"
     question with a quote that verifies, an **adjudication** call decides whether that quote answers it; yes /
     partly drops the question as mislabelled. This keeps hard unanswerables (the blind answerer was fooled by the
     near-miss) and removes wrong labels.
   - A failed question is removed, with a follow-up that refers back to it.
4. **Answer.** The teacher answers turn by turn (`think_frac` 0.5: thinking and no-think both). Instruction variants:
   the text and instruction in a system prompt (`system_frac` 0.35) or in the first user turn (4 layouts); strict
   ("only the text") or, for `outside_frac` 0.2, "say the text does not answer it, then you may add general
   knowledge, clearly marked". The context stays in the first message, so later turns are prefix-cache hits.
5. **Turn checks** (programmatic):
   - every quoted span of ≥ 6 words must occur in the context (`fabricated_citation`); quotes are read from all
     European quote styles, single quotes and markdown block quotes;
   - an answerable turn needs a verified quote of ≥ 3 words (or a shorter one that contains the reference answer);
     multi-part kinds from two passages; `locate` (long documents) at the reference place;
   - language, loops, format, length (the 8k-character echo trap of the hub) as everywhere.
6. **Verdict** (one call per conversation, judge or aux): `abstains`, `correct` (answerable turns only, against the
   reference), `unsupported` (claims the text does not make; for an unanswerable turn: an answer presented as if
   the text gave it). An answerable turn must not abstain and must be correct; an unanswerable one must abstain.
7. The conversation keeps its longest passing prefix (≥ 2 turns), else the item is dropped.

Records carry per passage id / URL / title / source / licence (attribution for the CC BY-SA release), the plan, the
label drops, the blind-check answers, the verdicts and the first failing reply. Generation-time typo noise
(`user_noise`) applies to the question turns only; contexts and intros stay verbatim for the quote checks.

Existing licence-clean RC sets (extractive_qa_sft_sources.md) are not used as seeds here: generation is the main
path, and the public pool after exclusions is ~0.2-0.5B tokens. NewsQA (MIT), QASPER / CUAD / Quoref / ROPES (CC BY
4.0) and HotpotQA / DROP (CC BY-SA) remain options for a small human-written complement [open].

## 2. B7 long context: `LongDocGenerator`

Items: one document of 40k-180k characters (`long_doc_w2`: Wikipedia long articles in 25 languages, FinePDFs,
FinePDFs-Edu in the EU languages) or a bundle of 2-6 related documents stitched to 60k-180k characters
(`long_bundle`: documents of the same MiniLM cluster, so they share a topic). ~10k-45k tokens of context, so a
conversation stays below ~60k tokens with its answers (the anneal packs at 64k). One task type per item (weights):

| task | what the user asks | checked by |
|---|---|---|
| `multihop` 0.3 | questions combining facts from two distant parts / documents | ≥ 2 verified quotes from different documents or ≥ 15 % of the text apart, verdict |
| `unanswerable` 0.2 | detail questions deep in the text, 40 % of them not answered by it | as RC (blind check + adjudication, abstention verdict) |
| `locate` 0.15 | "where is X discussed?" with citations | a verified quote within ±3,000 characters of the reference quote |
| `compare` 0.15 | what two documents say about one aspect (bundles only) | verified quotes from ≥ 2 documents |
| `summary` 0.2 | a summary of the document or one aspect, then detail questions | ≥ 4 verified reference facts; the verdict lists the covered facts (≥ min(4, half)) and no unsupported claim |

Everything else (writer, blind check, verdict, prefix rule) is the RC path. Per-turn completion cap 8k tokens.
The wave-1 `longctx` task (English FinePDFs-Edu, 97k documents) stays as it is.

## 3. Sources, licences, decontamination, item pools

`rclong_items.py` (workstation; MN5 has no internet), stages fetch -> decon -> build -> shard -> push:

| source (pinned HF revision) | licence | languages | used for |
|---|---|---|---|
| `wikimedia/wikipedia` 20231101 | CC BY-SA 4.0 (text also GFDL) | en + 24 EU | passages, long articles, bundles |
| `HuggingFaceFW/fineweb-edu` sample/100BT | ODC-By 1.0 (Common Crawl terms) | en | passages, bundles |
| `HuggingFaceFW/fineweb-2` | ODC-By 1.0 | 24 EU | passages, bundles |
| `HuggingFaceFW/finepdfs` | ODC-By 1.0 | en + 24 EU | passages, tables, long documents |
| `HuggingFaceFW/finepdfs-edu` | ODC-By 1.0 | 22 EU (no en: the wave-1 longctx pool; no ga) | long documents |

- **Fetch:** random row groups, whole documents, rc length (1.5k-40k characters) or long (40k-180k), boilerplate-heavy
  text skipped (< 60 % letters, menu-like lines); resumable per row group.
- **Decontamination** (document level): the eval-reference 13-gram index of the item-pool build
  (`_items_cool2t/_work/_refindex/merged`, copied locally by the passage-corpus track; posttrain_refs_v6sub + every
  capeval_v1 file incl. SQuAD v2, CoQA, Belebele), the rule of cool2t_items.py (a run ≥ 25 words or ≥ 50 % of the
  windows). Probe: 3 of 300 English Wikipedia documents dropped [V].
- **Build:** passages are paragraph-aligned windows of 110-380 words (a table is its own passage with the paragraph
  before it); MiniLM embeddings + spherical k-means (~40 passages per cluster) give the related passages of
  `rc_multi` and the related documents of `long_bundle`. Every passage / document is used once as primary.
  `data_tables` (for `sess_data_real`): markdown tables with ≥ 5 data rows, ≥ 3 columns and a numeric column, as
  header + rows.
- **Reuse of the passage-corpus track:** `_passages_v1` (668k snippets of ~160 words, decontaminated with the same
  index) feeds the grounded writers (`*_doc` tasks). The RC pools need whole documents (multi-passage contexts,
  tables, bundles, long documents) and ~10x more text, so they are fetched separately; the refindex copy is shared.
  The two may share a few documents; contexts are user turns (no loss), so this costs no training signal.
- **Shard + push:** `<pool>/S00..S63.jsonl` by `seeds.item_shard(id, 64)`, `_counts.json`, `_manifest_rclong.json`;
  rsync into MN5 `_items_cool2t/<pool>/` (nothing else there is touched).

## 4. B5 tools: breadth and volume

### 4.1 New task families

| task | generator / items | what is new |
|---|---|---|
| `sess_data_real` | `RealDataGenerator`, pool `data_tables` | data tasks over REAL tables (FinePDFs / FineWeb, ODC-By; en + EU): the table is a CSV of the workspace as extracted; the designer writes README (source, columns, rules true for this table), optionally one companion file, the reference `solution.py` and 2-4 questions; an answer that is a single cell value is rejected (`trivial_answer`) |
| `sess_web_wiki` | `WebTaskGenerator`, web store `enwiki_v1` | research sessions over the full English Wikipedia (6.4M pages, ~27x the 240k-page Simple English store that the capeval web held-out uses) |
| `sess_web_ml` | as above + `langs` | the user writes in one of the 24 EU languages, the sources are English pages |
| `sess_data_ml` | `DataTaskGenerator` + `langs` | data tasks whose user turns are in an EU language |
| `sess_api_ml` | `ApiDomainGenerator` + `langs` | API sessions; the simulated user writes in an EU language |
| `sess_api_mt` | `ApiDomainGenerator`, `scenario_set: scenarios_mt` | BFCL-style multi-turn function calling: `long_state` (4-6 requests that build on the state the earlier ones changed: "now move the second one too", "undo the last change"), `missing_tool` (one request has no tool: do the rest, say so, never invent a call), `long_output` (30-150-record results to filter), plus clarify / follow-up |
| `sess_plan` | `ApiDomainGenerator`, `scenario_set: scenarios_plan` | long-horizon planning: one goal needing 8-15 dependent calls across entities (6-10 tools), plus long_state / multi_step |

### 4.2 The user-language facet

`FacetSource.langs` (language -> weight) adds a `lang` facet as an extra draw: every other facet of an item is
unchanged (tested; the wave-1 items are byte-identical to HEAD on 2,100 items of all seven families). With it:
- the designer prompt of data / API / recovery / web tasks gets one paragraph ("the user writes in German; file
  contents, code and identifiers stay as they would be for such a user");
- the API user simulator's goal gets "Write every message in <language>";
- the finished session is dropped (`lang:<x>`) when a user turn or the final reply is not in that language (LID;
  tool results and system prompts are not checked).
Without the facet the prompts are byte-identical (tested). The new tasks use their own pool seeds (32xx), so their
items differ from the wave-1 pools.

### 4.3 Folded in from earlier work

| task | state |
|---|---|
| `sess_explore_code` / `sess_explore_docs` | in `cool2t_v1.yaml` since 12-18, not in wave 1. The MN5 library corpus (50k short FinePDFs-Edu documents) is being fetched (`explore_docs_corpus_local.yaml`, started 12-19); probe completion §5.3 |
| `prob_tool` | in the plan (RL problem seeds, `synth_container`), smoke passed 12-18 after the wave-1 enqueue |
| takeover T1 | `takeover_v1.yaml` (student_takeover.md): separate plan, needs a student server; ~0.12B trained tokens for ~335 GPU-h [est.]; the go is the user's (student_takeover.md §10) |

## 5. Probes (DS-V4.1-Flash test endpoint)

The endpoint was shared with three other probes on 12-19 and overloaded: a 5-token request took 2-3 minutes, and the
first runs of both probe jobs ended through the client's transport guard (32 unanswered requests in a row). The jobs
now retry (resume) every 10 minutes. Numbers below are from the records that came back [V]; n is small.

### 5.1 RC and long documents

PROBE_RC_TABLE

### 5.2 Sessions

PROBE_SESS_TABLE

### 5.3 Context gathering (explore)

PROBE_EXPLORE

## 6. Targets, volumes, GPU-h

PLAN_TABLE

## 7. Task groups and the enqueue

GROUPS

## 8. How to run

```bash
# tests
python -m pytest -q tests/unit/synthgen/test_rc.py tests/unit/synthgen/test_sessfam_wave2.py
# item pools (workstation; fetch + decon, then build / shard / push)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/rclong_items_local --yes
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/rclong_items_local --yes 'aux.stages=build shard push'
python scripts/posttrain/traces/rclong_items.py status --config config/posttrain/synthgen/items/rclong_items_v1.yaml
# full English Wikipedia web store (workstation build + stage to MN5 scratch web/enwiki_v1)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/web_enwiki_store_local --yes
# probes (DS test endpoint)
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/rclong_probe_local --yes
PYTHONPATH=. python scripts/run_autoexp.py --no-monitor -C config --config-name experiments/korbi/posttrain/sessfam_w2_probe_local --yes
python scripts/posttrain/traces/rclong_report.py --records 'output/rclong_probe/*/*.jsonl' --out output/rclong_probe/report.json
```

## 9. Open items

OPEN
