# Anneal data collection: G2e, G4 instruction following, G5 reading comprehension, P0.5 validation sets

Status 2026-12-16. This page covers the non-synthetic missing groups of `config/posttrain/anneal_groups_v1.yaml`
and the P0.5 fixed validation sets (README §2 P0.5). G7 long documents are built separately as fresh-document views.

Code: `scripts/posttrain/anneal/collect/`. Specs (typed): `config/posttrain/anneal_collect/*.yaml`.
Launchers (bash backend): `config/experiments/korbi/posttrain/anneal_collect_{sources,p05,spanqa_mn5}.yaml`.
Licences: `config/posttrain/datasets/registry_v0.yaml`, under the section "anneal extras" (kind `anneal_text`).

## 1. Pipeline

`collect_sources.py --spec <spec>` processes each source of a spec in six steps:

1. **Fetch.** Downloads a snapshot of the pinned HF revision, train split only. Datasets that HF serves only as a
   loading script use the commit of their `refs/convert/parquet` branch.
2. **Adapt.** Renders each row (`adapters.py`):
   - math rows become plain text, using four "Question / Answer" templates;
   - chat rows become ChatML conversations;
   - reading-comprehension rows become a context plus its questions.
3. **RC rendering** (`rc_render.py`). It does three things:
   - **Unanswerable share.** Sets the share of unanswerable questions to `rc.unanswerable_rate` (0.22) per source.
     Unanswerable questions are kept with probability k = r·A / ((1−r)·U), sampled by hash.
   - **Formats.** Renders half the documents as plain text (the "Question: / Answer:" shapes of the recall evals)
     and half as ChatML.
   - **Answers.** Answers are verbatim spans. Abstentions use phrases such as "Not answerable from the text."; TyDi
     items get the phrase in their own language.
4. **Decontamination.** Item-level: a document is dropped when its question or context shares a 13-word n-gram
   with an evaluation set listed in the spec's `decon_refs`. This is only a CPU pre-filter. The token-level
   `scripts/flag_decontam` pass over the finished shards is still the gate (P0.4) and has **not** been run on
   these shards.
5. **Split.** A `valid_fraction` of the documents goes to `<name>/valid/`. The split uses the sha1 of the
   context id (or conversation id), the same rule as `build_chat_mask_data.is_valid`. These held-out documents
   feed the P0.5 sets and carry an answer-only / assistant-only `.lossmask` sidecar.
6. **Tokenize and transfer.**
   - Tokenizer: tokenizer-256k-agent (HF). No `<bos>`; `<eos>` is appended; int32 MMIDIDX format.
   - ChatML documents go through Megatron's SFT ChatML renderer, so they are token-identical to the masked CH
     blocks.
   - Training shards are **full loss** with no sidecar: `<data>/anneal_sources/<group>/<name>/megatron-lm/
     shard_0000_text_document.{bin,idx}`.
   - `--rsync-to` copies each source directory to MN5 and checks every file size there. `manifest.json` records
     counts, drops, unanswerable statistics, formats, revision, git commit and the transfer.

Workstation run (MN5 has no internet). `templates/local_bash.sbatch` is the base template without srun:

```bash
python scripts/run_autoexp.py --local --no-monitor --config-name experiments/korbi/posttrain/anneal_collect_sources aux.spec=g2e --yes
python scripts/run_autoexp.py --local --no-monitor --config-name experiments/korbi/posttrain/anneal_collect_sources aux.spec=g5_public --yes
python scripts/run_autoexp.py --local --no-monitor --config-name experiments/korbi/posttrain/anneal_collect_sources aux.spec=g4_if 'aux.extra=--only nemo_if_chat --valid-only' --yes
python scripts/run_autoexp.py --local --no-monitor --config-name experiments/korbi/posttrain/anneal_collect_p05 --yes
```

- The work directory is `downloads/anneal_collect` (gitignored). The HF cache is deleted after each run.
- `run_autoexp --local` writes its job files to `./output/` (`++job.base_output_dir=./output`), not to
  `aux.work/runs`.

## 2. What is built on MN5

All counts are training-split counts; the valid columns are the held-out splits.

`<D>` = `/gpfs/projects/ehpc533/users/korbip/data`

| group | source (registry) | licence → decision | MN5 path (train) | docs | tokens | valid docs / tokens / loss tok | decon drops |
|---|---|---|---|---|---|---|---|
| G2e | gsm8k_train (`gsm8k_train`) | MIT, human → ok | `<D>/anneal_sources/G2e/gsm8k_train/megatron-lm` | 7,102 | 1.17 M | 367 / 60 k / 35 k | 4 |
| G2e | math_train (`math_train`) | MIT → ok_attribution [P-contest] | `…/G2e/math_train/megatron-lm` | 6,430 | 1.98 M | 327 / 96 k / 71 k | 743 ¹ |
| G2e | aqua_rat_train (`aqua_rat`) | Apache-2.0 → ok_attribution [P-contest] | `…/G2e/aqua_rat_train/megatron-lm` | 95,206 | 17.58 M | 1,962 / 361 k / 178 k | 299 |
| G5 | tweetqa (`tweet_qa`) | CC-BY-SA-4.0 → ok_attribution [share-alike] | `<D>/anneal_sources/G5/public/tweetqa/megatron-lm` | 10,376 | 0.93 M | 312 / 27 k / 2.5 k | 4 |
| G5 | qasper (`qasper`) | CC-BY-4.0 → ok_attribution | `…/G5/public/qasper/megatron-lm` | 889 | 3.83 M | 50 / 209 k / 3.1 k | 1 |
| G5 | cuad (`cuad_qa`) | CC-BY-4.0 → ok_attribution | `…/G5/public/cuad/megatron-lm` | 1,274 | 3.16 M | 62 / 154 k / 17 k | 0 |
| G5 | tydiqa_primary (`tydiqa`) | Apache-2.0 → ok_attribution [share-alike] | `…/G5/public/tydiqa_primary/megatron-lm` | 82,077 | 47.36 M | 1,395 / 802 k / 31 k | 10 |

¹ MATH train has templated near-copies of test problems (the same problem with other numbers), which the 13-gram
rule removes.

Totals: **G2e 20.7 M tokens**, **G5 public 55.3 M tokens**.

Unanswerable shares in G5 public:

| source | unanswerable | answerable | share |
|---|---|---|---|
| qasper | 272 | 1,994 | 12 % (all its natural ones) |
| cuad | 2,113 | 7,565 | 22 % |
| tydiqa | 18,390 | 65,092 | 22 % |
| tweetqa | 0 | 10,692 | 0 % (has none) |
| **overall** | 20,775 | 85,343 | **19.6 %** |

The synthetic G5 part, which is 65 % of the group, is rendered at 22 %.

Format split: about 50 % plain, 50 % ChatML. Decontamination refs:

- G2e: GSM8K test, MGSM-en, MATH test, MATH-500, AQuA test + validation.
- G5: SQuAD v2 validation (contexts + questions), CoQA validation (stories + questions).

How the sources are rendered:

- **gsm8k**: the `<<calc>>` annotations are removed and the answer is written as "The answer is X." (the MGSM CoT
  convention).
- **MATH**: the official solutions.
- **AQuA**: the crowd rationale and the answer letter.
- **QASPER**: the paper (≤ 24k chars) with all its questions. Questions whose evidence was cut off are dropped.
- **CUAD**: three 10k-char windows per contract. Each window keeps the questions whose answer spans are inside it,
  plus the clause categories that are absent from the whole contract; those are genuinely unanswerable.
- **TyDi** (11 languages):
  - questions with a minimal answer span or yes/no use the gold passage;
  - questions where the annotators found no passage get a random passage of the same article and are unanswerable.

**Group-share check for the parent.** G2e at `group_fraction` 0.25 of G2 is 285 M tokens per 10 B arm. The
built 20.7 M tokens are ~14 epochs of that, over the 4× epoch cap. Two ways out: build OpenMathReasoning
(§3, ≤ 0.29 B tokens), or lower the G2e fraction. G5 public at 0.35 × 3 % of a 10 B arm is 105 M tokens, about
1.9 epochs of 55 M.

## 3. Script / config only (not run)

| what | why not built | command |
|---|---|---|
| G2e `omr_cot_solutions` (nvidia/OpenMathReasoning cot, `openmathreasoning`, CC-BY-4.0 [P-contest]; DeepSeek-R1 / QwQ-32B) | large (144 × ~340 MB). Uses the solution AFTER `</think>` (a concise worked solution), one per problem, `has_answer_extracted`, ≤ 6000 chars. Probe on 1 of 144 files: 12,120 solutions, 11.4 M tokens (216 decon drops); the full build is bounded by the 306k problems, ≤ ~0.29 B tokens | `run_autoexp.py --local ... anneal_collect_sources aux.spec=g2e 'aux.extra=--only omr_cot_solutions'` (~50 GB cache; `max_files: N` in the spec builds a slice) |
| G4 `nemo_if_chat` (Nemotron-Instruction-Following-Chat-v1, IF rows) | **needs_legal**: the IF prompts were written by an unnamed "user language model", and the chat prompts come from nemo_v2. Responses are gpt-oss-120b / Qwen3-235B (Apache). Only its 2 % hash split is built, as the P0.5 `if` set (evaluation only, `--valid-only`). | after legal: `... aux.spec=g4_if 'aux.extra=--only nemo_if_chat'`. Keep `valid_fraction: 0.02` so the P0.5 rows stay held out |
| G4 `if_synth` | no licence-clean IF set with responses exists (registry: if_multi / nemo_if are prompts only; RLVR-IFeval and dolci IF are needs_legal; tulu-3 personas IF is GPT-4o; smoltalk2 IF is excluded; argilla ifeval-like is the Qwen2.5-72B licence → needs_legal). Clean route: verified teacher responses to the if_multi / nemo_if prompts from the synthgen track | set `files:` to the verified jsonl, `build: true`, run `aux.spec=g4_if` |
| G5 synthetic span QA (`spanqa_synth_v1`) | needs a teacher run | see §4 |
| G5 NewsQA | **needs_legal**: the data is a manual Microsoft download plus CNN stories; the MIT tag covers only the loader script | — |
| G5 BioASQ (kroshan re-upload) | **needs_legal**: no licence; BioASQ requires registration | — |
| G5 Tier B (DROP, Quoref, ROPES, HotpotQA) | Wikipedia contexts; need the SQuAD-v2 context dedupe first (extractive_qa_sft_sources.md) | add to `g5_public.yaml` (adapters still to write) |

Excluded G2e candidates (registry entries):

- AI-MO/NuminaMath-CoT: GPT-4o solutions.
- meta-math/MetaMathQA: GPT-3.5.
- nvidia/OpenMathInstruct-2: Llama-3.1-405B, naming clause.

**G7 hint.** Two licence-clean long-document QA sets are already in the registry: QASPER (full NLP papers,
CC-BY-4.0) and CUAD (full contracts of 10k-100k+ tokens, CC-BY-4.0). Both adapters can render the full text
(`max_context_chars` / `window_chars` up to ~200k chars) into a G7 long-task variant.

## 4. G5 synthetic span-QA generator (prepared)

`span_qa_synth.py` runs in four stages. Launcher: `anneal_collect_spanqa_mn5.yaml` with `aux.stage=passages |
assemble | render`, as a CPU pool step in the training image.

1. **passages.** Samples documents from licence-clean corpus shards (default: the finepdfs-edu fresh views,
   ODC-BY) and cuts them into paragraph-aligned passages of 600-2400 chars, two per document.
2. **generate.** For each passage, the teacher writes K questions whose answers are copied verbatim (JSON,
   OpenAI-compatible endpoint, resumable by id). `--teacher rule` is a model-free cloze generator for dry runs only.
3. **assemble.** Checks each pair: the answer must be a substring of the passage and ≤ 12 words, must not appear
   inside the question, and the question must not say "the passage". It then builds unanswerable candidates:
   - take up to 2 questions from the most similar *other* passages (hashed tf-idf cosine in [0.15, 0.8], same
     language, a different document);
   - keep a question only if its answer string does not occur in this passage.
4. **render.** `collect_sources.py --spec g5_synthetic.yaml` brings the unanswerable share to 22 %.

Local dry run (2026-12-16): 400 passages from the QASPER shard, rule teacher.

| stage | result |
|---|---|
| assemble | 1,135 answerable, 462 candidate negatives (drops: 269 answer-in-question, 20 refers-to-passage) |
| render | 505 docs, 307 k tokens, unanswerable 22.4 % |

Open item: the generate stage needs a served teacher. A synthgen plan task would need a generic client-command
runner in `synthgen_run.py` (synthgen track), or a pool step that pairs pool_teacher serving with this client.
The teacher must be an allowed generator (datasets.md §1).

## 5. P0.5 fixed validation sets

`<P>` = `/gpfs/projects/ehpc533/users/korbip/data/v8ml-valid/p05`. Each set is `<P>/<name>_text_document`, with a
`<name>.info.json` beside it. `<P>/p05_sets.txt` lists them as "name seq_length prefix".

| name | seq length | docs | tokens | loss tokens | sidecar | sources |
|---|---|---|---|---|---|---|
| `chat` | 4096 | 559 | 0.56 M | 0.39 M | yes | chat_sft_v1 valid: B1 oasst2 + tablegpt, B6 aya + smoltalk2-aya, B5 nemo_v1_tool (≤ 0.9 M); conversations ≤ 4095 tokens. All of B1 / B6 is used: below the 1 M target until more short chat valid data exists |
| `chat_reasoning` | 65536 | 302 | 3.00 M | 2.95 M | yes | chat_sft_v1 B2 valid: nemo_v1 math / code / stem, openthoughts3 (≤ 0.8 M each) |
| `rc_qa` | 4096 | 1,732 | 0.95 M | 50 k | yes (answers only) | G5 public held out: tweetqa, qasper, cuad, tydiqa (≤ 0.7 M) |
| `math_en_solutions` | 4096 | 2,656 | 0.52 M | 0.28 M | yes (solutions only) | G2e held out: gsm8k, MATH, AQuA (+ OpenMathReasoning when built: re-run p05) |
| `if` | 4096 | 1,196 | 2.00 M | 1.75 M | yes | Nemotron IF-Chat v1 IF rows (2 % hash split), conversations ≤ 4095 tokens |
| `lang_deu` / `lang_fra` / `lang_spa` / `lang_ita` / `lang_pol` / `lang_nld` / `lang_por` | 4096 | 1,965 / 1,540 / 881 / 2,125 / 2,020 / 1,817 / 1,902 | 2.0 M each (spa 2.3 M) | = tokens | no | held-out flag-ml documents of that language (hplt-4.0, nemotron-cc tower+ / opus, finewiki, finepdfs, ...) |

All 12 sets (and every G2e / G5 shard above) were checked on MN5: `.bin` size = 4 × Σ lengths (int32), and
sidecar size = tokens = `num_tokens` with matching `num_docs`. Each check was **0 bad**.

Sources and loss:

- **Held-out guarantee.**
  - chat / chat_reasoning: the `valid/` shards of build_chat_mask_data (hash split; the train shards of the same
    build exclude them).
  - rc_qa / math_en_solutions / if: the collect_sources hash split.
  - lang_*: documents of the existing `v8ml-valid/multilingual` set, which lie in the Megatron 998,2,0 validation
    part of the stage-3 views. The fresh-document views must keep excluding them; the parent checks this for the
    `v8ml-fresh` views.
- **Loss.** Sets with a sidecar carry assistant-only / answer-only loss and need `--dataloader-loss-mask-sidecar`.
  The lang_* sets are plain text with full loss.
- **rc_qa standard error.** rc_qa has few loss tokens: answers are short spans. Its standard error is larger than
  the 2-7 mnat target; compare arms on it with a paired difference.
- **`if` rows.** The `if` set uses needs_legal rows for evaluation only; it is never trained on.
- **Decontamination.** The chat_sft_v1 valid shards have not been checked by this track.

## 6. Tests

`python -m pytest tests/unit/test_anneal_collect.py`: 15 tests pass (CPU, 2026-12-16). They cover adapters, RC
rate and spans, the shard writer and sidecar, decon, span-QA checks and assemble, the P0.5 merge and language
sets, and spec loading. The real runs are the ones in §2 and §5.
