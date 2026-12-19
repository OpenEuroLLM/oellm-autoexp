# Semantic breadth of the generated prompts

Written 2026-12-19. Question (user): how do we make sure the ~400B chat / agentic anneal tokens cover many
different problems, and do not repeat the same problem reworded? Until now every diversity filter was
**lexical**:
- facet combinatorics;
- hash-rank selection;
- MinHash near-dup on the candidates and on the written prompts (`NearDupStep`, char 5-grams, Jaccard 0.8);
- decontamination.

A request reworded ("Ugh, this stupid tap keeps dripping, give me step-by-step instructions" vs "Can you give
me step-by-step instructions for fixing a leaking tap?") passes all of them. This document measures that kind of
repetition, ranks the levers and implements the cheap ones.

Labels: **[V]** measured, **[est.]** arithmetic / model, **[open]** a decision.

| what | where |
|---|---|
| metrics, clustering, dedup | `oellm_autoexp/synthgen/semantic.py` (embedder, `breadth`, `matched_breadth`, `kmeans`, `semantic_dedup`, `dedup_files`) |
| export step | `oellm_autoexp/synthgen/semdedup.py` `SemanticDedupStep` (config classes without numpy: the fleet driver's env has none) |
| document-grounded writer | `SpecGenerator.doc_seed` (`generators/spec.py`), builder option `doc_seed` in `cool2t_items.spec_items` (both default off) |
| probe + measurement | `scripts/posttrain/traces/semantic_breadth.py` (`snippets` / `probe` / `measure`), config `config/posttrain/synthgen/semantic_breadth_v1.yaml` |
| outputs (workstation) | `output/semantic_breadth/{report.json,report.md,probe/*.jsonl,snippets.jsonl.gz}` |
| tests | `tests/unit/synthgen/test_semantic_dedup.py` (5), `test_spec_doc_seed.py` (6), `test_semantic_breadth.py` (4) |
| distribution overview | [mix_overview.md](mix_overview.md) (separate script, same session) |

---

## 1. Method

**Embedder.** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`:
- Apache-2.0, 118M parameters, 50+ languages;
- trained on paraphrase pairs, so its cosine separates "same request reworded" from "same topic";
- loaded through `transformers` with mean pooling (no `sentence-transformers` package needed);
- runs on the local GPU (fp16) or on CPU;
- a copy is on MN5 at `/gpfs/projects/ehpc533/users/korbip/models/paraphrase-multilingual-MiniLM-L12-v2`. It was
  checked offline in the training image: torch 2.14, transformers 5.20 and sklearn are there, faiss is not, and
  the k-means is our own torch code.

**Calibration** (pairs from the probe, §2.2):

| cosine | what it looks like |
|---|---|
| ≥ 0.85 | the same request reworded ("step-by-step instructions to fix a leaking tap" x2; "short poem about adopting a dog with a shelter and ...") |
| 0.75-0.85 | the same problem template, different parameters ("two-week train itinerary through Europe, budget ...", start city and budget differ) |
| ~0.6 | same topic, a different request |
| 0.06-0.25 | unrelated (the pairwise mean of human prompt sets) |

A translation of the same request scores ~0.77 (de / en, checked on MN5), so cross-language versions are **not**
flagged at 0.85.

**Limit.** The model saturates on LaTeX math: two different olympiad problems with the same frame ("In △ABC, the
sides opposite ... find the area") score 0.99. Math pools keep the MinHash dedup; semantic dedup is not for
math / levels.

**Matched n.** Every nearest-neighbour statistic grows with n, so sets are compared at equal n (mean over 30
random subsamples). The metrics:
- pairwise mean cosine;
- NN mean / p90;
- the share of items whose NN is above 0.7 / 0.8 / 0.85 / 0.9;
- connected components at 0.85 per item;
- the Vendi score per item (effective number of distinct items / n, cosine kernel).

**Sets.** All written prompts that exist on the workstation:
- the 12-17 spec probe: nothink / if / bridge / mtif / edgy / unsafe, n 30-48 each;
- chat openings, n 30;
- the session-family openings, n 139 (5 families + explore);
- the regen rewrites;
- the item pools: levels_math (whole S00: 4,597), if_human, regen_think;
- the human references: OASST2 English / EU (5,000 each), Aya EU languages (5,000), 200 WildChat seeds, the
  regen_nothink pool sample, Nemotron v1 math prompts.

New writer outputs come from the **probe**: the nothink writer (`SpecGenerator.write`, the production code
path, DS-V4.1-Flash test endpoint, thinking off), writer only, no answers. It runs on three item sets:
- **random**: the first 100 English items of the `nothink_spec` S00 sample;
- **combo**: 12 fixed (task, domain, topic) units x 8 items (persona / trait / age / style / length vary as in
  the pool);
- **snip**: 6 passages x 8 items with the same task and the same passage (doc arms only).

The three arms are `base` (today's writer), `doc` (document-grounded, §3.1) and `doc_persona` (+ persona from the
passage, §3.2).

## 2. Measurements

### 2.1 Written prompts vs human prompts at small n [V]

At n = 100 (mean over 30 subsamples; the full tables at n = 40 / 100 / 1000 are in `output/semantic_breadth/report.md`):

| set | kind | pair mean | NN mean | NN p90 | Vendi / n |
|---|---|---:|---:|---:|---:|
| OASST2 English | human | 0.063 | 0.382 | 0.505 | 0.64 |
| WildChat (200) | human | 0.100 | 0.428 | 0.590 | 0.55 |
| OASST2 EU languages | human | 0.091 | 0.443 | 0.583 | 0.56 |
| Aya EU languages | human | 0.139 | 0.479 | 0.614 | 0.48 |
| regen_nothink pool (WildChat + Dolci seeds) | human | 0.166 | 0.494 | 0.690 | 0.42 |
| **nothink writer, today (probe base, random)** | written | **0.201** | **0.506** | 0.650 | **0.38** |
| nothink writer, grounded (probe doc) | written | 0.251 | 0.534 | 0.669 | 0.33 |
| grounded + persona from passage | written | 0.242 | 0.528 | 0.667 | 0.33 |
| session-family openings (139) | written | 0.187 | 0.526 | 0.763 | 0.38 |
| if_human pool (WildChat IF prompts) | items | 0.302 | 0.602 | 0.747 | 0.28 |

At n = 40, the 12-17 probe modes:

| mode | pair mean | NN mean | Vendi / n |
|---|---:|---:|---:|
| nothink | 0.215 | 0.478 | 0.55 |
| if | 0.245 | 0.466 | 0.54 |
| bridge | 0.236 | 0.531 | 0.50 |
| safety_edgy | 0.143 | 0.435 | 0.65 |
| safety_unsafe | 0.255 | 0.523 | 0.50 |
| OASST2 en (same n) | 0.067 | 0.324 | 0.80 |
| WildChat (same n) | 0.101 | 0.375 | 0.73 |

What this shows:
- **No near-duplicates at small n.** At n ≤ 100 no written set has an NN above 0.85. MinHash (Jaccard ≥ 0.8) and
  the 12-17 lexical checks (cool2t_items.md §8.1 finding 5) agree.
- **Written prompts are measurably more homogeneous than human prompts**, already at n = 100:
  - pairwise similarity is 2-3x that of OASST / WildChat;
  - the Vendi score per item is 0.38 vs 0.55-0.64.
  They are as similar as the Aya / WildChat-derived pools, not as varied as OASST. The cause is shared surface
  shape (persona introductions in ~50 %, similar length and register), and not yet repeated problems.
- **Math pools:** levels_math vs Nemotron math at n = 1000 have NN > 0.85 for 31 % vs 35 %. The embedder cannot
  tell LaTeX problems apart (§1), so these numbers say nothing; the MinHash dedup of the pool build stays the tool.

### 2.2 The collapse unit: same task x topic [V]

The probe's `combo` set holds 12 (task, topic) units x 8 prompts. Persona, trait, age, style and length vary as in
the pool:

| arm | unit | within-unit pair mean | P(pair > 0.7) | P(pair > 0.8) | P(pair > 0.85) | P(pair > 0.9) | random pair mean |
|---|---|---:|---:|---:|---:|---:|---:|
| base (today) | task x topic | **0.594** | **0.298** | **0.045** | 0.006 | 0 / 336 | 0.201 |
| doc | task x topic | 0.290 | 0.006 | 0 | 0 | 0 | 0.251 |
| doc_persona | task x topic | 0.271 | 0 | 0 | 0 | 0 | 0.242 |
| doc | task x passage | 0.518 | 0.137 | 0.024 | 0.006 | 0 / 168 | 0.251 |
| doc_persona | task x passage | 0.627 | 0.327 | 0.101 | 0.024 | 0 / 168 | 0.242 |

- **Today's writer collapses within a unit.** Inside one task x topic, two prompts are 3x as similar as two random
  prompts. 30 % of the pairs are the same problem template (> 0.7), 4.5 % the same template with near-identical
  parameters (> 0.8), and 0.6 % the same request reworded (> 0.85).
- **Persona, trait, style and length vary the surface, not the problem.** The full spec written twice (12-17 vs
  12-18 nothink probe, n = 40) gives cosine 0.75 on average and 10 % > 0.85. Swapping persona and style inside a
  unit (0.59) hardly moves a prompt further.
- **Collapse ranking by unit** (within pair mean): story x adopting a dog 0.72 (every prompt: "a short poem about
  adopting a dog from a shelter"), plan x train travel in Europe 0.66 ("a two-week rail itinerary, budget ..."),
  brainstorm x children's birthday 0.64, troubleshoot x home Wi-Fi 0.63, howto x leaking tap 0.62, recipe x
  vegetarian diets 0.61, explain x photosynthesis 0.60, math_word x weeknight dinners 0.58, compare x credit cards
  0.58, email x asking for a raise 0.53, code_write x Python scripts 0.52, advice x procrastination 0.45.
  - Concrete, narrow topics with an obvious canonical request collapse most.
  - Open situations (advice, email) collapse least.
  - So "math_word x cooking" is indeed nearly always "how much chicken / pasta for N people", but creative and
    planning tasks on concrete topics are worse.
- **Grounding in a passage removes the task x topic collapse entirely** (0.29, at the random level). The new unit is
  task x passage, which collapses like a topic does (0.52-0.63), but there are millions of passages instead of 480
  topics (§2.4).

### 2.3 Session-family openings [V]

The 139 kept openings of the five families + explore (n = 100):
- pair mean 0.19 and NN mean 0.53, as varied as the written chat prompts;
- no pair above 0.85;
- the closest pair (0.84) is two different API bookings by the same invented user name ("Dana Okoye" / "Dana
  Okafor"): the designers reuse a few names. That is lexical sameness of the session surface, not a repeated task.

The facet spaces of the families (10^9-10^14) and the sandbox-validated designs make within-unit collapse unlikely
there; not measured at scale.

### 2.4 Extrapolation to the planned pools [est.]

Model:
- inside a unit, a prompt has a probability p of exceeding the threshold with another prompt of the same unit
  (measured, §2.2);
- with m = items / units per unit, each item has (m - 1) p neighbours above the threshold;
- an occupancy model (the unit holds 1 / p equally likely "types") gives the share a dedup at that threshold would
  remove.

With 336 pairs, p(> 0.9) = 0 has a rule-of-three upper bound of 0.9 %.

| pool (current writer) | items | units (task x topic [x language]) | items / unit | neighbours > 0.8 per item | neighbours > 0.85 per item | redundant at 0.85 (occupancy, obs / upper) |
|---|---:|---:|---:|---:|---:|---|
| nothink_spec | 10.0M | 19,200 | 521 | 23 | 3.1 | 69 % / 79 % |
| if_spec | 8.0M | 11,520 | 693 | 31 | 4.1 | 76 % / 84 % |
| mtif_spec (first turn) | 6.0M | 10,560 | 567 | 25 | 3.4 | 71 % / 80 % |
| chat_spec (scenario: goal x topic) | 2.9M | 5,760 | 502 | 22 | 3.0 | 68 % / 78 % |
| safety_edgy (category x topic) | 3.0M | 4,800 | 615 | 27 | 3.7 | 73 % / 82 % |
| safety_unsafe (category x framing x setting) | 3.0M | 34,560 | 87 | 3.8 | 0.5 | 22 % / 30 % |
| bridge_spec (x 24 languages) | 7.0M | 460,800 | 15 | 0.6 | 0.08 | 4 % / 6 % |
| **grounded writer** (unit = task x passage, 2M passages) | 10.0M nothink | 80M | 0.12 | ~0 | ~0 | < 0.2 % |

Caveats:
- The occupancy figure is a coarse model (it treats "above the threshold" as an equivalence). The robust number
  is the neighbour count: at the planned sizes, every nothink / if / mtif / chat / edgy item has ~3-4 reworded
  twins and ~20-30 same-template siblings in its unit.
- p was measured on English nothink prompts and applied to the other modes (if / mtif first turns are written by
  the same writer; edgy / chat are assumptions).
- Bridge counts languages as separate units: a translation scores ~0.77 (§1), below 0.85.
- n = 12 units x 8 prompts; per-unit p varies 3x (§2.2 ranking).

**Answer to "is wave 1 repeating the same problems?": yes, at the template level.** The ~45M taxonomy-only spec
prompts of the plan cover ~50k task x topic units, each with ~500-700 variations of the same few problem
templates. The MinHash 0.8 step removes almost none of them (different wording); a semantic step at 0.85 would
remove most.

## 3. Levers, ranked by expected effect per cost

| # | lever | effect | cost | state |
|---|---|---|---|---|
| 1 | **document-grounded writing** (`SpecGenerator.doc_seed`) | removes the within-unit collapse (§3.1): the subject comes from a passage, so the unit is (task x passage), not (task x topic) | one snippet corpus on MN5; ~200 more prompt tokens per writer call (writer ≈ 5-10 % of a no-think item's tokens) | implemented, default off, probed |
| 2 | **semantic dedup + cluster caps at export** (`SemanticDedupStep`) | removes reworded duplicates the MinHash cannot see; caps dense clusters | one GPU-hour-scale embedding pass per 10^7 prompts; drops generated rows (paid compute) | implemented, tested, not run at scale |
| 3 | **persona from the passage** (`doc_seed.persona_from_doc`) | more distinct user roles (§3.2) | none beyond #1 | implemented, probed |
| 4 | **adaptive quotas during generation** | stops paying answers for prompts that land in dense regions | a per-server embedding index; pools sharded by unit | design only (§3.4) |
| 5 | a finer topic taxonomy (e.g. 10^4 teacher-written topics) | moves the collapse unit; still a fixed list | a one-off generation + pool rebuild | not done: #1 subsumes it |

### 3.1 Document-grounded writing

`SpecGenerator.doc_seed` (default off; `cool2t_items` builder option `doc_seed` for pools that should carry the
passage in the item):
- The writer gets a 160-220-word passage of a real document and is told to take the message's subject from it
  (a concrete topic, situation, object, fact, method or problem), as this user would meet it. The taxonomy topic
  is only a fallback.
- Task, persona, style, length and language stay facets.
- Passage = hash of the item id over the snippet corpus (`semantic_breadth.py snippets`: up to 4 passages per
  document, cut at paragraph starts, tables / reference lists skipped). Deterministic, and no pool rebuild: the
  existing pools can be written grounded by a new task.
- `frac` grounds a share of the items only.
- Records carry `meta.doc_seed = {id, persona_from_doc}` (ODC-By attribution: passage id -> document URL).
- **Copy check** (added after the probe): 12 % of the grounded prompts pasted ≥ 10 word 8-grams of the passage,
  mostly outside paste-type tasks ("can you explain this paragraph: ..."). `max_copy` (default 10 word 8-grams;
  summarize / rewrite / proofread / extract / data_table / feedback / classify exempt) rewrites such a prompt once
  with "in the user's own words", else drops it (`prompt_copied`). Tested with the fake teacher. The probe ran
  before this check.
- Backward compatibility is tested: without a doc, the writer prompt is byte-identical to `WRITE_GENERAL`; the
  builder without `doc_seed` writes identical items; with it, only `spec.doc` is added (drawn outside the rng
  stream).

Probe (DS test endpoint, writer only, 0 / 196 writer drops per arm with fastText LID):
- **Within-unit collapse: gone** (0.594 -> 0.290 within task x topic, ≈ random).
- **Writer cost:** ~+200 prompt tokens per call; completion length unchanged (147 words per prompt in both arms).
- **Topic skew: a new problem.** Each prompt was assigned to its nearest of the 40 taxonomy domains:

  | arm | normalized entropy | domains hit (of 40) | top domains |
  |---|---:|---:|---|
  | base | 0.89 | 32 | language and writing 12 %, vehicles 6 %, career 5 % |
  | doc | 0.68 | 26 | language and writing 38 %, home and garden 8 %, cooking 7 % |
  | doc_persona | 0.77 | 27 | language and writing 25 %, home and garden 9 %, parenting 8 % |

  FinePDFs-Edu (edu score ≥ 2) is school material: worksheets, policies, lesson plans. Grounded prompts drift to
  "I'm helping my grandkids with their reading homework" / "I am an elementary school teacher".
- **Global spread at n = 100 drops** (pair mean 0.25 vs 0.20, Vendi / n 0.33 vs 0.38), although the within-unit
  collapse is gone. The corpus decides the topic distribution, so it must be broad and balanced (§4).

### 3.2 Persona from the passage

`doc_seed.persona_from_doc: true` replaces the role facet with "a person who would plausibly run into the
passage's subject (a specific occupation or life situation and an age; not a student or teacher unless the subject
calls for one)". The trait facet stays.

In the random set (100 prompts), the self-introduced roles ("I'm a 52-year-old occupational therapist"):

| arm | prompts that introduce a role | distinct roles |
|---|---:|---:|
| base | 54 % | 47 |
| doc | 45 % | 40 |
| doc_persona | 59 % | 52 |

- The roles are new ones (copywriter, operations manager, facilities coordinator, dental hygienist), not the 98
  taxonomy roles.
- It also counters part of the corpus skew (domain entropy 0.77 vs 0.68).
- The cost: for the SAME passage and task, personas converge (task x passage pair mean 0.63 vs 0.52). This does
  not matter at < 1 item per task x passage unit.
- Generated persona lists (PersonaHub-style) were not built: PersonaHub is GPT-4o written (datasets.md §2), and
  persona_from_doc gets the same effect for free.

### 3.3 `SemanticDedupStep` (export, plan scope)

The pipeline position is after `NearDupStep` and before `StatsStep` / `ExportStep`:
```yaml
- {class_name: SemanticDedupStep, tags: [spec], per_task: true, cluster_size: 1000, threshold: 0.9,
   cap_factor: 0.0, embedder: {model: /gpfs/projects/ehpc533/users/korbip/models/paraphrase-multilingual-MiniLM-L12-v2}}
```
What it does, per pool (per task by default; `per_task: false` pools the tasks with task order as priority):
1. embeds the first user turn of every kept record;
2. runs spherical k-means with k = n / `cluster_size` (centroids fit on ≤ 200k points, assignment streamed; torch on
   GPU when present, numpy otherwise);
3. inside each cluster, drops an item when a higher-priority item (task order, then hash rank of the record id) is
   above `threshold` (SemDeDup's rule);
4. optionally caps survivors per cluster: `max_per_cluster`, or `cap_factor` x the median.

Dropped records get `near_dup` (a typed reason; no new enum value) and `meta.semantic_dup = {of, sim, cluster,
why: dup | cap}`, written to `<records>.semdedup.jsonl`.

The report (`ctx.report["semantic_dedup"]`) logs per pool:
- items, duplicates, capped, cluster-size p50 / p90 / max;
- the NN-similarity p50 / p90 and the share above the threshold;
- the 10 densest clusters with size, density, examples and dominant facet combinations (`meta.spec` task x domain);
- the facet combinations with the highest drop rate.

`dry_run_stats: true` logs all of that and drops nothing: this is the first thing to run on the wave-1 records.

- **Memory:** n x 384 fp32 (1.5 kB per record) + the prompts; 10M nothink records ≈ 15 GB + prompts.
- **Runtime [est.]:** MiniLM embeds ~5-10k prompts / s on one H100, so ~20-30 min per 10M; k-means with k = 10^4
  over 10^7 points runs in minutes on GPU.
- **Where:** in the export job (training image) on a GPU node, not on the login.
- **Scope:** spec tasks only (tag `spec`). Not math / levels (saturation, §1), not tool sessions (their openings
  are short and the workspace makes them distinct).

### 3.4 Adaptive quotas during generation (design, later wave)

The answer costs 10-20x the writer call. A gate between the writer and the answer would stop paying for prompts
that land in a dense region:
1. **write** (as now) -> **embed** on the server's CPU (MiniLM, ~100-300 prompts / s per core; the fleet writes
   ~20-60 spec prompts / s per server [est.]) -> **look up** in a per-unit index of the prompts already accepted
   (unit = task x topic for taxonomy items, task x passage for grounded ones).
2. Max cosine > τ (0.85): rewrite once with "make it clearly different from: <nearest prompt>" (one more writer
   call); if it still collides, skip the item (`semantic_dup_gate`, a record without rows, so resumes skip it).
3. Every unit keeps a density (mean NN cosine of its accepted prompts). The source's selection skips a unit whose
   density passes a cap, and the item budget goes to sparse units. With grounding, a dense unit can switch to a
   fresh passage instead.
4. **Prerequisite:** the pools are sharded by **unit** (hash of task x topic), not by item id. Today a unit's 520
   nothink items are spread over 64 servers (~8 each), so a per-server index sees almost none of its neighbours.
   A wave-2 pool built with `shard = hash(unit)` gives each server whole units, and no shared service is needed.
   Changing the shard key changes which server owns an item, not the item or its seeds. It only applies to new
   pools / tasks, never to the wave-1 files.
5. **Logged:** accepted / rewritten / skipped per unit, and the density histogram per segment, for the overview
   (`mix_overview.py --source records` can read it).

Not built now: it touches the fleet client loop (`synthgen_run.py`) and the pool sharding, both owned by the fleet
track, and wave 2 can get most of the gain from #1 + #2.

## 4. Recommendation

**Wave 1 (queued 12-18, not started; no change to the queued jobs):**
1. Let it run as is. The redundancy sits in the over-covered blocks (B1 x1.3, B3 x1.6, B8 x1.9 of the ledger's
   needed unique tokens, [mix_overview.md](mix_overview.md) §2), so it costs compute, not coverage.
2. **At export, add `SemanticDedupStep` to the spec tasks**, in two passes:
   - (a) `dry_run_stats: true` on the first day's records. This gives the real within-unit densities at scale
     (n = 336 pairs here) and the densest clusters per facet combination.
   - (b) `threshold: 0.9` (reworded twins) plus a per-cluster cap chosen per block, so each block stays ≥ the
     ledger's needed unique tokens. For example, B8 edgy / unsafe can lose ~45 %, B3 if / mtif ~35 %, B1 nothink /
     chat ~20 %.
   - Caps remove from dense clusters first, which is better than the random cut a lower target would make.
   - Do not use 0.85 on all tasks: at ~70 % estimated removal it would push B1 and B3 below the ledger.
3. Not on math / levels (embedder saturation) or on tool sessions.

**Wave 2:**
1. **New grounded spec tasks** (new task names, so new seeds and out paths, e.g. `nothink_doc`, `if_doc`,
   `mtif_doc`, `bridge_doc`) with `doc_seed: {snippets: <MN5 corpus>, persona_from_doc: true, max_copy: 10}`.
   Give them the volume that the taxonomy-only tasks still have left: lower those targets in the next re-enqueue.
   Those are plan targets, not queued jobs.
2. **Snippet corpus:** ≥ 500k passages from a broad licence-clean mix, not FinePDFs-Edu alone:
   - FineWeb / FineWeb-2 (ODC-By, general web; FineWeb-2 also gives EU-language passages for bridge);
   - FinePDFs non-edu;
   - FinePDFs-Edu at most ~20 %.
   - Stratify it by the nearest-domain assignment (`semantic_breadth.py`'s diagnostic), so no domain exceeds ~5 %.
   - Re-probe (n ≈ 100, the same config, a new `snippets.docs`) before the wave. Pass criteria: nearest-domain
     entropy ≥ 0.85, random-set pair mean ≤ 0.20, within-unit pair mean at the random level.
3. **Export:** `SemanticDedupStep` (0.9 + caps) on every spec task.
4. **Later:** adaptive quotas (§3.4) once pools can be sharded by unit; a passage for ChatGenerator scenarios
   (chat_spec is not a SpecGenerator task, so not covered by #1).

## 5. How to run

```bash
# workstation (needs the local pool samples, see semantic_breadth_v1.yaml)
python scripts/posttrain/traces/semantic_breadth.py snippets --config config/posttrain/synthgen/semantic_breadth_v1.yaml
PYTHONPATH=$HOME/.cache/oellm/pylibs:. OELLM_LID_MODEL=$HOME/.cache/oellm/lid/lid.176.ftz \
  python scripts/posttrain/traces/semantic_breadth.py probe --config config/posttrain/synthgen/semantic_breadth_v1.yaml
python scripts/posttrain/traces/semantic_breadth.py measure --config config/posttrain/synthgen/semantic_breadth_v1.yaml
```
- The probe needs fastText LID on the path (as `cool2t_spec_probe_local.yaml`). Without it, the fallback detector
  dropped 11 / 196 short English prompts as `prompt_lang` in the first base run; they were rewritten with LID.
- The teacher client is created per arm: an HTTP client is bound to the event loop that first used it, and a reused
  client failed every request of the second arm (`prompt_write_failed`).

## 6. Open items

- [you] Export-time semantic dedup for wave 1: OK to add `SemanticDedupStep` (dry run first, then 0.9 + per-block
  caps)?
- [you] Snippet corpus for wave 2: FineWeb / FineWeb-2 (ODC-By) + FinePDFs. Wikipedia is CC BY-SA, so not used.
- [me] After the OK: fetch and cut the corpus (workstation -> MN5, as the longctx fetch), wire
  `nothink_doc` / `if_doc` / `mtif_doc` / `bridge_doc` into a wave-2 plan, re-probe.
- [me] Run the dry-run stats on the wave-1 records when the first segment has written them.
- The measurements are small:
  - 12 units x 8 prompts, so p(> 0.9) is unmeasured (0 / 336);
  - 100 random prompts per arm;
  - one writer (DS-V4.1-Flash, thinking off);
  - English nothink only. Bridge, if, mtif and safety are extrapolated.
- MiniLM reads the first 256 tokens of a prompt: long pasted-text prompts are compared on their first ~200 words.
