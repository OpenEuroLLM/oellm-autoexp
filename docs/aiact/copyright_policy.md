# Copyright policy (draft): ambitious hybrid model family

**Status:** DRAFT, 2026-12-10. Not adopted. It is a proposal for the provider (see
[open_questions.md](open_questions.md) Q1). The provider has to adopt it as a single document and name the
people responsible (CoP Copyright Measure 1.1). Text marked **TODO** or **DECISION** needs input.

**Legal basis.** Art. 53(1)(c) of Regulation (EU) 2024/1689 (the AI Act) requires providers of
general-purpose AI models to:

> "put in place a policy to comply with Union law on copyright and related rights, and in particular to
> identify and comply with, including through state-of-the-art technologies, a reservation of rights
> expressed pursuant to Article 4(3) of Directive (EU) 2019/790"

The open-source exemption in Art. 53(2) does **not** cover this obligation (Recital 104; Commission
GPAI Guidelines C(2025) 5045, para. 75). Sources and dates are in [README.md](README.md#sources).

The structure follows the Copyright Chapter of the GPAI Code of Practice (10 July 2025), Measures
1.1–1.5. It does so even if we do not sign the Code (open_questions.md Q5), because that chapter is the
only published benchmark for what an "adequate" policy looks like.

---

## 1. Scope and responsibilities (CoP Measure 1.1)

- **Models covered:**
  - the "ambitious" hybrid base model: 84B total parameters, ~2.9B active, Engram tables; main run
    stopped at step 111,899;
  - every model derived from it by the provider or on its behalf: anneal, SFT, RL, merges,
    quantisations.

  The Commission treats all downstream development by the same provider as one model lifecycle
  (Guidelines para. 23–24), and "providers may choose to develop one policy and apply it to all their
  relevant models" (para. 24).
- **Data stages covered:** pretraining data, anneal / mid-training data, SFT data (including
  teacher-generated synthetic data and machine translations), RL prompts and environments (including the
  offline web cache), and evaluation data that is ever trained on.
- **Responsible persons:**
  - policy owner: **TODO (DECISION Q1/Q7)**;
  - pretraining data: OpenEuroLLM data team (training-data collection coordinated "in mid-2026 by AI
    Sweden, Prompsit, and UiO", MN5 `training-data-collection/README.md`), **TODO: named contact**;
  - post-training data and crawling: the post-training owner of this repo, **TODO: name**.
- **Review:** at every new training stage (anneal, SFT, RL), at every model release, and at least every
  6 months while the model is on the market. That matches the update rhythm of the training-content
  summary (Explanatory Notice C(2025) 8311, point 29).
- **Public summary:** we intend to publish this policy, or a summary of it, next to the model
  (encouraged by CoP Measure 1.1(2) and template Section 3.1). **DECISION Q5.**

## 2. Rules for data we obtain from third parties (pretraining and SFT datasets)

Almost all training data comes from **publicly available datasets compiled by third parties**: Common
Crawl derivatives, code collections, synthetic and SFT sets on Hugging Face. The inventory is in
[training_content_summary.md](training_content_summary.md) §2.1. Our own crawling is limited to the RL
offline web cache (§3). For third-party datasets the rules are:

1. **Lawful access only.** Use only datasets that the curator distributes publicly or that a consortium
   partner obtained lawfully. Do not use datasets known to come from shadow libraries or sites that
   courts or authorities have found to infringe (the spirit of CoP Measure 1.2(1)(b)).
   - **TODO (data team):** confirm that no source of the opt81 blend was sourced from such sites.
   - Keep the EU list of infringing websites (CoP Measure 1.2: "a dynamic list … will be made publicly
     available on an EU website") as an exclusion list for future crawls and dataset intake.
2. **A recorded licence and terms of use for every dataset.** The OpenEuroLLM Training Data Catalogue
   (`github.com/OpenEuroLLM/training-data-catalogue`, commit `8728bff2`, 2026-10-25) already records
   licence / terms for most web sources. Examples:
   - DCLM: CC-BY-4.0 plus Common Crawl terms of use;
   - FinePDFs, FineMath, MegaMath, OpenWebMath, FinePhrase: ODC-By 1.0 (plus CC terms where crawled);
   - FineWiki: CC-BY-SA 4.0 / GFDL;
   - Nemotron-CC-Tower+: CC0;
   - Common Pile / Comma: "only data that is either in the public domain or released under licenses that
     meet the Open Knowledge Foundation's Open Definition 2.1".

   **TODO (data team):** the catalogue has no entry or licence for: HPLT 4.0 (skeleton only),
   Nemotron-CC itself (only "See the Common Crawl website"), Nemotron-Pretraining-Specialized, SWE-ZERO,
   the Nemotron SFT sets, OmniThought, the marin / open-thoughts sets, agenttrove, glaive, and the
   MixtureVitae subsets (licence tiers per subset). Fill these in before release. The public summary
   must not claim more than is recorded.
3. **Datasets that forbid AI training are excluded.** If a dataset licence or its terms prohibit use for
   model training (template §2.1 note: "certain free and/or open licenses may determine the scope of the
   uses, including prohibiting uses relating to model training"), the dataset is not used.
   - **TODO (data team):** check every source against this rule.
4. **Opt-outs must have been honoured upstream (Art. 4(3) DSM).** For crawled datasets we rely on the
   curator's handling of machine-readable reservations at crawl time. What we know:
   - **HPLT:** "HPLT has filtered out data that at the time of crawling likely was subject to standard
     opt-out procedures (the `robots.txt` protocol)" (catalogue entry HPLT 2.0). **TODO:** confirm the same
     for HPLT 4.0 (crawls from Common Crawl and the Internet Archive).
   - **Common Crawl derivatives** (DCLM, Nemotron-CC, FineWeb family, FinePDFs, MegaMath, OpenWebMath,
     Tower+/OPUS translations of Nemotron-CC): Common Crawl's crawler honours `robots.txt` at crawl time.
     That is public knowledge; **TODO: cite CC's own statement.** Whether reservations expressed in other
     ways were honoured is **not documented** for any of them: TDMRep, `X-Robots-Tag`, meta tags, ToS
     text, and reservations added after the crawl.
   - **Code** (Common Pile stack-v2 subset, StarCoder data, Swallow-Code): licence-filtered to
     permissive / open licences by the curators. The Stack has a public opt-out ("Am I in the Stack"). **TODO:
     confirm that the opt-outs current at our download were applied.**
   - **Action:** the data team should state for each crawled source which reservation protocols were
     honoured, and when. Gaps are disclosed as gaps in the summary (§3.1 of the template), not papered
     over.
5. **Later opt-outs.** Reservations expressed after a dataset snapshot cannot be applied to weights that
   are already trained. Our commitment:
   - honour them in every **future** training stage (anneal, SFT, RL, next model), by re-filtering
     against current reservations where the URL is known (URLs and crawl ids exist in the LUMI release
     jsonl, `docs/cross_doc_seqs/metadata.md`);
   - act on complaints (§5).
6. **PII and illegal content** are handled by the data-processing rules
   ([training_content_summary.md](training_content_summary.md) §3.2), not by this policy. They are listed
   here because the same intake checklist applies.

## 3. Our own crawling: the RL offline web cache (CoP Measures 1.2, 1.3)

RL tool use runs offline on MN5. A page cache is recorded once, where there is internet, and replayed
inside the RL sandbox (`docs/nucleus_hybrid_posttraining/network_emulation.md`). The recorder is
`oellm_autoexp/rl/web/recorder.py`.

**Is it "training data"?**
- Pages are input to the policy during RL rollouts, the way retrieval input is. The Explanatory Notice
  says such input is not required in the mandatory summary sections "unless the model actively learns
  from this input data" (point 13).
- In RL, tool outputs normally sit in the context but are masked from the loss.
- We still treat the cache as crawled data under this policy and disclose it (summary §2.3). It is
  reproduced and stored, so it is a TDM act under Art. 2(2) DSM. **DECISION Q9:** mandatory or voluntary
  disclosure.

**What the recorder does today** (commit `31bcf9a5`, read 2026-12-10):

| item | behaviour | evidence |
|---|---|---|
| robots.txt (RFC 9309) | honoured by default: `respect_robots: bool = True`; each URL checked with `RobotFileParser.can_fetch(USER_AGENT, url)`; disallowed URLs are logged with failure `robots` and never fetched | `recorder.py` L19, L229, L250–269, L286–287 |
| Crawl-delay | honoured, capped at 30 s; ≥ 1 s between requests to one host | L19, L264–266 |
| user agent | `oellm-offline-web-recorder/1.0 (research; contact: see project page)` | L58 |
| opt-out switch | `--no-robots` exists for tests; the build script does not pass it | L434, `scripts/posttrain/rl/web/build_store.sh` |
| login / paywall | the seed policy denies login, auth, account and cart paths and social sites; the recorder does not log in, solve CAPTCHAs or bypass paywalls | `urls.py` L280–284 (DEFAULT_DENY), allowlist mode by default |
| Wikipedia | never crawled; built from dumps (HF `wikimedia/wikipedia` 20231101, Wikimedia Enterprise HTML dumps), CC BY-SA 4.0 / GFDL | `wiki.py`, network_emulation.md |
| measured | 2026-12-10 sample crawls: 365 pages fetched + 26 refused by robots.txt (workstation); 2,158 fetched + 120 refused (JUPITER) | network_emulation.md L213–214 |

**Gaps to close before the cache is used in a training run.** These are recommendations. The recorder
code is outside this track, so nothing is changed here.
1. **robots.txt fails open on server errors.**
   - Today a robots.txt that returns 5xx, or that cannot be reached, is treated as "allow everything":
     `rp.parse(... if status < 400 else [])` and `rp.parse([])` on exceptions (L259–262).
   - RFC 9309 §2.3.1.4 requires: if robots.txt is unreachable because of server or network errors,
     "the crawler MUST assume complete disallow".
   - 4xx (unavailable) may be treated as allow (§2.3.1.3).
   - **Fix:** treat 5xx and network errors as disallow.
2. **No other machine-readable opt-outs are read.** TDMRep (`/.well-known/tdmrep.json`, `tdm-reservation`
   header or meta), `X-Robots-Tag` / `<meta name="robots">` (`noai`, `noimageai`), and similar are
   ignored. CoP Measure 1.3(1)(b) asks providers to also follow "other appropriate machine-readable
   protocols … state-of-the-art … and widely adopted by rightsholders".
   - **Fix:** at least TDMRep and the robots meta tags; drop the page if a reservation is present.
3. **A real contact in the user agent.** Replace the placeholder "contact: see project page" with a URL
   to a page that explains the crawler, and a contact address (CoP Measure 1.3(4)).
4. **Publish crawler information** (CoP Measure 1.3(4)): name, purpose, robots.txt token, collection
   period, and a feed or page that rightsholders can watch for changes.
5. **Infringing-site list:** apply the EU list (CoP Measure 1.2(1)(b)) to the seed allowlist.
6. **AI-crawler tokens:** decide whether robots.txt rules aimed at AI crawlers (e.g. `GPTBot`, `CCBot`,
   `Google-Extended`) count as a reservation against us. We use our own token, so `can_fetch` only sees
   `*` and our name.
   - **Proposal:** also refuse if the site disallows any widely used AI-training crawler token. That is
     a conservative reading of "reservation of rights … in an appropriate manner".

## 4. Synthetic data from teacher models (SFT distillation, translation)

The SFT plan distils traces from **self-hosted** open-weight teachers and translates them with an
open-weight translator (`docs/nucleus_hybrid_posttraining/teacher_traces.md` §1.2 and §6,
`config/posttrain/traces/teachers.yaml`). These are licence questions (contract), not TDM questions. But
they decide whether our model can carry a free and open-source licence (Art. 53(2); Guidelines
para. 78–83). We therefore list them here.

| model | licence (per repo card, read 2026-12-10) | output / derivative clause | status |
|---|---|---|---|
| DeepSeek-V4.1-Flash-1017 | MIT | none | allowed |
| GLM-5.3 | "GLM-5.3 License" (MIT-style) | Model-as-a-Service above US$10B revenue needs Z.AI review; no output clause | allowed |
| Kimi-K3.1-Pro | "Kimi K3.1-Pro License" (MIT-style) | display clause for products > 100M MAU or > US$20M monthly revenue; licence silent on whether outputs create derivatives | allowed for generation; **legal check** whether the clause could reach users of our model |
| MiniMax-M3.1-Flash (stand-in; MiniMax-M4 has no open weights) | "MiniMax Community License": "for non-commercial purposes" | commercial use of derivatives needs attribution or authorisation | **do not use before legal review**: a non-commercial restriction inherited by our model would break the FOSS conditions (Guidelines para. 83: "limitations to non-commercial or research-only use") |
| Inkling 2 Small (`thinkingmachines/Inkling-2-Small` @ `885d78bf…`, NVFP4, added 2026-12-18: second teacher + cross-family judge) | Apache-2.0 (card front matter, `license_link` to apache.org; the repo has no LICENSE and no NOTICE file) **plus** the linked Thinking Machines "Model Acceptable Use Policy" (last updated 2026-07-15): "By accessing, downloading, or using any Model Materials, you agree to be bound"; covers the weights "and any modified version"; may be updated unilaterally | none: no output, distillation, revenue, MAU or naming clause, no "derivative works" condition. The AUP lists prohibited uses (harmful uplift, CSAM, automated decisions on individuals' rights, unlicensed professional advice, …) and "Do not use the Model Materials to generate content falsely representing AI-generated outputs as human-generated" | allowed for generation and judging (`ok_attribution`: name teacher, repo and revision in the training-content summary). Our rules from the AUP: synthetic rows stay labelled as model-generated (`meta.teacher`, data / model cards); no harmful completions generated with it (safety data = refusals + classification only); re-read the AUP before large runs. The AUP binds the Model Materials, not a student trained on outputs, so nothing reaches users of our model (`docs/nucleus_hybrid_posttraining/teacher_inkling2small.md` §2) |
| Mistral 5 Flash Preview (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, added and **dropped** 2026-12-18: NOT USED) | "Mistral 5 Ecosystem Open-Weight License" (modified MIT) | no output clause; a MaaS business or a licensee above US$1B revenue needs a commercial licence "before using the Model or its derivative works"; attribution notice on copies of the Model | allowed for generation and judging (`ok_attribution`: name it in the training-content summary); **legal check** whether a model trained on its outputs is a "derivative work" (then the US$1B clause would reach users of our model). Rows carry `meta.teacher`, so they can be dropped without regenerating (`teacher_mistral5flash.md` §2) |
| MiniMax-H3 | H3 Community Licence | outputs may not "improve any other artificial intelligence model" | excluded |
| EuroLLM-22B-Instruct-2512 (translator) | Apache-2.0 | none | allowed |

Rules:
1. Only teachers whose licence allows using outputs to train a model **that is released under a free
   and open-source licence without field-of-use restrictions**.
2. Record per trace: teacher repo, revision (HF sha), licence (already in the trace schema,
   `teacher_traces.md` §3: field `licence`).
3. **Prompts:** the prompt sources (AoPS, StackExchange, contest sites, …) have their own licences and
   site terms (`teacher_traces.md` "Licence caveat", open item 5).
   - Use only prompt sets whose licence allows redistribution of derivatives.
   - **TODO:** a list per prompt set.
4. **Synthetic data inside the pretraining blend** (NVIDIA Nemotron SFT sets, OpenThoughts, marin /
   open-thoughts-4 [Qwen3-32B], Superior-Reasoning [gpt-oss-120b], hermes-agent traces [Kimi / GLM
   configs], FinePhrase [SmolLM2-1.7B], Swallow [Qwen3-235B], SWE-ZERO, …) was generated by third
   parties.
   - The teacher's licence terms bind the dataset creator; whether they reach downstream users depends on
     the dataset licence.
   - **TODO (data team):** confirm that no pretraining SFT set carries output-use terms that would bind
     us. One example to check: any OpenAI-generated set, e.g. `Salesforce/APIGen-MT-5k`, which is
     "GPT-4 output under OpenAI terms" (`teacher_traces.md` L155). It is an RL / SFT candidate, not in
     the pretraining blend.
5. **Seed-only use of licence-blocked sets (draft, 2026-12-13; legal still to confirm).** Datasets whose
   responses come from excluded generators (Dolci-Instruct-SFT: GPT-4.1; Dolci-Think safety subsets:
   GPT-written prompts; Silo-SFT-v1 and EuroMultiSynth: Gemma-4; SmolTalk2 Multi-Turn IF: GPT-4o) are
   used only as **seeds** (registry field `seed_use: seed_only (regenerated)`): their user turns are
   rewritten by an allowed teacher (DeepSeek-V4.1-Flash, MIT) and the response is written fresh by that
   teacher; the original responses are dropped when the row is read, never shown to the teacher and never
   trained on (`oellm_autoexp/traces/synth/regen.py`). Each row records the seed dataset, seed id, the
   seed's prompt source and `regenerated_by`. The risk is much lower than training on the outputs, but not
   zero: a rewritten prompt is still derived from a prompt that a restricted model may have written (the
   GPT-written safety prompts, persona prompts), and the output terms of those models may be argued to
   reach derivatives. Seed prompts from excluded prompt sources (Llama Magpie, NC sets, benchmark-derived
   sets) are skipped. Details: `docs/nucleus_hybrid_posttraining/synthetic_data.md` §3.

6. **Document passages as prompt seeds; the release licence of the synthetic data (user decision 2026-12-19).**
   The wave-2 spec prompts are written from passages of real documents, so the topics follow real text rather
   than a fixed taxonomy (`docs/nucleus_hybrid_posttraining/semantic_breadth.md` §3.1, §5). The prompt writer
   sees one ~160-word passage and writes a user message about its subject. It must not paste the passage: a
   copy check rewrites or drops a prompt that shares ≥ 10 word 8-grams with it, except for paste-type tasks
   such as summarize or proofread.
   - **Sources:**
     - FineWeb sample-100BT, FineWeb-2 (24 EU languages), FinePDFs, FinePDFs-Edu (≤ 20 %): all ODC-By 1.0,
       subject to the Common Crawl terms of use;
     - Wikipedia (HF `wikimedia/wikipedia` 20231101, English + 24 EU languages): CC BY-SA 4.0 (text also GFDL).
     - Revisions are pinned in `config/posttrain/synthgen/passages/passage_corpus_v1.yaml`.
   - **Decision (user, 2026-12-19): Wikipedia is allowed, because the generated data is released under
     CC BY-SA.** A prompt written from a Wikipedia passage may be an adaptation of CC BY-SA text, and so may the
     answer that follows it. Share-alike is met by releasing the synthetic chat data (the cool2t generation
     outputs: prompts and answers) under **CC BY-SA 4.0**. ODC-By passages only need attribution, which the
     same release carries.
   - **Attribution handling:**
     - every passage in `_passages_v1/corpus.jsonl.gz` carries `id`, `source`, `dataset`, `revision`,
       `licence`, `url` and (Wikipedia) `title`;
     - every generated record carries `meta.doc_seed.id`, and the item carries the passage itself in
       `spec.doc`;
     - the release ships the passage table (`id`, `url` / title, `licence`, dataset + revision) with the data,
       plus a NOTICE that credits Wikipedia contributors (CC BY-SA 4.0, a link to each article URL),
       FineWeb / FineWeb-2 / FinePDFs (ODC-By 1.0, Hugging Face) and Common Crawl;
     - the dataset card states the CC BY-SA 4.0 licence and that the rows are model-generated (teacher, revision).
   - **Scope:**
     - Share-alike attaches to the released synthetic data; it is not a restriction on fields of use.
     - Whether a model trained on CC BY-SA text is itself an adaptation is the same open question as for any
       pretraining on Wikipedia, which the base model already did. Nothing new for the model licence.
     - ODC-By and CC BY-SA are both FOSS-compatible (no non-commercial or field-of-use limits, Guidelines
       para. 83).
   - **Decontamination:** passages are checked against the eval-reference 13-gram index of the item pools
     (run ≥ 25 words or ≥ 50 % of the windows) before they enter the corpus.

## 5. Point of contact and complaints (CoP Measure 1.5)

- **Contact:** **TODO (DECISION Q7).** One electronic address, e.g. a functional mailbox at the provider.
  Publish it in the model card, in the training-content summary (template §1.1), and in the crawler page.
- **Complaints:** rightsholders and their representatives, including collective management
  organisations, can send substantiated complaints electronically. Our commitments:
  - acknowledge within 14 days;
  - decide in a diligent, non-arbitrary way and within a reasonable time;
  - for a valid complaint about training data:
    - exclude the work or domain from all future training stages;
    - record it in a removal list kept with the data recipes;
    - say so in the next update of the summary (no names of complainants).

  Retraining or unlearning already released weights is not promised. The Guidelines accept this for
  models placed on the market before 2 August 2025 (para. 111). For ours it is a policy choice that must
  be stated openly. **DECISION Q8.**
- **Information requests:** for domains not listed in the summary, we answer good-faith requests on
  whether content from a domain was used, as far as we can tell from the URL metadata (Explanatory Notice
  point 16, voluntary "upon request" mechanism).

## 6. Infringing outputs (CoP Measure 1.4)

1. **Technical safeguards:**
   - deduplication and decontamination already reduce verbatim memorisation of repeated documents
     (summary §3.3);
   - **TODO:** measure verbatim regurgitation before release, e.g. extraction probes on high-repetition
     sources: the pretraining sets were seen up to ~2–2.7 epochs (math and synthetic sets, see the
     inventory).
2. **Documentation:** the model card states that copyright-infringing uses are prohibited by law and
   that users are responsible for their outputs, "without prejudice to the free and open source nature
   of the license" (CoP Measure 1.4(1)(b), the variant for FOSS models).

## 7. Record keeping

Keep for at least 10 years after the model is placed on the market. That matches the CoP retention
period for model documentation (Transparency Measure 1.1) and Art. 54(3)(b). Keep:
- this policy, with version history (git);
- data recipes: the datamix files, the decontamination lists, the removal list;
- per-dataset licence records;
- crawler logs (`fetch_log` in `web.sqlite`, which already records robots refusals);
- complaints and their handling.
