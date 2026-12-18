# Open questions and decisions: AI Act compliance of the ambitious model release

**Status:** 2026-12-10. Each item names who has to answer it, what depends on it, and a recommendation.
The legal sources are listed in [README.md](README.md#sources). "Guidelines" means the Commission GPAI
Guidelines, C(2025) 5045 (18 July 2025). "CoP" means the GPAI Code of Practice (10 July 2025).

## A. Decisions (user / consortium)

### Q1. Who is the provider? (blocking)
- **Why it matters:** every obligation in Art. 53 falls on the "provider": "a natural or legal person,
  public authority, agency or other body that develops … or that has … a general-purpose AI model
  developed and places it on the market … under its own name or trademark, whether for payment or free
  of charge" (Art. 3(3)).
- **Guidance:** for consortia, "usually the coordinator of the collaborative or the consortium is the
  provider. Alternatively, the collaborative or the consortium might be the provider. This must be
  assessed on a case-by-case basis" (Guidelines para. 51). Uploading to a hub makes the uploader the
  provider (para. 51, "actor A … uploads it to an online repository hosted by actor C, then actor A is
  the provider").
- **Options:**
  - (a) Charles University as OpenEuroLLM coordinator;
  - (b) the institution that trained the model and publishes it under its own name: the employer of the
    training team, or the holder of the MN5 allocation ehpc533;
  - (c) the consortium as such, if it has a legal form.
- **Recommendation:** decide with the OpenEuroLLM coordinator and legal office before any public upload.
  The provider must be the entity under whose name the model appears on Hugging Face. Also check the grant
  agreement (Digital Europe Programme No 101195233) for IP ownership and publication rules.
- **Owner:** user + OpenEuroLLM coordination. **Blocks:** summary §1.1, copyright policy §1, contact
  point.

### Q2. Release licence (blocking for the open-source exemption)
- **Facts:**
  - The repo has no licence, model card or acceptable-use policy for the 84B model.
  - The autoexp code is Apache-2.0 (`LICENSE`).
  - The 32B dense exports used `apache-2.0` (`scripts/downstream_eval/upload_hf.py:26`).
  - OpenEuroLLM's first base model ("Prelude") is reported as Apache 2.0. That is from a third-party
    summary of OpenEuroLLM material; **verify**.
- **Exemption conditions:** Art. 53(2) exempts from Art. 53(1)(a)–(b) only models "released under a free
  and open-source licence that allows for the access, usage, modification, and distribution of the
  model, and whose parameters, including the weights, the information on the model architecture, and the
  information on model usage, are made publicly available".
  - These licence terms disqualify (Guidelines para. 83): non-commercial or research-only limits;
    prohibitions on distribution; user-scale thresholds; separate commercial licences.
  - Narrow safety-oriented use restrictions are acceptable if proportionate and non-discriminatory
    (para. 84).
- **Recommendation:** Apache-2.0 (or MIT) for weights and code, plus a separate, non-binding acceptable-use
  document. A RAIL-style licence with broad use restrictions risks losing the exemption.
- **Dependency:** keep teacher-model licences compatible (Q12).

### Q3. No monetisation (condition of the exemption)
- **Rule:** Recital 103 and Guidelines para. 85–89 treat these as monetisation:
  - a price for access or use;
  - dual licensing;
  - paid support that the model needs in order to work;
  - hosting the model exclusively behind a paid or ad-funded platform;
  - collecting personal data for access, except purely for security.
- **Question:** will any partner (e.g. a company in the consortium) offer the model **only** against
  payment, or require registration that collects personal data?
- **Recommendation:** release openly on Hugging Face without registration. Paid services offered
  alongside are fine if "purely optional" (para. 88).

### Q4. Release date relative to the deadlines
- **Facts:**
  - Chapter V (GPAI obligations) applies from **2 August 2025** (Art. 113(b)).
  - The Commission's fines (Art. 101) and enforcement powers apply from **2 August 2026** (Guidelines
    para. 106, 115). These dates are unchanged by the Digital Omnibus (Regulation (EU) 2026/1744).
  - The 2-year grace period of Art. 111(3), "by 2 August 2027", covers only models placed on the market
    **before 2 August 2025**. It **does not apply** to this model.
- **Consequence:** every applicable obligation must be met **on the day of the first public release**,
  in particular the public summary and the copyright policy.
- **Question:** what is the target release date for the base model and for the instruct model? Both are
  the same model lifecycle (Guidelines para. 23). The summary is updated per version (Explanatory Notice
  points 29–30).

### Q5. Sign the GPAI Code of Practice?
- **Effect:** adhering to a code assessed as adequate is "a straightforward way of demonstrating
  compliance". The Commission then focuses enforcement on adherence to the code (Guidelines para. 94).
  Under the Digital Omnibus, codes are assessed by the Commission instead of approved by implementing act.
  Providers can still rely on codes "assessed as adequate" (Omnibus recital 41, new Art. 56(6)).
- **What applies to us:**
  - **Transparency chapter:** does **not** apply to exempt open-source providers ("these Measures do not
    apply to providers of general-purpose AI models released under a free and open-source license that
    satisfy the conditions specified in that provision", Commitment 1).
  - **Copyright chapter:** applies.
  - **Safety and Security chapter:** only for systemic-risk models, so not for us.
- **Cost of signing the Copyright chapter:**
  - a written policy (we have the draft);
  - robots.txt + "other appropriate machine-readable protocols" for our crawler (gaps listed in
    copyright_policy.md §3);
  - the EU infringing-site list;
  - output safeguards and a statement in the documentation;
  - a contact point and a complaint mechanism.

  These are mostly things Art. 53(1)(c) requires anyway.
- **Who signed:** the signatory list is published by the Commission
  (<https://digital-strategy.ec.europa.eu/en/policies/contents-code-gpai>, page updated 2026-12-07). Our
  search did not find universities or open-source research projects among the signatories, but did find
  consortium members Aleph Alpha and AMD Silo AI (secondary sources; **verify on the official list**).
- **Recommendation:**
  - Do not sign as a single research group.
  - If OpenEuroLLM signs centrally (as provider of all its models), sign the Copyright chapter only.
    Otherwise implement the copyright policy as "alternative adequate means" (Art. 53(4)) and say so in
    template §3.1 ("Signatory: No").
- **Owner:** consortium.

### Q6. Systemic-risk status and notification
- **Thresholds:**
  - presumption of high-impact capabilities above **10^25 FLOP** cumulative training compute
    (Art. 51(2));
  - notification to the Commission within two weeks once the threshold "is met or it becomes known that
    it will be met" (Art. 52(1)).
- **Our estimate:** 1.3–2.7 × 10^23 FLOP for pretraining to step 111,899, plus ≤ 0.5 × 10^23 for the
  planned post-training ([README.md](README.md) §2). That is 30–70× below the threshold, so no
  notification is due.
- **Watch items:** the Commission can still designate a model ex officio (Art. 51(1)(b), Annex XIII), but
  that is unlikely at this size. Re-check before anything that would add ~10^24 FLOP or more:
  continuing pretraining to the configured 15.9T tokens, or very large RL.
- **Decision:** none needed now. Re-run `README.md` §2 before any major extra training.

### Q7. Contact point
- **Where it is needed:**
  - summary §1.1;
  - copyright complaints (CoP Copyright Measure 1.5);
  - downstream-provider requests (Transparency Measure 1.2, voluntary for us);
  - the crawler user agent.
- **Recommendation:** one functional mailbox at the provider, e.g. `ai-act@<provider domain>`, not a
  personal address.

### Q8. Handling of opt-outs and complaints that arrive after training
- **Question:** will the provider promise only "excluded from future training", or also retraining /
  unlearning of released weights?
- **Recommendation:** promise only future exclusion, and state it openly (copyright_policy.md §5).

### Q9. Report the RL offline web cache as crawled training data?
- **Background:** the Explanatory Notice (point 13) excludes retrieval-style input "unless the model
  actively learns from this input data". RL trains on trajectories that contain fetched pages as context.
- **Recommendation:** report it in template §2.3 anyway; it is conservative and cheap. Then the crawler
  gaps in copyright_policy.md §3 must be fixed **before** the cache is built for a training run.

### Q10. How much voluntary detail in the public summary?
- **Facts:** the template requires only broad size ranges and the "large" datasets. Our draft also
  publishes the per-source token table and the language table.
- **Recommendation:** publish it, in line with OpenEuroLLM's openness aim. Check with the data team that
  no source is under terms that forbid disclosure.
- **Also decide:** report "1B–10T tokens" (what was trained, 7.51T) or "> 10T" (the prepared pool,
  15.9T).

### Q11. Public model name and version scheme
- **Needed for:** the summary §1.2, the Model Documentation and the model card.
- **Requirement:** each released version (base, anneal, instruct, RL) needs an identifier and a release
  date.

### Q12. Teacher models for SFT distillation
- **Facts** (`docs/nucleus_hybrid_posttraining/teacher_traces.md` §1.2):
  - DeepSeek-V4.1-Flash (MIT) and GLM-5.3 are clean.
  - Kimi-K3.1-Pro has a display clause above 100M MAU / US$20M monthly revenue.
  - MiniMax-M3.1-Flash grants rights only "for non-commercial purposes".
  - **Update 2026-12-18 (closed for the second teacher):** Mistral 5 Flash Preview was dropped by the user (licence)
    and is NOT USED; its question below is moot unless it returns. The second teacher and cross-family judge is now
    **Inkling 2 Small** (`thinkingmachines/Inkling-2-Small`): Apache-2.0, no output / distillation / revenue /
    naming clause, so it meets the recommendation below. On top sits a Model Acceptable Use Policy (browse-wrap,
    binds the weights and modified versions, not outputs or a student; we follow its use restrictions and keep
    synthetic data labelled as AI-generated; `teacher_inkling2small.md` §2). Remaining legal point (low priority):
    whether the AUP binds an Apache-2.0 licensee at all; it does not reach our model either way.
  - Mistral 5 Flash Preview (2026-12-18, NOT USED): no output clause; MaaS / > US$1B
    revenue licensees need a commercial licence for "the Model or its derivative works"
    (`teacher_mistral5flash.md` §2). Question for legal: is a model distilled from its outputs a "derivative work"
    in the sense of that licence? Judge-only use (filter decisions, no text trained on) is the lower-risk use.
- **Risk:** a teacher licence that propagates a non-commercial or attribution-at-scale condition to our
  model could break the FOSS conditions of Art. 53(2) (Guidelines para. 83).
- **Recommendation:** use only MIT / Apache-style teachers without output clauses. Legal review before
  any MiniMax or Kimi use.

### Q13. Research exemption: not relied upon
- **What the Act exempts:** "AI systems or AI models, including their output, specifically developed and
  put into service for the sole purpose of scientific research and development" (Art. 2(6)), and
  research before placing on the market (Art. 2(8); Art. 3(63)).
- **Why it does not cover us:** a public upload "to a public catalogue, hub, or repository for direct
  download" is placing on the market (Guidelines para. 53).
- **Open point:** whether a non-commercial academic release is "in the course of a commercial activity"
  (Art. 3(10)) is a legal question. The Guidelines do not make an exception for it.
- **Recommendation:** assume the AI Act applies from the first public upload. Internal checkpoints
  shared only inside the consortium for research stay out of scope until release. **Confirm with legal.**

## B. Information needed from the data team (OpenEuroLLM WP3/WP4)

| # | item | for |
|---|---|---|
| D1 | Latest acquisition date (MM/YYYY) of each dataset in the opt81 blend | summary §1.3 |
| D2 | Licence / terms of use for each source without a catalogue entry: HPLT 4.0, Nemotron-CC (beyond CC terms), Nemotron-Pretraining-Specialized v1/1.1/1.2, all NVIDIA SFT sets, SWE-ZERO, OmniThought, open-thoughts / marin sets, AgentTrove, glaive, inclusionAI sets, MixtureVitae subsets | copyright policy §2.2, summary §2.1 |
| D3 | Confirmation that no dataset licence prohibits AI training | copyright policy §2.3 |
| D4 | Per crawled source: which opt-out protocols were honoured at crawl time (robots.txt, TDMRep, metadata), and the crawl period. In particular HPLT 4.0 (CC + Internet Archive) and the Common Crawl derivatives | summary §3.1 |
| D5 | Were any sets obtained non-publicly (consortium-internal tokenized copies, pre-release HPLT 4.0)? If yes, they move to summary §2.2.2 | summary §2.1 / §2.2 |
| D6 | CSAM / terrorist-content / illegal-content measures per source, or a statement that only the curators' filters apply | summary §3.2 |
| D7 | PII handling for the sources outside the flag collection (LUMI / HF-only sets, full stack-v2 sample) | summary §3.2 |
| D8 | Confirmation that no source comes from shadow libraries or sites listed as infringing | copyright policy §2.1 |
| D9 | Collection date ranges for the large datasets (DCLM, Common Pile stack-v2, FinePhrase, HPLT 4.0) | summary §2.1 |
| D10 | Whether the OpenEuroLLM data team will publish a consortium-wide copyright policy and training-data catalogue that our summary can link to | all |

## C. Information needed from the training / post-training side

| # | item | for | status |
|---|---|---|---|
| T1 | Exact GPU-hours of the main lineage from Slurm accounting (sacct over all pools and accounts) | compute and energy | estimated in README §2; refine |
| T2 | Measured energy (BSC node-level energy accounting, if available) | Annex XI 2(e) | not available; estimate used |
| T3 | Evaluation results to publish (FLAG, lm-eval) and limitations | technical documentation §8 | partly in `docs/nucleus_hybrid_log.md` |
| T4 | Final anneal / SFT / RL data lists, teachers and compute | summary update, compute update | planned |
| T5 | Fix the RL web recorder gaps (robots fail-open, TDMRep, contact) before building the cache for training | copyright policy §3 | open (code outside this track) |
