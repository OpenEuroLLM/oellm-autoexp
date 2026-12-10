# EU AI Act compliance: ambitious hybrid model release

**Status:** 2026-12-10, first draft. These are working notes and not legal advice. The provider's legal
office should review them before release.

**Model.** The "ambitious" hybrid: 1.6 × 10^11 parameters in total, of which 8.4 × 10^10 are outside the
Engram tables and 3.0 × 10^9 are active per token. It was pretrained on MareNostrum 5. The main run
stopped at step 111,899 (7.51T tokens). Anneal → SFT (distilled and translated traces) → RL are planned
(`docs/nucleus_hybrid_posttraining/README.md`). The intended release is open weights.

| file | content |
|---|---|
| [README.md](README.md) | does the Act apply, compute estimate, provider role, obligations, timeline, checklist |
| [training_content_summary.md](training_content_summary.md) | draft public summary per the AI Office template (mandatory, Art. 53(1)(d)) |
| [copyright_policy.md](copyright_policy.md) | draft copyright policy (mandatory, Art. 53(1)(c)) |
| [technical_documentation.md](technical_documentation.md) | Annex XI / XII-style documentation (mandatory only if not exempt; parts needed anyway) |
| [open_questions.md](open_questions.md) | decisions and inputs needed (Q1–Q13, D1–D10, T1–T5) |
| `scripts/aiact/compute_estimate.py`, `scripts/aiact/datamix_inventory.py` | reproduce the numbers |

## 1. Short answer

1. **The model is a general-purpose AI (GPAI) model.**
   - Its training compute is about 1.6 × 10^23 FLOP (range 1.3–2.7 × 10^23). That is above the Commission's
     indicative criterion of "greater than 10^23 FLOP and it can generate language" (Guidelines para. 17).
   - It also meets Recital 98: "at least a billion of parameters and trained with a large amount of data
     using self-supervision at scale".
   - The lowest estimate (6·N·D) is only 1.3× above 10^23, which is inside the Guidelines' 30 % error
     margin. The attention and hardware estimates are clearly above it. We should treat the model as GPAI.
2. **It is not a GPAI model with systemic risk.**
   - Cumulative compute, including the planned post-training, is ≤ 3.2 × 10^23 FLOP. That is about 30×
     below the 10^25 presumption of Art. 51(2).
   - Even if every GPU-hour the whole account used on MN5 since September had run at peak (3.8 × 10^24),
     the total would still be below 10^25.
   - No notification under Art. 52 is due.
3. **Obligations apply from the first public release.**
   - Uploading to a public hub is "placing on the market" (Guidelines para. 53).
   - The grace period to 2 Aug 2027 (Art. 111(3)) covers only models placed on the market before
     2 Aug 2025, so it does not help us.
   - The Commission can fine since 2 Aug 2026.
4. **If released under a real free and open-source licence**, publicly, with weights, architecture and
   usage information, and **without monetisation**, the open-source exemption (Art. 53(2), 54(6)) removes
   the Annex XI / XII documentation duties. **Two obligations remain:**
   - **the copyright policy** (Art. 53(1)(c));
   - **the public summary of training content** in the AI Office template (Art. 53(1)(d)).
5. **Biggest blockers:**
   - who the provider is (Q1);
   - the licence (Q2);
   - data-team inputs on dataset licences, opt-out handling and dates (D1–D9);
   - teacher-licence hygiene for SFT (Q12).

## 2. Training compute estimate

Method: Commission GPAI Guidelines C(2025) 5045, Annex A. The Guidelines accept any method "accurate
within an overall error margin of 30%" (para. 123) and count all operations equally regardless of
precision (para. 125). Measured inputs come from read-only extraction from the MN5 logs on 2026-12-10:
- Megatron iteration lines for all 111,893 logged lineage steps;
- pool step wall times;
- parameter counts from the step-95,000 export;
- `sacct`.

To reproduce: `python3 scripts/aiact/compute_estimate.py`.

### 2.1 What counts

- **Lineage.** The final weights come from one run, trained from random initialisation:
  - v4_2ph, steps 1–23,691 at 8k;
  - head-dim widening at 9,815;
  - 64k from 23,692;
  - v4b with six inserted V layers from 35,901;
  - the Engram fork from 62,901 to 111,899.

  Tokens: 111,899 × 2^26 = **7.509 × 10^12**. This matches the logged consumed samples exactly;
  4 batches were skipped as reproducible NaNs.
- **Below 10^25 FLOP:** "the total amount of compute directly contributing to parameter updates" counts
  (para. 118). That is the lineage only.
- **For the systemic-risk check:** cumulative compute counts. The Guidelines include:
  - pre-training, fine-tuning and RL;
  - the **forward passes for non-public synthetic data**, including discarded samples (para. 120). These
    are our planned teacher traces.
  - any weights merged in (para. 121).

  The Guidelines exclude:
  - publicly accessible synthetic data;
  - evaluations;
  - "exploratory research … whose results are discarded";
  - training the teacher / parent models;
  - auxiliary reward models;
  - activation recomputation (para. 122).

  So discarded precursors (v2/v3/v4_ldm, ~32k GPU-h), the rejected V-layer arms (~50k GPU-h) and the
  branch experiments are excluded. Even counting them would add < 0.3 × 10^23.

### 2.2 Numbers

| method | value (FLOP) |
|---|--:|
| architecture-based, 6·N_active·D, per-phase N_active 2.80 → 3.05B (without input embedding) | **1.34 × 10^23** |
| same + attention FLOPs (6 / 12 attention layers, causal over real document lengths) | 2.0 × 10^23 |
| same, crediting sparse attention from step 52k | 1.5 × 10^23 |
| upper variant: full causal attention over 8k / 64k, no document-mask credit | 2.4 × 10^23 |
| hardware-based, GPU-h × 989 TFLOP/s × U: 550k GPU-h of step time, U = 8.3 % (measured) | **1.63 × 10^23** |
| same on 638k GPU-h pool wall time (restarts, saves, validation) | 1.9 × 10^23 |
| sum of Megatron-logged TFLOP/s × GPU-seconds | **1.63 × 10^23** |
| peak-only bound: 638k GPU-h × 989 TFLOP/s (U = 100 %) | 2.3 × 10^24 |
| absolute bound: whole MN5 account since 2026-09-01 (1.07M GPU-h, all projects) at peak | 3.8 × 10^24 |
| planned post-training (anneal 500B + SFT + RL, central 76k GPU-h, + 17k GPU-h teacher traces), at U = 8.3 % | +0.3 × 10^23 (full plan: +0.5 × 10^23) |

**Reported value:** 1.6 × 10^23 FLOP for pretraining (range 1.3–2.7 × 10^23 including recompute-free
attention variants). Cumulative after post-training: ≤ 3.2 × 10^23.

| threshold | ratio |
|---|---|
| GPAI indicative criterion (10^23) | **1.3–2.7× above** |
| systemic-risk presumption (10^25) | **≥ 30× below** |

Notes:
- **Why utilisation is low.** U = 8.3 % is low because Megatron's FLOP count excludes the recompute pass
  and the MoE / Engram communication overheads. The hardware estimate with the Guidelines' example
  utilisation of 50 % (para. 138) would give 9.8 × 10^23. That still sits within an order of magnitude and
  is far from 10^25, but the measured value is the honest one.
- **Downstream modifiers.** Someone who fine-tunes our model becomes a provider only with more than
  one third of our training compute (Guidelines para. 63), i.e. > ~5 × 10^22 FLOP. We should publish the
  number so they can check (para. 64).

### 2.3 Hardware and time

- **Hardware:** MN5 accelerated partition, 4 × H100 64 GB per node, 128–256 nodes.
- **Main run:** 2026-11-02 → 2026-12-07 = 35 days wall clock. 550k GPU-h step time, 638k GPU-h pool
  wall time = 2.7 × 10^4 H100-days. That is 744k GPU-h counting whole host allocations, which includes
  evaluations and idle time.

### 2.4 Energy (Annex XI 2(e))

Slurm energy accounting is off (ConsumedEnergy = 0). The estimate uses the lineage pool wall time
(638k GPU-h):

| assumption | MWh |
|---|--:|
| GPUs only, measured mean 378 W (nvidia-smi, 21,040 samples during main-run training, 2026-12-03) | 241 (lower bound) |
| GPUs at 700 W board power | 447 |
| **central:** 4 × 378 W + 0.7 kW per node (CPUs, memory, NICs; assumed) × PUE 1.05–1.08 (BSC) | **≈ 370–380** |
| upper: node at HPL power (MN5-ACC TOP500: 4,158.9 kW / 1,120 nodes = 3.7 kW) × PUE | 620–640 |

**Reported:** 3.7 × 10^2 MWh (range 2.4–6.4 × 10^2).

## 3. Roles and obligations

### 3.1 Provider

- **The definition:** the provider is the entity that develops the model, or has it developed, and
  "places it on the market … under its own name or trademark, whether for payment or free of charge"
  (Art. 3(3)).
- **Consortia:** "usually the coordinator … is the provider. Alternatively, the collaborative or the
  consortium might be the provider. This must be assessed on a case-by-case basis" (Guidelines para. 51).
- **For us:** OpenEuroLLM is coordinated by Charles University and funded by Digital Europe grant
  101195233. **DECISION Q1.**
- **Authorised representative:** an EU-established provider needs none (Art. 54).

### 3.2 Obligations

| obligation | not exempt | exempt open-source (Art. 53(2)) | status |
|---|---|---|---|
| Art. 53(1)(a) technical documentation (Annex XI §1), for the AI Office on request | yes | **no** | draft: [technical_documentation.md](technical_documentation.md) |
| Art. 53(1)(b) information for downstream providers (Annex XII) | yes | **no** (but usage info must be public for the exemption, Guidelines para. 90–92) | same draft, §9 |
| Art. 53(1)(c) copyright policy, incl. Art. 4(3) DSM opt-outs | yes | **yes** | draft: [copyright_policy.md](copyright_policy.md) |
| Art. 53(1)(d) public training-content summary (AI Office template) | yes | **yes** | draft: [training_content_summary.md](training_content_summary.md) |
| Art. 53(3) cooperation with the Commission / AI Office | yes | yes | – |
| Art. 54 authorised representative | only if established outside the EU | no | n/a |
| Art. 52 / 55 systemic-risk duties | no (< 10^25) | no | – |

**Conditions for the exemption** (Art. 53(2); Recitals 102–104; Guidelines §4.2):
1. The licence allows access, use, modification and redistribution without field-of-use restrictions.
   - Disqualifying terms: non-commercial or research-only, distribution bans, user-scale thresholds,
     separate commercial licences.
   - Allowed: attribution, same-terms distribution, narrow safety restrictions (para. 78–84).
2. Weights, architecture and usage information are publicly available (para. 90–92).
3. No monetisation (para. 85–89):
   - no price, dual licensing or mandatory paid support;
   - no exclusive paid or ad-funded hosting;
   - no personal data required for access beyond security.
4. The model is not systemic-risk.

### 3.3 Code of Practice

The GPAI Code of Practice (10 July 2025) has Transparency, Copyright and Safety & Security chapters.
- The Transparency chapter does not apply to exempt open-source providers.
- Safety & Security applies only to systemic-risk models.
- Only the **Copyright chapter** is relevant.

Recommendation: see open_questions.md Q5.
- If OpenEuroLLM signs centrally, sign the Copyright chapter.
- Otherwise use the copyright policy as "alternative adequate means" (Art. 53(4)).
- The draft policy follows the chapter's Measures 1.1–1.5 either way.

## 4. Timeline (confirmed vs proposed)

| date | event | status |
|---|---|---|
| 1 Aug 2024 | AI Act in force | confirmed (Art. 113) |
| 2 Aug 2025 | GPAI obligations (Chapter V) apply | confirmed (Art. 113(b)) |
| 10 / 18 / 24 Jul 2025 | Code of Practice / GPAI Guidelines / training-content template published | confirmed |
| 5 Dec 2025 | template re-adopted as Communication C(2025) 8311 | confirmed (document header) |
| 8 Jul 2026 (OJ 24 Jul, in force 27 Jul) | **Digital Omnibus on AI, Regulation (EU) 2026/1744** | **adopted** |
| 2 Aug 2026 | Commission enforcement powers and fines for GPAI providers (Art. 101) | confirmed (Guidelines para. 106, 115) |
| 2 Aug 2027 | deadline for GPAI models placed on the market **before** 2 Aug 2025 (Art. 111(3)) | confirmed; **not relevant to us** |
| first public upload of our model | all applicable obligations due on that day | – |
| every 6 months, or on materially significant new training data | update the summary (Explanatory Notice point 29) | – |

**What the Omnibus changes.** It does **not** change the GPAI obligations in Arts. 51–55 or the
open-source exemption. Relevant changes:
- **Codes of practice** are now assessed by the Commission (new Art. 56(6)) instead of approved by
  implementing act. Providers can still rely on codes "assessed as adequate" (recital 41).
- **High-risk dates** move: Annex III to 2 Dec 2027, Annex I to 2 Aug 2028 (Art. 113(c)). This matters
  for downstream deployers, not for us as model provider.
- **Art. 50(2) marking of synthetic content** applies to AI *systems*, with a transition to 2 Dec 2026 for
  systems already on the market (new Art. 111(4)). It is relevant if we offer a chat interface, not for a
  weights release.
- **AI literacy (Art. 4)** is softened to "take measures to support".

We found no delegated act changing the 10^25 threshold (Art. 51(3)) as of 2026-12-10. Searched: EUR-Lex
and secondary sources.

## 5. Checklist

Owner abbreviations: U = user, C = OpenEuroLLM coordination / legal, D = data team, P = post-training
owner (this repo).

| # | item | owner | status |
|---|---|---|---|
| 1 | Decide the provider entity and contact mailbox (Q1, Q7) | U + C | open |
| 2 | Decide the licence: FOSS without use restrictions (Q2); no monetisation (Q3) | U + C | open |
| 3 | Decide on Code of Practice signing (Q5) | C | open |
| 4 | Data-team inputs D1–D10: dates, licences, opt-outs, illegal-content measures | D | open |
| 5 | Finalise and adopt the copyright policy; publish a summary | C + U | draft |
| 6 | Fix the RL web recorder before building the training cache: robots.txt fail-open on 5xx (RFC 9309 §2.3.1.4), TDMRep / robots meta, a real contact in the user agent, a public crawler page (copyright_policy.md §3) | P | open |
| 7 | Teacher-licence policy; exclude MiniMax pending review (Q12); record teacher and revision per trace | U + P | partly (schema has `licence`) |
| 8 | Fill and publish the training-content summary on the provider website and next to the weights, at release | U + D | draft |
| 9 | Model card with architecture, usage, capabilities, limitations, integration info (the exemption needs these public anyway) | P | draft in technical_documentation.md |
| 10 | Update the compute / energy numbers and the summary after anneal, SFT and RL; republish per version | P | planned |
| 11 | Regurgitation probe before release (copyright_policy.md §6) | P | open |
| 12 | Keep the records: policy, recipes, licences, crawl logs, complaints, for 10 years | C | open |

## Sources (accessed 2026-12-10)

- Regulation (EU) 2024/1689 (AI Act), OJ L 2024/1689, 12.7.2024: <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>.
  - Verbatim text read from the consolidated mirror <https://artificialintelligenceact.eu/> ("complete,
    official texts exactly as published in the Official Journal"), because EUR-Lex blocks automated access.
  - Articles read: Art. 2(6), 2(8), 3, 51–54, 101, 111, 113; Recitals 97, 98, 102–109, 111; Annexes XI,
    XII.
- Regulation (EU) 2026/1744 (Digital Omnibus on AI), OJ L 2026/1744, 24.7.2026:
  <https://eur-lex.europa.eu/eli/reg/2026/1744/oj>. Read from the OJ PDF.
- Commission Guidelines on the scope of the obligations for providers of GPAI models, C(2025) 5045 final,
  18.7.2025:
  <https://ai-act-service-desk.ec.europa.eu/sites/default/files/2025-07/guidelines_on_the_scope_of_the_obligations_for_generalpurpose_ai_models_established_by_regulation_1cx2atxgq79us4n3x8jfgyy1qlm_118340-3.pdf>.
  Paragraphs cited: 17, 23–24, 51, 53, 63–64, 72–92, 94, 106, 109–115, 118–144.
- Explanatory Notice and Template for the Public Summary of Training Content, C(2025) 8311 final,
  5.12.2025:
  <https://digital-strategy.ec.europa.eu/en/library/explanatory-notice-and-template-public-summary-training-content-general-purpose-ai-models>.
  FAQ page last updated 26.3.2026.
- General-Purpose AI Code of Practice, Transparency chapter (with the Model Documentation Form) and
  Copyright chapter, 10.7.2025: <https://digital-strategy.ec.europa.eu/en/policies/contents-code-gpai>
  (page updated 7.12.2026).
- Directive (EU) 2019/790 (DSM), Art. 4(3).
- RFC 9309 (Robots Exclusion Protocol) §2.3.1.3–2.3.1.4: <https://www.rfc-editor.org/rfc/rfc9309.html>.
- OpenEuroLLM: launch press release, 3.2.2025, <https://www.openeurollm.eu/blog/launch-press-release>;
  "First year progress", 6.3.2026; Training Data Catalogue
  <https://github.com/OpenEuroLLM/training-data-catalogue> (commit `8728bff2`).
- MareNostrum 5 ACC power: TOP500 <https://top500.org/system/180238/> (4,158.9 kW HPL); PUE ≈ 1.05–1.08
  from BSC presentations (secondary).
