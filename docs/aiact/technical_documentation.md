# Technical documentation (draft): ambitious hybrid base model

**Status:** DRAFT, 2026-12-10. It covers the base checkpoint at pretraining step 111,899. Post-training
(anneal, SFT, RL) has not run; sections marked *(update at release)* change with it.

**What this document is.** It is structured after **Annex XI, Section 1** (documentation for the AI
Office, Art. 53(1)(a)) and **Annex XII** (information for downstream providers, Art. 53(1)(b)) of
Regulation (EU) 2024/1689. The field names of the **Model Documentation Form** of the GPAI Code of
Practice (Transparency chapter, 10 July 2025) are given in brackets.

**Which parts are mandatory for us** (see [README.md](README.md) §3):

| scenario | Annex XI / XII documentation |
|---|---|
| Released under a free and open-source licence, weights + architecture + usage info public, no monetisation, compute < 10^25 FLOP (Art. 53(2)) | **Not mandatory.** But the exemption itself requires that "the information on the model architecture, and the information on model usage, are made publicly available" (Art. 53(2)). The Guidelines (para. 92) say usage information "should as a minimum include information about the model's input and output modalities, capabilities, and limitations" and "the technical means (e.g. instructions for use, infrastructure, tools) required for the model to be integrated into AI systems". Sections **1, 2, 3, 7, 8, 9** below are therefore needed in public form anyway. The rest is good practice and helps downstream providers. |
| Not exempt (e.g. restrictive licence, or monetised) | **Mandatory:** all of Annex XI Section 1, kept up to date and given to the AI Office on request; all of Annex XII, given to downstream providers. Records kept for 10 years (CoP Transparency Measure 1.1). |
| Systemic risk (≥ 10^25 FLOP or designation) | Not our case (compute ≈ 1.6 × 10^23, README §2). Annex XI Section 2 would also apply. |

Legend: **[XI 1(a)]** = Annex XI, Section 1, point 1(a); **[XII 2(b)]** = Annex XII, point 2(b).

---

## 1. General description

### 1.1 Identification [MDF: Legal name, Model name, Model authenticity, Release dates, Model dependencies]

| item | content |
|---|---|
| Provider | **TODO (open_questions.md Q1)** |
| Model name / version | **TODO (Q11).** Internal: "ambitious" hybrid v4b, Engram fork; checkpoint `iter_0111899` of run `recall_surgery/v4b_learned_fork_bg_learned` |
| Authenticity | **TODO at release:** SHA-256 of every released weight file, published with the model card |
| Release date / Union market date [XI 1(c), XII 1(c)] | **TODO** (not released) |
| Dependencies | none: trained from random initialisation; not a modification of another GPAI model ([training_content_summary.md](training_content_summary.md) §1.2) |

### 1.2 Intended tasks and integration [XI 1(a), XII 1(a); MDF: Intended uses, Type and nature of AI systems]

- **The base model** (this checkpoint) is a pretrained, not instruction-tuned language model for text and
  code continuation in English and ~40 European languages. Intended uses:
  - research on language models and model architectures;
  - a starting point for fine-tuning: domain adaptation, instruction tuning, distillation;
  - text and code completion;
  - scoring and likelihood estimation;
  - few-shot prompting.
- **The planned instruct / thinking model** *(update at release)*: chat assistant, reasoning (with
  `<think>` traces), tool use (function calling, code execution, web search through tools), reading
  comprehension with calibrated abstention, translation and multilingual dialogue.
- **AI systems it can be integrated into:** chat assistants, coding assistants, retrieval-augmented QA,
  agents with tool access, translation and text-processing pipelines, on-premise and edge deployments.
  The design target is quantised inference on 24–32 GB consumer GPUs with expert offloading
  (`docs/inference_model_size.md`).
- **Not intended / should not be integrated without additional measures:**
  - high-risk uses under Annex III of the AI Act without the system provider's own conformity work;
  - safety-critical decisions;
  - automated decisions about people;
  - medical, legal or financial advice without human oversight.
  - The base model has no safety tuning.

### 1.3 Acceptable use policy [XI 1(b), XII 1(b); MDF: Acceptable Use Policy]

**TODO (Q2).**
- Recommendation: an open licence plus a short, non-binding acceptable-use statement. It should name what
  the law prohibits: Art. 5 practices, copyright infringement (CoP Copyright Measure 1.4(1)(b)), illegal
  content.
- It should not add licence restrictions that would void the FOSS status (Guidelines para. 83–84).

### 1.4 Distribution and licence [XI 1(c), 1(f), XII 1(c), 1(h); MDF: Distribution channels, License]

| item | content |
|---|---|
| Channels | **TODO:** planned public download (Hugging Face Hub) of the HF-format export (`oellm_autoexp/hf_export/`), plus the inference code: the vLLM model port in the OpenEuroLLM vLLM fork (`submodules/vllm`, `oellm_ambitious.py`) and HF `transformers` remote code |
| Licence | **TODO (Q2)**; recommended Apache-2.0 |
| Additional assets | training code (this repo, Apache-2.0; Megatron-LM fork `oellm/v0.19-hybrid`), data recipes (mixture files), evaluation code. **TODO:** decide what is published |

## 2. Model properties

### 2.1 Architecture and parameters [XI 1(d), XII 1(f); MDF: Model architecture, Design specifications, Total model size]

| item | value (source: `docs/nucleus_hybrid_log.md` §1, `docs/nucleus_hybrid_posttraining/README.md` §1.1) |
|---|---|
| Type | Decoder-only autoregressive language model. Hybrid of linear attention (CKDA) and softmax attention, sparse Mixture-of-Experts feed-forward, hashed n-gram memory (Engram), multi-stream residual (mHC-4) |
| Depth | 48 mixer blocks at a 7:1 ratio with attention first (6 softmax-attention + 42 CKDA linear-attention blocks), each followed by a MoE layer. Plus 6 inserted shared-KV attention ("V") layers. 104 Megatron layers in total |
| Hidden size | 2,048 |
| Attention | 16 query heads × 256 dims, GQA with 2 KV heads, no positional encoding (NoPE), QK-norm, output gate. Since step 52,000, per-token sparse attention (page_maxpool selection: page 64, top 32 pages, local window 512, 1 sink) |
| Linear attention (CKDA) | 16 heads × 128, complex / signed gated delta rule ("Complex KDA") with a low-rank output gate |
| MoE | 360 routed experts (FFN width 768) per layer, top-5 routing + 1 shared expert; sigmoid router with expert-bias balancing and a global auxiliary loss (1e-4) |
| Engram memory | hashed [2,3,4]-gram embedding tables at 2 layers (8 hash heads × 25,973,845 rows × 64 dims × 2 layers = **79.8B parameters**). They are lookup tables: < 0.1 % of the FLOPs per token, kept in host memory at inference |
| Residual | mHC-4: 4 residual streams mixed by Sinkhorn-normalised matrices |
| Vocabulary | 262,144 (OpenEuroLLM `tokenizer-256k`, `-agent` variant with chat / tool / FIM delimiters as single tokens) |
| Parameters | counted from the step-95,000 export (safetensors headers): **total 163,783,120,808 (1.6 × 10^11)**; Engram tables 79,792,208,640; without Engram 83,990,912,168 (of which routed experts 81.5B, dense part 2.45B). **Active per token 3,049,233,576 (3.0 × 10^9)** without the input embedding (3.59B with it); "A2.9B" in the name is the count before the V layers. MDF range: **100B–500B** (total incl. Engram). **TODO at release:** recount for the released checkpoint |
| Context length [XII 2(b)] | trained at 65,536 tokens (phase 2); positional-encoding-free attention. Longer contexts were evaluated but not trained (`docs/nucleus_hybrid_log.md` §4) |

**Design rationale (short).**
- The model targets the quality of ~30–35B-A3B MoE models at much lower inference cost.
- Linear-attention layers (CKDA) keep the KV cache small: 12 KiB/token in bf16 for the 6 attention layers.
  That allows long contexts on small GPUs.
- Many small experts and the Engram tables add capacity without active compute. Engram lookups can live
  in host memory.
- The choices came from screening runs at 0.1–0.5B active parameters (`docs/nucleus_hybrid_log.md` §2–§3).

### 2.2 Modalities and formats [XI 1(e), XII 1(g), 2(b); MDF: Input / Output modalities]

| | |
|---|---|
| Input | text (including source code), max. 65,536 tokens (trained context) |
| Output | text (including source code); generation length bounded by the context window |
| Format | token ids of the `tokenizer-256k-agent` vocabulary. Chat format ChatML (`<\|im_start\|>`, `<\|im_end\|>`), reasoning `<think>…</think>`, tool-call delimiters as single tokens. **TODO:** the chat template (jinja) is still to be written (`docs/nucleus_hybrid_posttraining/README.md` §1.3) |

## 3. Integration [XI 2(a), XII 1(d), 1(e), 2(a); MDF: Technical means, Required hardware / software]

- **Software.**
  - Training: Megatron-LM fork (`submodules/Megatron-LM`, branch `oellm/v0.19-hybrid`) in the container
    `MegatronTraining-hybrid-ep_x86_64_202610161948.sif`.
  - Inference: the vLLM fork (`submodules/vllm`, branch `oellm/main`, model `oellm_ambitious`). It matches
    HF transformers to ~1e-4 on test checkpoints. It decodes ~100 tokens/s per request at batch 1 with
    full CUDA graphs and UVA Engram tables (`docs/nucleus_hybrid_log.md`, memory note vllm-fast-decode).
  - HF transformers export with remote code (`oellm_autoexp/hf_export/`).
  - Custom kernels (CKDA, sparse attention) are Triton / CuTe. **TODO at release:** pin versions and
    publish install instructions.
- **Hardware.**
  - bf16 weights excluding Engram: ~168 GB GPU memory, e.g. 4 × 80 GB or 2 × 141 GB GPUs. Engram tables
    (~160 GB in bf16) in host RAM.
  - Quantised (4-bit) variants with expert offloading target a single 24–32 GB GPU plus host memory
    (`docs/inference_model_size.md`). **TODO:** verify and state the tested configurations at release.
- **Interaction with external software [XII 1(d)]:** none in the base model. The instruct model will emit
  tool calls in a documented format to be executed by the integrating system *(update at release)*.

## 4. Training process [XI 2(b); MDF: Design specifications of the training process, Decision rationale]

- **Objective:** next-token prediction (cross-entropy) with z-loss 1e-5, MoE load-balancing terms (expert
  bias, global auxiliary loss 1e-4), and an Engram row-norm cap.
- **Optimizer:** `muown_classical` (orthogonalised momentum updates for matrix parameters, Adam for the
  rest), constant learning rate 8.5e-4, no warm-up, no weight decay on matrix parameters. No decay has
  run yet; a WSD anneal is planned.
- **Schedule:**
  - phase 1: steps 0–23,691 at 8,192-token sequences, batch 8,192 sequences (1.59T tokens);
  - phase 2: from 23,691 at 65,536-token sequences, batch 1,024 (67.1M tokens per step);
  - stopped at step 111,899 = 7.51T tokens (2026-12-07).
- **Changes during training, all on the same model, function-preserving or copy-initialised:**

  | step | change |
  |---:|---|
  | 9,815 | attention head dim widened from 128 to 256 |
  | 25,000 | Engram gradient clip and row-norm cap |
  | 35,900 | six shared-KV "V" attention layers inserted |
  | 51,000 | cross-document packing of related documents |
  | 52,000 | per-token sparse attention |
  | 62,900 | per-stream Engram gates |

  Details: `docs/nucleus_hybrid_log.md` §4.
- **Infrastructure:** MareNostrum 5 accelerated partition (BSC, EuroHPC), 4 × NVIDIA H100 64 GB per node,
  128–256 nodes. Megatron-FSDP + expert parallelism 4 (MoonEP), bf16 compute with FP8 expert-weight
  all-gather.
- **Planned post-training** *(update at release)*: WSD anneal (~500B tokens) → SFT on distilled and
  translated data → rejection-sampling fine-tuning → RL with verifiable rewards
  (`docs/nucleus_hybrid_posttraining/README.md`).

## 5. Data [XI 2(c), XII 2(c); MDF: Data type, provenance, how obtained, number of data points, scope, curation, unsuitability, biases]

| item | content |
|---|---|
| Type / modality | text (incl. code) |
| Provenance | publicly available datasets (web crawls via Common Crawl / Internet Archive derivatives, code collections, synthetic SFT / reasoning sets). No user data, no licensed private data, no own crawling for pretraining. Full list: [training_content_summary.md](training_content_summary.md) §2 |
| Number of data points | training: 7.51 × 10^12 tokens processed (~6.5 × 10^12 unique) from a pool of 1.59 × 10^13 unique tokens; validation: 7 fixed held-out sets (all, web_en, multilingual, code, math, reasoning, long_64k), evaluated fully at their own length; testing: benchmark suites (§8) |
| Scope | ~80 % English / code / math, 20 % multilingual (all 24 EU official languages + ~16 more); domains: general web, encyclopedic, scientific PDFs, code, math, instruction / reasoning / agent traces |
| Curation | OpenEuroLLM collection pipeline: quality filtering (incl. "propella" quality / safety classifier, BSC educational classifier), PII masking (openai-privacy-filter), tokenisation. Our benchmark decontamination: whole-document removal on verbatim benchmark overlap, 94B tokens removed in total. Mixture weighting by category (opt81) |
| Unsuitable content | PII masking; safety classifier on the code sample; upstream URL / content filters. **TODO (data team, D6):** CSAM / illegal-content measures per source |
| Identifiable biases | **TODO:** not systematically measured. Known skews: English-dominant data (~80 %), uneven EU-language coverage (Spanish 2.6 % vs Maltese 0.02 %), web-text demographic biases inherited from crawls, ~29 % synthetic data from other models (inheriting their styles and biases). Known model-level bias: Winogrande "closer-mention" bias at 0-shot (`docs/nucleus_hybrid_log.md`) |

## 6. Computational resources and energy [XI 2(d), 2(e); MDF: Training time, Amount of computation, Measurement methodology, Energy]

See [README.md](README.md) §2 for the method and all numbers. In MDF format:

| MDF item | value |
|---|---|
| Training time | phase measured: main pretraining run 2026-11-02 → 2026-12-07 (wall-clock **35 days**, range "1–3 months"); hardware: **2.7 × 10^4 NVIDIA H100-days** |
| Amount of computation (to 2 significant figures) | **1.6 × 10^23 FLOP** (pretraining to step 111,899; method in README §2). Order of magnitude: 10^24 |
| Measurement methodology | Three methods, agreeing within the Guidelines' 30 % margin: architecture-based 6·N_active·D with per-phase active parameters (1.3 × 10^23; 2.0 × 10^23 including attention FLOPs); hardware-based GPU-h × 989 TFLOP/s × measured utilisation 8.3 % (1.6 × 10^23 on step time, 1.9 × 10^23 on pool wall time); sum of Megatron-logged FLOP (1.6 × 10^23). Reported value: 1.6 × 10^23 FLOP, range 1.3–2.7 × 10^23. Script: `scripts/aiact/compute_estimate.py` |
| Energy used for training (to 2 significant figures) | **3.7 × 10^2 MWh** (central estimate incl. PUE; range 2.4–6.4 × 10^2 MWh; README §2.4) |
| Energy methodology | GPU-hours (pool wall time of the lineage, 638k GPU-h) × node power. GPU power measured with nvidia-smi during main-run training: mean 378 W (21,040 samples, 2026-12-03); +0.7 kW per node assumed for CPUs, memory, network. Upper bound: node power derived from MN5-ACC's TOP500 HPL measurement: 4,158.9 kW for the partition, i.e. ~3.7 kW per 4-GPU node including CPUs and network. Data-centre PUE 1.05–1.08 (BSC). Lower bound: H100 board power 700 W × GPU-hours. No measured energy counters were available (open_questions.md T2) |
| Inference compute (benchmarked) | **TODO:** FLOP per generated token ≈ 2 × active parameters ≈ 6 × 10^9 plus attention; measure at release |

## 7. Capabilities, limitations and risks [Guidelines para. 92: "capabilities, and limitations"]

**Capabilities** (base model, step ~100k; `docs/nucleus_hybrid_posttraining/README.md` §1.2):
- FLAG suite (OpenEuroLLM, 9 categories, multilingual) total ~0.50, on par with the OpenEuroLLM 32B
  dense model at 300k steps.
- Full suite at 70k: +2.5 points mean over the 32B dense; −4.6 vs Qwen3-30B-A3B; −6.2 vs
  Qwen3.5-35B-A3B.

**Known limitations:**
- Over-abstention in reading comprehension: SQuAD v2 refuses 14–24 % of answerable questions.
- Weaker English math without explicit reasoning (MATH500 22 % plain vs 62 % with a `<think>` prefill).
- A "closer-mention" bias on Winogrande at 0-shot.
- Not instruction-tuned and not safety-tuned (base model).
- Can produce false, biased, toxic or copyrighted text.
- Training data ends in 2026 (TODO exact date) and has no knowledge of later events.
- Weaker in low-resource European languages: Irish, Maltese, Icelandic, Basque.

**Risks and mitigations** *(update at release)*:
- benchmark decontamination of the training data;
- PII masking;
- planned safety SFT (refusals);
- no systemic-risk evaluation obligations (compute < 10^25 FLOP). Basic red-teaming before the instruct
  release is recommended.

## 8. Evaluation [XI 1 (training and testing process, results of evaluation); Art. 53(1)(a)]

- **Pointers:**
  - `docs/eval_campaign_handover.md` (FLAG campaign);
  - `docs/nucleus_hybrid_log.md` §1–§4 (validation losses, FLAG over checkpoints);
  - `docs/nucleus_hybrid_posttraining/README.md` §1.2 and §7 (planned post-training evals);
  - eval specs in `config/evals/`.
- **Validation loss** at step 79k: 1.1648 on the held-out "all" set, 1.1861 on long_64k.
- **TODO at release:** a results table for the released checkpoint, with the protocol (shots, prompts,
  harness version) and the decontamination status per benchmark (`docs/decontamination_eval_set.csv`).

## 9. Information for downstream providers (Annex XII summary)

Downstream providers integrating the model into an AI system need these items, all of which are above:

| Annex XII item | where |
|---|---|
| tasks, AI systems | §1.2 |
| AUP | §1.3 |
| release, distribution | §1.4 |
| interaction with hardware / software | §3 |
| software versions | §3 |
| architecture, parameters | §2.1 |
| modalities, formats, max size (context) | §2.2 |
| technical means for integration | §3 |
| training / validation / test data: type, provenance, curation | §5 and the public summary |

Contact for further information requests: **TODO (Q7)**. CoP Transparency Measure 1.2 (voluntary for
exempt providers) asks for an answer within 14 days.
