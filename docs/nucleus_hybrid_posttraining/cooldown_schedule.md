# Cooldown schedule: decay to 0, constant lr + checkpoint merging, or both

**Status:** plan, 2026-12-13. Nothing launched; ehpc533 refuses new submissions (over budget).

**Question (user, 2026-12-13):** for the anneal from the branch point 111,899, should we run the planned 1-sqrt decay
to 0 (README §3.1), or keep the lr high on the anneal (high-quality) data and get the "annealed" model by merging
checkpoints? Does some data need a low lr anyway?

**Constraint:** there is no mid-size model to test on. The s3 screen model (~0.5B active / ~12B total) is trained
on a few B tokens. So the decision has to come from cheap arms on the 84B itself (§4), with s3 for plumbing only
(§5).

Labels as in [`README.md`](README.md): **[V]** verified from a source or measured, **[est.]** my arithmetic or
expectation, **[open]** needs a decision by the user. For the 2026 papers I read abstracts and summaries, not the
full texts.

Contents: [1 Short answer](#1-short-answer) · [2 Literature](#2-literature) ·
[3 Why merging is not decaying](#3-why-merging-is-not-decaying-and-which-data-needs-a-low-lr) ·
[4 Experiment on the 84B](#4-experiment-on-the-84b-compute-efficient) · [5 What s3 can and cannot do](#5-what-s3-can-and-cannot-do) ·
[6 Implementation](#6-implementation-items) · [7 Open items](#7-open-items-and-decisions)

---

## 1. Short answer

- **Constant lr + merging removes the optimizer noise about as well as a decay.** Recent papers put it level with
  WSD or ahead on benchmarks (WSM, PMA), and ahead after fine-tuning (WSO).
- **It is not the same operation.** A merge applies a decay to gradients computed on the high-lr trajectory. A real
  decay computes its gradients at the low-lr points. Fine structure (exact formats, rare facts, long-tail tokens)
  is fit only when the model actually trains at low lr (§3).
- **Base-model metrics favour the decay; everything trained on afterwards favours the undecayed model.** Decay gives
  sharper minima, which adapt worse in SFT / RL. Our next stage is RL, so this matters.
- **Prior recommendation [est.]:** constant lr on the anneal mix with merging, plus a short **moderate** decay at the
  end (to ~0.2× peak, not 0) that holds the chat / format / long-context data, merged over its tail. The constant
  trunk stays a branch point: more compute later continues it instead of re-annealing.
- **This prior is what §4 tests**, at ~1.4k extra GPU-h on top of the planned M0 micro-anneal.

## 2. Literature

**Merging instead of decaying**

| paper | finding |
|---|---|
| WSM (Tian et al., ICLR 2026, arXiv:2507.17634) | Warmup-Stable-Merge: no decay, merge checkpoints instead. Cosine / linear / inverse-sqrt decays are each a weighted checkpoint average (same identity as `merge_hf.py`'s `update_scale`). Beats WSD: +3.5 MATH, +2.9 HumanEval, +5.5 MMLU-Pro. The merge window length matters most. |
| PMA (ByteDance Seed, arXiv:2505.12082) | Dense and MoE up to 100B+: a merge of constant-lr checkpoints matches the annealed model at any point of training; used to predict annealing results cheaply. |
| Luo et al., ICLR 2026 (arXiv:2511.18903), "How LR decay wastes your best data" | With an ascending-quality curriculum, the best data meets the smallest lr and adds little. Best: curriculum + **moderate** decay + model averaging (+1.64 over random order). This is our setting: the anneal mix is the high-quality end. |
| Sanyal et al. 2023 (LAWA, arXiv:2306.03241) | Averaging recent checkpoints at high lr gives most of a low-lr gain early in training. |

**Against a full replacement**

| paper | finding |
|---|---|
| Hägele et al. 2024 (arXiv:2405.18392) | Averaging at constant lr closes much of the gap to a cooldown, not all of it. 1-sqrt cooldown of ~20 % matches cosine. |
| "When, Where and Why to Average Weights?" (arXiv:2502.06761) | Averaging stands in for a shorter decay but replacing the schedule entirely was consistently worse than annealing; averaging adds little once the lr decays to 0. |
| Bergsma et al. 2025 (arXiv:2502.15938) | Linear decay to 0 beats a 10 % floor for the **base** loss, more so at high tokens per parameter. (README §3.1 cites it for the current plan.) |

**After the base model**

| paper | finding |
|---|---|
| WSO (Yano et al., ICLR 2026, arXiv:2603.16127) | 1B / 8B: no decay has the worst pretraining loss (+0.127 at 8B) and the best result after SFT (+1.1 at 8B). Decay leads to sharper minima. |
| Springer et al. 2025 (arXiv:2503.19206); "(How) LRs regulate catastrophic overtraining" (arXiv:2604.13627) | Long-trained models fine-tune worse; avoiding the pretraining decay and annealing only in post-training reduces it. Release the pre-cooldown model + optimizer state. |
| Aleph Alpha, "Good pretraining, bad SFT" (2026, blog) | 30B MoE: the cooldown checkpoint is better on every pretraining signal and 0.113 worse in post-SFT aggregate than the constant one. |
| arXiv:2510.06213, training dynamics vs PTQ | Quantization error grows during the lr decay; weight averaging reduces it (relevant to the Q4 target; not checked in detail). |

**Ours** [V]:
- the hub's chat cooldowns (`posttraining_hub_review.md` §4.1): the chat-relevant lr window is narrow (~2× either
  way), and a near-zero-lr tail changes little;
- the 1.7B ladder: a 20 % decay gave CoQA F1 +8.4, SQuAD v2 +4.0 (README §0). So the decay is worth much more than
  more constant-lr tokens; that says nothing about decay vs merge.

## 3. Why merging is not decaying, and which data needs a low lr

**The identity.** At constant lr η, θ_T = θ_0 − η Σ_t u_t (u_t the optimizer's update direction). A merge
Σ c_i θ_i equals θ_1 plus every update between θ_{i−1} and θ_i scaled by S_i = Σ_{k≥i} c_k (`merge_hf.py`
docstring, WSM). So a merge **is** a decay schedule over its window, applied after the fact:

| merge weights (oldest first) | S over the window | emulates |
|---|---|---|
| uniform 1:1:…:1 | 1 − x | linear decay to 0 |
| linear 1:2:…:n | ≈ 1 − x² | a gentle decay, most of it late |
| c_i = S_i − S_{i+1}, S_i = 1 − √x_i (x_i the update's midpoint in the window) | 1 − √x | **1-sqrt to 0**. n = 5: 0.354 / 0.259 / 0.178 / 0.145 / 0.065: the **oldest** checkpoint weighs most |
| as above with S_i = f + (1 − f)(1 − √x_i) | floor f | moderate decay to f × peak |

`merge_hf.py --weights a,b,c,…` takes any of these; no code change.

**Where the identity breaks** (second order):
- The u_t of the merge were computed at the noisy high-lr points. A decayed run computes them at the low-lr points
  further down the valley ("river valley" picture, Wen et al. 2024, arXiv:2410.05192).
- Averaging removes the noise across the valley. It does not take the steps that only make sense once that noise is
  gone: fitting low-signal, high-precision patterns.
- The merged point is not a point the optimizer visited. Its Muon / Adam state belongs to no model; RL starts
  fresh anyway (README §6), so that costs nothing here.

**Muon specifics** [est.]:
- No weight decay on the Muown parameters, so the AdamW picture "weights are an EMA of updates with timescale
  1 / (η λ)" does not apply to them. At constant lr, old data is overwritten only by later updates.
- Muown updates have a fixed RMS ∝ η, so the lr directly sets the step size, and the noise floor at 8.5e-4 is set
  by it. The identity above is linear in the updates and holds for any optimizer (WSM tests several).

**Data that probably needs a low lr** [est., §4 measures it per set]:

| data | why | where it should sit |
|---|---|---|
| masked chat (CH): template, turn structure, `<think>` / no-think switch, tool calls | exact format; the hub saw the narrow lr window | the moderate-lr window (t/T ≈ 0.7-0.93 of a 1-sqrt decay, `posttraining_hub_review.md` §4.1), not the near-0 tail |
| reading comprehension with abstention (G5), English worked solutions (G2e) | behaviour + exactness of short answers | same |
| long documents / long-context tasks (G7) | rare, long-range signal | same, or through the whole anneal at a fixed share |
| knowledge-dense text (G1 high-quality, wiki-like) | rare facts are fit at low lr | partly; merging gets much of it [est.] |
| general web / code / multilingual bulk | gains mainly from noise removal | constant lr + merge is enough |

This is what the existing two-phase ramp does (`aux.late_mix` / `aux.late_frac`, `single_phase_anneal.md` §4). In
the hybrid schedule the transition moves to the start of the moderate tail.

## 4. Experiment on the 84B (compute-efficient)

### 4.1 Why on the 84B and why it is cheap

- The answer depends on tokens per parameter and on what comes next (RL). The 84B is at ~2,600 tokens per active
  parameter (7.51T / 2.9B); s3 is at single digits. Overtraining is exactly what drives the papers' "decay hurts
  fine-tuning" effect, so s3 cannot settle it (§5).
- Per token, the 84B costs 71 GPU-h per B tokens [V]; s3 ~24-60 [V/est.]. So s3 is not cheaper per token anyway.
- **WSD's own trick makes the comparison cheap:** a constant-lr run is a trunk. Every merge of it is free (CPU), and
  every decay is a branch that costs only its own tokens. The constant arm also stands in for the "keep training"
  option.

### 4.2 Tier 1: three paired 10B arms (+1.4k GPU-h over the plan)

Micro-anneal geometry (`anneal_micro_mn5.yaml`): from the protected 111,899, 64 nodes, gbs 256 × 64k, lr 4.25e-4
peak, 10B tokens = 596 steps, ~0.7k GPU-h per arm. Same mix (M0, or the D1 winner if it comes first), seed and
`train_iters` for all three, so the data order is paired (an arm of another length gets another sample order).

| arm | lr over the 10B | readout models | cost |
|---|---|---|---|
| **M0** (planned D1 control = A0.2) | 1-sqrt 1 → 0 | final; merge of the last 3-5 saves | already planned |
| **K** constant | 1 (lr_decay_style constant) | final; merges of the last 10 / 25 / 50 % with uniform, linear and 1-sqrt-emulating weights (§3) | +0.7k |
| **Dm** moderate | 1-sqrt 1 → 0.2 | final; 1-sqrt-emulating merge of its last 25 % | +0.7k |

Saves for the merges: K every 50 steps in its second half (6 inputs), Dm every 50 steps in its last 150. Merges are
CPU jobs (`merge_hf.py`, ~2-3 h per 4 inputs on one node, README §3.2).

**Readouts per model** (all exist or are planned):
1. the 7 fixed validation sets + the P0.5 sets (`chat`, `rc_qa`, `math_en_solutions`, `if`, per language): std.
   error ~2-7 mnat; paired per-sample losses via `paired_valid_check`;
2. per-group training loss (`lm loss [chat_*]` / `[text]`) along the run;
3. the fast panel (README §7.1) and the math think-rate;
4. the Q4 RTN gap (the login-GPU int4 probe chain of 2026-12-13);
5. **adaptability probe** [est. proxy for RL]: from each of the ~4 best models, 0.5B tokens of CH-only masked chat
   at constant 0.1 × peak (20-step warm-up), 64 nodes, ~36 GPU-h each. Read the held-out `chat` loss gained and
   the forgetting on the 7 fixed sets (the WSO measurement). If the RL stack is ready by then, a short RL run on
   one verifier environment replaces it.

Total Tier 1: ~1.4k training + ~0.15k adaptability + ~0.3k panels ≈ **1.9k GPU-h** on top of M0. The planned
programme (D1 5.4k + A0 5k) and the final anneal (35.6k) are the scale for comparison.

**What each comparison answers:**

| comparison | question |
|---|---|
| K-merge (1-sqrt weights) vs M0, per fixed set | does merging reach the decay on our model; the per-set gap = the data that needs a low lr (§3 table) |
| K-merge uniform / linear / 1-sqrt | which merge shape and window |
| Dm (+ merge) vs M0 | does a moderate floor lose base loss, and does it gain adaptability / chat |
| adaptability probe on M0 / K-merge / Dm | the WSO effect at 7.5T tokens on an 84B MoE |
| Q4 gap | the 2510.06213 effect |

**Decision rule** [open: the user sets the weights between base, chat and adaptability]:
- K-merge within noise of M0 on the fixed sets and not worse on the panel, **and** better or equal in the
  adaptability probe → **hybrid schedule** for the final anneal (§4.3).
- M0 better only on chat / rc / format sets → hybrid schedule with those groups concentrated in the moderate tail
  (the two-phase ramp, transition at the tail start).
- M0 better across the board by more than ~2× the standard error, and not worse in adaptability → keep the current
  plan (1-sqrt to 0 over the whole anneal + merge of the last 3-5).

**A free check before Tier 1** (uses A0.1 and the decay probes, no extra training): the annealing-law fit
(`anneal_law_fit.py`, Tissue et al.) is calibrated on real decays. Feed it the schedule that a merge emulates
(`update_scale` of A0.1's merges). If it predicts the merged loss, merge ≈ decay to first order on our model; the
residual is the low-lr effect of §3. The A0.1 window (95k-110k, 1T tokens) is long, so this is a sanity check, not
the decision.

### 4.3 Tier 2: the final anneal as a trunk (≈ one extra tail)

If Tier 1 favours merging:
- Run the final anneal on the final mix at **constant lr** as a trunk, with persistent saves every 500 steps (README
  §3.1) and merge inputs every ~100 steps over the last part.
- At the chosen length, branch a **moderate tail**: 1-sqrt to 0.2× over the last ~10-20 % of the tokens, with the
  chat / rc / long-context groups up-weighted (the late mix). Merge its last 25 %.
- Optionally a second tail (to 0) for a base-model release, if one is wanted (README §2: the release "base" is
  [open]). One extra 10 % tail of a 500B anneal is 50B tokens = 3.6k GPU-h.
- Branch the tails without changing `train_iters` (as the decay probes do: only `lr_decay_iters` /
  `lr_wsd_decay_iters` differ), so trunk and tails read the same data stream.
- **The anneal length becomes an anytime choice.** The trunk can stop at 250B if the hours run out and still give
  a merged model + a tail; with more hours it continues. A0.3 (60B decay probe on the main stream, 4.3k GPU-h)
  then matters less: it can be dropped or replaced by the trunk's own curve [open].
- Candidates for RL: the trunk merge (most plastic) and the tail merge (best behaviour). The adaptability probe
  picks one [open].

Per Hägele et al., a constant trunk + ~20 % tail matches a full-length decay on base loss. The annealing-law fit
predicts trunk + tail vs full 1-sqrt on our curves before committing (no extra compute).

### 4.4 Storage

- A full save of the 84B is ~1.1 TB (model + optimizer) [V]; an HF export ~232 GiB (FP8 experts) [V].
- Tier 1 needs ~12 merge inputs (K 6, Dm 3, M0 3). As HF exports (export, then delete the checkpoint) that is
  ~2.8 TB of scratch transiently; as full saves ~13 TB. Check `/gpfs/scratch/ehpc533` before launching.
- Merge inputs need weights only. `--no-save-optim` exists, but it is run-wide; a save-model-only interval next to
  the persistent saves, or an online averaging accumulator (§6), removes most of this.

## 5. What s3 can and cannot do

**Cannot:** decide this. It is ~0.5B active at a few B tokens (single-digit tokens per active parameter) vs
~2,600 for the 84B. It runs LDM and quantile balancing, the main run mHC-4 and the expert bias
(`campaign_3b_hybrid_midtraining.md`, 2026-11-09). Its per-token cost is not lower. The literature's effects
(decay helps base loss at high tokens per parameter; decay hurts fine-tuning in overtrained models) scale with
exactly the quantity s3 lacks.

**Can** (2 nodes, < 0.3k GPU-h, fits acc_debug / small allocations while no big host is available):
- **plumbing:** the constant and floor schedules on resume (check the logged lr per group within 3 steps, the
  `2c8a1a0f4` bound reset), model-only saves or the accumulator, merging Megatron checkpoints, paired data order
  across arms;
- **merge-shape sanity:** on a short s3 trunk with dense saves, that the 1-sqrt-emulating merge tracks a real
  1-sqrt decay of the same window better than uniform / linear. This is an optimizer-noise property and transfers
  better than data effects [est.];
- **the law-fit equivalence check** of §4.2 at small scale, where real decays are cheap.

## 6. Implementation items

| item | state |
|---|---|
| constant-lr arm `K` and floor arm `Dm` in `anneal_micro_mn5.yaml` (`lr_decay_style: constant`; `min_lr: 0.2 × lr` with WSD minus_sqrt) | **missing** (config only). Megatron takes `min_lr` per parameter group (`optimizer_param_scheduler.py`): check that every group's floor is 0.2 × **its own** peak (Engram group 7 keeps its own bounds), in the logged lr within 3 steps |
| tail branch from a trunk without a new data order (fixed `train_iters`, own `lr_decay_iters`) | pattern exists (`anneal_decay_probe_mn5.yaml`); needs a trunk/tail variant of `anneal_final_mn5.yaml` |
| merge weights emulating 1-sqrt / floor (§3) | `merge_hf.py --weights a,b,…` works; a helper that prints the weights for (n, shape, floor) is **missing** |
| merging Megatron checkpoints directly (no HF export per input) | **missing**; today every input needs an HF export |
| online weight averaging in Megatron (sharded fp32 accumulator in host memory, saved with the checkpoint; ~2.6 GB per GPU at 64 nodes for 164B params) | **missing** [est. cost: one host copy per merge interval] |
| adaptability probe config (CH-only, 0.1 × peak, 0.5B tokens, 64 nodes) | **missing** |
| annealing-law fit with an emulated (merge) schedule | `anneal_law_fit.py` exists; the merge → schedule input is **missing** |

## 7. Open items and decisions

- **Run Tier 1 (K, Dm next to M0)** before fixing the final anneal schedule: +1.9k GPU-h. [open]
- Decision weights between base metrics, chat, adaptability and the Q4 gap (§4.2 rule). [open]
- Floor of the moderate tail: 0.2× is a guess; Luo et al. argue for "moderate" without one value. Tier 1 tests
  one floor; a second (0.1×) is +0.7k. [open]
- Whether a separately released base model gets its own tail to 0 (§4.3). [open]
- A0.3 (60B decay probe) under a trunk design: keep, drop or repurpose. [open]
