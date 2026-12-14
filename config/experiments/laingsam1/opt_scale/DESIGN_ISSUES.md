# opt_scale: open design issues before scaling beyond 100M

Status 2026-11-21. Owner: Sam Laing. This note lists the parts of the setup that are not yet
consistent or not yet decided, and that matter once results from several model sizes are fitted
together. Each issue gives the current state, why it matters, and a proposed decision. The
history of the runs is in `LOG.md`; results are in `sweep100m/` (see `make_sweep_page.py`).

## What is already in good shape

- **Architecture.** The team's hybrid Gated-DeltaNet MoE, the same as Swagatam's 100M baseline:
  - layer pattern `LELELE*E` per block (3 Gated DeltaNet, 1 attention, 4 MoE)
  - 96 experts, top 4, plus a shared expert
  - tied embeddings, 262,144-token vocabulary
  - no Engram or other components outside the standard Qwen3.5-style design
- **Training recipe.** The same for every run:
  - WSD schedule; the cooldown is the last 20 % of each budget, linear to 0
  - warmup of N tokens (N = active parameters without embedding), at least 50 steps
  - gradient clipping 1.0
  - the same data mix (`data/datamix_v8ml_flagfull_jsc.txt`)
  - step counts scaled with the batch size, so every batch size sees the same tokens
- **Ladders.** One stable run per setting, with cooldowns branching off at 1x / 2x / 4x
  (20 / 40 / 80 tokens per active parameter).
- **Scoring.** Every cooldown's final checkpoint is scored on one fixed validation set:
  the first 25,600 held-out sequences, in fixed order.
- **Checkpoint loading.** The cooldown load race (Megatron loading a newer rolling checkpoint
  instead of `--ckpt-step`) is fixed. Every load since then is checked by `check_runs.py`:
  464 of 464 correct on 2026-11-21.

## 1. Data reader differs between runs

**State.**
- The 100M grid, the weight decay sweep and phases 1–2 use the default **cyclic** reader.
  Its sample index is sized for the stable run, so a cooldown rereads data the stable run has
  already seen.
- The 250M runs (`sweep250m/`) and the 100M 8x extension (`sweep100m/ext8x_*`) use the
  **in-order** reader (`dataloader_type: single`).

**Why it matters.**
- Measured at 100M (`data_order_check/`), rereading costs about 0.003 in loss at 4x, and more
  on longer runs.
- That is small compared with the learning rate effects (0.01–0.1), but it is a systematic
  offset between sizes and between the 4x and 8x budgets, exactly where a scaling law is
  sensitive.

**Proposal.**
- In-order reader for everything from now on.
- Treat the 100M cyclic-reader results as having a known offset, and state it wherever 100M
  and larger sizes are compared.
- Optionally rerun 2–3 central 100M ladders with the in-order reader to measure the offset at
  1x, 2x and 4x directly.

## 2. No fixed rule for model shape

**State.** Width × number of blocks (4 mixer + 4 MoE layers per block):

| Size | Width | Blocks | Mixer+MoE pairs | Width / pairs | Active parameters (no embedding) |
|---|---|---|---|---|---|
| 100M | 640 | 4 | 16 | 40 | 101M |
| 250M | 896 | 5 | 20 | 45 | 246M |
| 500M | 1152 | 6 | 24 | 48 | 486M |
| team 230M (Swagatam) | 640 | 9 | 36 | 18 | 227M |

**Why it matters.**
- The loss at fixed N depends on the shape, and so can the best learning rate.
- If the shape rule changes between sizes, the fitted exponents absorb that change.
- Our sizes follow a rough rule (aspect ratio 40–48, rising slowly). This is at the low end of
  the 40–90 range a colleague suggested, and very different from the team's 230M config.

**Proposal.**
- Write down one rule (for example width / pairs ≈ 45, or depth fixed and only width growing)
  before the 250M grid is submitted, and derive every size from it.
- Document why it differs from the team's 230M.

## 3. Weight decay is not settled, and Muown has none on its matrices

**State.**
- The grid ran AdamW and Muon at weight decay 0.1.
- The weight decay sweep (100M, 1x results, 2026-11-21) shows 0.3 is better than 0.1:
  - AdamW at lr 2e-3, batch 512: −0.034
  - Muon at batch 512: about −0.01
  - wd 0 and 0.03 are worse than 0.1
  - The effect grows with batch size and learning rate, and is usually larger at longer budgets.
- For `muown_classical`, `--weight-decay` does not reach the weight matrices ("Matrix weight
  decay remains disabled"). Its own flags (`--muown-classical-v-weight-decay`,
  `--muown-classical-g-weight-decay`) default to 0. **So every Muown run has had no weight
  decay on its matrices.**

**Why it matters.**
- The best learning rate found by the grid is conditional on a weight decay that is not the
  best one. The learning rate × weight decay interaction can move it.
- The comparison of Muown with Muon and AdamW is not like for like.

**Proposal.**
- Finish the weight decay sweep at 2x and 4x.
- Decide one rule for all sizes: a fixed value, or a fixed lr × wd product (the decay
  timescale).
- Add 0.6 / 1.0 if 0.3 stays best, because the optimum is not yet bracketed.
- Run Muown with its own weight decay flags at a few values before comparing optimizers.

## 4. How N and compute are counted

**State.**
- Budgets use N = active parameters without the embedding (20N / 40N / 80N tokens).
- The vocabulary is 262,144, so the embedding is large relative to the body:

| Size | Embedding | Active body |
|---|---|---|
| 100M | 168M | 101M |
| 250M | 235M | 246M |
| 500M | 302M | 486M |

- The output projection (tied to the embedding) roughly doubles the compute per token compared
  with 6 × N at 100M. Megatron's printed TFLOP/s/GPU is about 2x the 6 × N estimate.

**Why it matters.**
- Scaling-law fits at small sizes depend strongly on whether embedding parameters and the
  output layer are counted. Fitted exponents differ between the conventions (Kaplan et al.
  2020 vs Hoffmann et al. 2022; reconciled in Pearce & Song 2024).
- With an embedding this large, the choice moves the result noticeably.

**Proposal.**
- Record for every run: active parameters with and without embedding, total parameters,
  tokens, and compute both as 6 × N × D and as Megatron's measured FLOPs.
- Choose the fitting convention later, with all of these available.

## 5. One seed per setting

**State.** Every ladder is a single run. Near the optimum, the loss differences between
neighbouring settings are often 0.002–0.01. Run-to-run noise is estimated at about 0.005,
but not measured.

**Why it matters.** The location of the best learning rate, and its shift with batch size and
budget, are read from differences of this size. Without a measured noise level, neither the
fits nor a Gaussian-process prior has correct error bars.

**Proposal.** 2–3 extra seeds at the best setting of each optimizer at 100M (and later one per
size): about 3–6 ladders per size. A same-seed repeat also separates GPU nondeterminism from
seed variance.

## 6. Smaller points

- **Learning rate grid edges.** At batch 256 and 512, Muon's best learning rate at 1x and 2x is
  8e-3, the top of the grid. Muown at batch 512, 2x is at its top too. These optima are not
  bracketed; adding 1.6e-2 would fix it.
- **No muP-style scaling.** Initialisation (std 0.02), warmup rule and the Adam part of the
  Muon-family optimizers are not scaled with width. So the best learning rate is expected to
  move with size and must be searched per size. This is the reason for grids at 250M and 500M.
- **Unique data.** Not checked: whether the data mix holds enough unique tokens for 500M at 4x
  (40B tokens) and 8x (80B) without repetition. Check before the 500M grid.
- **Multi-node checkpointing.** Saving crashed on 4 nodes with JUPITER's default NCCL settings
  (PXN with `NCCL_NET_GDR_LEVEL=2`; see `LOG.md`, 2026-11-21). Fix under test in
  `smoke_test/21_ckpt_nccl_fix.yaml` and `22_ckpt_load_4node.yaml`. Not a data issue, but every
  run at 250M and above depends on it.

## Before submitting the 250M and 500M grids

1. One data reader (in-order) for all new runs.
2. One shape rule, written down, with every size derived from it.
3. A weight decay rule, and Muown with real weight decay.
4. Per-run records of parameters (with and without embedding), tokens and measured FLOPs.
5. Repeat seeds at 100M to measure the noise.
6. The multi-node checkpoint fix verified (tests 21 and 22).
