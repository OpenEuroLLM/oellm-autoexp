# Loss-curve backtest: ambitious main-run lineage, fit to 20k / 40k / 60k (2026-11-29)

Question: does a parametric fit to the loss up to step 20k, 40k or 60k predict the rest of the curve, including
the recent flattening?

![fit to 20k / 40k / 60k, predicted vs actual](backtest_light.png)

## Data

Validation loss on the fixed `all` set, every 1,000 steps from 1k to 75k (67.1M tokens per step, so 75k steps
= 5.0T tokens). The sets are the same documents in every segment, so this curve is continuous across all the
interventions below. The train loss is not: cross-document packing at 51k and the packing pools at 61k each
lower it by about 8 mnat without any learning.

| steps | run (MN5 `/gpfs/scratch/ehpc533/hybrid_nucleus/production/`) | what changed |
|---|---|---|
| 1-9,814 | `main_mhc4/ambitious_e360_eng80_v4_2ph` | head dim 128, phase 1 (8k context) |
| 9,815-35,900 | `main_mhc4/ambitious_e360_eng80_v4_2ph_hd256` | head dim widened to 256 (outputs unchanged); 8k->64k + new mix at 23,691; Engram lr x1 + row cap at 25k |
| 35,901-62,900 | `kvshare_k_fresh35900_20261116/runs/v4b_learned/main` | six V layers inserted with closed gates; cross-doc packing 51k; sparse attention 52k; packing pools 61k |
| 62,901-75,306 | `kvshare_k_fresh35900_20261116/runs/v4b_learned/fork_bg_learned_62900` | per-stream Engram gates (this fork is the main run) |

The learning rate is constant (8.5e-4) throughout, so no cooldown is mixed into the curve.

Reproduce (the log parse reads ~550 Slurm logs; `val_stitched.csv` here is its output):

    python scripts/korbi/campaign/loss_backtest.py --log-dirs <the four run dirs, in order> --out <dir>
    python scripts/korbi/campaign/loss_backtest.py --from-csv docs/loss_extrapolation/v4b_backtest --out docs/loss_extrapolation/v4b_backtest

Forms, with x in tokens: E + A·x^-a (free a), E + A·x^-0.3, and log-linear (a - b·ln x). Each form is fitted from
step 5k (past the warm-up) and, for the 40k / 60k cuts, also from 24k (phase 2 only).

## Result: prediction error (predicted - actual, mnat)

| fit window | form | in-sample RMSE | at 50k | at 60k | at 75k |
|---|---|---|---|---|---|
| 5k-20k | E+PL | 0.2 | +13.3 | +14.0 | +14.4 |
| | E+PL a=0.3 | 0.4 | +10.6 | +10.8 | +10.4 |
| | log-linear | 2.2 | -13.2 | -18.9 | -27.0 |
| 5k-40k | E+PL | 1.6 | -0.8 | -3.5 | -7.6 |
| | **E+PL a=0.3** | 2.6 | **+4.7** | **+4.3** | **+3.3** |
| | log-linear | 2.3 | -5.5 | -10.3 | -17.4 |
| 24k-40k | E+PL | 0.3 | +3.6 | +6.1 | +9.7 |
| | E+PL a=0.3 | 0.8 | -2.1 | -4.5 | -7.8 |
| | log-linear | 1.1 | -4.2 | -8.7 | -15.4 |
| 5k-60k | E+PL | 1.5 | | | -4.3 |
| | **E+PL a=0.3** | 2.5 | | | **+0.5** |
| | log-linear | 3.2 | | | -11.2 |
| 24k-60k | E+PL | 0.7 | | | +1.0 |
| | E+PL a=0.3 | 1.1 | | | -2.8 |
| | log-linear | 1.6 | | | -6.0 |

Negative means the run did worse than predicted, i.e. it flattened more than the form expected.

- **The 20k cut cannot work.** Phase 1 ends at 23,691. The switch to 64k context and the new mix made validation
  fall faster again: the slope went from -45 to -60 mnat per doubling (figure below). Every phase-1 fit misses by
  10-27 mnat at 75k. That is a data change, not a failure of the forms.
- **The flattening was predictable from 40k.** E+PL with a fixed exponent of 0.3, fitted from 5k to 40k, stays
  within +3 to +5 mnat over the whole 35k-step horizon. Fitted to 60k, it is +0.5 at 75k.
- **Log-linear is always too optimistic.** It assumes a constant slope per doubling. Its 75k error is -27, -17 and
  -11 mnat for the 20k, 40k and 60k cuts. The free-exponent E+PL is unstable at short windows: a = 1.27 from
  24k-40k, 0.13 from 5k-40k.
- The exponent 0.3 is an assumption, not a fit. The asymptote it implies (E ≈ 1.01) is a fit artifact, not an
  irreducible loss.

![slope of validation loss per token doubling](slope_light.png)

**Is it flattening?** Yes, steadily. The loss change per doubling of tokens went from about -60 mnat at 27k to -42
at 40k, then about -27 to -43 from 45k to 75k (±5k windows; the point-to-point noise is ~5 mnat). The E+PL a=0.3
fit made at 40k predicts -33 at 75k, and the data are at -33. Two short plateaus sit on top of the trend:
- 51k-52k: +1.2 mnat, the sparse-attention switch (the t21 paired branch measured +0.002-0.003).
- 61k-64k: 1.1761 -> 1.1750 over 3k steps, around the packing-pools change and the Engram fork. The curve
  returned to the trend afterwards (75k: 1.1673, +0.5 vs the 60k fit).

At constant step size the per-1k drop shrinks like 1/step: -1.9 mnat per 1k at 35k, -0.7 at 72k. Both are on
the same law.

## Forecast to the end of the schedule (step 236,733 = 15.9T tokens, constant lr)

| fit window | E+PL | E+PL a=0.3 | log-linear |
|---|---|---|---|
| 5k-75k | 1.111 | 1.121 | 1.081 |
| 24k-75k | 1.136 | 1.118 | 1.097 |

Best-backtested form: about **1.12** (current 1.167). Log-linear (1.08-1.10) is a lower bound that every backtest
has overshot. These are constant-lr numbers: a final decay would come on top. Packing or architecture changes
after 75k, like the ones at 51k and 52k, shift the curve by a few mnat each.
