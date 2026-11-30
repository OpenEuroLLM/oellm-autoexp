# Paired layer-2 Engram validation, main vs fork (2026-11-30)

The fork's trial (`docs/engram_main_run_trial_plan.md`) rested on a premise: layer 2's Engram gate
was **dead** in the main run, so `main - main_l2off ~ 0`, and reviving it with per-stream gates
should make `fork - fork_l2off < 0`. Both arms were run in ONE layout (8 nodes, `eval_iters 3`,
the same samples per arm), so the differences are paired and the 128-vs-264-node layout artifact
of the in-training validations cannot appear.

Readout from the `validation-<set> loss at iteration <step> on validation set` lines of
`production/kvshare_k_fresh35900_20261116/runs/v4b_learned/fork_bg_learned_62900_eval/{63000,64000}/<arm>/`.

## Step 64,000 (validation loss, lower is better)

| set | main | main_l2off | fork | fork_l2off | main − l2off | fork − l2off |
|---|---|---|---|---|---|---|
| all | 1.17346 | 1.56533 | 1.17349 | 1.53796 | **−0.39186** | **−0.36447** |
| code | 0.76806 | 0.93964 | 0.76772 | 0.94639 | −0.17158 | −0.17867 |
| long_64k | 1.19924 | 1.52482 | 1.19950 | 1.51371 | −0.32557 | −0.31421 |
| math | 0.48861 | 1.15669 | 0.48911 | 1.12845 | −0.66808 | −0.63934 |
| multilingual | 1.61456 | 2.09958 | 1.61486 | 2.10771 | −0.48502 | −0.49284 |
| reasoning | 0.47621 | 0.77668 | 0.47625 | 0.75029 | −0.30048 | −0.27404 |
| web_en | 1.82744 | 2.24198 | 1.82769 | 2.18084 | −0.41454 | −0.35315 |

## Findings

1. **The "dead gate" premise is false.** Zeroing layer 2's Engram output costs the *main* run
   0.39 nats on `all` (1.17346 → 1.56533) and 0.67 on `math`. Layer 2's Engram was heavily
   load-bearing in the main run all along, so there was no dead gate for the fix to revive.
2. **The fork's gates do not make layer 2's Engram carry more information.** `fork − fork_l2off`
   is *less* negative than `main − main_l2off` on five of seven sets (all, long_64k, math,
   reasoning, web_en) and marginally more negative on two (code, multilingual). Net: neutral to
   slightly less.
3. **The fork's validation advantage was a layout artifact.** In this single 8-node layout the two
   runs are identical on `all` (1.17346 vs 1.17349); the earlier "+0.015 nats at 63,000" came from
   comparing validations taken at 128 vs 264 nodes. At 63,000 the same layout gives main 1.17401
   vs fork 1.17436 — the fork is 0.00035 *worse*, not 0.015 better.

## Consequence

The gate trial's question is answered negatively, and by the strongest instrument available
(paired validation loss on identical samples): the revived per-stream gates neither revived a dead
gate nor improved validation loss. That is consistent with every benchmark readout — recall parity,
flat knowledge, no multilingual gain, and the `sib200` jump shown to be a subsampling artefact.

## Limits

- One step pair (63,000 / 64,000) and `eval_iters 3`; the paired design removes layout noise but the
  sample count is modest.
- `engram_output_scale 0` removes layer 2's Engram output; it does not distinguish the read from the
  gate, so "carries information" is measured as the loss cost of removing it, not as a gate value.
