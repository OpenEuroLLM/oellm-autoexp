#!/usr/bin/env python3
"""Training-compute and energy estimate of the ambitious main run for AI Act purposes.

Reproduces the numbers in docs/aiact/README.md §2 from measured inputs. The inputs were extracted
read-only on 2026-12-10 from the main-run logs on MN5 (Megatron iteration lines of every step in the
lineage 1..111,899; pool step wall times; safetensors headers of the step-95,000 export; nvidia-smi
power samples on p264 host014 on 2026-12-03). Change the constants or pass flags to update.

Methods (Commission GPAI Guidelines C(2025) 5045, Annex A.2):
  architecture-based  C ~= 6 * N_active * D   (+ attention FLOPs, see the variants)
  hardware-based      C  = N_gpu * L * H * U  (here: GPU-hours x 3600 x peak x utilisation)
  logged              sum over steps of (Megatron TFLOP/s/GPU x GPUs x step time)
The Guidelines (para. 123) accept any method "accurate within an overall error margin of 30%".
"""
from __future__ import annotations

import argparse

H100_PEAK_BF16 = 989e12          # FLOP/s dense BF16, the value the Guidelines use for H100 (para. 144)
TOKENS_PER_STEP = 2 ** 26        # 8k x 8192 (phase 1) and 64k x 1024 (phase 2)

# Lineage phases: (name, first step, last step, active params without input embedding)
PHASES = [
    ("v4_2ph 8k, head dim 128", 1, 9814, 2.796e9),
    ("hd256 8k", 9815, 23691, 2.878e9),
    ("hd256 64k (pre-v4b)", 23692, 35900, 2.878e9),
    ("v4b (+6 V layers)", 35901, 62900, 3.030e9),
    ("Engram fork", 62901, 111899, 3.049e9),
]
SKIPPED_STEPS = 4                # reproducible-NaN batches skipped

# Measured (2026-12-10, read-only from MN5 logs)
GPU_H_STEP_TIME = 550_364        # sum of step times of lineage iterations x GPUs
GPU_H_POOL_WALL = 638_360        # wall time of all pool steps in the lineage run dirs (restarts, saves, ...)
GPU_H_ACCOUNT = 1_069_210        # whole user account on MN5 since 2026-09-01 (sacct), all projects
LOGGED_FLOP = 1.628e23           # sum of Megatron-logged TFLOP/s x GPU-seconds over lineage iterations
LOGGED_FLOP_WITH_REPEATS = 1.693e23
ATTN_VARIANTS = {                # 6ND + attention FLOPs (6 attention layers; 12 from 35,901), computed from
    "6ND + causal attention over real segment lengths": 1.997e23,      # Megatron's per-regime constants
    "same, crediting sparse attention from 52k": 1.482e23,
    "6ND + full causal attention over 8k / 64k (no document-mask credit)": 2.424e23,
}
GPU_POWER_MEASURED_W = 378       # mean nvidia-smi power.draw during main-run training (21,040 samples)
GPU_TDP_W = 700                  # H100 SXM board power
NODE_OVERHEAD_KW = 0.7           # assumption: 2 x Xeon 8460Y+, 512 GB DDR5, NICs, fans, under load
NODE_HPL_KW = 4158.9 / 1120      # MN5-ACC TOP500 HPL power / nodes = upper bound per node under full load
PUE = (1.05, 1.08)               # BSC data centre

# Planned post-training (docs/nucleus_hybrid_posttraining/README.md §8, teacher_traces.md §7), GPU-h
POST_TRAINING_GPU_H = {"lean": 30_000, "central": 76_000, "full": 137_000}
TEACHER_TRACES_GPU_H = 17_000    # 4-teacher mix incl. translation (teacher_traces.md §7); synthetic data
                                 # that is not public counts towards cumulative compute (Guidelines para. 120)


def e(x: float) -> str:
    return f"{x:.2e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--peak", type=float, default=H100_PEAK_BF16)
    a = ap.parse_args()

    print("## Tokens and architecture-based estimate (6 * N_active * D)\n")
    print("| phase | steps | tokens (T) | N_active (B) | 6ND (FLOP) |")
    print("|---|--:|--:|--:|--:|")
    c6 = 0.0
    tok = 0.0
    for name, s0, s1, n in PHASES:
        d = (s1 - s0 + 1) * TOKENS_PER_STEP
        tok += d
        c6 += 6 * n * d
        print(f"| {name} | {s0:,}-{s1:,} | {d / 1e12:.3f} | {n / 1e9:.3f} | {e(6 * n * d)} |")
    print(f"| **total** | 1-{PHASES[-1][2]:,} | **{tok / 1e12:.3f}** | | **{e(c6)}** |")
    print(f"\n(minus {SKIPPED_STEPS} skipped NaN batches: {(tok - SKIPPED_STEPS * TOKENS_PER_STEP) / 1e12:.4f}T "
          "tokens actually trained on)\n")
    for k, v in ATTN_VARIANTS.items():
        print(f"- {k}: {e(v)} FLOP")

    print("\n## Hardware-based estimate (GPU-h x 3600 x peak x utilisation)\n")
    util = LOGGED_FLOP / (GPU_H_STEP_TIME * 3600 * a.peak)
    print(f"- measured utilisation (logged FLOP / (step-time GPU-s x peak)): {100 * util:.2f} %")
    for name, gh in (("lineage step time", GPU_H_STEP_TIME), ("lineage pool wall time", GPU_H_POOL_WALL)):
        print(f"- {name}: {gh:,} GPU-h -> at measured utilisation {e(gh * 3600 * a.peak * util)} FLOP; "
              f"at 100 % of peak {e(gh * 3600 * a.peak)} FLOP")
    print(f"- absolute upper bound, whole account at 100 % of peak: {GPU_H_ACCOUNT:,} GPU-h -> "
          f"{e(GPU_H_ACCOUNT * 3600 * a.peak)} FLOP")
    print(f"- logged TFLOP/s x GPU-seconds: {e(LOGGED_FLOP)} (with repeated steps {e(LOGGED_FLOP_WITH_REPEATS)})")

    print("\n## Planned post-training (not run yet)\n")
    for k, gh in POST_TRAINING_GPU_H.items():
        tot = gh + TEACHER_TRACES_GPU_H
        print(f"- {k}: {gh:,} + {TEACHER_TRACES_GPU_H:,} (teacher traces) GPU-h -> at measured utilisation "
              f"{e(tot * 3600 * a.peak * util)}; at 100 % of peak {e(tot * 3600 * a.peak)} FLOP")

    print("\n## Energy (lineage pool wall time)\n")
    node_h = GPU_H_POOL_WALL / 4
    lo = GPU_H_POOL_WALL * GPU_POWER_MEASURED_W / 1e6
    tdp = GPU_H_POOL_WALL * GPU_TDP_W / 1e6
    mid = node_h * (4 * GPU_POWER_MEASURED_W / 1e3 + NODE_OVERHEAD_KW) / 1e3
    hi = node_h * NODE_HPL_KW / 1e3
    print(f"- GPUs only, measured mean {GPU_POWER_MEASURED_W} W: {lo:,.0f} MWh (lower bound)")
    print(f"- GPUs only at board power {GPU_TDP_W} W: {tdp:,.0f} MWh")
    print(f"- central: nodes at 4 x {GPU_POWER_MEASURED_W} W + {NODE_OVERHEAD_KW} kW = {mid:,.0f} MWh IT, "
          f"{mid * PUE[0]:,.0f}-{mid * PUE[1]:,.0f} MWh with PUE {PUE[0]}-{PUE[1]}")
    print(f"- upper: nodes at HPL power {NODE_HPL_KW:.2f} kW = {hi:,.0f} MWh IT, "
          f"{hi * PUE[0]:,.0f}-{hi * PUE[1]:,.0f} MWh with PUE")


if __name__ == "__main__":
    main()
