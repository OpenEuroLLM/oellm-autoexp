#!/bin/bash
# Prefix-caching regression test of oellm_ambitious on an MN5 login node's H100 (alogin2), detached, under the
# per-GPU flock (login_run.sh). A tiny fp32 export with every stateful layer kind (attention, kvshare, CKDA, Engram,
# MoE with dense routing), IEEE fp32 Triton dots, eager. GRPO groups (n = 8 separate requests, then resent) and
# 6-turn episodes (next prompt = prompt + output + tool result, teacher-forced) under each cache config must match
# a no-cache run to fp32 noise; the negative controls (CKDA / Engram state dropped on a hit) must be detected.
# The CKDA decays of the export are set ~0 (--long-memory) so a stale recurrent state shows.
#
#   bash scripts/posttrain/infer/login_pcache_check.sh <workdir> [gpu] [configs]     (from the snapshot root)
#     configs: default,dense,spec,dense+spec (default; see prefix_ckpt_check.py)
#   -> <workdir>/pcache.log: PCACHE lines, last line "PCACHE PASS|FAIL", then "login_run exit <rc>"
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?login_pcache_check.sh <workdir> [gpu] [configs]}
mkdir -p "$WORK"
RUN_ENV="TRITON_F32_DEFAULT=ieee ${RUN_ENV:-}" bash scripts/posttrain/infer/login_run.sh "$WORK/pcache.log" "${2:-2}" \
  scripts/posttrain/infer/prefix_ckpt_check.py check --variant mix --work "$WORK" \
  --configs "${3:-default,dense,spec,dense+spec}" --corrupt ckda,engram --long-memory
