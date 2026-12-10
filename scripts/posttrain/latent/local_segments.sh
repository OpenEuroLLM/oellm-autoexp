#!/bin/bash
# Train one run on a shared single local GPU in segments: each segment holds the GPU flock for at most
# SEGMENT seconds of training (train.py / atf_train.py save and exit 0 at --time-budget), then releases it so
# other users of the GPU get a turn, and the next segment resumes from <out>/ckpt/last.pt. Stops at <out>/DONE.
#
#   LOCK=<flock file> bash scripts/posttrain/latent/local_segments.sh <out> <module: train|atf_train> <args...>
set -uo pipefail
cd "$(dirname "$0")/../../.."
OUT=${1:?out}; MOD=${2:?module}; shift 2
LOCK=${LOCK:?LOCK=<flock file>}
SEGMENT=${SEGMENT:-1500}
mkdir -p "$OUT"
for i in $(seq 1 ${MAX_SEGMENTS:-40}); do
  [ -f "$OUT/DONE" ] && { echo "DONE after $((i - 1)) segments"; exit 0; }
  echo "segment $i $(date -Is)" >> "$OUT/segments.log"
  flock "$LOCK" python -m "oellm_autoexp.latent.$MOD" --out "$OUT" --time-budget "$SEGMENT" "$@" >> "$OUT/train.log" 2>&1
  rc=$?
  [ $rc -ne 0 ] && { echo "segment $i failed rc=$rc" | tee -a "$OUT/segments.log"; exit $rc; }
  sleep 20
done
