#!/bin/bash
# Chat evals on one MN5 login-node GPU (alogin2, no Slurm) despite the 300 s CPU rlimit per process: run
# mn5_login_smoke.sh (server + chat_eval.py) again and again until <WORK>/<model>/<PROFILE>/COMPLETE exists. Use
# --chunk-tokens (resumable segments) so a killed server loses one segment per sample, not the samples.
#   bash scripts/posttrain/evals/mn5_login_loop.sh MAX_ROUNDS GPU MODEL_PATH KIND WORKDIR PROFILE [chat_eval args...]
# e.g. ... 40 3 /gpfs/projects/ehpc533/models/Qwen3-1.7B ref $WORK nothink --chunk-tokens 2048 --tasks math500
# Env as in mn5_login_smoke.sh (VLLM_GPU_MEM, VLLM_MAX_MODEL_LEN, CHAT_EVAL_SERVE_ARGS, CHAT_EVAL_CONCURRENCY).
set -uo pipefail
ROUNDS=${1:?MAX_ROUNDS}; GPU=${2:?GPU}; MODEL=${3:?MODEL}; KIND=${4:?KIND}; WORK=${5:?WORKDIR}; PROFILE=${6:?PROFILE}
shift 6
HERE=$(cd "$(dirname "$0")" && pwd)
DONE=$WORK/$(basename "$MODEL")/$PROFILE/COMPLETE
for ((r = 1; r <= ROUNDS; r++)); do
  [ -f "$DONE" ] && { echo "[login_loop] complete after $((r - 1)) rounds"; exit 0; }
  echo "[login_loop] round $r/$ROUNDS $(date +%T)"
  bash "$HERE/mn5_login_smoke.sh" "$GPU" "$MODEL" "$KIND" "$WORK" "$PROFILE" "$@"
  echo "[login_loop] round $r rc=$? $(date +%T)"
  sleep 5
done
[ -f "$DONE" ] && exit 0
echo "[login_loop] not complete after $ROUNDS rounds" >&2; exit 1
