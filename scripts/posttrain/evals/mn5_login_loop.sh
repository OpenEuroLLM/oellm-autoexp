#!/bin/bash
# Chat evals on one MN5 login-node GPU (alogin2, no Slurm) despite the 300 s CPU rlimit per process: run
# mn5_login_smoke.sh (server + chat_eval.py) again and again, one task at a time, until each task's
# <WORK>/<model>/<PROFILE>/<task>/COMPLETE exists. Use --chunk-tokens (resumable segments) so a killed server loses
# one segment per sample, not the samples; one task per round keeps re-grading of finished tasks out of the budget.
#   bash scripts/posttrain/evals/mn5_login_loop.sh MAX_ROUNDS GPU MODEL_PATH KIND WORKDIR PROFILE TASKS [chat_eval args...]
# e.g. ... 40 3 /gpfs/projects/ehpc533/models/Qwen3-1.7B ref $WORK nothink math500,ifeval --chunk-tokens 4096
# MAX_ROUNDS is per task. Env as in mn5_login_smoke.sh (VLLM_GPU_MEM, VLLM_MAX_MODEL_LEN, CHAT_EVAL_SERVE_ARGS,
# CHAT_EVAL_CONCURRENCY). The login GPUs are also used by processes that do not take the flock: before every round
# the loop waits (without spending a round) until the GPU has VLLM_GPU_MEM of its memory free (LOGIN_LOOP_WAIT_FREE=0
# turns that off; LOGIN_LOOP_WAIT_MAX seconds per round, default 12 h; two checks 10 s apart).
set -uo pipefail
ROUNDS=${1:?MAX_ROUNDS}; GPU=${2:?GPU}; MODEL=${3:?MODEL}; KIND=${4:?KIND}; WORK=${5:?WORKDIR}; PROFILE=${6:?PROFILE}
TASKS=${7:?TASKS (comma list)}
shift 7
HERE=$(cd "$(dirname "$0")" && pwd)
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
# hold the GPU lock across all rounds and tasks (re-acquiring it per round lets other users take the GPU in the
# gaps); LOGIN_LOOP_PER_ROUND_LOCK=1 restores the per-round lock
if [ "${LOGIN_LOOP_PER_ROUND_LOCK:-0}" != 1 ] && [ "${LOGIN_GPU_LOCK_HELD:-0}" != 1 ]; then
  export LOGIN_GPU_LOCK_HELD=1
  exec flock "$LOCKS/gpu$GPU.lock" bash "$0" "$ROUNDS" "$GPU" "$MODEL" "$KIND" "$WORK" "$PROFILE" "$TASKS" "$@"
fi
OUT=$WORK/$(basename "$MODEL")/$PROFILE
wait_free() {  # until GPU $GPU has >= VLLM_GPU_MEM (fraction) of its memory free, twice in a row
  [ "${LOGIN_LOOP_WAIT_FREE:-1}" = 1 ] || return 0
  local t0=$SECONDS ok=0 line used total
  while [ $((SECONDS - t0)) -lt "${LOGIN_LOOP_WAIT_MAX:-43200}" ]; do
    line=$(nvidia-smi -i "$GPU" --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null)
    used=${line%%,*}; total=${line##*, }
    if [ -n "$total" ] && awk -v u="$used" -v t="$total" -v f="${VLLM_GPU_MEM:-0.30}" 'BEGIN{exit !((t-u)/t >= f+0.02)}'; then
      ok=$((ok + 1)); [ $ok -ge 2 ] && return 0
    else
      [ $ok = 0 ] && [ $(((SECONDS - t0) % 1800)) -lt 60 ] && echo "[login_loop] waiting for GPU $GPU memory: used $used / $total MiB $(date +%T)"
      ok=0
    fi
    if [ $ok = 1 ]; then sleep 10; else sleep 60; fi
  done
  return 0
}
rc=0
for task in ${TASKS//,/ }; do
  for ((r = 1; r <= ROUNDS; r++)); do
    [ -f "$OUT/$task/COMPLETE" ] && break
    wait_free
    echo "[login_loop] $task round $r/$ROUNDS $(date +%T)"
    bash "$HERE/mn5_login_smoke.sh" "$GPU" "$MODEL" "$KIND" "$WORK" "$PROFILE" --tasks "$task" "$@"
    echo "[login_loop] $task round $r rc=$? $(date +%T)"
    sleep 5
  done
  if [ -f "$OUT/$task/COMPLETE" ]; then echo "[login_loop] $task complete"; else echo "[login_loop] $task NOT complete" >&2; rc=1; fi
done
exit $rc
