#!/bin/bash
#SBATCH --account=project_465002530 --partition=dev-g --nodes=1 --gpus-per-node=8 --ntasks=1 --cpus-per-task=56 --mem=0 --time=03:00:00 --job-name=pk_dprobe -o /scratch/project_465002530/poppelko_serve/logs/dprobe_%j.out
# DSpark diagnostic on one LUMI-G node: start serve_lumi.sh ds41, sample host memory, then run soak.py.
# Default arm is the config that OOM-killed jobs 24619188/24620495 (48 draft CUDA graphs) plus
# --release-weight-page-cache, to test whether dropping the checkpoint page cache removes the
# host OOM during DSpark graph capture.
#   DSPARK  speculative-config JSON (default: k=5, probabilistic/block, adaptive verification on)
#   EXTRA   extra vllm args (default --release-weight-page-cache; set EXTRA=--compilation-config ... to limit graphs)
#   UTIL / MAXSEQS / MAXBT / LOAD_STRATEGY / VLLM_SAFETENSORS_PREFETCH_WINDOW: serve_lumi.sh knobs
#   WAIT_S  seconds to wait for /v1/models (default 5400); SOAK_N / SOAK_S soak concurrency and duration
set -uo pipefail
B=/scratch/project_465002530/poppelko_serve
W=$B/logs/dprobe_${SLURM_JOB_ID:-local}
mkdir -p "$W"
DSPARK=${DSPARK:-'{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'}
RELEASE_PC=${RELEASE_PC:-1}
SOAK_N=${SOAK_N:-64}
SOAK_S=${SOAK_S:-1200}
WAIT_S=${WAIT_S:-5400}
# Optional capture grid JSON (no commas in the env var: read from a file)
CUDAGRAPH_JSON=""
if [ -n "${CUDAGRAPH_JSON_FILE:-}" ] && [ -r "$CUDAGRAPH_JSON_FILE" ]; then
  CUDAGRAPH_JSON=$(tr -d '\n' < "$CUDAGRAPH_JSON_FILE")
fi
export MAXSEQS=${MAXSEQS:-128} UTIL=${UTIL:-0.85} MAXBT=${MAXBT:-1024} SQFS=${SQFS:-1} EAGER=${EAGER:-0}
export VLLM_SAFETENSORS_PREFETCH_WINDOW=${VLLM_SAFETENSORS_PREFETCH_WINDOW:-2}
export VLLM_ENABLE_CUDAGRAPH_GC=${VLLM_ENABLE_CUDAGRAPH_GC:-0}
echo "probe $SLURM_JOB_ID node $(hostname) $(date -Is)"
echo "UTIL=$UTIL MAXSEQS=$MAXSEQS MAXBT=$MAXBT EAGER=$EAGER window=${VLLM_SAFETENSORS_PREFETCH_WINDOW:-unset} gc=${VLLM_ENABLE_CUDAGRAPH_GC} release_pc=$RELEASE_PC cudagraph='${CUDAGRAPH_JSON:-default}' soak=${SOAK_N}x${SOAK_S}s"

memlog() {
  while true; do
    echo "== $(date +%s) $(date -Is)"
    awk '/^(MemTotal|MemFree|MemAvailable|Cached|Shmem|SReclaimable|SUnreclaim|CommitLimit|Committed_AS):/{printf "%s %s %s; ", $1,$2,$3}' /proc/meminfo; echo
    for f in /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory/memory.usage_in_bytes; do
      [ -r "$f" ] && echo "cgroup $(cat "$f") ($f)"
    done
    ps -eo pid,rss,cmd --sort=-rss | awk 'NR==1 || $2 > 500000' | cut -c1-160 | head -14
    p=$(pgrep -f 'VLLM::Worker_TP0_EP0' | head -1)
    if [ -n "$p" ] && [ -r "/proc/$p/smaps_rollup" ]; then
      echo "tp0_smaps: $(awk '/^(Rss|Pss|Pss_Anon|Pss_File|Pss_Shmem|Anonymous|Locked|Private_Dirty|Shared_Dirty|Private_Hugetlb|Shared_Hugetlb):/{printf "%s %s kB; ", $1, $2}' /proc/$p/smaps_rollup)"
    fi
    sleep 15
  done
}
memlog >> "$W/mem.log" 2>&1 &
MON=$!
cleanup() {
  kill "$MON" 2>/dev/null || true
  pkill -TERM -u "$USER" -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
  sleep 8
  pkill -KILL -u "$USER" -f "VLLM::" 2>/dev/null || true
  pkill -KILL -u "$USER" -f "vllm.entrypoints.cli.main serve" 2>/dev/null || true
}
trap cleanup EXIT

ARGS=(--speculative-config "$DSPARK")
[ "$RELEASE_PC" = 1 ] && ARGS+=(--release-weight-page-cache)
[ -n "$CUDAGRAPH_JSON" ] && ARGS+=(--compilation-config "$CUDAGRAPH_JSON")
echo "starting server $(date -Is)"
setsid bash "$B/serve_lumi.sh" ds41 "${ARGS[@]}" > "$W/server.out" 2>&1 &
SRV=$!
t0=$(date +%s)
while ! curl -s -m 5 localhost:8400/v1/models >/dev/null; do
  sleep 15
  if ! kill -0 "$SRV" 2>/dev/null; then
    echo "server exited before ready after $(( $(date +%s) - t0 )) s $(date -Is)"; exit 1
  fi
  if [ $(( $(date +%s) - t0 )) -gt "$WAIT_S" ]; then
    echo "server not up after ${WAIT_S}s $(date -Is)"; exit 2
  fi
done
echo "server UP after $(( $(date +%s) - t0 )) s $(date -Is)"
"$B/env/gen/bin/python" "$B/soak.py" --url http://localhost:8400 --which ds41 --n "$SOAK_N" --secs "$SOAK_S" > "$W/soak.out" 2>&1
echo "soak rc=$? $(date -Is)"
cat "$W/soak.out"
kill -0 "$SRV" 2>/dev/null && echo "server alive after soak" || echo "server exited during soak"
tail -3 "$W/server.out"
