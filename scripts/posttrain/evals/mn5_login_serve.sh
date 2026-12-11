#!/bin/bash
# A vLLM server on one MN5 login-node GPU (alogin2, no Slurm) that is restarted whenever the 300 s CPU rlimit kills
# it, until DEADLINE_MIN minutes have passed. For judge servers (clients with retries + a cache ride over the
# restarts) and other short tests; reach it from the workstation with an ssh tunnel:
#   ssh -N -L PORT:alogin2:PORT marenostrum_new
#   bash scripts/posttrain/evals/mn5_login_serve.sh GPU MODEL_PATH PORT DEADLINE_MIN [ref|oellm] [vllm serve args...]
# Holds the GPU's flock of the shared lock dir for the whole time. Env: VLLM_GPU_MEM [0.85], VLLM_MAX_MODEL_LEN
# [32768], VLLM_SERVE_ARGS [FULL_DECODE_ONLY CUDA graphs without torch.compile].
set -uo pipefail
cd "${OELLM_REPO:-$(dirname "$0")/../../..}"  # OELLM_REPO: a synced snapshot when this file is a copy
GPU=${1:?GPU}; MODEL=${2:?MODEL}; PORT=${3:?PORT}; DEADLINE_MIN=${4:?DEADLINE_MIN}; KIND=${5:-ref}
shift 4; [ $# -gt 0 ] && shift
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$GPU VLLM_DP=1 VLLM_TP=1 VLLM_GPU_MEM=${VLLM_GPU_MEM:-0.85}
export VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-32768} TRITON_LIBCUDA_PATH=/.singularity.d/libs CC=gcc-13 CXX=g++-13
export VLLM_SERVE_ARGS=${VLLM_SERVE_ARGS:---compilation-config={\"mode\":0,\"cudagraph_mode\":\"FULL_DECODE_ONLY\"}}
export END=$(( $(date +%s) + DEADLINE_MIN * 60 ))
# SINGULARITYENV_* (not --env, which splits values at commas: the compilation-config JSON has commas)
for v in CUDA_VISIBLE_DEVICES VLLM_DP VLLM_TP VLLM_GPU_MEM VLLM_MAX_MODEL_LEN TRITON_LIBCUDA_PATH CC CXX VLLM_SERVE_ARGS END; do
  export "SINGULARITYENV_$v=${!v}"
done
exec flock "$LOCKS/gpu$GPU.lock" singularity exec --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash -c '
  source scripts/korbi/vllm/setup_vllm_uv.sh
  n=0
  while [ "$(date +%s)" -lt "$END" ]; do
    n=$((n + 1)); echo "[login_serve] start $n $(date +%T)"
    # shellcheck disable=SC2086
    timeout $((END - $(date +%s))) bash scripts/posttrain/evals/serve_vllm.sh "$0" "$1" "$2" $VLLM_SERVE_ARGS "${@:3}"
    echo "[login_serve] server $n exited rc=$? $(date +%T)"; sleep 3
  done' "$MODEL" "$PORT" "$KIND" "$@"
