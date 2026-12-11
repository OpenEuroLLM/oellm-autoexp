#!/bin/bash
# Short chat-eval plumbing check on one MN5 login-node GPU (alogin2; no Slurm). Every login process is SIGKILLed after
# 300 s CPU, so: a tiny model, eager mode, the smoke profile. Holds the per-GPU flock of the shared GPU-test lock dir.
#   bash scripts/posttrain/evals/mn5_login_smoke.sh GPU MODEL_PATH KIND WORKDIR [PROFILE] [chat_eval args...]
# e.g. ... 3 /gpfs/projects/ehpc533/models/Qwen3-0.6B ref /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/chat_evals/login
set -uo pipefail
cd "${OELLM_REPO:-$(dirname "$0")/../../..}"
GPU=${1:?GPU}; MODEL=${2:?MODEL}; KIND=${3:?KIND}; WORK=${4:?WORKDIR}; PROFILE=${5:-smoke}
shift 4; [ $# -gt 0 ] && shift
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$WORK" "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$GPU VLLM_DP=1 VLLM_TP=1 VLLM_GPU_MEM=${VLLM_GPU_MEM:-0.30}
export VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-16384} CHAT_EVAL_SERVE_ARGS=${CHAT_EVAL_SERVE_ARGS:---enforce-eager}
export CHAT_EVAL_CONCURRENCY=${CHAT_EVAL_CONCURRENCY:-64} TRITON_LIBCUDA_PATH=/.singularity.d/libs CC=gcc-13 CXX=g++-13
# SINGULARITYENV_* (singularity --env splits values at commas, e.g. a --compilation-config JSON)
for v in CUDA_VISIBLE_DEVICES VLLM_DP VLLM_TP VLLM_GPU_MEM VLLM_MAX_MODEL_LEN CHAT_EVAL_SERVE_ARGS CHAT_EVAL_CONCURRENCY \
         TRITON_LIBCUDA_PATH CC CXX; do export "SINGULARITYENV_$v=${!v}"; done
LOCK=(flock "$LOCKS/gpu$GPU.lock")
[ "${LOGIN_GPU_LOCK_HELD:-0}" = 1 ] && LOCK=()  # the caller (mn5_login_loop.sh) holds it
exec "${LOCK[@]}" singularity exec --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash -c \
  'source scripts/korbi/vllm/setup_vllm_uv.sh && exec bash scripts/posttrain/evals/chat_eval_node.sh "$@"' _ \
  "$MODEL" "$KIND" "$(basename "$MODEL")" "$WORK" /gpfs/projects/ehpc533/users/korbip/data/chat_evals/chat_v1 \
  "$PROFILE" "$@"
