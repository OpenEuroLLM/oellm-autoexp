#!/bin/bash
# sbatch wrapper for s3_grpo.sh on MN5's interactive GPU node (qos acc_interactive: 1 job per user, 2 h; 40 CPUs +
# 2 GPUs is what the QOS accepts). From the snapshot root:
#   sbatch -p accinteractive -q acc_interactive -A ehpc533 -N1 -c 40 --gres=gpu:2 -t 01:58:00 \
#     -o <workdir>/job_%j.log scripts/posttrain/rl/signal/s3_grpo_job.sh <workdir> [arm]
# --cleanenv: the submit shell's BASH_ENV (Lmod init under /apps) made the container's bash fail with an I/O error
# and lose PATH on the interactive node (job 50019586: dirname / seq / curl not found); HOME is set inside s3_grpo.sh.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
module load singularity/4.1.5 > /dev/null 2>&1
mkdir -p "$1"
ENVS=()
for v in ITERS TASKS LR PROMPTS GBS VLLM_MEM REPLAY EXTRA_ARGS SAVE_EVERY; do [ -n "${!v-}" ] && ENVS+=(--env "$v=${!v}"); done
export HF_HOME=$HYB/cache/hf TRITON_CACHE_DIR=$HYB/cache/triton TORCHINDUCTOR_CACHE_DIR=$HYB/cache/inductor
singularity exec "${ENVS[@]}" --env GPUS=0,1 --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env HF_HOME=$HF_HOME \
  --env TRITON_CACHE_DIR=$TRITON_CACHE_DIR --env TORCHINDUCTOR_CACHE_DIR=$TORCHINDUCTOR_CACHE_DIR \
  --env TRITON_LIBCUDA_PATH=/.singularity.d/libs --env CXX=g++-13 --env CC=gcc-13 --env OMP_NUM_THREADS=8 \
  --env NVIDIA_PYTORCH_VERSION=25.12 --cleanenv --no-home --nv --bind /gpfs "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" \
  bash scripts/posttrain/rl/signal/s3_grpo.sh "$@"
