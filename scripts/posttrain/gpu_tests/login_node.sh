#!/bin/bash
# Run scripts/posttrain/gpu_tests/run_gpu_tests.sh on an MN5 login node's own 4 H100s (alogin1 / alogin2), inside
# the training image, detached from the ssh session -- no Slurm job. The login nodes kill any process after 300 s
# of CPU time (hard RLIMIT_CPU, per process), so only the short tiny-model suites fit (refit; rl / sft pieces may
# be killed); the full run is the acc_interactive job (posttrain_gpu_tests_mn5).
#
#   bash scripts/posttrain/gpu_tests/login_node.sh <workdir> <suites>      (from the snapshot root)
#   -> <workdir>/login_run.log, <workdir>/results.txt
# Shared GPUs: GPU_TESTS_ALLOW_BUSY=1 skips the all-GPUs-idle check (the caller holds flock locks on the GPUs it
# uses, e.g. RL_TRAIN_GPUS=2,3 RL_SERVER_GPUS=3 RL_SERVER_DP=1); GPU_TESTS_FOREGROUND=1 runs attached, so a
# wrapping flock holds its locks until the tests end.
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?login_node.sh <workdir> <suites>}
SUITES=${2:-refit}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
mkdir -p "$WORK"
[ "${GPU_TESTS_ALLOW_BUSY:-0}" = 1 ] || { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q . \
  && { echo "GPUs busy on $(hostname), not starting"; exit 1; }; }
module load singularity/4.1.5 > /dev/null 2>&1
export HF_HOME=$HYB/cache/hf TRITON_CACHE_DIR=$HYB/cache/triton TORCHINDUCTOR_CACHE_DIR=$HYB/cache/inductor
export TRITON_LIBCUDA_PATH=/.singularity.d/libs HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CXX=g++-13 CC=gcc-13 OMP_NUM_THREADS=8 TORCHINDUCTOR_COMPILE_THREADS=1 NCCL_DEBUG=WARN WANDB_MODE=offline
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 NVIDIA_PYTORCH_VERSION=25.12
unset CUDA_DEVICE_MAX_CONNECTIONS  # Megatron-FSDP refuses 1
export TINY_MOE_DISPATCHER=${TINY_MOE_DISPATCHER:-alltoall}  # MoonEP's NVLink buffer: not supported on login nodes
export PYTHONPATH=.:submodules/Megatron-LM:flash-linear-attention:submodules/cute_kernels:$HYB/retention:$HYB/pylibs_ep:$HYB/pylibs_rl
# the image's environment script resets PYTHONPATH (and friends): pass them explicitly, as the autoexp launcher does
ENVS=()
for v in PYTHONPATH HF_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TRITON_LIBCUDA_PATH HF_HUB_OFFLINE HF_DATASETS_OFFLINE \
         TRANSFORMERS_OFFLINE CXX CC OMP_NUM_THREADS TORCHINDUCTOR_COMPILE_THREADS NCCL_DEBUG WANDB_MODE NCCL_IB_DISABLE \
         NCCL_NVLS_ENABLE NVIDIA_PYTORCH_VERSION REFIT_VARIANTS TINY_MOE_DISPATCHER RL_MODES RL_TRAIN_GPUS \
         RL_SERVER_GPUS RL_SERVER_DP RLVAL_SUITES RLVAL_FAILOVER_GPUS RLVAL_ROBUST_PUSH RLVAL_ASYNC_ITERS RLVAL_WEB_STORE \
         REFIT_MTP_EXPORT REFIT_MTP_K REFIT_MTP_SERVER_GPU REFIT_MTP_CHECK_GPU REFIT_MTP_FRESH_GPU REFIT_MTP_GPU_MEM; do
  [ -n "${!v-}" ] && ENVS+=(--env "$v=${!v}")
done
RUN=(singularity exec "${ENVS[@]}" --nv --bind /gpfs "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif"
     bash scripts/posttrain/gpu_tests/run_gpu_tests.sh "$WORK" "$SUITES")
if [ "${GPU_TESTS_FOREGROUND:-0}" = 1 ]; then
  "${RUN[@]}" > "$WORK/login_run.log" 2>&1 < /dev/null
  exit $?
fi
setsid nohup "${RUN[@]}" > "$WORK/login_run.log" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), log $WORK/login_run.log"
