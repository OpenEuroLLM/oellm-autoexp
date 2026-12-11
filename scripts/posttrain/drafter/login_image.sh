#!/bin/bash
# Run one command inside the MN5 training image on a login node's own GPUs, detached, holding the per-GPU flocks
# (shared with other agents), with the Megatron env of gpu_tests/login_node.sh and the vLLM runtime ($INFER_PY).
#
#   bash scripts/posttrain/drafter/login_image.sh <log> <gpus> <command...>     (from the snapshot root;
#        LOGIN_IMAGE_ROOT=<snapshot root> when run from a copy)   -> <log> ends with "login_image exit <rc>"
set -uo pipefail
cd "${LOGIN_IMAGE_ROOT:-$(dirname "$0")/../../..}"
LOG=${1:?login_image.sh <log> <gpus> <command...>}
GPUS=${2:?gpus}
shift 2
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$(dirname "$LOG")" "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
INNER=$LOG.inner.sh
cat > "$INNER" <<EOF
set -uo pipefail
cd "$PWD"
source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
set +e
# Megatron (python3 of the image): the PYTHONPATH of gpu_tests/login_node.sh; vLLM: \$INFER_PY with its own path
export MEGATRON_PYTHONPATH=.:submodules/Megatron-LM:flash-linear-attention:submodules/cute_kernels:$HYB/retention:$HYB/pylibs_ep:$HYB/pylibs_rl
export VLLM_PYTHONPATH=\$PYTHONPATH PYTHONPATH=\$MEGATRON_PYTHONPATH
export CUDA_VISIBLE_DEVICES=$GPUS TINY_MOE_DISPATCHER=alltoall
unset CUDA_DEVICE_MAX_CONNECTIONS
$*
echo "login_image exit \$?"
EOF
LOCKARGS=()
for g in ${GPUS//,/ }; do LOCKARGS+=(flock "$LOCKS/gpu$g.lock"); done
setsid nohup "${LOCKARGS[@]}" singularity exec --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env HF_HOME=$HYB/cache/hf --env TRITON_CACHE_DIR=$HYB/cache/triton --env TORCHINDUCTOR_CACHE_DIR=$HYB/cache/inductor \
  --env TRITON_LIBCUDA_PATH=/.singularity.d/libs --env CC=gcc-13 --env CXX=g++-13 --env OMP_NUM_THREADS=8 \
  --env TORCHINDUCTOR_COMPILE_THREADS=1 --env NCCL_IB_DISABLE=1 --env NCCL_NVLS_ENABLE=0 --env WANDB_MODE=offline \
  --env NVIDIA_PYTORCH_VERSION=25.12 --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$INNER" > "$LOG" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), log $LOG"
