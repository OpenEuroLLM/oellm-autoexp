#!/bin/bash
# Run one command with the vLLM runtime ($INFER_PY) inside the training image on an MN5 login node's own GPUs,
# detached, holding the per-GPU flocks (other agents share the login GPUs). The model switches default to
# vllm_server.sh's (the RL rollout server); override them in the environment of this script via RUN_ENV.
#
#   RUN_ENV="OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1" bash scripts/posttrain/infer/login_run.sh <log> <gpus> \
#       scripts/posttrain/infer/profile_decode.py --model <slice> --mode timing      (from the snapshot root)
#   -> <log> (ends with "login_run exit <rc>")
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=${1:?login_run.sh <log> <gpus> <python script> [args]}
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
export OELLM_MHC_IMPL=triton OELLM_LOCAL_EXPERT_LOAD=1 OELLM_ENGRAM_DECODE_IMPL=batched OELLM_FUSION_IMPL=triton
export OELLM_ENGRAM_TABLES=uva OELLM_DECODE_KERNELS=triton VLLM_LOGGING_LEVEL=WARNING VLLM_USE_FLASHINFER_SAMPLER=0
${RUN_ENV:+export $RUN_ENV}
export CUDA_VISIBLE_DEVICES=$GPUS
"\$INFER_PY" $*
echo "login_run exit \$?"
EOF
LOCKARGS=()
for g in ${GPUS//,/ }; do LOCKARGS+=(flock "$LOCKS/gpu$g.lock"); done
setsid nohup "${LOCKARGS[@]}" singularity exec --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
  --env TRITON_CACHE_DIR=$HYB/cache/triton --env TRITON_LIBCUDA_PATH=/.singularity.d/libs --env CC=gcc-13 \
  --env CXX=g++-13 --env OMP_NUM_THREADS=8 --env NCCL_IB_DISABLE=1 --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$INNER" > "$LOG" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), log $LOG"
