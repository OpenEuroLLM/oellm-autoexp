#!/bin/bash
# Teacher vLLM env (scripts/korbi/vllm/setup_vllm_teacher.sh) install + one-GPU smoke test on an MN5 login node,
# inside the training image, detached, with the per-GPU flock.
#   bash scripts/posttrain/infer/teacher_smoke.sh <log> <gpu> <config dir> [teacher_smoke.py args]   (snapshot root)
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=${1:?log}; GPU=${2:?gpu}; MODEL=${3:?config dir}; shift 3
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$(dirname "$LOG")"
module load singularity/4.1.5 > /dev/null 2>&1
cat > "$LOG.inner.sh" <<EOT
cd "$PWD"
source scripts/korbi/vllm/setup_vllm_teacher.sh || { echo "teacher env install failed"; exit 1; }
set +e
echo "TEACHER_PY \$TEACHER_PY"
CUDA_VISIBLE_DEVICES=$GPU "\$TEACHER_PY" scripts/posttrain/infer/teacher_smoke.py --model $MODEL $*
echo "teacher_smoke exit \$?"
EOT
setsid nohup flock "$LOCKS/gpu$GPU.lock" singularity exec --env TRITON_LIBCUDA_PATH=/.singularity.d/libs \
  --env CC=gcc-13 --env CXX=g++-13 --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$LOG.inner.sh" > "$LOG" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), log $LOG"
