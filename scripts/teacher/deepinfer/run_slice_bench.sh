#!/bin/bash
# DeepSeek-V4.1-Flash real-weight slice on an MN5 login node (alogin2), inside the training image, with the teacher
# vLLM env (scripts/korbi/vllm/setup_vllm_teacher.sh, upstream vLLM 0.35.0), detached, under the per-GPU flock.
#   bash scripts/teacher/deepinfer/run_slice_bench.sh slice <log> <slice dir> [make_dsv41_slice.py args]
#   bash scripts/teacher/deepinfer/run_slice_bench.sh bench <log> <gpu> <slice dir> [bench_dsv41_slice.py args]
# BENCH_ENV="A=1 B=2" exports extra env into the run (e.g. VLLM_MOE_ROUTING_SIMULATION_STRATEGY=uniform_random).
# (run from a snapshot root; see docs/nucleus_hybrid_posttraining/deepinfer_hopper.md)
set -uo pipefail
cd "$(dirname "$0")/../../.."
MODE=${1:?slice|bench}; LOG=${2:?log}; shift 2
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
SRC=${DSV41_SRC:-/gpfs/projects/ehpc533/users/korbip/models/DeepSeek-V4.1-Flash-1017}
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$(dirname "$LOG")" "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
if [ "$MODE" = slice ]; then
  OUT=${1:?slice dir}; shift
  CMD="for i in 1 2 3 4 5 6 7 8 9 10; do \"\$TEACHER_PY\" scripts/teacher/deepinfer/make_dsv41_slice.py $SRC $OUT $* && grep -q 'SLICE COMPLETE' $LOG && break; done"
  LOCK=()
else
  GPU=${1:?gpu(s), e.g. 3 or 0,1,2,3}; OUT=${2:?slice dir}; shift 2
  CMD="CUDA_VISIBLE_DEVICES=$GPU \"\$TEACHER_PY\" scripts/teacher/deepinfer/bench_dsv41_slice.py --model $OUT $*"
  LOCK=()
  for g in ${GPU//,/ }; do LOCK+=(flock "$LOCKS/gpu$g.lock"); done
fi
cat > "$LOG.inner.sh" <<EOT
cd "$PWD"
source scripts/korbi/vllm/setup_vllm_teacher.sh || { echo "teacher env install failed"; exit 1; }
set +e
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
${BENCH_ENV:+export $BENCH_ENV}
$CMD
echo "run_slice_bench $MODE exit \$?"
EOT
setsid nohup "${LOCK[@]}" singularity exec --env TRITON_LIBCUDA_PATH=/.singularity.d/libs \
  --env CC=gcc-13 --env CXX=g++-13 --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$LOG.inner.sh" > "$LOG" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), log $LOG"
