#!/bin/bash
# The 84B Q4 degradation measurement (q4_eval_84b.py) on one of an MN5 login node's own H100s, detached:
# prep (tokens + the compact Engram tables), run (layer-streamed forward of all variants), report. Every
# python process stops itself at ~200 s CPU (the login nodes SIGKILL at 300 s) with exit 75, and this loop
# starts the next one; each process holds the GPU's flock only while it runs (other agents share the GPUs).
#
#   bash scripts/posttrain/quant/login_q4_eval.sh <work dir> <gpu> [export]      (from the snapshot root)
#   -> <work dir>/q4_eval.log, <work dir>/report.json
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?login_q4_eval.sh <work> <gpu> [export]}
GPU=${2:?gpu}
MODEL=${3:-/gpfs/scratch/ehpc533/hybrid_nucleus/hf_exports/ambitious_v4b_fork_bg_fp8_105000}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$WORK" "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
INNER=$WORK/inner.sh
cat > "$INNER" <<EOF
set -uo pipefail
cd "$PWD"
source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
${Q4_VARIANTS:+export Q4_VARIANTS=$Q4_VARIANTS}
export CUDA_VISIBLE_DEVICES=$GPU OELLM_MHC_IMPL=triton OELLM_FUSION_IMPL=triton PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"\$INFER_PY" scripts/posttrain/quant/q4_eval_84b.py "\$@" --work "$WORK"
EOF
run() {  # run <cmd> [--model ...]: repeat while the step asks to resume
  local rc=75 n=0
  while [ $rc = 75 ] && [ $n -lt 200 ]; do
    local lock=(flock "$LOCKS/gpu$GPU.lock")
    [ "$1" = run ] || lock=()  # prep / report: no GPU
    "${lock[@]}" singularity exec --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
      --env TRITON_CACHE_DIR=$HYB/cache/triton --env TRITON_LIBCUDA_PATH=/.singularity.d/libs --env CC=gcc-13 \
      --env CXX=g++-13 --env OMP_NUM_THREADS=4 --nv --bind /gpfs \
      "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$INNER" "$@" < /dev/null
    rc=$?; n=$((n + 1))
    echo "== $1 step $n exit $rc $(date -Is)"
  done
  return $rc
}
if [ "${Q4_LOOP:-0}" != 1 ]; then
  Q4_LOOP=1 setsid nohup bash "$0" "$WORK" "$GPU" "$MODEL" >> "$WORK/q4_eval.log" 2>&1 < /dev/null &
  echo "started on $(hostname), log $WORK/q4_eval.log"
  exit 0
fi
run prep --model "$MODEL" && run run --model "$MODEL" && run report
echo "q4_eval exit $?"
