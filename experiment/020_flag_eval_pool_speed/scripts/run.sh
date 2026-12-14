#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
bench="$PWD/experiment/020_flag_eval_pool_speed/scripts/bench.py"
source scripts/korbi/vllm/setup_vllm_uv.sh
export PYTHONPATH="$PWD/submodules/oellm-eval:$PYTHONPATH:$OELLM_HYBRID_ENV/pylibs_oellm:$OELLM_HYBRID_ENV/oellm_mn5/oellm_mn5_stage/evalchemy"
export OELLM_MHC_IMPL=triton OELLM_FUSION_IMPL=triton OELLM_DECODE_KERNELS=triton
export OELLM_DECODE_KERNELS_OFF=mhc_split,mhc_coeffs OELLM_CKDA_SPLIT=1
export OELLM_MHC_WRITE4=1 OELLM_MHC_READ_WARPS=2 OELLM_ENGRAM_HASH_PREFILL=1
export OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1 OELLM_LOCAL_EXPERT_LOAD=1
export OELLM_ENGRAM_TABLES=uva OELLM_ENGRAM_LOOKUP=leader OELLM_ENGRAM_DECODE_IMPL=batched
export OELLM_DECODE_GRAPHS=0 OELLM_GRAPH_MAX_ROWS=256 OELLM_VLLM_CUDAGRAPH=full_decode OELLM_VLLM_ENFORCE_EAGER=0
export VLLM_MAX_STOP_STRINGS=64 VLLM_LOGGING_LEVEL=INFO
unset OELLM_GEN_CACHE
root=/gpfs/scratch/ehpc533/hybrid_nucleus
model="$root/hf_exports/ambitious_v4b_fork_bg_fp8_105000"
out="$root/flag_eval_speed_020/$(hostname)_$(date -u +%Y%m%dT%H%M%SZ)_${SLURM_STEP_ID:-local}"
mkdir -p "$out"
cp SYNC_STAMP "$out/"
echo "Benchmark results: $out"
status=0
run() {
    local mode=$1 arm=$2
    shift 2
    "$INFER_PY" "$bench" "$mode" "$arm" --model "$model" --out "$out" "$@" || status=1
}
export OELLM_MHC_COEFFS_ROWS_MIN=0
run score score768 --budget 768
run score score2048 --budget 2048
run score score8192 --budget 8192
export OELLM_MHC_COEFFS_ROWS_MIN=512
run score score8192_mhc --budget 8192
run decode decode_tp4_64 --world-size 1 --budget 32768
run decode decode_dp4_256 --world-size 4 --budget 8192
exit "$status"
