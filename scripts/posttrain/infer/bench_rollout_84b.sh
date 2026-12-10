#!/bin/bash
# 84B rollout-server benchmark (one MN5 node, 4 H100): speculative decoding and FP8 experts in the RL server
# layout (scripts/posttrain/rl/vllm_server.sh: DP4 x EP4, UVA Engram tables, the 012 fast-decode switches,
# FULL_DECODE_ONLY CUDA graphs). NOT run yet -- needs a compute node (see inference_speed.md, open items).
#
#   sbatch -A ehpc533 -q acc_ehpc -N 1 --gres=gpu:4 -c 80 -t 01:30:00 --wrap \
#     "module load singularity/4.1.5; singularity exec --nv --bind /gpfs $SIF \
#      bash scripts/posttrain/infer/bench_rollout_84b.sh <export> <outdir>"        (from a synced snapshot root)
#
# Arms (one server start each, ~4 min for the 84B with the GPFS prefetch):
#   base        no speculative decoding (bf16 experts: the current vllm_server.sh default)
#   fp8         OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1 (half the expert bytes)
#   fp8_ngram3  fp8 + ngram k=3 (prompt lookup 2..4; CPU proposer: turns async scheduling off)
#   fp8_ngramg3 fp8 + ngram_gpu k=3 (keeps async scheduling)
# Each arm: bench_client.py at concurrency 4,16,64,128 (= 1,4,16,32 requests per GPU), 1024 new tokens,
# temperature 1 (RL), then a greedy run of the same prompts for the identical-output check against `base`
# (kept running on port 8300 while the others start on 8301: not enough GPU memory for two 84B servers, so the
# check compares saved greedy outputs instead -- bench.json `greedy` of each arm).
# Env: ARMS (default "base fp8 fp8_ngram3 fp8_ngramg3"), LEVELS, MAX_TOKENS.
set -uo pipefail
cd "$(dirname "$0")/../../.."
EXPORT=${1:?bench_rollout_84b.sh <export> <outdir>}
OUT=${2:?outdir}
mkdir -p "$OUT"
ARMS=${ARMS:-base fp8 fp8_ngram3 fp8_ngramg3}
LEVELS=${LEVELS:-4,16,64,128}
MAX_TOKENS=${MAX_TOKENS:-1024}
PORT=8300
source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
GRAPHS='--compilation-config {"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"} --max-num-seqs 64'
for arm in $ARMS; do
  ENVS=(RL_VLLM_TRANSFER=oellm_disk)
  SPEC=""
  case $arm in
    fp8*) ENVS+=(OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1) ;;
  esac
  case $arm in
    *_ngram3) SPEC='--speculative-config {"method":"ngram","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}' ;;
    *_ngramg3) SPEC='--speculative-config {"method":"ngram_gpu","num_speculative_tokens":3,"prompt_lookup_min":2,"prompt_lookup_max":4}' ;;
  esac
  LOG=$OUT/server_$arm.log
  env "${ENVS[@]}" "RL_VLLM_EXTRA_ARGS=$GRAPHS $SPEC" RL_VLLM_MAX_MODEL_LEN=16384 \
    bash scripts/posttrain/rl/vllm_server.sh "$EXPORT" $PORT > "$LOG" 2>&1 &
  PID=$!
  for _ in $(seq 1 180); do
    curl -sf http://127.0.0.1:$PORT/health > /dev/null && break
    kill -0 $PID 2> /dev/null || break
    sleep 10
  done
  if curl -sf http://127.0.0.1:$PORT/health > /dev/null; then
    grep -E "KV cache memory|GPU KV cache size|Model loading took|peak activation" "$LOG" | head -8 > "$OUT/memory_$arm.txt"
    "$INFER_PY" scripts/posttrain/infer/bench_client.py --url http://127.0.0.1:$PORT --tokenizer "$EXPORT" \
      --levels "$LEVELS" --max-tokens "$MAX_TOKENS" --temperature 1.0 --out "$OUT/bench_$arm.json" \
      2>&1 | tee "$OUT/bench_$arm.txt"
    "$INFER_PY" scripts/posttrain/infer/bench_client.py --url http://127.0.0.1:$PORT --tokenizer "$EXPORT" \
      --levels 4 --max-tokens 256 --temperature 0.0 --out "$OUT/greedy_$arm.json" > /dev/null 2>&1
  else
    echo "server $arm did not start" | tee "$OUT/bench_$arm.txt"; tail -40 "$LOG"
  fi
  pkill -TERM -P $PID 2> /dev/null; kill $PID 2> /dev/null; wait $PID 2> /dev/null; sleep 15
done
echo "results: $OUT/bench_*.txt (per-request decode tok/s, aggregate tok/s, mean accepted length), memory_*.txt"
