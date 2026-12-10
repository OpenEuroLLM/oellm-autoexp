#!/bin/bash
# Power sampling vs standard sampling with the 84B ambitious base export on ONE MN5 node (4 H100), inside the
# training image (a pool run or an sbatch step; nothing here submits a job). Serves the export with
# scripts/posttrain/evals/serve_vllm.sh (kind oellm, DP4 x EP, prefix caching per POWER_PREFIX_CACHING) and
# runs power_sample_math.py against it; the result JSONL is resumable, so a timed-out run continues.
#
#   bash scripts/posttrain/sampling/run_power_84b.sh <export dir> <out dir>          (from the snapshot root)
#
# Env (defaults): POWER_DATA [<out>/MATH500.json]  POWER_N [100]  POWER_START [0]
#   POWER_METHODS [greedy,temp1:16,lowtemp:16,power:4]  POWER_ALPHA [4]  POWER_MAX_NEW [3072]  POWER_BLOCK [192]
#   POWER_MCMC [10]  POWER_CONCURRENCY [256]  POWER_TIME_LIMIT [seconds of client time, 1e9]
#   POWER_PREFIX_CACHING [off: the oellm_ambitious vLLM model has no hybrid prefix caching -- see
#   docs/nucleus_hybrid_posttraining/power_sampling.md; set "on" once the CKDA/Engram align-mode state is supported]
# Cost guide (docs): one power sample ~ 9-16x the tokens of one standard sample of the same length.
set -uo pipefail
cd "$(dirname "$0")/../../.."
EXPORT=${1:?run_power_84b.sh <export dir> <out dir>}
OUT=${2:?out dir}
mkdir -p "$OUT"
INFER_PY=$( (source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null; echo "$INFER_PY") )
export INFER_PY
source scripts/posttrain/evals/serve_vllm.sh  # wait_health
PORT=${POWER_PORT:-8430}
PC=--no-enable-prefix-caching
[ "${POWER_PREFIX_CACHING:-off}" = on ] && PC=--enable-prefix-caching
VLLM_SERVED_NAME=policy VLLM_MAX_MODEL_LEN=${POWER_MAX_LEN:-8192} VLLM_MAX_NUM_SEQS=${POWER_MAX_SEQS:-256} \
  bash scripts/posttrain/evals/serve_vllm.sh "$EXPORT" "$PORT" oellm --max-logprobs 25 $PC \
  > "$OUT/server.log" 2>&1 &
SPID=$!
trap 'pkill -TERM -P $SPID 2>/dev/null; kill $SPID 2>/dev/null' EXIT
wait_health "http://127.0.0.1:$PORT" 3600 "$SPID" || { tail -50 "$OUT/server.log"; exit 1; }
"$INFER_PY" scripts/posttrain/sampling/power_sample_math.py \
  --data "${POWER_DATA:-$OUT/MATH500.json}" --start "${POWER_START:-0}" --n "${POWER_N:-100}" \
  --base-url "http://127.0.0.1:$PORT/v1" --model policy --tokenizer "$EXPORT" \
  --methods "${POWER_METHODS:-greedy,temp1:16,lowtemp:16,power:4}" --alpha "${POWER_ALPHA:-4}" \
  --max-new-tokens "${POWER_MAX_NEW:-3072}" --block-size "${POWER_BLOCK:-192}" --n-mcmc "${POWER_MCMC:-10}" \
  --concurrency "${POWER_CONCURRENCY:-256}" --time-limit "${POWER_TIME_LIMIT:-1000000000}" --save-text \
  --out "$OUT/results.jsonl" 2>&1 | tee -a "$OUT/client.log"
"$INFER_PY" scripts/posttrain/sampling/summarize_power_math.py "$OUT/results.jsonl" | tee "$OUT/summary.txt"
