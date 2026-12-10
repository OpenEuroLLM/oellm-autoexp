#!/bin/bash
# Chat evals of one model on one node: start serve_vllm.sh, wait for /health, run chat_eval.py for each profile,
# stop the server. Cluster-agnostic; the cluster's vLLM env must be sourced first (INFER_PY, PYTHONPATH):
#   JUPITER: source scripts/posttrain/evals/jupiter_vllm_env.sh   (jupiter_chat_eval.sbatch does this)
#   MN5:     source scripts/korbi/vllm/setup_vllm_uv.sh           (inside the training image)
#
#   chat_eval_node.sh MODEL_PATH KIND(ref|oellm) LABEL OUT_ROOT DATA_DIR PROFILE[,PROFILE...] [chat_eval.py args...]
# Results: OUT_ROOT/LABEL/PROFILE/ (resumable: rerunning skips finished items). Server settings via the env of
# serve_vllm.sh (VLLM_TP / VLLM_DP / VLLM_MAX_MODEL_LEN ...). Extra env: CHAT_EVAL_PORT [18100],
# CHAT_EVAL_LOAD_TIMEOUT [2700], CHAT_EVAL_SERVE_ARGS (extra vllm serve args, e.g. --enforce-eager), CHAT_EVAL_TEMPLATE (template file; default: ours for KIND=oellm, the tokenizer's
# otherwise), CHAT_EVAL_CONCURRENCY [256].
set -uo pipefail
MODEL=${1:?MODEL_PATH}; KIND=${2:?ref|oellm}; LABEL=${3:?LABEL}; OUT_ROOT=${4:?OUT_ROOT}; DATA=${5:?DATA_DIR}
PROFILES=${6:?PROFILE[,PROFILE]}
shift 6
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
source "$REPO/scripts/posttrain/evals/serve_vllm.sh"
PORT=${CHAT_EVAL_PORT:-18100}
mkdir -p "$OUT_ROOT/$LABEL"
SLOG=$OUT_ROOT/$LABEL/server_${SLURM_JOB_ID:-local}.log
TEMPLATE=${CHAT_EVAL_TEMPLATE:-}
[ -z "$TEMPLATE" ] && [ "$KIND" = oellm ] && TEMPLATE=$REPO/oellm_autoexp/hf_export/chat_template_oellm.jinja
t0=$SECONDS
# shellcheck disable=SC2086  # CHAT_EVAL_SERVE_ARGS: extra vllm serve args, word-split on purpose
bash "$REPO/scripts/posttrain/evals/serve_vllm.sh" "$MODEL" "$PORT" "$KIND" ${CHAT_EVAL_SERVE_ARGS:-} > "$SLOG" 2>&1 &
SPID=$!
trap 'kill $SPID 2>/dev/null; wait $SPID 2>/dev/null' EXIT
if ! wait_health "http://127.0.0.1:$PORT" "${CHAT_EVAL_LOAD_TIMEOUT:-2700}" "$SPID"; then
  tail -80 "$SLOG"; exit 1
fi
echo "[chat_eval_node] $LABEL server up after $((SECONDS - t0)) s"
rc=0
WS=${TMPDIR:-/tmp}/chatevals_ws_$$
mkdir -p "$WS"
for prof in ${PROFILES//,/ }; do
  echo "[chat_eval_node] $LABEL profile $prof start $(date +%T)"
  "$INFER_PY" "$REPO/scripts/posttrain/evals/chat_eval.py" --base-url "http://127.0.0.1:$PORT/v1" \
    --tokenizer "$MODEL" ${TEMPLATE:+--chat-template "$TEMPLATE"} --profile "$prof" --data-dir "$DATA" \
    --out "$OUT_ROOT/$LABEL/$prof" --label "$LABEL" --workspace-root "$WS" \
    --concurrency "${CHAT_EVAL_CONCURRENCY:-256}" "$@" || rc=1
  echo "[chat_eval_node] $LABEL profile $prof end $(date +%T) rc=$rc"
done
rm -rf "$WS"
exit $rc
