#!/bin/bash
# One OpenAI-compatible vLLM server for the chat evals (no reasoning / tool-call parser: the harness parses
# <think>...</think> and <tool_call>{json}</tool_call> itself). Cluster-agnostic: source the cluster's env first,
# which sets INFER_PY and PYTHONPATH:
#   JUPITER: source scripts/posttrain/evals/jupiter_vllm_env.sh
#   MN5:     source scripts/korbi/vllm/setup_vllm_uv.sh    (inside the training image)
#
#   serve_vllm.sh MODEL_PATH PORT [ref|oellm] [extra vllm serve args...]    # foreground; the caller backgrounds it
#   source serve_vllm.sh                                                    # only defines wait_health
#     wait_health http://127.0.0.1:PORT 1800 [server pid]                   # 0 once /health answers
#
# kind ref   (default): an upstream HF model (Qwen3 / Qwen3.5 ...); DP4 x EP over a node's 4 GPUs by default.
# kind oellm: an oellm_ambitious export: --trust-remote-code, the validated fast model-code switches (OELLM_*, the
#   defaults of scripts/evals/spec.py ModelCode), Engram tables in host memory (UVA), DP4 x EP by default (models
#   with the MoE post-activation bound need EP under TP, docs: memory vllm-oellm-ambitious-port), and our ChatML
#   template (oellm_autoexp/hf_export/chat_template_oellm.jinja) unless the export ships one.
# Settings (env, defaults in brackets):
#   VLLM_TP [1]  VLLM_DP [4]  VLLM_EP [1 when dp*tp > 1]  VLLM_MAX_MODEL_LEN [40960]
#   VLLM_GPU_MEM [0.85 oellm, 0.90 ref]  VLLM_MAX_NUM_SEQS [1024 oellm, 256 ref]  VLLM_SERVED_NAME [basename]
#   VLLM_COMPILATION [oellm: '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":1024}'; the
#   decode baseline of docs/nucleus_hybrid_posttraining/decode_baseline.md; "none" passes no --compilation-config]
#   VLLM_CHAT_TEMPLATE [see above]  VLLM_HOST [0.0.0.0]  VLLM_MAX_NUM_BATCHED_TOKENS [vLLM default]
wait_health() {
  local url=${1:?wait_health URL TIMEOUT [PID]} timeout=${2:-1800} pid=${3:-} t0=$SECONDS
  while (( SECONDS - t0 < timeout )); do
    curl -sf -m 5 "$url/health" >/dev/null 2>&1 && { echo "[wait_health] $url up after $((SECONDS - t0)) s"; return 0; }
    if [ -n "$pid" ] && ! kill -0 "$pid" 2>/dev/null; then
      echo "[wait_health] server pid $pid died after $((SECONDS - t0)) s" >&2; return 1
    fi
    sleep 5
  done
  echo "[wait_health] $url not up after $timeout s" >&2
  return 1
}
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then return 0; fi

set -uo pipefail
MODEL=${1:?serve_vllm.sh MODEL_PATH PORT [ref|oellm] [vllm args...]}
PORT=${2:?port}
KIND=${3:-ref}
shift 2; [ $# -gt 0 ] && shift
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
[ -n "${INFER_PY:-}" ] || { echo "[serve_vllm] INFER_PY unset: source the cluster's vLLM env first" >&2; exit 1; }
TP=${VLLM_TP:-1}
DP=${VLLM_DP:-4}
EP=${VLLM_EP:-$([ $((TP * DP)) -gt 1 ] && echo 1 || echo 0)}
ARGS=(--model "$MODEL" --served-model-name "${VLLM_SERVED_NAME:-$(basename "$MODEL")}"
      --host "${VLLM_HOST:-0.0.0.0}" --port "$PORT"
      --tensor-parallel-size "$TP" --data-parallel-size "$DP"
      --max-model-len "${VLLM_MAX_MODEL_LEN:-40960}")
[ "$EP" = 1 ] && ARGS+=(--enable-expert-parallel)
# explicit scheduler budget per engine (capeval: 8192 = per GPU at DP4; posttraining_improvement.md)
[ -n "${VLLM_MAX_NUM_BATCHED_TOKENS:-}" ] && ARGS+=(--max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS")
case $KIND in
  oellm)
    # validated fast settings (scripts/evals/spec.py ModelCode defaults; experiments 008 / 012, vLLM PR #2)
    : "${OELLM_MHC_IMPL:=triton}" "${OELLM_FUSION_IMPL:=triton}" "${OELLM_DECODE_KERNELS:=triton}"
    : "${OELLM_DECODE_KERNELS_OFF:=mhc_split,mhc_coeffs}" "${OELLM_CKDA_SPLIT:=1}" "${OELLM_MHC_WRITE4:=1}"
    : "${OELLM_MHC_READ_WARPS:=2}" "${OELLM_ENGRAM_HASH_PREFILL:=1}" "${OELLM_MOE_FP8:=w8a16}"
    : "${OELLM_MOE_FP8_DIRECT:=1}" "${OELLM_ENGRAM_TABLES:=uva}" "${OELLM_ENGRAM_DECODE_IMPL:=batched}"
    : "${OELLM_ENGRAM_LOOKUP:=leader}" "${OELLM_ENGRAM_MADVISE:=normal}" "${OELLM_LOCAL_EXPERT_LOAD:=1}"
    : "${OELLM_DECODE_GRAPHS:=0}" "${OELLM_GRAPH_MAX_ROWS:=256}" "${OELLM_VLLM_CUDAGRAPH:=full_decode}"
    : "${OELLM_VLLM_ENFORCE_EAGER:=0}" "${VLLM_MAX_STOP_STRINGS:=64}"
    export OELLM_MHC_IMPL OELLM_FUSION_IMPL OELLM_DECODE_KERNELS OELLM_DECODE_KERNELS_OFF OELLM_CKDA_SPLIT \
      OELLM_MHC_WRITE4 OELLM_MHC_READ_WARPS OELLM_ENGRAM_HASH_PREFILL OELLM_MOE_FP8 OELLM_MOE_FP8_DIRECT \
      OELLM_ENGRAM_TABLES OELLM_ENGRAM_DECODE_IMPL OELLM_ENGRAM_LOOKUP OELLM_ENGRAM_MADVISE OELLM_LOCAL_EXPERT_LOAD \
      OELLM_DECODE_GRAPHS OELLM_GRAPH_MAX_ROWS OELLM_VLLM_CUDAGRAPH OELLM_VLLM_ENFORCE_EAGER VLLM_MAX_STOP_STRINGS
    rm -f /dev/shm/oellm_engram_* 2>/dev/null  # stale UVA tables of a killed server on this node
    ARGS+=(--trust-remote-code --gpu-memory-utilization "${VLLM_GPU_MEM:-0.85}"
           --max-num-seqs "${VLLM_MAX_NUM_SEQS:-1024}")
    COMPILATION=${VLLM_COMPILATION:-'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":1024}'}
    [ "$COMPILATION" != none ] && ARGS+=(--compilation-config "$COMPILATION")
    TEMPLATE=${VLLM_CHAT_TEMPLATE:-}
    if [ -z "$TEMPLATE" ] && [ ! -f "$MODEL/chat_template.jinja" ] && [ ! -f "$MODEL/chat_template_oellm.jinja" ] \
       && ! grep -qs '"chat_template"' "$MODEL/tokenizer_config.json"; then
      TEMPLATE=$REPO/oellm_autoexp/hf_export/chat_template_oellm.jinja
    fi
    [ -z "$TEMPLATE" ] && [ -f "$MODEL/chat_template_oellm.jinja" ] && TEMPLATE=$MODEL/chat_template_oellm.jinja
    ;;
  ref)
    ARGS+=(--gpu-memory-utilization "${VLLM_GPU_MEM:-0.90}" --max-num-seqs "${VLLM_MAX_NUM_SEQS:-256}")
    TEMPLATE=${VLLM_CHAT_TEMPLATE:-}
    ;;
  *) echo "[serve_vllm] kind must be ref or oellm, got $KIND" >&2; exit 2 ;;
esac
[ -n "$TEMPLATE" ] && ARGS+=(--chat-template "$TEMPLATE")
echo "[serve_vllm] $INFER_PY -m vllm.entrypoints.openai.api_server ${ARGS[*]} $*"
exec "$INFER_PY" -m vllm.entrypoints.openai.api_server "${ARGS[@]}" "$@"
