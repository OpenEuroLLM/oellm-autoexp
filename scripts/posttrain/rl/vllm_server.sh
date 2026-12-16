#!/bin/bash
# One vLLM rollout server for RL (OpenAI API + the RL control routes), inside the MN5 training image.
#
#   vllm_server.sh <hf export dir> <port> [extra vllm args...]
#
# - VLLM_SERVER_DEV_MODE=1 exposes /pause, /resume, /init_weight_transfer_engine, /start_weight_update,
#   /update_weights, /finish_weight_update (vllm/entrypoints/rl/online/api_router.py).
# - --weight-transfer-config backend oellm_nccl (default) / oellm_disk: the model's in-place refit
#   (vllm/distributed/weight_transfer/oellm_engine.py); RL_VLLM_TRANSFER selects it.
# - one server per node: DP4 x EP over its 4 GPUs (RL_VLLM_DP, default 4), so the trainer's weight push
#   counts 4 workers per server (--rl-vllm-workers-per-server).
# - the Engram tables stay in host memory (UVA, frozen in RL); the fast-decode switches of experiment 012.
# - decode baseline (docs/nucleus_hybrid_posttraining/decode_baseline.md): fp8 experts through the w8a16 MoE kernel
#   (OELLM_MOE_FP8=w8a16 + _DIRECT; a no-op for bf16 exports), the model's own decode graphs off (OELLM_DECODE_GRAPHS=0)
#   and vLLM's FULL_DECODE_ONLY CUDA graphs up to 1024 rows instead (RL_VLLM_COMPILATION), --max-num-seqs 1024
#   (RL_VLLM_MAX_NUM_SEQS).
# - RL_VLLM_EXTRA_ARGS: more vLLM flags (word-split), e.g. --skip-tokenizer-init --enforce-eager for tests.
set -uo pipefail
MODEL=${1:?vllm_server.sh <hf export> <port> [vllm args]}
PORT=${2:?port}
shift 2
cd "$(dirname "$0")/../../.."
source scripts/korbi/vllm/setup_vllm_uv.sh
export VLLM_SERVER_DEV_MODE=1
export OELLM_MHC_IMPL=${OELLM_MHC_IMPL:-triton} OELLM_LOCAL_EXPERT_LOAD=${OELLM_LOCAL_EXPERT_LOAD:-1}
export OELLM_ENGRAM_DECODE_IMPL=${OELLM_ENGRAM_DECODE_IMPL:-batched} OELLM_FUSION_IMPL=${OELLM_FUSION_IMPL:-triton}
export OELLM_ENGRAM_TABLES=${OELLM_ENGRAM_TABLES:-uva} OELLM_ENGRAM_LOOKUP=${OELLM_ENGRAM_LOOKUP:-replicated}
export OELLM_DECODE_KERNELS=${OELLM_DECODE_KERNELS:-triton} VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
export OELLM_MOE_FP8=${OELLM_MOE_FP8-w8a16} OELLM_MOE_FP8_DIRECT=${OELLM_MOE_FP8_DIRECT:-1}
export OELLM_DECODE_GRAPHS=${OELLM_DECODE_GRAPHS:-0}
COMPILATION=${RL_VLLM_COMPILATION:-'{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":1024}'}
DP=${RL_VLLM_DP:-4}
TRANSFER=${RL_VLLM_TRANSFER:-oellm_nccl}
# the weight push's NCCL group joins this server's workers with the trainer, and NCCL needs one version on
# every peer: the trainer runs the image's libnccl (2.31.2), vLLM's own wheel brings 2.29.7 (a mismatch hangs
# the handshake). vLLM's communicators load VLLM_NCCL_SO_PATH: the image's library.
if [ "$TRANSFER" = oellm_nccl ] && [ -z "${VLLM_NCCL_SO_PATH:-}" ] && [ -e /usr/lib/x86_64-linux-gnu/libnccl.so.2 ]; then
  export VLLM_NCCL_SO_PATH=$(readlink -f /usr/lib/x86_64-linux-gnu/libnccl.so.2)
fi
# stale tables of a killed server; OELLM_ENGRAM_UVA_KEEP=1 keeps tables staged beforehand (infer/stage_uva_tables.py)
[ "${OELLM_ENGRAM_UVA_KEEP:-0}" = 1 ] || rm -f /dev/shm/oellm_engram_* 2>/dev/null
# RL routing replay (docs/nucleus_hybrid_posttraining/rl_algorithms.md): OELLM_ROUTING_REPLAY=full|threshold makes
# the server return the routed experts (all / those with a selection margin < OELLM_ROUTING_REPLAY_TAU)
REPLAY=()
# RL_VLLM_SPEC_MTP=k > 0: MTP speculative decoding with k draft tokens (the export needs an MTP head; the trainer's
# --rl-push-mtp keeps the drafter in sync with the policy)
SPEC=()
[ "${RL_VLLM_SPEC_MTP:-0}" -gt 0 ] && SPEC=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$RL_VLLM_SPEC_MTP}")
# RL_VLLM_SPEC_DSPARK=<drafter dir> (a post-hoc DSpark drafter, docs/nucleus_hybrid_posttraining/drafter.md part II):
# k = RL_VLLM_SPEC_K drafts per step (default 4), probabilistic drafts (RL_VLLM_SPEC_DRAFT_SAMPLE). Its weights are
# not part of the policy push; a re-trained drafter is hot-swapped with scripts/posttrain/drafter/push_drafter.py
if [ -n "${RL_VLLM_SPEC_DSPARK:-}" ]; then
  [ "${RL_VLLM_SPEC_MTP:-0}" -gt 0 ] && { echo "vllm_server.sh: RL_VLLM_SPEC_MTP and RL_VLLM_SPEC_DSPARK are exclusive" >&2; exit 2; }
  SPEC=(--speculative-config "{\"method\":\"dspark\",\"model\":\"$RL_VLLM_SPEC_DSPARK\",\"num_speculative_tokens\":${RL_VLLM_SPEC_K:-4},\"draft_sample_method\":\"${RL_VLLM_SPEC_DRAFT_SAMPLE:-probabilistic}\"}")
fi
[ "${OELLM_ROUTING_REPLAY:-off}" != off ] && REPLAY=(--enable-return-routed-experts)
# prefix caching ON (RL_VLLM_PREFIX_CACHING=0 turns it off): vLLM's mamba_cache_mode align checkpoints the CKDA /
# Engram states every 544 tokens; a hit restores them exactly (bit-identical resend) and recomputes the tokens after the
# last checkpoint. Dense retention (RL_VLLM_PREFIX_RETENTION, default None) also keeps the checkpoints passed during
# decode, so turn k+1 of a multi-turn episode reuses turn k's output. Cost: about 1 % decode (scheduler bookkeeping) and
# chunk-split float noise vs a no-cache server. Multi-turn hits need the episode on the same server + DP rank
# (X-data-parallel-rank). docs/nucleus_hybrid_posttraining/prefix_caching.md
PAR=(--data-parallel-size "$DP")
if [ "${RL_VLLM_PREFIX_CACHING:-1}" = 1 ]; then
  PAR+=(--enable-prefix-caching --prefix-cache-retention-interval "${RL_VLLM_PREFIX_RETENTION:-None}")
else
  PAR+=(--no-enable-prefix-caching)
fi
[ "$DP" -gt 1 ] && PAR+=(--enable-expert-parallel)
exec "$INFER_PY" -m vllm.entrypoints.openai.api_server --model "$MODEL" --trust-remote-code \
  --host 0.0.0.0 --port "$PORT" "${PAR[@]}" \
  --max-model-len "${RL_VLLM_MAX_MODEL_LEN:-32768}" --gpu-memory-utilization "${RL_VLLM_GPU_MEM:-0.85}" \
  --compilation-config "$COMPILATION" --max-num-seqs "${RL_VLLM_MAX_NUM_SEQS:-1024}" \
  --weight-transfer-config "{\"backend\": \"$TRANSFER\"}" \
  --served-model-name policy "${REPLAY[@]}" "${SPEC[@]}" ${RL_VLLM_EXTRA_ARGS:-} "$@"
