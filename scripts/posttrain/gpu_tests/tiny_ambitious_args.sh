# Source me: TINY_MODEL_ARGS = the ambitious v4b fork's model flags (the main run's rendered argv,
# config/experiments/korbi/recall_surgery/v4b_learned_fork_bg_learned_mn5.yaml) at a tiny size, for the
# post-training GPU tests on one node (scripts/posttrain/gpu_tests/run_gpu_tests.sh). Every layer kind of the
# main run is in the pattern: attention (gated NoPE, XSA, qk-norm, GQA, per-token page_maxpool sparse), CKDA
# (signed gates, beta up to 2, exact key norm, fp32 Akk), MoE (sigmoid + expert bias + global aux, shared
# expert, pab), Engram (sign hash, per-stream gates) and inserted V layers (shared KV, learnable gates),
# on mHC-4; Megatron-FSDP + MoonEP expert parallelism (EP 2) and muown_classical like the main run.
#
#   layer:  0 1 2 3 4 5 6 7 | 8 9 10 11 12 13 14 15
#   kind:   * E N L E L V E | * E L  N  E  L  V  E      V layers 6 / 14 read the KV of attention 0 / 8
TINY_PATTERN='*ENLELVE*ELNELVE'
TINY_MODEL_ARGS=(
  --is-hybrid-model --hybrid-layer-pattern "$TINY_PATTERN" --num-layers 16
  --spec megatron.core.models.hybrid.hybrid_layer_specs hybrid_stack_spec
  --hidden-size 256 --ffn-hidden-size 512 --num-attention-heads 4 --kv-channels 64
  --group-query-attention --num-query-groups 2 --qk-layernorm --attention-output-gate
  --exclusive-self-attention --position-embedding-type none --max-position-embeddings 65536
  --normalization RMSNorm --swiglu --disable-bias-linear --untie-embeddings-and-output-weights
  --attention-dropout 0.0 --hidden-dropout 0.0 --activation-func-clamp-value 10.0
  --experimental-attention-variant complex_kda --linear-num-key-heads 4 --linear-num-value-heads 4
  --linear-key-head-dim 64 --linear-value-head-dim 64 --linear-beta-adam --linear-beta-max 2.0
  --linear-drop-qkv-silu --linear-fla-kda-exact-key-norm --linear-fla-kda-akk-fp32
  --page-sparse-selector page_maxpool --page-sparse-backend rowmask --page-sparse-per-group
  --kv-share-layers 6 14 --kv-share-source-layers 0 8 --v-block-learnable-gate
  --mhc --residual-mixer-lr-mult 0.25
  --num-experts 8 --moe-router-topk 2 --moe-ffn-hidden-size 128 --moe-shared-expert-intermediate-size 128
  --moe-router-score-function sigmoid --moe-router-enable-expert-bias --moe-router-dtype fp32
  --moe-router-load-balancing-type global_aux_loss --moe-aux-loss-coeff 0.0001
  --moe-grouped-gemm
  --moe-expert-post-act-norm --mlp-post-act-norm --post-act-norm-floor 1.0
  --engram-ngram-orders 2 3 --engram-num-heads 2 --engram-embed-dim 16 --engram-table-size 997
  --engram-sign-hash --engram-hash-per-layer --engram-conv-prenorm --engram-gate-signed-sqrt
  --engram-branch-gates --engram-branch-query learned --engram-gate-logit-scale --engram-gate-query-eps 1e-12
  --engram-table-parallel dp --engram-table-rowwise-v --engram-lr-mult 1.0 --engram-clip-grad 1.0
  --optimizer muown_classical --muon-qkv-headwise --adam-beta2 0.95 --weight-decay 0.1
  --embedding-wd-mult 0.0 --moe-router-wd-mult 0.0 --output-z-loss-coeff 1e-05
  --use-megatron-fsdp --use-distributed-optimizer --ckpt-format fsdp_dtensor
  --megatron-fsdp-main-grads-dtype fp32 --expert-model-parallel-size 2
  --bf16 --use-flash-attn --tokenizer-type HuggingFaceTokenizer
  --padded-vocab-size 262144 --dataloader-add-bos
)
# MoonEP as in the main run; TINY_MOE_DISPATCHER=alltoall where its NVLink shared buffer is not supported (the MN5
# login nodes: "nvl_shared_buffer ... operation not supported")
if [ "${TINY_MOE_DISPATCHER:-moonep}" = moonep ]; then
  TINY_MODEL_ARGS+=(--moe-token-dispatcher-type flex --moe-flex-dispatcher-backend moonep)
else
  TINY_MODEL_ARGS+=(--moe-token-dispatcher-type "$TINY_MOE_DISPATCHER")
fi
