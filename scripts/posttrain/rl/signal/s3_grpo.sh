#!/bin/bash
# Real-learning-signal RL run (docs/nucleus_hybrid_posttraining/rl_validation.md §1): GRPO on easy verifiable math
# with the s3 testbed hybrid (12.8B total / ~1B active: attention + CKDA 1:7, 144-expert MoE top-3, Engram, LDM;
# t16_s3_sparse_fixed/dense iter 3000 + its HF export) through the production RL stack: vLLM rollout server (DP x EP
# on the same GPUs) + train_rl.py with NCCL weight pushes. Routed experts frozen (OELLM_RL_FREEZE=experts) so trainer
# + server fit on 2 H100 64 GB (acc_interactive). Inside the training image, from the snapshot root:
#
#   bash scripts/posttrain/rl/signal/s3_grpo.sh <workdir> [arm]      arm: ngu (default) | grpo | lenpen
# GPUS (default 0,1), ITERS (default 40), TASKS (arith | gsm8k | mix, default mix).
set -uo pipefail
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH
export HOME=${S3_HOME:-/tmp/s3_grpo_home_$(id -u)}; mkdir -p "$HOME"   # the job runs with --no-home
cd "$(dirname "$0")/../../../.."
ROOT=$PWD
WORK=${1:?workdir}; ARM=${2:-ngu}
GPUS=${GPUS:-0,1}; NG=$(echo "$GPUS" | tr ',' '\n' | wc -l); ITERS=${ITERS:-40}
HN=/gpfs/scratch/ehpc533/hybrid_nucleus
CKPT=${S3_CKPT:-$HN/production/t16_s3_sparse_fixed/dense/ckpt}
EXP=${S3_EXPORT:-$HN/hf_exports/t16_s3_dense_3000}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
mkdir -p "$WORK"
export PYTHONPATH=$HYB/pylibs_moonep_ec3eb8b:$ROOT:$ROOT/submodules/Megatron-LM:$ROOT/flash-linear-attention:$ROOT/submodules/cute_kernels:$HYB/retention:$HYB/pylibs_ep:$HYB/pylibs_rl
export ANGULAR_MUOWN_COMPACT_CKPT=1 CUDA_DEVICE_MAX_CONNECTIONS=8 ENGRAM_SPARSE_GRAD=1 ENGRAM_STEP_GROUP=8 ENGRAM_STEP_LOOKUP=1
export FLA_TENSOR_CACHE_SIZE=64 LIGER_WGRAD_ADDMM=1 MEGATRON_LAZY_SINGLETON_GROUPS=1 MHC_FUSED_READ=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True WANDB_MODE=offline NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1} NCCL_NVLS_ENABLE=0
export OELLM_RL_FREEZE=experts OELLM_AGENT_TOKENIZER=$WORK/tok
[ -e /usr/lib/x86_64-linux-gnu/libnccl.so.2 ] && export MEGATRON_RL_NCCL_SO=$(readlink -f /usr/lib/x86_64-linux-gnu/libnccl.so.2)
# the export predates the chat template in exports: a tokenizer dir with it (the trainer renders prompts with it)
if [ ! -f "$WORK/tok/tokenizer_config.json" ]; then
  mkdir -p "$WORK/tok"; cp "$EXP"/{tokenizer.json,tokenizer_config.json,special_tokens_map.json,added_tokens.json,tokenizer.model} "$WORK/tok/" 2>/dev/null
  python3 - "$WORK/tok/tokenizer_config.json" oellm_autoexp/hf_export/chat_template_oellm.jinja <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c["chat_template"] = open(sys.argv[2]).read(); json.dump(c, open(sys.argv[1], "w"), indent=1)
PY
fi
# tasks: the GPU test's arithmetic (s3 pass@1 0.375 without thinking) + GSM8K train
[ -f "$WORK/arith.jsonl" ] || python3 scripts/posttrain/gpu_tests/make_math_tasks.py "$WORK/arith.jsonl" 4096 > /dev/null
[ -f "$WORK/gsm8k_train.jsonl" ] || python3 scripts/posttrain/rl/signal/make_gsm8k_tasks.py "$WORK" > /dev/null
[ -f "$WORK/arith_val.jsonl" ] || python3 - "$WORK" <<'PY'
import json, random, sys
w = sys.argv[1]; rng = random.Random(123)
with open(f"{w}/arith_val.jsonl", "w") as f:
    for i in range(256):
        a, b, c = rng.randint(2, 60), rng.randint(2, 60), rng.randint(2, 9)
        f.write(json.dumps({"problem": f"Compute ({a} + {b}) * {c}.", "answer": str((a + b) * c), "problem_id": f"val_{i}"}) + "\n")
PY
case ${TASKS:-mix} in
  arith) ENVS="- agent_type: OellmMathAgent
  agent_args: {env_id: arith, tasks_path: $WORK/arith.jsonl}
  weight: 1.0" ;;
  gsm8k) ENVS="- agent_type: OellmMathAgent
  agent_args: {env_id: gsm8k, tasks_path: $WORK/gsm8k_train.jsonl}
  weight: 1.0" ;;
  *) ENVS="- agent_type: OellmMathAgent
  agent_args: {env_id: arith, tasks_path: $WORK/arith.jsonl}
  weight: 0.5
- agent_type: OellmMathAgent
  agent_args: {env_id: gsm8k, tasks_path: $WORK/gsm8k_train.jsonl}
  weight: 0.5" ;;
esac
echo "$ENVS" > "$WORK/envs_$ARM.yaml"
# ---- vLLM server: DP x EP over the same GPUs, chat without thinking (the base model was not trained to think)
PORT=${PORT:-8370}
( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
  CUDA_VISIBLE_DEVICES=$GPUS RL_VLLM_DP=$NG RL_VLLM_MAX_MODEL_LEN=2048 RL_VLLM_GPU_MEM=${VLLM_MEM:-0.35} \
    RL_VLLM_TRANSFER=oellm_nccl OELLM_ROUTING_REPLAY=${REPLAY:-off} \
    bash scripts/posttrain/rl/vllm_server.sh "$EXP" "$PORT" --tokenizer "$WORK/tok" ) > "$WORK/vllm_$ARM.log" 2>&1 &
SPID=$!
for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break; kill -0 $SPID 2> /dev/null || break; sleep 5; done
curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "S3_GRPO FAIL: server"; tail -40 "$WORK/vllm_$ARM.log"; exit 1; }
# ---- model args of the s3 run (its rendered command), minus data / eval / logging / pretraining-only flags
MODEL=(--is-hybrid-model --hybrid-layer-pattern "*ELELELELELELELE*ELELELELELELELE*ELELELELELELELE"
  --spec megatron.core.models.hybrid.hybrid_layer_specs hybrid_stack_spec
  --hidden-size 1280 --ffn-hidden-size 3584 --num-attention-heads 10 --kv-channels 128 --group-query-attention
  --num-query-groups 2 --qk-layernorm --attention-output-gate --exclusive-self-attention --position-embedding-type none
  --max-position-embeddings 65536 --normalization RMSNorm --swiglu --disable-bias-linear --untie-embeddings-and-output-weights
  --attention-dropout 0.0 --hidden-dropout 0.0 --activation-func-clamp-value 10.0
  --experimental-attention-variant complex_kda --linear-num-key-heads 10 --linear-num-value-heads 10 --linear-beta-max 2.0
  --linear-drop-qkv-silu --depth-memory --depth-memory-impl cute --depth-memory-unwind
  --num-experts 144 --moe-router-topk 3 --moe-ffn-hidden-size 896 --moe-shared-expert-intermediate-size 896
  --moe-router-score-function sigmoid --moe-router-dtype fp32 --moe-router-load-balancing-type quantile_balancing
  --moe-router-quantile-balancing-ema 0.9 --moe-aux-loss-coeff 0.0 --moe-grouped-gemm --moe-permute-fusion
  --moe-expert-post-act-norm --mlp-post-act-norm --post-act-norm-floor 1.0 --moe-token-dispatcher-type alltoall
  --engram-conv-prenorm --engram-gate-signed-sqrt --engram-hash-per-layer --engram-ngram-orders 2 3 --engram-num-heads 8
  --engram-table-momentum-dtype bf16 --engram-table-parallel dp --engram-table-rowwise-v --engram-table-size 19480384
  --engram-token-map $HYB/data/engram_token_map_256k.npy
  --fused-qk-norm-rope --fused-residual-rmsnorm --fused-short-conv --gdn-fused-out-norm
  --bf16 --use-flash-attn --tokenizer-type HuggingFaceTokenizer --tokenizer-model /gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent
  --padded-vocab-size 262144 --use-megatron-fsdp --use-distributed-optimizer --ckpt-format fsdp_dtensor --no-strict-fsdp-dtensor-load
  --megatron-fsdp-main-grads-dtype fp32 --expert-model-parallel-size $NG
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 2 --manual-gc --manual-gc-interval 100)
RL=(--load "$CKPT" --ckpt-step 3000 --finetune --no-load-optim --no-load-rng --perform-rl-step
  --optimizer adam --lr ${LR:-2e-6} --min-lr ${LR:-2e-6} --lr-decay-style constant --weight-decay 0.0 --adam-beta2 0.99
  --clip-grad 1.0 --seq-length 1024 --micro-batch-size 1 --log-interval 1 --eval-iters 0 --eval-interval 1000000
  --distributed-timeout-minutes 30 --train-iters "$ITERS" --save "$WORK/ckpt_$ARM" --save-interval ${SAVE_EVERY:-1000}
  --langrl-env-config "$WORK/envs_$ARM.yaml" --grpo-prompts-per-step ${PROMPTS:-32} --grpo-group-size 8 --grpo-iterations 1
  --global-batch-size ${GBS:-256} --inference-max-seq-length 512 --rl-default-temperature 1.0
  --rl-inference-logprobs-is-correction --rl-importance-sampling-truncation-coef 2.0 --rl-inference-backend vllm
  --rl-vllm-endpoints "http://127.0.0.1:$PORT $NG" --rl-vllm-workers-per-server $NG --rl-vllm-weight-sync nccl
  --rl-vllm-tokenizer "$WORK/tok" --no-rl-vllm-enable-thinking --rl-vllm-packed-buffer-mb 256
  --moe-router-bias-update-rate 0.0 --engram-lr-mult 0.0 --liger-fused-linear-cross-entropy --rl-fused-logprobs
  --grpo-kl-beta 0.0 --rl-use-sequence-packing --grpo-clamp-eps-lower 0.2 --grpo-clamp-eps-upper 0.28
  --grpo-loss-aggregation token_mean --no-grpo-adv-std-norm)
case $ARM in
  ngu) RL+=(--grpo-ngu-p 0.5 --grpo-ngu-max-samples 32 --grpo-ngu-rounds-per-collection 1 --grpo-ngu-staleness 1
            --grpo-dynamic-sampling-max-draws 3 --grpo-advantage-mode ngu_anchor --rl-overlong-buffer 128 --rl-overlong-max-tokens 512) ;;
  grpo) RL+=(--rl-overlong-buffer 128 --rl-overlong-max-tokens 512) ;;
  lenpen) RL+=(--grpo-ngu-p 0.5 --grpo-ngu-max-samples 32 --grpo-ngu-rounds-per-collection 1 --grpo-dynamic-sampling-max-draws 3
               --grpo-advantage-mode ngu_anchor --rl-overlong-buffer 128 --rl-overlong-max-tokens 512 --rl-length-penalty-coef 0.1) ;;
esac
CUDA_VISIBLE_DEVICES=$GPUS torchrun --standalone --nproc-per-node "$NG" submodules/Megatron-LM/train_rl.py "${MODEL[@]}" "${RL[@]}" \
  ${EXTRA_ARGS:-} > "$WORK/train_$ARM.log" 2>&1
RC=$?
pkill -TERM -P $SPID 2> /dev/null; kill $SPID 2> /dev/null
python3 - "$WORK/train_$ARM.log" <<'PY'
import re, sys
for line in re.findall(r"RL collection (\d+): (.*)", open(sys.argv[1]).read()):
    kv = dict(re.findall(r"(\w+)=(\S+)", line[1]))
    print(line[0], *(f"{k}={kv.get(k)}" for k in ("mean_raw_reward", "mean_response_length", "truncated_fraction",
                                                 "ngu_give_up_rate", "ngu_easy_rate", "num_samples")))
PY
echo "S3_GRPO rc=$RC arm=$ARM ($WORK/train_$ARM.log)"
