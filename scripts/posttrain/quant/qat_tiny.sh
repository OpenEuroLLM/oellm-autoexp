#!/bin/bash
# QAT test on a small ambitious-shaped model (the post-training tiny model at Q4_K-compatible widths: hidden 512,
# 16 experts x 512, all expert rows a multiple of 256) on two of an MN5 login node's H100s, in segments that
# stay below the login nodes' 300 s CPU limit per process (--exit-interval, resume from the checkpoint).
#
#   base:  0 -> BASE_ITERS steps on DCLM (WSD, stable phase)
#   arms from BASE_ITERS -> TOTAL_ITERS (the WSD decay):  bf16 | qat (--qat-format $QAT_FORMAT from BASE_ITERS)
#   evals at TOTAL_ITERS (train_iters = the loaded iteration: no step, the end-of-training validation;
#   same samples for every eval): each arm with bf16 weights and with each PTQ format in EVAL_FORMATS
#
#   bash scripts/posttrain/quant/qat_tiny.sh <work> <gpu a,gpu b> [stage ...]     (from the snapshot root)
#   stages: smoke | base | arms | evals | all (default)  -> <work>/qat_tiny.log, <work>/results.tsv
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?qat_tiny.sh <work> <gpus> [stages]}
GPUS=${2:?gpus}
shift 2
STAGES=${*:-all}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$WORK" "$LOCKS"

if [ "${QAT_INNER:-0}" != 1 ]; then  # host side: detach, then every segment in the image under the GPU flocks
  if [ "${QAT_DETACHED:-0}" != 1 ]; then
    QAT_DETACHED=1 setsid nohup bash "$0" "$WORK" "$GPUS" $STAGES >> "$WORK/qat_tiny.log" 2>&1 < /dev/null &
    echo "started on $(hostname), log $WORK/qat_tiny.log"
    exit 0
  fi
  module load singularity/4.1.5 > /dev/null 2>&1
  export QAT_INNER=1 QAT_GPUS=$GPUS
  ENVS=()
  for v in QAT_INNER QAT_GPUS QAT_FORMAT BASE_ITERS TOTAL_ITERS SEG EVAL_FORMATS EVAL_ITERS QAT_TARGETS LR; do
    [ -n "${!v-}" ] && ENVS+=(--env "$v=${!v}")
  done
  exec singularity exec "${ENVS[@]}" --nv --bind /gpfs "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" \
    bash "$0" "$WORK" "$GPUS" $STAGES
fi

# ------------------------------------------------------------------ inside the image
export HF_HOME=$HYB/cache/hf TRITON_CACHE_DIR=$HYB/cache/triton TORCHINDUCTOR_CACHE_DIR=$HYB/cache/inductor
export TRITON_LIBCUDA_PATH=/.singularity.d/libs HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CXX=g++-13 CC=gcc-13 OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=1 NCCL_DEBUG=WARN WANDB_MODE=offline
export NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0 NVIDIA_PYTORCH_VERSION=25.12 CUDA_DEVICE_MAX_CONNECTIONS=8
export TINY_MOE_DISPATCHER=alltoall TOKENIZERS_PARALLELISM=false
# the main run's code-path switches (as run_gpu_tests.sh)
export TORCH_EXTENSIONS_DIR=$HYB/cache/torch_ext_train  # the CUDA Q4_K kernel, compiled on first use
export ENGRAM_SPARSE_GRAD=1 ENGRAM_STEP_LOOKUP=1 ENGRAM_STEP_GROUP=1 MHC_FUSED_READ=1 ANGULAR_MUOWN_COMPACT_CKPT=1
export PYTHONPATH=.:submodules/Megatron-LM:flash-linear-attention:submodules/cute_kernels:$HYB/retention:$HYB/pylibs_ep:$HYB/pylibs_rl
export CUDA_VISIBLE_DEVICES=$QAT_GPUS
NPROC=$(echo "$QAT_GPUS" | tr ',' '\n' | wc -l)
LOCKARGS=()  # every torchrun holds the GPUs' flocks (shared login GPUs), released between segments
if command -v flock > /dev/null; then for g in ${QAT_GPUS//,/ }; do LOCKARGS+=(flock "$LOCKS/gpu$g.lock"); done; fi
source scripts/posttrain/gpu_tests/tiny_ambitious_args.sh
TOK=/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent
DATA=/gpfs/projects/ehpc533/users/korbip/data/flag-decon-v2-agenttok/dclm-1.0/megatron-lm/01_0_0000_text_document
BASE_ITERS=${BASE_ITERS:-600}
TOTAL_ITERS=${TOTAL_ITERS:-900}
SEG=${SEG:-60}
QAT_FORMAT=${QAT_FORMAT:-q4_k}
QAT_TARGETS=${QAT_TARGETS:-experts shared_experts}
EVAL_FORMATS=${EVAL_FORMATS:-q4_k q4_k_m sym128}
EVAL_ITERS=${EVAL_ITERS:-32}
COMMON=(
  "${TINY_MODEL_ARGS[@]}" --tokenizer-model "$TOK"
  # Q4_K-compatible widths (every expert row a multiple of 256)
  --hidden-size 512 --ffn-hidden-size 1024 --num-attention-heads 8 --moe-ffn-hidden-size 512
  --moe-shared-expert-intermediate-size 512 --num-experts 16 --moe-router-topk 2 --expert-model-parallel-size 1
  --data-path "$DATA" --split 98,2,0 --dataloader-type cyclic --num-workers 1
  --seq-length 2048 --micro-batch-size 1 --global-batch-size 16 --train-iters "$TOTAL_ITERS"
  --lr "${LR:-2e-3}" --min-lr 0.0 --lr-warmup-iters 50 --lr-decay-style WSD
  --lr-wsd-decay-iters $((TOTAL_ITERS - BASE_ITERS)) --lr-wsd-decay-style linear --clip-grad 1.0
  --log-interval 10 --eval-interval 100000 --eval-iters "$EVAL_ITERS" --distributed-timeout-minutes 20
  --seed 1234 --save-interval 100000 --log-throughput
  --fsdp-fp8-param-gather experts  # as the main run: QAT fake-quantizes the FP8-gathered weights
)
note() { echo "[$(date -Is)] $*" | tee -a "$WORK/results.tsv.log"; }
latest() { cat "$1/latest_checkpointed_iteration.txt" 2>/dev/null || echo 0; }
port() { echo $((29600 + RANDOM % 300)); }

segment() {  # segment <name> <load dir> <save dir> [extra]: one launch of torchrun
  local name=$1 load=$2 save=$3; shift 3
  mkdir -p "$WORK/$name"
  "${LOCKARGS[@]}" torchrun --nproc-per-node "$NPROC" --master-port "$(port)" submodules/Megatron-LM/pretrain_hybrid.py "${COMMON[@]}" \
    --data-cache-path "$WORK/cache" --save "$save" ${load:+--load "$load"} "$@" >> "$WORK/$name/train.log" 2>&1
}

train() {  # train <name> <init load dir or ""> <until iteration> [extra]
  local name=$1 init=$2 until=$3; shift 3
  local ck=$WORK/$name/ckpt tries=0
  mkdir -p "$ck"
  while [ "$(latest "$ck")" -lt "$until" ] && [ $tries -lt 30 ]; do
    local load=$ck
    [ "$(latest "$ck")" = 0 ] && load=$init
    local before; before=$(latest "$ck")
    [ "$before" = 0 ] && [ -n "$init" ] && before=$(latest "$init")
    # --exit-interval = this segment's end: a resume at a multiple of the exit interval trains nothing
    local stop=$((before + SEG)); [ $stop -gt "$until" ] && stop=$until
    segment "$name" "$load" "$ck" --exit-interval "$stop" "$@"
    local rc=$?
    note "$name segment -> iteration $(latest "$ck") (exit $rc)"
    [ "$(latest "$ck")" -le "$before" ] && { note "$name: no progress, stop"; return 1; }
    tries=$((tries + 1))
  done
}

evaluate() {  # evaluate <arm> <label> [extra]: validation of <arm>'s final checkpoint
  local arm=$1 label=$2; shift 2
  local out=$WORK/eval_${arm}_$label.log
  [ -s "$out" ] && grep -q "validation loss" "$out" && return 0
  "${LOCKARGS[@]}" torchrun --nproc-per-node "$NPROC" --master-port "$(port)" submodules/Megatron-LM/pretrain_hybrid.py "${COMMON[@]}" \
    --data-cache-path "$WORK/cache" --load "$WORK/$arm/ckpt" --exit-interval 100000 \
    --no-load-optim --no-load-rng "$@" > "$out" 2>&1
  local loss; loss=$(grep -o "lm loss value: [0-9.E+-]*" "$out" | tail -1 | awk '{print $4}')
  note "eval $arm $label: $loss"
  printf '%s\t%s\t%s\n' "$arm" "$label" "$loss" >> "$WORK/results.tsv"
}

for st in $STAGES; do
  case $st in
    smoke)  # 20 steps, QAT from step 10 with the bucket self-check; FP8 and BF16 expert gathers
      mkdir -p "$WORK/smoke"
      for g in experts none; do
        QAT_CHECK=1 "${LOCKARGS[@]}" torchrun --nproc-per-node "$NPROC" --master-port "$(port)" submodules/Megatron-LM/pretrain_hybrid.py \
          "${COMMON[@]}" --train-iters 20 --exit-interval 20 --save-interval 1000 --log-interval 1 \
          --lr-wsd-decay-iters 5 --lr-warmup-iters 2 --data-cache-path "$WORK/cache" --qat-format q4_k_m --qat-start-iter 10 \
          --qat-targets experts shared_experts --fsdp-fp8-param-gather $g > "$WORK/smoke/train_$g.log" 2>&1
        note "smoke (fp8 gather $g) exit $?"
      done ;;
    base|all)
      train base "" "$BASE_ITERS" ;;&
    arms|all)
      train arm_bf16 "$WORK/base/ckpt" "$TOTAL_ITERS"
      train arm_qat "$WORK/base/ckpt" "$TOTAL_ITERS" --qat-format "$QAT_FORMAT" --qat-start-iter "$BASE_ITERS" \
        --qat-targets $QAT_TARGETS ;;&
    evals|all)
      for arm in arm_bf16 arm_qat; do
        evaluate $arm bf16
        for f in $EVAL_FORMATS; do  # q4_k_m: its Q6_K tensors as Q6_K (what llama.cpp stores)
          evaluate $arm "$f" --qat-format "$f" --qat-start-iter 0 --qat-targets $QAT_TARGETS --qat-q6k-tensors q6_k
        done
      done ;;
  esac
done
note "qat_tiny done ($STAGES)"
