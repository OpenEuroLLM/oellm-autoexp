#!/bin/bash
# Tiny ambitious hybrid with an MTP head, end to end, inside the MN5 training image (one GPU):
#   train   pretrain_hybrid.py from scratch on real text (one dclm shard of flag-decon-v2-agenttok), the tiny
#           model of gpu_tests/tiny_ambitious_args.sh (every layer kind of the 84B: attention, CKDA, MoE, Engram,
#           V layers, mHC-4) + MTP depth(s) "/*E" (attention + MoE); EP 1. One segment per call (resumes from
#           <work>/ckpt; MTP_TINY_MINUTES of wall time incl. startup: login nodes kill a process at 300 s CPU).
#   export  the newest checkpoint -> HF export with the mtp.* tensors (export_ambitious convert_mtp) +
#           prompts.json (real-text prompts: document starts from the shard's last documents, unseen in training)
#   serve   vLLM: --spec none vs --spec mtp (k = 1, 2) greedy, plus temperature 1 (spec_decode_check.py run /
#           compare): identical greedy output and the MTP acceptance
#   dflash  a post-hoc DFlash drafter for the same export (dflash_train.py gen / feats / train) and its acceptance
#
#   bash scripts/posttrain/drafter/mtp_tiny.sh <work> train|export|serve|dflash     (from the snapshot root, in the image)
# Env: MTP_TINY_DEPTHS [1], MTP_TINY_LOSS [0.3] (--mtp-loss-scaling-factor), MTP_TINY_MINUTES [4],
#      MTP_TINY_DATA [the dclm shard prefix], MTP_TINY_MBS [8], MTP_TINY_LR [3e-3], MTP_TINY_OPT [adam | muown]
set -uo pipefail
cd "${MTP_TINY_ROOT:-$(dirname "$0")/../../..}"  # MTP_TINY_ROOT: the snapshot root when run from a copy
WORK=${1:?mtp_tiny.sh <work> train|export|serve}
STAGE=${2:?stage}
mkdir -p "$WORK"
TOK=${OELLM_AGENT_TOKENIZER:-/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent}
DATA=${MTP_TINY_DATA:-/gpfs/projects/ehpc533/users/korbip/data/flag-decon-v2-agenttok/dclm-1.0/megatron-lm/01_0_0000_text_document}
DEPTHS=${MTP_TINY_DEPTHS:-1}
source scripts/posttrain/gpu_tests/tiny_ambitious_args.sh
MTP=$(printf '/*E%.0s' $(seq 1 "$DEPTHS"))
ARGS=()
skip=0
for ((i = 0; i < ${#TINY_MODEL_ARGS[@]}; i++)); do
  a=${TINY_MODEL_ARGS[$i]}
  if [ "$a" = --expert-model-parallel-size ]; then i=$((i + 1)); continue; fi  # one GPU: EP 1
  # MTP_TINY_OPT=adam: Adam instead of the main run's muown_classical (faster steps for a minutes-long test)
  if [ "${MTP_TINY_OPT:-adam}" = adam ]; then
    [ "$a" = --muon-qkv-headwise ] && continue
    if [ "$a" = --optimizer ]; then ARGS+=(--optimizer adam); i=$((i + 1)); continue; fi
  fi
  ARGS+=("$a")
  if [ "$a" = --hybrid-layer-pattern ]; then ARGS+=("$TINY_PATTERN$MTP"); i=$((i + 1)); fi
done
COMMON=("${ARGS[@]}" --tokenizer-model "$TOK" --seq-length 1024 --micro-batch-size "${MTP_TINY_MBS:-8}"
        --global-batch-size "${MTP_TINY_MBS:-8}" --mtp-loss-scaling-factor "${MTP_TINY_LOSS:-0.3}"
        --lr "${MTP_TINY_LR:-3e-3}" --min-lr 3e-4 --lr-decay-style cosine --lr-warmup-iters 100 --train-iters 6000
        --log-interval 50 --eval-iters 0 --eval-interval 1000000 --distributed-timeout-minutes 20)
vllm_env() {  # the serving switches of vllm_server.sh (UVA Engram tables: the host lookup cannot be graph-captured)
  export PYTHONPATH=${VLLM_PYTHONPATH:-$PYTHONPATH}  # login_image.sh: the vLLM runtime's path
  export OELLM_MHC_IMPL=triton OELLM_LOCAL_EXPERT_LOAD=1 OELLM_ENGRAM_DECODE_IMPL=batched OELLM_FUSION_IMPL=triton
  export OELLM_ENGRAM_TABLES=uva OELLM_DECODE_KERNELS=triton OELLM_DECODE_GRAPHS=0 VLLM_LOGGING_LEVEL=WARNING
}
case $STAGE in
  train)
    export ENGRAM_SPARSE_GRAD=1 ENGRAM_STEP_LOOKUP=1 ENGRAM_STEP_GROUP=1 MHC_FUSED_READ=1 ANGULAR_MUOWN_COMPACT_CKPT=1
    export CUDA_DEVICE_MAX_CONNECTIONS=8
    torchrun --standalone --nproc-per-node 1 submodules/Megatron-LM/pretrain_hybrid.py "${COMMON[@]}" \
      --data-path "$DATA" --split 100,0,0 --data-cache-path "$WORK/dcache" --num-workers 1 \
      --save "$WORK/ckpt" --load "$WORK/ckpt" --save-interval 1000000 \
      --exit-duration-in-mins "${MTP_TINY_MINUTES:-4}" >> "$WORK/train.log" 2>&1
    echo "train exit $?"
    grep -E "iteration +[0-9]+/" "$WORK/train.log" | tail -2
    ;;
  export)
    CKPT=$(ls -d "$WORK"/ckpt/iter_* | sort | tail -1)
    python3 scripts/posttrain/gpu_tests/args_to_config_yaml.py "$WORK/config.yaml" "${COMMON[@]}"
    rm -rf "$WORK/export"
    python3 -m oellm_autoexp.hf_export.export_ambitious --ckpt-dir "$CKPT" --config "$WORK/config.yaml" \
      --out-dir "$WORK/export" --tokenizer "$TOK" > "$WORK/export.log" 2>&1
    echo "export exit $? ($CKPT)"
    python3 -c "import json; c = json.load(open('$WORK/export/config.json')); print('mtp', c.get('mtp_num_layers'), c.get('mtp_block_types'))"
    python3 - "$DATA" "$WORK/prompts.json" <<'EOF'
import json, sys
sys.path.insert(0, "submodules/Megatron-LM")
from megatron.core.datasets.indexed_dataset import IndexedDataset
ds = IndexedDataset(sys.argv[1])
out = []
for i in range(len(ds) - 1, 0, -1):  # the shard's last documents: a short training run never reaches them
    d = ds[i]
    if len(d) >= 200:
        out.append([int(x) for x in d[:64]])
    if len(out) == 48 + 3000:
        break
json.dump(out[:48], open(sys.argv[2], "w"))  # evaluation prompts
json.dump(out[48:], open(sys.argv[2].replace(".json", "_train.json"), "w"))  # drafter training prompts (DFlash)
print("prompts", len(out))
EOF
    ;;
  serve)
    vllm_env
    C=${MTP_TINY_CHECK:-scripts/posttrain/infer/spec_decode_check.py}
    RUN=(run --model "$WORK/export" --prompts-file "$WORK/prompts.json" --num-prompts 48 --max-tokens 128
         --max-num-seqs 16 --max-batched 2048 --gpu-mem 0.3 --sampled ${MTP_TINY_SERVE_EXTRA:-})
    "$INFER_PY" $C "${RUN[@]}" --spec none --out "$WORK/none.json" > "$WORK/none.log" 2>&1; echo "none exit $?"
    for k in 1 2; do
      "$INFER_PY" $C "${RUN[@]}" --spec mtp --k $k --out "$WORK/mtp$k.json" > "$WORK/mtp$k.log" 2>&1
      echo "mtp k=$k exit $?"; grep -E "SPEC_ACCEPT|Error|error" "$WORK/mtp$k.log" | tail -4
      "$INFER_PY" $C compare "$WORK/none.json" "$WORK/mtp$k.json" 2>&1 | tail -3
    done
    ;;
  dflash)
    # a post-hoc DFlash drafter for the same export (dflash_train.py): the target's generations of 3000 unseen
    # prompts + its aux hidden states (outputs of layers DFLASH_LAYERS), a 2-layer drafter, then vLLM none vs dflash
    vllm_env
    D=${MTP_TINY_DFLASH:-scripts/posttrain/drafter/dflash_train.py}
    C=${MTP_TINY_CHECK:-scripts/posttrain/infer/spec_decode_check.py}
    K=${DFLASH_K:-4}
    [ -f "$WORK/dflash_data/gen.json" ] || "$INFER_PY" $D gen --model "$WORK/export" --prompts "$WORK/prompts_train.json" \
      --work "$WORK/dflash_data" > "$WORK/dflash_gen.log" 2>&1; echo "gen exit $?"
    [ -f "$WORK/dflash_data/feats_meta.json" ] || "$INFER_PY" $D feats --model "$WORK/export" --work "$WORK/dflash_data" \
      --target-layers "${DFLASH_LAYERS:-1,7,13}" > "$WORK/dflash_feats.log" 2>&1; echo "feats exit $?"
    tail -1 "$WORK/dflash_feats.log"
    for s in $(seq 1 "${DFLASH_SEGMENTS:-2}"); do
      "$INFER_PY" $D train --model "$WORK/export" --work "$WORK/dflash_data" --out "$WORK/dflash" --block $K \
        --minutes "${DFLASH_MINUTES:-3.5}" >> "$WORK/dflash_train.log" 2>&1; echo "train exit $?"
    done
    grep DFLASH_VALID "$WORK/dflash_train.log" | tail -2
    RUN=(run --model "$WORK/export" --prompts-file "$WORK/prompts.json" --num-prompts 48 --max-tokens 128
         --max-num-seqs 16 --max-batched 2048 --gpu-mem 0.3 --sampled ${MTP_TINY_SERVE_EXTRA:-})
    [ -f "$WORK/none.json" ] || { "$INFER_PY" $C "${RUN[@]}" --spec none --out "$WORK/none.json" > "$WORK/none.log" 2>&1; }
    "$INFER_PY" $C "${RUN[@]}" --spec dflash --draft-model "$WORK/dflash" --k $K --out "$WORK/dflash$K.json" \
      > "$WORK/dflash$K.log" 2>&1; echo "dflash k=$K exit $?"
    grep -E "SPEC_ACCEPT|Error" "$WORK/dflash$K.log" | tail -4
    "$INFER_PY" $C compare "$WORK/none.json" "$WORK/dflash$K.json" 2>&1 | tail -3
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
