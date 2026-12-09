#!/bin/bash
# SFT smoke on one GPU node: the --sft code path with the ChatML format (--sft-tokenizer-prompt-format chatml)
# on the tiny ambitious model (scripts/posttrain/gpu_tests/tiny_ambitious_args.sh: every layer kind of the main
# run, Megatron-FSDP, MoonEP EP 2, muown_classical). Run by scripts/posttrain/gpu_tests/run_gpu_tests.sh, or alone:
#
#   bash scripts/posttrain/sft/sft_smoke.sh <workdir>
#
# 1. synthetic conversations (make_synthetic_sft.py) -> build_sft_jsonl.py, packed to 2048 tokens
# 2. the loss-mask token count of the packs through SFTDataset itself (CPU)
# 3. torchrun --nproc-per-node 2 pretrain_hybrid.py: seq 2048, micro-batch 1, global batch 4, 10 steps,
#    validation at 5 / 10, a save at 10 into <workdir>/ckpt
# 4. SFT_SMOKE PASS / FAIL from the log: finite losses, mean of the last 3 below the first 3, no NaN
#    iteration, finished, checkpoint written, loss-mask tokens > 0
#
# The launcher is pretrain_hybrid.py (the main run's: config/backend megatron launcher_script): pretrain_gpt.py
# builds a GPTModel config and not the hybrid stack. Environment: OELLM_AGENT_TOKENIZER (tokenizer dir),
# PYTHON (default python), NPROC (2), SFT_SMOKE_PORT (29531), SFT_SMOKE_LR (1e-3: the model is random-init, the
# loss must move in 10 steps), SFT_SMOKE_LAUNCHER (default submodules/Megatron-LM/pretrain_hybrid.py).
set -uo pipefail
WORK=${1:?usage: sft_smoke.sh <workdir>}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON:-python}
TOK=${OELLM_AGENT_TOKENIZER:-/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent}
NPROC=${NPROC:-2}
SEQ=2048
LAUNCHER=${SFT_SMOKE_LAUNCHER:-$REPO/submodules/Megatron-LM/pretrain_hybrid.py}
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
LOG=$WORK/train.log
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/submodules/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export HF_DATASETS_CACHE=$WORK/hf_datasets_cache HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
# the main run's code-path switches (config/experiments/korbi/recall_surgery/..._fork_bg_learned_mn5 backend.env)
export ENGRAM_SPARSE_GRAD=${ENGRAM_SPARSE_GRAD:-1} ENGRAM_STEP_LOOKUP=${ENGRAM_STEP_LOOKUP:-1}
export ENGRAM_STEP_GROUP=${ENGRAM_STEP_GROUP:-1} MHC_FUSED_READ=${MHC_FUSED_READ:-1}
export ANGULAR_MUOWN_COMPACT_CKPT=${ANGULAR_MUOWN_COMPACT_CKPT:-1}
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-8}
# shellcheck source=../gpu_tests/tiny_ambitious_args.sh
source "$REPO/scripts/posttrain/gpu_tests/tiny_ambitious_args.sh"

fail() { echo "SFT_SMOKE FAIL: $*"; exit 1; }

# ---- 1. data ----
"$PY" scripts/posttrain/sft/make_synthetic_sft.py --out-dir "$WORK/data/raw" --n 400 || fail "synthetic data"
"$PY" scripts/posttrain/sft/build_sft_jsonl.py --out-dir "$WORK/data" \
  --source chat="$WORK/data/raw/chat.jsonl" --source sharegpt="$WORK/data/raw/sharegpt.jsonl:sharegpt" \
  --source pairs="$WORK/data/raw/pairs.jsonl:pair@0.5" --tokenizer "$TOK" --pack-seq-length $SEQ \
  --valid-fraction 0.05 || fail "build_sft_jsonl"

# ---- 2. loss-mask tokens through SFTDataset ----
LOSS_TOKENS=$("$PY" - "$WORK/data/train.jsonl" "$TOK" $SEQ <<'EOF' 2>"$WORK/dataset_check.err" | tail -1
import sys
import numpy as np
from megatron.core.datasets.gpt_dataset import GPTDatasetConfig
from megatron.core.datasets.utils import Split
from megatron.core.tokenizers import MegatronTokenizer
from megatron.training.datasets.sft_dataset import SFTDataset, SFTLowLevelDataset
path, tok_path, seq = sys.argv[1], sys.argv[2], int(sys.argv[3])
tok = MegatronTokenizer.from_pretrained(tokenizer_path=tok_path, metadata_path={"library": "sft"}, prompt_format="chatml")
cfg = GPTDatasetConfig(random_seed=1234, sequence_length=seq, blend=([path], None), split="1,0,0", tokenizer=tok,
                       reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
                       create_attention_mask=False, context_parallel_size=1)
low = SFTLowLevelDataset(path)
ds = SFTDataset(low, path, np.arange(len(low)), len(low), Split.train, cfg)
n = min(len(ds), 8)
mask = sum(int(ds[i]["loss_mask"].sum()) for i in range(n))
segs = sum(int((ds[i]["cu_seqlens"] < seq).sum()) for i in range(n))
print(f"packs {n} segments {segs} loss_tokens {mask} of {n * seq}")
EOF
)
echo "[dataset] $LOSS_TOKENS"
[[ $LOSS_TOKENS =~ loss_tokens\ ([0-9]+) ]] && (( BASH_REMATCH[1] > 0 )) || fail "no loss-mask tokens ($(tail -3 "$WORK/dataset_check.err"))"

# ---- 3. training ----
torchrun --nproc-per-node "$NPROC" --master-port "${SFT_SMOKE_PORT:-29531}" "$LAUNCHER" \
  "${TINY_MODEL_ARGS[@]}" \
  --sft --sft-tokenizer-prompt-format chatml --tokenizer-type SFTTokenizer --tokenizer-model "$TOK" \
  --train-data-path "$WORK/data/train.jsonl" --valid-data-path "$WORK/data/valid.jsonl" \
  --dataloader-inter-document-masking --no-create-attention-mask-in-dataloader \
  --dataloader-type cyclic --num-workers 1 \
  --seq-length $SEQ --micro-batch-size 1 --global-batch-size 4 --train-iters 10 \
  --lr "${SFT_SMOKE_LR:-1e-3}" --min-lr 0.0 --lr-decay-style cosine --lr-warmup-iters 2 --clip-grad 1.0 \
  --eval-interval 5 --eval-iters 1 --log-interval 1 --log-throughput \
  --save "$WORK/ckpt" --save-interval 10 --distributed-timeout-minutes 20 \
  2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}

# ---- 4. verdict ----
"$PY" - "$LOG" "$WORK/ckpt" "$RC" <<'EOF'
import math, os, re, sys
log, ckpt, rc = sys.argv[1], sys.argv[2], int(sys.argv[3])
text = open(log, errors="replace").read()
num = r"([0-9.eE+-]+|nan|inf)"
losses = [float(x) for x in re.findall(r" iteration\s+\d+/\s*\d+ \|.*? lm loss: " + num, text, re.I)]
val = re.findall(r"validation\S* loss at [^|]*\|.*? lm loss value: " + num, text, re.I)
nan_iters = [int(x) for x in re.findall(r"number of nan iterations:\s+(\d+)", text)]
problems = []
if rc != 0:
    problems.append(f"torchrun exit {rc}")
if len(losses) < 10:
    problems.append(f"{len(losses)} of 10 training losses logged")
if not all(math.isfinite(x) for x in losses):
    problems.append(f"non-finite loss {losses}")
elif len(losses) >= 6 and not sum(losses[-3:]) / 3 < sum(losses[:3]) / 3:
    problems.append(f"loss not decreasing {losses}")
if any(nan_iters):
    problems.append("nan iterations")
if not val or not all(math.isfinite(float(v)) for v in val):
    problems.append(f"validation losses {val}")
if "[after training is done]" not in text:
    problems.append("training did not finish")
if not os.path.isfile(os.path.join(ckpt, "latest_checkpointed_iteration.txt")):
    problems.append("no checkpoint")
print("losses", [round(x, 4) for x in losses], "validation", val)
print("SFT_SMOKE FAIL: " + "; ".join(problems) if problems else "SFT_SMOKE PASS")
sys.exit(1 if problems else 0)
EOF
