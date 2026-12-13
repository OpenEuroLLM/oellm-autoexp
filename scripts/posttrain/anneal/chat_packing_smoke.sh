#!/bin/bash
# Chat-aware packing plans (build_chat_packing_plan.py, docs/nucleus_hybrid_posttraining/anneal_packing.md) end to end
# on the tiny ambitious model, 2 GPUs. Run by scripts/posttrain/gpu_tests/run_gpu_tests.sh (suite "chatpack"), or
# alone inside the training image:
#
#   bash scripts/posttrain/anneal/chat_packing_smoke.sh <workdir>
#
# 1. data as masked_anneal_smoke.sh: synthetic conversations -> build_chat_mask_data.py (masked chat shards, BOS
#    added at load time), plain text documents; one --data-args-path mix 50 % plain + 50 % chat
# 2. arm "base": the anneal's data path without plans (sidecar, document masking + BOS, --loss-token-floor 1,
#    per-group losses chat / plain), reference-layout sampler 2 x 1, 12 steps -> builds the blend's index cache
# 3. related-document groups on the first chat shard (consecutive conversations in threes, .docgroup.npz), then
#    build_chat_packing_plan.py on base's cache (windows of 4 steps) + an offline check through Megatron's datasets
#    (check_chat_packing_plan.py, group boundaries): text samples identical, every conversation whole, groups in one
#    attention segment, loss tokens recovered
# 4. arm "plan": base + --packing-plan-path (boundaries group, the anneal default) on the same cache
# 5. CHAT_PACKING_SMOKE PASS / FAIL: both arms 12 finite steps, decreasing loss; plan arm prints its plan line;
#    "lm loss [chat]" / "[plain]" finite (per-token dataset ids); step-1 "lm loss [plain]" within 5 % of base (the
#    text samples are the same; the plan adds filler text to chat sequences); offline check PASS with more chat
#    loss tokens than base.
# Environment: OELLM_AGENT_TOKENIZER, PYTHON, NPROC (2), CHATPACK_SMOKE_PORT (29561).
set -uo pipefail
WORK=${1:?usage: chat_packing_smoke.sh <workdir>}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON:-python}
TOK=${OELLM_AGENT_TOKENIZER:-/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent}
NPROC=${NPROC:-2}
SEQ=2048
GBS=4
ITERS=12
LAUNCHER=$REPO/submodules/Megatron-LM/pretrain_hybrid.py
mkdir -p "$WORK"
WORK=$(cd "$WORK" && pwd)
cd "$REPO"
export PYTHONPATH="$REPO:$REPO/submodules/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export ENGRAM_SPARSE_GRAD=${ENGRAM_SPARSE_GRAD:-1} ENGRAM_STEP_LOOKUP=${ENGRAM_STEP_LOOKUP:-1}
export ENGRAM_STEP_GROUP=${ENGRAM_STEP_GROUP:-1} MHC_FUSED_READ=${MHC_FUSED_READ:-1}
export ANGULAR_MUOWN_COMPACT_CKPT=${ANGULAR_MUOWN_COMPACT_CKPT:-1}
# shellcheck source=../gpu_tests/tiny_ambitious_args.sh
source "$REPO/scripts/posttrain/gpu_tests/tiny_ambitious_args.sh"
fail() { echo "CHAT_PACKING_SMOKE FAIL: $*"; exit 1; }

# ---- 1. data ----
D=$WORK/data
if [ ! -f "$D/ready" ]; then
  "$PY" scripts/posttrain/sft/make_synthetic_sft.py --out-dir "$D/raw" --n 600 || fail "synthetic data"
  "$PY" scripts/posttrain/anneal/build_chat_mask_data.py --input "$D/raw/chat.jsonl" --input "$D/raw/pairs.jsonl" \
    --out-dir "$D/chat" --tokenizer "$TOK" --workers 2 --valid-fraction 0.1 --max-tokens $SEQ \
    > "$D/build.log" 2>&1 || fail "build_chat_mask_data ($(tail -3 "$D/build.log"))"
  "$PY" - "$D" "$TOK" <<'EOF' || fail "plain text"
import os, random, sys
sys.path.insert(0, "scripts/posttrain/sft")
import build_sft_jsonl as b
from transformers import AutoTokenizer
d, tok = sys.argv[1], AutoTokenizer.from_pretrained(sys.argv[2])
words = "the of and a to in is was for on that with as by at from his her an were are which this be".split()
words += "river mountain city music science history language water light forest market winter".split()
rng = random.Random(0)
def doc(n):
    s = " ".join(rng.choice(words) for _ in range(n)).capitalize() + "."
    return tok(s, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
os.makedirs(f"{d}/plain", exist_ok=True)
b.write_megatron(f"{d}/plain/text_document", [doc(rng.randint(50, 600)) for _ in range(1500)])
EOF
  touch "$D/ready"
fi
MIX=$WORK/mix.txt
{ echo "0.5 $D/plain/text_document"
  for m in "$D"/chat/*_text_document.lossmask.json; do echo "0.25 ${m%.lossmask.json}"; done; } > "$MIX"
(( $(wc -l < "$MIX") == 3 )) || fail "expected 2 chat shards: $(cat "$MIX")"

COMMON=(
  "${TINY_MODEL_ARGS[@]}" --tokenizer-model "$TOK" --data-args-path "$MIX"
  --dataloader-loss-mask-sidecar --dataloader-inter-document-masking --no-create-attention-mask-in-dataloader
  --dataloader-type cyclic --num-workers 1 --split 100,0,0 --loss-token-floor 1.0
  --data-sampler-reference-dp-size 2 --data-sampler-reference-micro-batch-size 1
  --seq-length $SEQ --micro-batch-size 1 --global-batch-size $GBS --train-iters $ITERS
  --lr 1e-3 --min-lr 0.0 --lr-decay-style constant --lr-warmup-iters 0 --clip-grad 1.0
  --log-interval 1 --distributed-timeout-minutes 20 --seed 1234 --eval-iters 0 --eval-interval 1000
  --log-loss-groups chat=/chat/ plain=/plain/ --data-cache-path "$WORK/cache"
)
run() {  # name, port, extra args...
  local name=$1 port=$2; shift 2
  mkdir -p "$WORK/$name"
  torchrun --nproc-per-node "$NPROC" --master-port "$port" "$LAUNCHER" "${COMMON[@]}" "$@" \
    > "$WORK/$name/train.log" 2>&1
  echo "[$name] exit $? ($(grep -c ' iteration ' "$WORK/$name/train.log") iteration lines)"
}

# ---- 2. arm base ----
PORT=${CHATPACK_SMOKE_PORT:-29561}
run base "$PORT"

# ---- 3. plan + offline check ----
rm -rf "$WORK/plan"
FIRST_CHAT=$(sed -n 2p "$MIX" | cut -d" " -f2)
"$PY" - "$FIRST_CHAT" <<'EOF' || fail "doc groups"
import sys
sys.path.insert(0, "scripts/posttrain/anneal")
import build_chat_packing_plan as bcp
from cds_data import IndexedTokens
n = len(IndexedTokens(sys.argv[1]).lengths)
print("grouped documents:", bcp.write_doc_groups(sys.argv[1], [f"g{i // 3}" for i in range(n)]))
EOF
"$PY" scripts/posttrain/anneal/build_chat_packing_plan.py --data-args-path "$MIX" --data-cache-path "$WORK/cache" \
  --seq-length $SEQ --global-batch-size $GBS --train-iters $ITERS --phase-start 0 --ref-dp 2 --ref-mbs 1 \
  --out "$WORK/plan" --window 4 --lookahead 8 > "$WORK/plan_build.log" 2>&1 \
  || fail "build_chat_packing_plan ($(tail -3 "$WORK/plan_build.log"))"
"$PY" scripts/posttrain/anneal/check_chat_packing_plan.py --plan "$WORK/plan" --data-args-path "$MIX" \
  --data-cache-path "$WORK/cache" --tokenizer "$TOK" --boundaries group > "$WORK/plan_check.log" 2>&1
CHECK_RC=$?

# ---- 4. arm plan ----
run plan "$((PORT + 1))" --packing-plan-path "$WORK/plan" --packing-plan-boundaries group

# ---- 5. verdict ----
"$PY" - "$WORK/base/train.log" "$WORK/plan/train.log" "$WORK/plan_check.log" "$CHECK_RC" <<'EOF'
import math, re, sys
num = r"([0-9.eE+-]+|nan|inf)"
def it_lines(path):
    return [l for l in open(path, errors="replace") if re.search(r" iteration\s+\d+/\s*\d+ \|", l)]
def field(line, key):
    m = re.search(re.escape(key) + r": " + num, line)
    return float(m.group(1)) if m else None
problems = []
arms = {}
for name, path in (("base", sys.argv[1]), ("plan", sys.argv[2])):
    L = it_lines(path)
    lm = [field(l, "lm loss") for l in L]
    arms[name] = L
    if len(lm) < 12 or any(x is None or not math.isfinite(x) for x in lm):
        problems.append(f"{name}: lm loss {lm}")
    elif not sum(lm[-3:]) / 3 < sum(lm[:3]) / 3:
        problems.append(f"{name}: loss not decreasing {lm}")
    for g in ("chat", "plain"):
        v = [field(l, f"lm loss [{g}]") for l in L]
        if sum(x is not None and math.isfinite(x) for x in v) < 6:
            problems.append(f"{name}: lm loss [{g}] {v}")
    text = open(path, errors="replace").read()
    # the plan arm stops at the end of its plans (--packing-plan-at-end exit) = the last step
    if "[after training is done]" not in text and "[exiting program at iteration 12]" not in text:
        problems.append(f"{name}: did not finish")
    print(name, "lm loss", [round(x, 3) for x in lm if x is not None])
    for g in ("chat", "plain"):
        print(name, f"lm loss [{g}]", [None if x is None else round(x, 3) for x in (field(l, f"lm loss [{g}]") for l in L)])
    print(name, "grad norm", [field(l, "grad norm") for l in L])
plan_text = open(sys.argv[2], errors="replace").read()
m = re.search(r"> packing plans: .*", plan_text)
print(m.group(0) if m else "no packing plan line")
if not m or "planned from 0 to 12" not in m.group(0) or "boundaries=group" not in m.group(0):
    problems.append("plan arm: packing plan line missing / wrong range")
if arms["base"] and arms["plan"]:
    pb, pp = field(arms["base"][0], "lm loss [plain]"), field(arms["plan"][0], "lm loss [plain]")
    if pb is None or pp is None or abs(pp - pb) > 0.05 * abs(pb):
        problems.append(f"step-1 lm loss [plain] plan {pp} vs base {pb}")
check = open(sys.argv[3], errors="replace").read()
print("".join(l for l in check.splitlines(True) if l.startswith(("ok", "FAIL", "loss tokens", "check_chat", "     "))))
if "joined to the previous one" not in check:
    problems.append("no related-document group in the plan")
if sys.argv[4] != "0" or "CHECK_CHAT_PACKING_PLAN PASS" not in check:
    problems.append("offline plan check failed")
print("CHAT_PACKING_SMOKE FAIL: " + "; ".join(problems) if problems else "CHAT_PACKING_SMOKE PASS")
sys.exit(1 if problems else 0)
EOF
