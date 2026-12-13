#!/bin/bash
# Masked chat documents inside a pretraining blend, end to end on the tiny ambitious model (docs/
# nucleus_hybrid_posttraining/single_phase_anneal.md). Run by scripts/posttrain/gpu_tests/run_gpu_tests.sh (suite
# "anneal"), or alone (2 GPUs):
#
#   bash scripts/posttrain/anneal/masked_anneal_smoke.sh <workdir>
#
# 1. data: synthetic conversations (make_synthetic_sft.py) -> build_chat_mask_data.py (masked chat shards +
#    held-out valid shard); plain text documents (no sidecar); a copy of the chat shards whose weight table is
#    [0, 0] (every token masked)
# 2. arm A "blend": 50 % plain + 50 % masked chat, --dataloader-loss-mask-sidecar, --log-loss-groups chat / plain,
#    document masking + BOS as the anneal, fixed validation on the chat valid shard (assistant-only loss) and plain
#    text; 12 steps, validation at 6 / 12
# 3. arm Z "all masked": 100 % of the all-masked copy, no aux / z losses, weight decay 0: the loss gradient is
#    exactly zero through the whole stack -> grad norm 0.000 every step
# 3b. arm F "floor": arm A with --loss-token-floor 1 (the anneal default: a token mean with a constant
#    denominator); the same data and init, so step 1 logs the same lm loss (the report keeps the true count) and a
#    smaller grad norm (the masked chat samples, ~46 % loss tokens, are no longer renormalized to a full sample)
# 4. MASKED_ANNEAL_SMOKE PASS / FAIL: A finite + decreasing lm loss, finite "lm loss [chat]" and "lm loss [plain]"
#    every step, both validation sets finite; Z grad norm 0 at every step, its losses 0; F finite + decreasing, its
#    step-1 lm loss = A's, its step-1 grad norm < A's.
# Environment: OELLM_AGENT_TOKENIZER, PYTHON, NPROC (2), MASKED_SMOKE_PORT (29541), MASKED_SMOKE_LR (1e-3).
set -uo pipefail
WORK=${1:?usage: masked_anneal_smoke.sh <workdir>}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON:-python}
TOK=${OELLM_AGENT_TOKENIZER:-/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent}
NPROC=${NPROC:-2}
SEQ=2048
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
fail() { echo "MASKED_ANNEAL_SMOKE FAIL: $*"; exit 1; }

# ---- 1. data ----
D=$WORK/data
if [ ! -f "$D/ready" ]; then
  "$PY" scripts/posttrain/sft/make_synthetic_sft.py --out-dir "$D/raw" --n 600 || fail "synthetic data"
  "$PY" scripts/posttrain/anneal/build_chat_mask_data.py --input "$D/raw/chat.jsonl" --input "$D/raw/pairs.jsonl" \
    --out-dir "$D/chat" --tokenizer "$TOK" --workers 2 --valid-fraction 0.1 --max-tokens $SEQ \
    > "$D/build.log" 2>&1 || fail "build_chat_mask_data ($(tail -3 "$D/build.log"))"
  "$PY" - "$D" "$TOK" <<'EOF' || fail "plain text / all-masked copy"
import json, os, random, sys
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
for split, n in (("plain", 1500), ("plain_valid", 60)):
    os.makedirs(f"{d}/{split}", exist_ok=True)
    b.write_megatron(f"{d}/{split}/text_document", [doc(rng.randint(50, 600)) for _ in range(n)])
# all-masked copy of the chat shards: same .bin/.idx/.lossmask (hard links), weight table [0, 0]
os.makedirs(f"{d}/chat_zero", exist_ok=True)
for name in sorted(os.listdir(f"{d}/chat")):
    if name.endswith(".lossmask.json"):
        pre = name[: -len(".lossmask.json")]
        for ext in (".bin", ".idx", ".lossmask"):
            dst = f"{d}/chat_zero/{pre}{ext}"
            if not os.path.exists(dst):
                os.link(f"{d}/chat/{pre}{ext}", dst)
        meta = json.load(open(f"{d}/chat/{name}"))
        meta["weights"] = [0.0, 0.0]
        json.dump(meta, open(f"{d}/chat_zero/{name}", "w"))
EOF
  touch "$D/ready"
fi
CHAT=() ; ZERO=()
for m in "$D"/chat/*_text_document.lossmask.json; do
  p=${m%.lossmask.json}; CHAT+=(0.25 "$p"); ZERO+=(0.5 "$D/chat_zero/$(basename "$p")")
done
(( ${#CHAT[@]} == 4 )) || fail "expected 2 chat shards, got ${#CHAT[@]} entries"
CHAT_VALID=$(ls "$D"/chat/valid/chat_*_text_document.idx | head -1); CHAT_VALID=${CHAT_VALID%.idx}
echo "[data] chat shards: ${CHAT[*]}"; grep -A4 '"train"' "$D/chat/manifest.json" | tr -d '\n '; echo

COMMON=(
  "${TINY_MODEL_ARGS[@]}" --tokenizer-model "$TOK"
  --dataloader-loss-mask-sidecar --dataloader-inter-document-masking --no-create-attention-mask-in-dataloader
  --dataloader-type cyclic --num-workers 1 --split 100,0,0
  --seq-length $SEQ --micro-batch-size 1 --global-batch-size 4 --train-iters 12
  --min-lr 0.0 --lr-decay-style constant --lr-warmup-iters 0 --clip-grad 1.0
  --log-interval 1 --distributed-timeout-minutes 20 --seed 1234
)
run() {  # name, port, extra args...
  local name=$1 port=$2; shift 2
  mkdir -p "$WORK/$name"
  torchrun --nproc-per-node "$NPROC" --master-port "$port" "$LAUNCHER" "${COMMON[@]}" \
    --data-cache-path "$WORK/$name/cache" "$@" > "$WORK/$name/train.log" 2>&1
  echo "[$name] exit $? ($(grep -c ' iteration ' "$WORK/$name/train.log") iteration lines)"
}

# ---- 2. arm A: blend of plain + masked chat ----
run blend "${MASKED_SMOKE_PORT:-29541}" --data-path 0.5 "$D/plain/text_document" "${CHAT[@]}" \
  --lr "${MASKED_SMOKE_LR:-1e-3}" --log-loss-groups chat=/chat/ plain=/plain/ \
  --fixed-valid-data-path "$CHAT_VALID" "$D/plain_valid/text_document" --validation-set-names chat plain \
  --fixed-valid-seq-lengths $SEQ $SEQ --eval-interval 6 --eval-iters 1

# ---- 3. arm Z: every token masked -> zero loss gradient ----
run allmasked "$((${MASKED_SMOKE_PORT:-29541} + 1))" --data-path "${ZERO[@]}" --lr 1e-3 \
  --moe-aux-loss-coeff 0.0 --output-z-loss-coeff 0.0 --weight-decay 0.0 --optimizer adam \
  --log-loss-groups chat=/chat_zero/ \
  --eval-iters 0 --eval-interval 1000

# ---- 3b. arm F: arm A with --loss-token-floor 1 ----
run floor "$((${MASKED_SMOKE_PORT:-29541} + 2))" --data-path 0.5 "$D/plain/text_document" "${CHAT[@]}" \
  --lr "${MASKED_SMOKE_LR:-1e-3}" --log-loss-groups chat=/chat/ plain=/plain/ --loss-token-floor 1.0 \
  --eval-iters 0 --eval-interval 1000

# ---- 4. verdict ----
"$PY" - "$WORK/blend/train.log" "$WORK/allmasked/train.log" "$WORK/floor/train.log" <<'EOF'
import math, re, sys
num = r"([0-9.eE+-]+|nan|inf)"
def it_lines(path):
    return [l for l in open(path, errors="replace") if re.search(r" iteration\s+\d+/\s*\d+ \|", l)]
def field(line, key):
    m = re.search(re.escape(key) + r": " + num, line)
    return float(m.group(1)) if m else None
problems = []
A, Z = it_lines(sys.argv[1]), it_lines(sys.argv[2])
la = [field(l, "lm loss") for l in A]
chat = [field(l, "lm loss [chat]") for l in A]
plain = [field(l, "lm loss [plain]") for l in A]
text = open(sys.argv[1], errors="replace").read()
vals = re.findall(r"validation[^\n]*?\b(chat|plain)\b[^\n]*?lm loss value: " + num, text)
if len(la) < 12 or any(x is None or not math.isfinite(x) for x in la):
    problems.append(f"A: lm loss {la}")
elif not sum(la[-3:]) / 3 < sum(la[:3]) / 3:
    problems.append(f"A: loss not decreasing {la}")
# a group can be absent from a 4-sample batch (logged NaN -> not printed): require most steps
if sum(x is not None and math.isfinite(x) for x in chat) < 6 or sum(x is not None for x in plain) < 6:
    problems.append(f"A: group losses chat {chat} plain {plain}")
if "[after training is done]" not in text:
    problems.append("A: did not finish")
for name in ("chat", "plain"):
    v = [float(x) for n, x in vals if n == name]
    if not v or not all(math.isfinite(x) for x in v):
        problems.append(f"A: validation {name} {v}")
gz = [field(l, "grad norm") for l in Z]
lz = [field(l, "lm loss") for l in Z]
if len(gz) < 12 or any(g is None or g != 0.0 for g in gz):
    problems.append(f"Z: grad norm {gz}")
if any(x not in (None, 0.0) for x in lz):
    problems.append(f"Z: lm loss {lz}")
print("A lm loss", [round(x, 3) for x in la if x is not None])
print("A lm loss [chat]", [None if x is None else round(x, 3) for x in chat])
print("A lm loss [plain]", [None if x is None else round(x, 3) for x in plain])
print("A grad norm", [field(l, "grad norm") for l in A])
print("A validation", vals)
print("Z grad norm", gz, "Z lm loss", lz)
F = it_lines(sys.argv[3])
lf = [field(l, "lm loss") for l in F]
gf, ga = [field(l, "grad norm") for l in F], [field(l, "grad norm") for l in A]
if len(lf) < 12 or any(x is None or not math.isfinite(x) for x in lf) or not sum(lf[-3:]) < sum(lf[:3]):
    problems.append(f"F: lm loss {lf}")
elif not (abs(lf[0] - la[0]) <= 1e-3 * abs(la[0]) and gf[0] is not None and ga[0] is not None and gf[0] < ga[0]):
    problems.append(f"F: step 1 lm loss {lf[0]} vs A {la[0]}, grad norm {gf[0]} vs A {ga[0]}")
print("F lm loss", [round(x, 3) for x in lf if x is not None])
print("F lm loss [chat]", [None if x is None else round(x, 3) for x in (field(l, "lm loss [chat]") for l in F)])
print("F grad norm", gf)
print("MASKED_ANNEAL_SMOKE FAIL: " + "; ".join(problems) if problems else "MASKED_ANNEAL_SMOKE PASS")
sys.exit(1 if problems else 0)
EOF
