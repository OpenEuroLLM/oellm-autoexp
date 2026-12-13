#!/bin/bash
# Cooldown tooling end to end on the tiny ambitious model (docs/nucleus_hybrid_posttraining/cooldown_schedule.md §6),
# 2 GPUs, mock data, fsdp_dtensor + async save like the anneal. Inside the training image (the environment of
# scripts/posttrain/gpu_tests/login_node.sh), from the repo root:
#
#   bash scripts/posttrain/merge/cooldown_smoke.sh <workdir>
#
# 1. trunk: constant lr with min_lr = lr (as the main run saved it), 12 steps, a save every 2, online weight
#    averaging 1-sqrt over the snapshots 6, 8, 10, 12 (fp64 accumulator); it exits at 8 and resumes to 12, so the
#    accumulator goes through a save + reload in the middle of its window
# 2. merges: merge_megatron.py of the saves 6..12 with merge_weights.py's 1-sqrt weights (offline) and
#    --from-weight-avg of iter 12 (online) -> both Megatron checkpoints; every model tensor must be bit-identical
#    between the two and to an independent float64 computation from the four saves
# 3. load: Megatron loads the offline merge (--finetune) and trains 1 step at lr 0 (expert-bias rate 0, no
#    weight decay) with a save: the saved model must equal the merge to fp32 rounding (the lr-0 step still rounds a
#    few ulps in the mHC / optimizer arithmetic) and be far from the trunk's own last save
# 4. export: merge_megatron.py --format hf (the exporter on the merged reader) == export_ambitious of the merged
#    checkpoint, every safetensors tensor identical
# 5. tails from the trunk's save 6 (train_iters unchanged, --override-opt-param-scheduler, --log-lr-groups):
#    Dm = WSD minus_sqrt to min_lr 0.2 x lr over iterations 6..12; K = constant. Every param group (default,
#    residual mixer x0.25, Engram tables x2) must have min_lr = 0.2 x its own max_lr after the load, Dm's
#    lr / max_lr must be the same for every group, below 1 from the first logged step, decreasing, and 0.2 at 12;
#    K's lr = max_lr in every group.
# COOLDOWN_SMOKE PASS / FAIL. Environment: OELLM_AGENT_TOKENIZER, NPROC (2), COOLDOWN_SMOKE_PORT (29561).
set -uo pipefail
WORK=${1:?usage: cooldown_smoke.sh <workdir>}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
PY=${PYTHON:-python}
TOK=${OELLM_AGENT_TOKENIZER:-/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent}
NPROC=${NPROC:-2}
PORT=${COOLDOWN_SMOKE_PORT:-29561}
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
fail() { echo "COOLDOWN_SMOKE FAIL: $*"; exit 1; }

COMMON=(
  "${TINY_MODEL_ARGS[@]}" --tokenizer-model "$TOK" --mock-data
  --seq-length 2048 --micro-batch-size 1 --global-batch-size 4 --train-iters 12
  --engram-lr-mult 2.0 --log-interval 1 --log-lr-groups --eval-iters 0 --eval-interval 1000000
  --distributed-timeout-minutes 20 --seed 1234 --clip-grad 1.0
)
AVG=(--weight-avg-shape 1-sqrt --weight-avg-start 6 --weight-avg-interval 2 --weight-avg-end 12 --weight-avg-dtype fp64)
run() {  # name, port, extra args...
  local name=$1 port=$2; shift 2
  mkdir -p "$WORK/$name"
  torchrun --nproc-per-node "$NPROC" --master-port "$port" "$LAUNCHER" "${COMMON[@]}" "$@" \
    >> "$WORK/$name/train.log" 2>&1
  echo "[$name] exit $? ($(grep -c ' iteration ' "$WORK/$name/train.log") iteration lines)"
}

# ---- 1. trunk: constant lr (min_lr = lr), online averaging, exit at 8 + resume ----
T=$WORK/trunk
if [ ! -d "$T/ckpt/iter_0000012" ]; then
  rm -rf "$T"
  TRUNK=(--lr 1e-3 --min-lr 1e-3 --lr-decay-style constant --lr-warmup-iters 0 "${AVG[@]}"
         --save "$T/ckpt" --load "$T/ckpt" --save-interval 2 --async-save --ckpt-assume-constant-structure)
  run trunk "$PORT" "${TRUNK[@]}" --exit-interval 8
  run trunk "$((PORT + 1))" "${TRUNK[@]}"
fi
for i in 6 8 10 12; do [ -d "$T/ckpt/iter_$(printf %07d $i)" ] || fail "trunk save $i missing ($T/trunk.log)"; done
grep -q "weight averaging: resumed with 2 of 4 snapshots" "$T/train.log" || fail "accumulator not resumed at 8"

# ---- 2. offline merge vs online average ----
W=$("$PY" scripts/posttrain/merge/merge_weights.py --n 4 --shape 1-sqrt --digits 17 2> /dev/null | sed 's/^--weights //')
echo "[merge] 1-sqrt weights $W"
IN=(); for i in 6 8 10 12; do IN+=("$T/ckpt/iter_$(printf %07d $i)"); done
rm -rf "$WORK/merge_off" "$WORK/merge_on" "$WORK/hf_direct"
"$PY" scripts/posttrain/merge/merge_megatron.py --inputs "${IN[@]}" --weights "$W" --out "$WORK/merge_off" \
  > "$WORK/merge_off.log" 2>&1 || fail "offline merge ($(tail -3 "$WORK/merge_off.log"))"
"$PY" scripts/posttrain/merge/merge_megatron.py --from-weight-avg "$T/ckpt/iter_0000012" --out "$WORK/merge_on" \
  > "$WORK/merge_on.log" 2>&1 || fail "online extract ($(tail -3 "$WORK/merge_on.log"))"

# ---- 3. load the merge into Megatron, 1 step at lr 0, save -> must equal the merge ----
L=$WORK/load
rm -rf "$L"
run load "$((PORT + 2))" --lr 0.0 --min-lr 0.0 --lr-decay-style constant --weight-decay 0.0 \
  --moe-router-bias-update-rate 0.0 --load "$WORK/merge_off" --finetune --no-load-optim --no-load-rng \
  --train-iters 1 --save "$L/ckpt" --save-interval 1

# ---- 4. HF export: direct (merged reader) vs export_ambitious of the merged checkpoint ----
"$PY" scripts/posttrain/gpu_tests/args_to_config_yaml.py "$WORK/config.yaml" "${COMMON[@]}"
"$PY" scripts/posttrain/merge/merge_megatron.py --inputs "${IN[@]}" --weights "$W" --out "$WORK/hf_direct" \
  --format hf --config "$WORK/config.yaml" --tokenizer "$TOK" > "$WORK/hf_direct.log" 2>&1 \
  || fail "direct HF export ($(tail -3 "$WORK/hf_direct.log"))"
rm -rf "$WORK/hf_ckpt"
"$PY" -m oellm_autoexp.hf_export.export_ambitious --ckpt-dir "$WORK/merge_off/iter_0000012" \
  --config "$WORK/config.yaml" --out-dir "$WORK/hf_ckpt" --tokenizer "$TOK" > "$WORK/hf_ckpt.log" 2>&1 \
  || fail "export of the merged checkpoint ($(tail -3 "$WORK/hf_ckpt.log"))"

# ---- 5. tails from the trunk's save 6: Dm (1-sqrt to 0.2 x lr) and K (constant) ----
for arm in Dm K; do
  A=$WORK/tail_$arm
  rm -rf "$A"; mkdir -p "$A/ckpt"
  cp -al "$T/ckpt/iter_0000006" "$A/ckpt/"
  echo 6 > "$A/ckpt/latest_checkpointed_iteration.txt"
done
TAIL=(--lr 1e-3 --min-lr 2e-4 --lr-warmup-iters 0 --override-opt-param-scheduler --no-load-rng)
run tail_Dm "$((PORT + 3))" "${TAIL[@]}" --lr-decay-style WSD --lr-wsd-decay-style minus_sqrt \
  --lr-decay-iters 12 --lr-wsd-decay-iters 6 --load "$WORK/tail_Dm/ckpt" --save "$WORK/tail_Dm/ckpt" --save-interval 100
run tail_K "$((PORT + 4))" "${TAIL[@]}" --lr-decay-style constant \
  --load "$WORK/tail_K/ckpt" --save "$WORK/tail_K/ckpt" --save-interval 100

# ---- verdict ----
"$PY" - "$WORK" "$W" <<'EOF'
import math, re, sys
from pathlib import Path
import torch
sys.path.insert(0, "scripts/posttrain/merge")
import merge_megatron as mm

work, w = Path(sys.argv[1]), [float(x) for x in sys.argv[2].split(",")]
problems = []

def model(path):
    c = mm.Checkpoint(path)
    return {k: c.read([(k, (0,) * len(v.size), tuple(v.size))])[0] for k, v in c.tensors("model.").items()}

ins = [model(work / f"trunk/ckpt/iter_{i:07d}") for i in (6, 8, 10, 12)]
off, on = model(work / "merge_off"), model(work / "merge_on")
ref = {}
for k in ins[-1]:
    acc = None
    for m, c in zip(ins, w):
        x = m[k].to(torch.float64) * c
        acc = x if acc is None else acc.add_(x)
    ref[k] = (acc / sum(w)).to(ins[-1][k].dtype)
n_diff_on = sum(not torch.equal(off[k], on[k]) for k in off)
n_diff_ref = sum(not torch.equal(off[k], ref[k]) for k in off)
moved = max(float((off[k].double() - ins[-1][k].double()).abs().max()) for k in off)
print(f"[merge] {len(off)} model tensors; offline != online: {n_diff_on}; offline != reference: {n_diff_ref}; "
      f"max |merge - iter 12| {moved:.3e}")
if n_diff_on or n_diff_ref or set(off) != set(ins[-1]) or moved == 0.0:
    problems.append(f"merge: {n_diff_on} online / {n_diff_ref} reference mismatches, moved {moved}")
try:
    # the step at lr 0 may still round a few fp32 ulps (mHC / optimizer arithmetic): the saved model must be the merge
    # to ~1e-6 relative, and far closer to it than to the trunk's last save
    loaded = model(work / "load/ckpt")
    worst, n_exact = 0.0, 0
    for k in off:
        d = float((loaded[k].double() - off[k].double()).abs().max())
        scale = max(1.0, float(off[k].double().abs().max()))
        ref_d = float((off[k].double() - ins[-1][k].double()).abs().max())
        n_exact += d == 0.0
        worst = max(worst, d / scale)
        if d > 1e-6 * scale or (ref_d > 0 and d > 0.01 * ref_d):
            problems.append(f"load: {k} differs by {d:.3e} (merge vs iter 12: {ref_d:.3e})")
    print(f"[load] Megatron load of the merge + 1 step at lr 0 -> saved: {n_exact}/{len(off)} tensors identical, "
          f"max relative difference {worst:.2e}")
except SystemExit as e:
    problems.append(f"load: {e}")
from safetensors.torch import load_file
def hf(d):
    out = {}
    for f in sorted(Path(d).glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out
a, b = hf(work / "hf_direct"), hf(work / "hf_ckpt")
n_hf = sum(not torch.equal(a[k], b[k]) for k in b) + len(set(a) ^ set(b))
print(f"[export] {len(b)} HF tensors; direct != via merged ckpt: {n_hf}")
if n_hf or not b:
    problems.append(f"export: {n_hf} differences")

num = r"([0-9.eE+-]+|-)"
def lr_groups(log):
    rows = {}
    for line in open(log, errors="replace"):
        m = re.search(r" iteration\s+(\d+)/", line)
        g = re.search(r"lr groups: ([^|]*)\|", line)
        if m and g:
            rows[int(m.group(1))] = [tuple(float("nan") if x == "-" else float(x)
                                           for x in re.match(r"\d+=" + num + r"\[" + num + "," + num + r"\]", e).groups())
                                     for e in g.group(1).split()]
    return rows
for arm in ("Dm", "K"):
    rows = lr_groups(work / f"tail_{arm}/train.log")
    its = sorted(rows)
    print(f"[{arm}] logged iterations {its}")
    for it in its:
        print(f"[{arm}]   {it}: " + " ".join(f"{lr:.3e}/[{lo:.2e},{hi:.2e}]" for lr, lo, hi in rows[it]))
    if its[:1] != [7] or its[-1:] != [12]:
        problems.append(f"{arm}: iterations {its}")
        continue
    for it in its:
        for lr, lo, hi in rows[it]:
            if not math.isnan(lo) and not math.isclose(lo, 0.2 * hi, rel_tol=1e-6):
                problems.append(f"{arm} it {it}: min_lr {lo} != 0.2 x max_lr {hi}")
    ratios = [[lr / hi for lr, lo, hi in rows[it]] for it in its]
    if len({round(x, 9) for x in sum(ratios, [])} if arm == "K" else []) > 1 or (arm == "K" and abs(ratios[0][0] - 1) > 1e-9):
        problems.append(f"K: lr != max_lr {ratios}")
    if arm == "Dm":
        per_it = [r[0] for r in ratios]
        if any(max(r) - min(r) > 1e-4 * max(r) for r in ratios):  # the log prints 5 significant digits
            problems.append(f"Dm: groups at different points of the schedule {ratios}")
        # Megatron: lr after step it = min + (max - min)(1 - sqrt((it - 6) / 6)) for it in 7..12
        exp = [0.2 + 0.8 * (1 - math.sqrt((it - 6) / 6)) for it in its]
        if any(abs(a - b) > 1e-4 * b for a, b in zip(per_it, exp)):
            problems.append(f"Dm: lr / max_lr {per_it} != expected {exp}")
        if not per_it[0] < 1 or abs(per_it[-1] - 0.2) > 1e-9:
            problems.append(f"Dm: first {per_it[0]}, last {per_it[-1]}")
print("COOLDOWN_SMOKE FAIL: " + "; ".join(problems) if problems else "COOLDOWN_SMOKE PASS")
sys.exit(1 if problems else 0)
EOF
