#!/bin/bash
# Q1 on the MareNostrum login node's H100s (quant_probe_login.py): an export view, the plan, four owner processes
# holding the GPU memory (cuipc.py, asleep), then worker processes until the task list is done. Every process stays
# under the login node's 300 s CPU limit. Run from a synced snapshot, in the background:
#
#   setsid nohup bash scripts/korbi/campaign_midtraining/quant_probe_login.sh <export> <out> [probe args] \
#       > <out>.log 2>&1 < /dev/null &
set -u
BASE=$1
OUT=$2
shift 2
ROOT=$(pwd)
SCRIPTS=${Q1_SCRIPTS:-$ROOT/scripts/korbi/campaign_midtraining}  # dev copies for a test
SIF=${Q1_SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
mkdir -p "$OUT"
cat SYNC_STAMP > "$OUT/sync_stamp.txt" 2>/dev/null
# an export view: hard links to the immutable weights; this checkout's model code (atomic replace)
VIEW=${BASE}_probe
[ -d "$VIEW" ] || cp -al "$BASE" "$VIEW"
for f in oellm_ambitious/configuration_oellm_ambitious.py oellm_ambitious/modeling_oellm_ambitious.py \
         oellm_ambitious/mhc_kernels.py oellm_ambitious/oellm_kernels.py \
         oellm_ambitious/sparse_attention.py oellm_ambitious/page_sparse.py oellm_ambitious/sparse_variants.py \
         oellm_hybrid/configuration_oellm_hybrid.py oellm_hybrid/modeling_oellm_hybrid.py; do
  cp -L "oellm_autoexp/hf_export/$f" "$VIEW/$(basename $f).new" && mv "$VIEW/$(basename $f).new" "$VIEW/$(basename $f)"
done
D=${Q1_DATA:-/gpfs/projects/ehpc533/users/korbip/data/v8ml-valid}
DATA=""
for s in web_en multilingual code math reasoning long_64k; do DATA="$DATA${DATA:+,}$s=$D/${s}_text_document"; done
[ -n "${Q1_DATA_SPEC:-}" ] && DATA=$Q1_DATA_SPEC
# the image's own cache paths (/workspace/cache) are read-only: every cache explicitly, inside the container
C=/gpfs/projects/ehpc533/users/korbip/hybrid_v019/cache
KV=("PYTHONPATH=$ROOT:$ROOT/flash-linear-attention:$ROOT/submodules/cute_kernels"
    "HF_HOME=$C/hf" "HF_MODULES_CACHE=$C/hf/modules" "TORCHINDUCTOR_CACHE_DIR=$C/inductor"
    "TRITON_CACHE_DIR=$C/triton" TORCHINDUCTOR_FX_GRAPH_CACHE=1 OMP_NUM_THREADS=2
    OELLM_HF_PIPELINE=0 CC=gcc CXX=g++ HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
# on the login node every python runs in its own container; inside a job step (already in the image) directly
if [ -n "${SINGULARITY_CONTAINER:-}${APPTAINER_CONTAINER:-}" ]; then
  RUN=(env "${KV[@]}" python3)
else
  module load singularity/4.1.5 >/dev/null 2>&1
  RUN=(singularity exec --nv --bind /gpfs)
  for kv in "${KV[@]}"; do RUN+=(--env "$kv"); done
  RUN+=("$SIF" python3)
fi
py() {
  "${RUN[@]}" "$SCRIPTS/$@" 2>&1 | grep -v "compat/lib\|_pytree.py\|SyntaxWarning\|quant_api.py\|Configuration class for"
  return "${PIPESTATUS[0]}"
}
ARGS=(--model "$VIEW" --out "$OUT" --data "$DATA" "$@")
if [ ! -f "$OUT/manifest.json" ]; then
  py quant_probe_login.py plan "${ARGS[@]}" || { echo "[q1] plan failed"; exit 1; }
fi
OWNERS=()
cleanup() { for p in "${OWNERS[@]}"; do kill "$p" 2>/dev/null; done; }
trap cleanup EXIT INT TERM
# owners: fresh memory (the previous run's buffers died with their owners), so the state restarts at the loading
rm -f "$OUT"/handle_gpu*.bin
python3 - "$OUT/state.json" <<'PY'
import json, os, sys
p = sys.argv[1]
if os.path.exists(p):
    s = json.load(open(p))
    s["done"] = [t for t in s["done"] if not t.startswith(("load:", "set:", "eset:"))]
    s["layer_src"], s["engram_src"] = {}, {}
    json.dump(s, open(p, "w"))
PY
readarray -t SIZES < <(python3 -c "import json,sys; print('\n'.join(map(str, json.load(open(sys.argv[1]))['gpu_bytes'])))" "$OUT/manifest.json")
for g in "${!SIZES[@]}"; do
  [ "${SIZES[$g]}" -gt 0 ] || continue
  "${RUN[@]}" "$SCRIPTS/cuipc.py" \
      "$g" "${SIZES[$g]}" "$OUT/handle_gpu$g.bin" > "$OUT/owner_gpu$g.log" 2>&1 &
  OWNERS+=($!)
done
for g in "${!SIZES[@]}"; do
  [ "${SIZES[$g]}" -gt 0 ] || continue
  for i in $(seq 120); do [ -s "$OUT/handle_gpu$g.bin" ] && break; sleep 1; done
  [ -s "$OUT/handle_gpu$g.bin" ] || { echo "[q1] owner $g did not start:"; cat "$OUT/owner_gpu$g.log"; exit 1; }
done
echo "[q1] owners up: ${OWNERS[*]}"
fails=0
last=""
while :; do
  py quant_probe_login.py run "${ARGS[@]}"
  rc=$?
  [ $rc -eq 0 ] && { echo "[q1] done"; break; }
  now=$(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['done']))" "$OUT/state.json" 2>/dev/null)
  if [ $rc -ne 75 ]; then
    [ "$now" = "$last" ] && fails=$((fails + 1)) || fails=1
    echo "[q1] worker exit $rc (tasks done: $now, failures without progress: $fails)"
    [ $fails -ge 3 ] && { echo "[q1] giving up"; exit 1; }
  fi
  last=$now
done
