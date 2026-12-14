#!/bin/bash
# First synthetic-data batch against ONE served teacher endpoint: every generator with a small n, then stats and
# the conversation rows for build_chat_mask_data.py (docs/nucleus_hybrid_posttraining/synthetic_data.md §9).
#
#   URL=http://<head>:8200/v1 WORK=/gpfs/scratch/ehpc533/hybrid_nucleus/traces/gen_v0 \
#     bash scripts/posttrain/traces/synth_batch_mn5.sh
#
# Sizes per generator come from the environment (N_NOTHINK=..., default small); the item files come from
# build_synth_items.py (ITEMS dir, default <WORK>/../items_v0). `chat` needs no items. Outputs are resumable:
# an id already in the output file is skipped, so a rerun continues where the previous stopped.
#
# Deps: PYTHONPATH must see the repo and the IF checkers (posttrain_ifdeps/pylibs); the language filter wants
# fastText (OELLM_LID_MODEL), else the weak stop-word fallback is used.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
REPO=${REPO:-$(pwd)}
URL=${URL:?set URL (http://head:port/v1)}
WORK=${WORK:?set WORK (output dir)}
ITEMS=${ITEMS:-$(dirname "$WORK")/items_v0}
CFG=${CFG:-$REPO/config/posttrain/traces/synth_v0.yaml}
TEACHER=${TEACHER:-ds41flash}
AUX=${AUX:-ds41flash_nothink}
CONC=${CONC:-64}
PY=${PY:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/autoexp_env/bin/python}
IFDEPS=${IFDEPS:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/posttrain_ifdeps}
export PYTHONPATH="$REPO:$IFDEPS/pylibs${PYTHONPATH:+:$PYTHONPATH}"
export OELLM_LID_MODEL=${OELLM_LID_MODEL:-$IFDEPS/lid.176.ftz}
export NLTK_DATA=${NLTK_DATA:-$IFDEPS/nltk_data} OELLM_NLTK_DATA=${OELLM_NLTK_DATA:-$IFDEPS/nltk_data}

N_NOTHINK=${N_NOTHINK:-64} N_BRIDGE=${N_BRIDGE:-32} N_MTIF=${N_MTIF:-16} N_SAFETY=${N_SAFETY:-32}
N_IDENTITY=${N_IDENTITY:-16} N_LEVELS=${N_LEVELS:-8} N_CHAT=${N_CHAT:-16}
mkdir -p "$WORK"
S="$PY scripts/posttrain/traces/synth_data.py"

run() {  # $1 = generator, $2 = n, rest = extra args
  local gen=$1 n=$2; shift 2
  echo "=== $gen n=$n $(date +%T)"
  $S run --config "$CFG" --teacher "$TEACHER" --aux-teacher "$AUX" --url "$URL" \
    --gen "$gen" --n "$n" --concurrency "$CONC" --shuffle --out "$WORK/$gen.jsonl" "$@" 2>&1 | tail -3
}

run nothink  "$N_NOTHINK"  --items "$ITEMS/nothink.jsonl"
run bridge   "$N_BRIDGE"   --items "$ITEMS/bridge.jsonl"
run mtif     "$N_MTIF"     --items "$ITEMS/mtif.jsonl"
run safety   "$N_SAFETY"   --items "$ITEMS/safety.jsonl"
run identity "$N_IDENTITY" --items "$ITEMS/identity.jsonl"
run levels   "$N_LEVELS"   --items "$ITEMS/levels.jsonl"
run chat     "$N_CHAT"

echo "=== stats $(date +%T)"
$S stats --records "$WORK"/*.jsonl --out "$WORK/stats.json" 2>&1 | tail -40
echo "=== export"
$S export --records "$WORK"/*.jsonl --out "$WORK/synth_sft.jsonl" 2>&1 | tail -2
echo "done $(date +%T)"
