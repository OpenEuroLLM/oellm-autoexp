#!/bin/bash
# Generate the three tool-environment task sets (oellm_autoexp/rl/envs) and stage them to MN5.
#   WEB_STORE=/path/simplewiki_v1/web.sqlite OUT=/path/tool_envs bash scripts/posttrain/rl/envs/build_tool_envs.sh
# -> $OUT/{web_multihop,data_analysis,repo_bugfix}_{train,val}.jsonl (+ build.log), then, unless NO_STAGE=1,
#    rsync to $MN_HOST:$MN_DEST (default /gpfs/projects/ehpc533/users/korbip/data/posttrain/rl_tasks/tool_envs).
# The web store is built with scripts/posttrain/rl/web/build_store.sh (WIKI_HF=<Simple English parquet>) and staged
# with scripts/posttrain/rl/web/stage_to_mn5.sh <dir> simplewiki_v1. Knobs: SEED (0), N_WEB (800), N_DATA (440),
# N_BUG (330), VAL_FRAC (0.1), PY. Then on MN5 (training image):
#   python -m oellm_autoexp.rl.envs.smoke --tasks $MN_DEST/*_val.jsonl --n 5 --web-store <store>
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-python3}
OUT=${OUT:?set OUT}
SEED=${SEED:-0}
VAL=${VAL_FRAC:-0.1}
mkdir -p "$OUT"
{
  if [ -n "${WEB_STORE:-}" ]; then
    $PY -m oellm_autoexp.rl.envs.web_multihop --store "$WEB_STORE" --n "${N_WEB:-800}" --seed "$SEED" \
      --val-frac "$VAL" --out "$OUT/web_multihop_train.jsonl"
  fi
  $PY -m oellm_autoexp.rl.envs.data_analysis --n "${N_DATA:-440}" --seed "$SEED" --val-frac "$VAL" \
    --out "$OUT/data_analysis_train.jsonl"
  $PY -m oellm_autoexp.rl.envs.repo_bugfix --n "${N_BUG:-330}" --seed "$SEED" --val-frac "$VAL" \
    --out "$OUT/repo_bugfix_train.jsonl"
} 2>&1 | tee "$OUT/build.log"
( cd "$OUT" && sha256sum ./*.jsonl > SHA256SUMS && wc -l ./*.jsonl && du -sh . )
if [ "${NO_STAGE:-0}" != 1 ]; then
  HOST=${MN_HOST:-marenostrum_new}
  DEST=${MN_DEST:-/gpfs/projects/ehpc533/users/korbip/data/posttrain/rl_tasks/tool_envs}
  ssh "$HOST" "mkdir -p '$DEST'"
  rsync -a "$OUT"/*.jsonl "$OUT/SHA256SUMS" "$OUT/build.log" "$HOST:$DEST/"
  ssh "$HOST" "cd '$DEST' && sha256sum -c --quiet SHA256SUMS && echo '[build_tool_envs] staged + verified: $DEST'"
fi
