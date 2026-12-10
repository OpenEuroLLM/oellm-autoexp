#!/bin/bash
# Build an offline-web store on a machine WITH internet (this workstation for now; the JUPITER
# login nodes for the full-scale build, once JUPITER access is back). Steps, each skippable:
#   1. URL seeds from training data   (urls.py extract; INPUTS)
#   2. polite crawl of the seeds      (recorder.py; resumable, skips cached + failed URLs)
#   3. Wikipedia from dumps           (wiki.py; WIKI_HF parquet files/URLs, WIKI_ENTERPRISE)
#   4. coverage of the training data's Wikipedia URLs
#   5. offline CA                     (netem.py init-ca -> OUT/netem_ca)
#   6. finalize                       (WAL checkpoint, journal DELETE, FTS optimize, VACUUM)
#
#   OUT=/path/store INPUTS="sft/*.jsonl.zst rl_tasks/*.jsonl" \
#   WIKI_HF="https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet" \
#     bash scripts/posttrain/rl/web/build_store.sh
#
# Knobs: PY (python), MAX_SEEDS (0 = all), MAX_PER_HOST (0 = no cap), WORKERS (16),
#   FOLLOW (links per page, 0), FOLLOW_POLICY (same-host|policy|any), POLICY (json),
#   MIN_HOST_INTERVAL (1.0 s), MAX_BYTES (2 MiB), WIKI_ENTERPRISE_LIMIT (0), DL (download dir,
#   default OUT/dl; delete it after the build), SKIP_FINALIZE=1.
# Then: scripts/posttrain/rl/web/stage_to_mn5.sh "$OUT" <name>
set -euo pipefail
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${PY:-python3}
OUT=${OUT:?set OUT to the store directory}
mkdir -p "$OUT"
STORE=$OUT/web.sqlite
DL=${DL:-$OUT/dl}
log() { echo "[build_store $(date +%H:%M:%S)] $*"; }

if [ -n "${INPUTS:-}" ]; then
  log "1. seeds from: $INPUTS"
  # shellcheck disable=SC2086
  $PY -m oellm_autoexp.rl.web.urls extract --out "$OUT/seeds/seeds.jsonl" \
    ${POLICY:+--policy "$POLICY"} ${FIELDS:+--fields $FIELDS} \
    ${MAX_RECORDS:+--max-records "$MAX_RECORDS"} $INPUTS
fi

if [ -s "$OUT/seeds/seeds.jsonl" ] && [ "${SKIP_CRAWL:-0}" != 1 ]; then
  log "2. crawl $(wc -l < "$OUT/seeds/seeds.jsonl") seeds (max ${MAX_SEEDS:-all}, per host ${MAX_PER_HOST:-no cap})"
  $PY -m oellm_autoexp.rl.web.recorder --store "$STORE" --seeds "$OUT/seeds/seeds.jsonl" \
    --workers "${WORKERS:-16}" --limit "${MAX_SEEDS:-0}" --max-per-host "${MAX_PER_HOST:-0}" \
    --follow-links "${FOLLOW:-0}" --follow-policy "${FOLLOW_POLICY:-same-host}" \
    ${POLICY:+--policy "$POLICY"} --min-host-interval "${MIN_HOST_INTERVAL:-1.0}" \
    --max-bytes "${MAX_BYTES:-2097152}"
fi

if [ -n "${WIKI_HF:-}" ]; then
  log "3a. Wikipedia (HF parquet): $WIKI_HF"
  # shellcheck disable=SC2086
  $PY -m oellm_autoexp.rl.web.wiki hf --store "$STORE" --download-dir "$DL" $WIKI_HF
fi
if [ -n "${WIKI_ENTERPRISE:-}" ]; then
  log "3b. Wikipedia (Enterprise HTML): $WIKI_ENTERPRISE"
  # shellcheck disable=SC2086
  $PY -m oellm_autoexp.rl.web.wiki enterprise --store "$STORE" \
    --limit "${WIKI_ENTERPRISE_LIMIT:-0}" $WIKI_ENTERPRISE
fi

if [ -s "$OUT/seeds/seeds.wikipedia.jsonl" ] && [ -f "$STORE" ]; then
  log "4. coverage of the training data's Wikipedia URLs"
  $PY -m oellm_autoexp.rl.web.urls coverage --seeds "$OUT/seeds/seeds.wikipedia.jsonl" \
    --store "$STORE" | tee "$OUT/seeds/wikipedia_coverage.json"
fi

log "5. offline CA"
$PY -m oellm_autoexp.rl.web.netem init-ca --dir "$OUT/netem_ca"

if [ "${SKIP_FINALIZE:-0}" != 1 ] && [ -f "$STORE" ]; then
  log "6. finalize"
  $PY -m oellm_autoexp.rl.web.service finalize --store "$STORE"
fi
$PY -m oellm_autoexp.rl.web.service stats --store "$STORE" | tee "$OUT/stats.json"
du -sh "$OUT"/* | sed 's/^/[build_store] /'
