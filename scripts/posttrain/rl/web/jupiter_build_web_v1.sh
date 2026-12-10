#!/bin/bash
# Build the offline-web store web_v1 on a JUPITER login node (internet, local /tmp, no CPU
# limit). Resumable: each finished part is kept. Run detached:
#   setsid nohup bash $W/code/scripts/posttrain/rl/web/jupiter_build_web_v1.sh > $W/logs/web_v1.log 2>&1 &
# with the minimal code tree in $W/code (oellm_autoexp/{__init__,rl/__init__}.py,
# oellm_autoexp/rl/web/, scripts/posttrain/rl/web/). Parts:
#   1. English Wikipedia, HF parquet 20231101.en (41 files, in $W/dl or downloaded) -> local /tmp
#   2. Simple English Wikipedia, Enterprise HTML (links work)
#   3. compliant crawl of the training-data seeds (robots / X-Robots-Tag / TDMRep honoured)
#   4. merge, licence backfill, CA, finalize, coverage + crawl-decision stats; copy to $W/web_v1
# Then from the workstation: scripts/posttrain/rl/web/jupiter_to_mn5.sh $W/web_v1 \
#   /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/web_v1
set -euo pipefail
W=${W:-/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2/web}
L=${L:-/tmp/$USER/web_v1_build}
PY=${PY:-$HOME/work/venv/bin/python3}
SEEDS=${SEEDS:-$W/seeds/dolci_seeds.jsonl}
ENTERPRISE=${ENTERPRISE:-https://dumps.wikimedia.org/other/enterprise_html/runs/20250320/simplewiki-NS0-20250320-ENTERPRISE-HTML.json.tar.gz}
cd "$W/code"
export PYTHONPATH=$W/code
mkdir -p "$L" "$W/parts"
log() { echo "[web_v1 $(date +%H:%M:%S)] $*"; }

if [ ! -f "$L/enwiki.done" ]; then
  log "1. English Wikipedia (HF text)"
  if [ ! -d "$W/dl/wikipedia/20231101.en" ]; then
    $PY -c "from huggingface_hub import snapshot_download; snapshot_download('wikimedia/wikipedia', repo_type='dataset', allow_patterns=['20231101.en/*'], local_dir='$W/dl/wikipedia', max_workers=16)"
  fi
  rm -f "$L"/enwiki_text.sqlite*
  $PY -m oellm_autoexp.rl.web.wiki hf --store "$L/enwiki_text.sqlite" "$W"/dl/wikipedia/20231101.en/*.parquet
  touch "$L/enwiki.done"
fi
if [ ! -f "$L/simplewiki.done" ]; then
  log "2. Simple English Wikipedia (Enterprise HTML)"
  rm -f "$L"/simplewiki_html.sqlite*
  $PY -m oellm_autoexp.rl.web.wiki enterprise --store "$L/simplewiki_html.sqlite" --workers 24 "$ENTERPRISE"
  touch "$L/simplewiki.done"
fi
if [ ! -f "$L/crawl.done" ]; then
  log "3. crawl (resumable; opt-outs honoured)"
  $PY -m oellm_autoexp.rl.web.recorder --store "$L/crawl.sqlite" --seeds "$SEEDS" \
    --max-per-host "${MAX_PER_HOST:-30}" --limit "${MAX_SEEDS:-20000}" --workers 32 2>&1 | grep -v " INFO " || true
  touch "$L/crawl.done"
fi
log "4. merge + finish"
OUT=$L/web_v1
rm -rf "$OUT"; mkdir -p "$OUT/seeds"
cp "$L/enwiki_text.sqlite" "$OUT/web.sqlite"
$PY -m oellm_autoexp.rl.web.service merge --store "$OUT/web.sqlite" "$L/simplewiki_html.sqlite" "$L/crawl.sqlite"
$PY -m oellm_autoexp.rl.web.service license --store "$OUT/web.sqlite" --source wikipedia
$PY -m oellm_autoexp.rl.web.netem init-ca --dir "$OUT/netem_ca"
$PY -m oellm_autoexp.rl.web.service finalize --store "$OUT/web.sqlite"
base=${SEEDS%.jsonl}
cp "$SEEDS" "$OUT/seeds/seeds.jsonl"
cp "$base.wikipedia.jsonl" "$OUT/seeds/seeds.wikipedia.jsonl" 2> /dev/null || true
cp "$base.stats.json" "$OUT/seeds/seeds.stats.json" 2> /dev/null || true
[ -f "$OUT/seeds/seeds.wikipedia.jsonl" ] && $PY -m oellm_autoexp.rl.web.urls coverage \
  --seeds "$OUT/seeds/seeds.wikipedia.jsonl" --store "$OUT/web.sqlite" > "$OUT/seeds/wikipedia_coverage.json"
$PY -m oellm_autoexp.rl.web.service stats --store "$OUT/web.sqlite" > "$OUT/stats.json"
$PY - "$OUT/web.sqlite" > "$OUT/crawl_decisions.json" <<'PYX'
import json, sqlite3, sys
c = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
print(json.dumps({
    "decisions": {f"{d}:{r}": n for d, r, n in c.execute(
        "SELECT decision, reason, count(*) FROM crawl_log GROUP BY 1, 2")},
    "licenses": dict(c.execute("SELECT license, count(*) FROM licenses GROUP BY 1").fetchall())},
    indent=1))
PYX
( cd "$OUT" && sha256sum web.sqlite > web.sqlite.sha256 )
cat "$OUT/stats.json" "$OUT/crawl_decisions.json"
du -sh "$OUT"/*
cp "$L"/{simplewiki_html,crawl}.sqlite "$W/parts/" 2> /dev/null || true
rm -rf "$W/web_v1"; cp -r "$OUT" "$W/web_v1"
log "done: $W/web_v1"
