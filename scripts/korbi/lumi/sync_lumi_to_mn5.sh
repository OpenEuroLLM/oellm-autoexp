#!/bin/bash
# Sync LUMI generation outputs to MN5 (run from the WORKSTATION: its ssh agent holds the BSC key; forwarded to LUMI).
# Production only (out/, tasks placed on lumi in config/posttrain/synthgen/placement.yaml); out_smoke/ is never synced.
# Shard files are append-only; rsync copies whole files, so a re-run fixes a line caught mid-write. MN5 consumers use a
# shard once its segment has ended (_provenance.jsonl / _runs/lumi/segments).
#   bash scripts/korbi/lumi/sync_lumi_to_mn5.sh prob_math            # -> MN5 <plan out_root>/prob_math/shards/
#   STEM=cool2t_v1 DRY=1 bash scripts/korbi/lumi/sync_lumi_to_mn5.sh prob_math
set -euo pipefail
TASK=${1:?task}
STEM=${STEM:-cool2t_v1}
PLAN=config/posttrain/synthgen/$STEM.yaml
B=/scratch/project_465002530/poppelko_serve
MN5_USER=${MN5_USER:-eit847786}; MOVER=${MOVER:-transfer1.bsc.es}
cd "$(dirname "$0")/../../.."
python3 - "$PLAN" "$TASK" <<'EOF'
import sys, yaml
plan, task = sys.argv[1], sys.argv[2]
lumi = (((yaml.safe_load(open("config/posttrain/synthgen/placement.yaml")).get("plans") or {}).get(plan) or {})
        .get("sites") or {}).get("lumi") or {}
if task not in lumi:
    sys.exit(f"{task} is not placed on lumi for {plan}: not syncing")
EOF
DST=$(python3 -c "import yaml;print(yaml.safe_load(open('$PLAN'))['out_root'])")
SRC=$B/out/$STEM/$TASK/
DRYF=""; [ -n "${DRY:-}" ] && DRYF="--dry-run"
echo "sync $SRC -> $MN5_USER@$MOVER:$DST/$TASK/"
ssh -A -o BatchMode=yes lumi "test -d $SRC && ssh -o BatchMode=yes $MN5_USER@$MOVER 'mkdir -p $DST/$TASK' && \
  rsync -a $DRYF --info=stats1 $SRC $MN5_USER@$MOVER:$DST/$TASK/" 2>&1 | grep -v -i "lmod\|module\|spelling\|cache file\|TCL\|#%Module\|^load \|^$"
