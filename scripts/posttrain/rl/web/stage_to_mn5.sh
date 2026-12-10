#!/bin/bash
# Copy a finished offline-web store (web.sqlite + netem_ca/) from this workstation to MN5:
#   scripts/posttrain/rl/web/stage_to_mn5.sh <store_dir> <name>
#   -> marenostrum_new:/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/<name>/
# The store must be finalized (build_store.sh does it). VERIFY=sha re-hashes on the MN5 login
# node (login processes die at 300 s CPU: fine up to ~50 GB); the default checks sizes only.
# Large stores built on JUPITER go with hpctransfer instead (no data through the workstation):
#   python3 hpctransfer.py jupiter:<store_dir>/ marenostrum_new:<dest>/ --mkpath --jobs 16 --no-perms
# (hpctransfer.py, rangehash.py, clusters.json live in ~/hpctransfer on the MN5 home).
set -euo pipefail
SRC=${1:?store dir}
NAME=${2:?name}
HOST=${MN_HOST:-marenostrum_new}
ROOT=${MN_WEB_ROOT:-/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web}
DEST=$ROOT/$NAME
[ -f "$SRC/web.sqlite" ] || { echo "no $SRC/web.sqlite" >&2; exit 1; }
[ -f "$SRC/netem_ca/ca.crt" ] || { echo "no CA in $SRC/netem_ca (netem.py init-ca)" >&2; exit 1; }
if [ -s "$SRC/web.sqlite-wal" ]; then
  echo "$SRC/web.sqlite has a WAL: run 'python -m oellm_autoexp.rl.web.service finalize' first" >&2
  exit 1
fi
MODE=$(python3 -c "import sqlite3,sys; print(sqlite3.connect(f'file:{sys.argv[1]}?mode=ro', uri=True).execute('PRAGMA journal_mode').fetchone()[0])" "$SRC/web.sqlite")
[ "$MODE" = delete ] || { echo "journal_mode=$MODE (expected delete): finalize first" >&2; exit 1; }
( cd "$SRC" && sha256sum web.sqlite > web.sqlite.sha256 )
ssh "$HOST" "mkdir -p '$DEST'"
rsync -a --partial --info=progress2 --exclude 'leaves/' \
  "$SRC/web.sqlite" "$SRC/web.sqlite.sha256" "$SRC/netem_ca" "$HOST:$DEST/"
[ -f "$SRC/stats.json" ] && rsync -a "$SRC/stats.json" "$HOST:$DEST/"
[ -d "$SRC/seeds" ] && rsync -a "$SRC/seeds" "$HOST:$DEST/"
LOCAL_SIZE=$(stat -c %s "$SRC/web.sqlite")
REMOTE_SIZE=$(ssh "$HOST" "stat -c %s '$DEST/web.sqlite'")
[ "$LOCAL_SIZE" = "$REMOTE_SIZE" ] || { echo "size mismatch $LOCAL_SIZE vs $REMOTE_SIZE" >&2; exit 1; }
if [ "${VERIFY:-size}" = sha ]; then
  ssh "$HOST" "cd '$DEST' && sha256sum -c web.sqlite.sha256"
fi
# group-readable for the shared hybrid_nucleus tree; the CA keys stay private
ssh "$HOST" "chmod -R g+rX '$DEST' && chmod 600 '$DEST'/netem_ca/*.key"
echo "[stage_to_mn5] $SRC -> $HOST:$DEST ($LOCAL_SIZE bytes)"
