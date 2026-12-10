#!/bin/bash
# On a compute node (inside the training image): copy an offline-web store to node-local disk
# and start the replay service (search / fetch + HTTP and HTTPS proxy) once per node.
#
#   bash scripts/posttrain/rl/web/stage_and_serve.sh <shared_store_dir> [local_dir] [port]
#     shared_store_dir  e.g. /gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/<name>
#                       (web.sqlite + netem_ca/, from stage_to_mn5.sh)
#     local_dir         default /tmp/oellm_rl_web   (node-local; matches config/posttrain/rl_envs)
#     port              default 8765                (web_autostart.port in the env config)
#
# Idempotent and safe to call from every task of a node (flock): the copy happens once, a
# healthy service is reused. Writes <local_dir>/netem.env (proxy + CA exports, for manual
# use; the RL agents get the same settings through the env config's `netem:` block).
# The service is detached and ends with the job; stop it with: kill $(cat <local_dir>/service.pid)
# Env: OELLM_PY (python, default python3), WEB_WAIT_S (start-up timeout, default 120).
set -euo pipefail
SRC=${1:?shared store dir}
LOCAL=${2:-/tmp/oellm_rl_web}
PORT=${3:-8765}
cd "$(dirname "$0")/../../../.."
export PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}
PY=${OELLM_PY:-python3}
BASE=http://127.0.0.1:$PORT
healthy() { $PY -c "import sys; from oellm_autoexp.rl.web.service import health; sys.exit(0 if health('$BASE') else 1)"; }

mkdir -p "$LOCAL"
exec 9> "$LOCAL/.stage.lock"
flock 9
if healthy; then
  echo "[web] service already up on $BASE"
else
  [ -f "$SRC/web.sqlite" ] || { echo "[web] no $SRC/web.sqlite" >&2; exit 1; }
  SIZE=$(stat -c %s "$SRC/web.sqlite")
  if [ "$(stat -c %s "$LOCAL/web.sqlite" 2> /dev/null || echo 0)" != "$SIZE" ]; then
    AVAIL=$(df -B1 --output=avail "$LOCAL" | tail -1)
    [ "$AVAIL" -gt "$SIZE" ] || { echo "[web] $LOCAL: $AVAIL bytes free < store $SIZE" >&2; exit 1; }
    T0=$(date +%s)
    cp "$SRC/web.sqlite" "$LOCAL/web.sqlite.tmp" && mv "$LOCAL/web.sqlite.tmp" "$LOCAL/web.sqlite"
    echo "[web] staged $SIZE bytes in $(( $(date +%s) - T0 )) s"
  fi
  mkdir -p "$LOCAL/netem_ca"
  chmod 700 "$LOCAL/netem_ca"
  cp "$SRC"/netem_ca/{ca.crt,ca.key,leaf.key} "$LOCAL/netem_ca/"
  chmod 600 "$LOCAL"/netem_ca/*.key
  # public/: this node's system CAs + ours, with node-local paths (wgetrc)
  $PY -m oellm_autoexp.rl.web.netem init-ca --dir "$LOCAL/netem_ca" > /dev/null
  setsid nohup $PY -m oellm_autoexp.rl.web.service serve --store "$LOCAL/web.sqlite" \
    --host 127.0.0.1 --port "$PORT" --readonly --proxy --ca-dir "$LOCAL/netem_ca" \
    > "$LOCAL/service.log" 2>&1 < /dev/null 9>&- &
  echo $! > "$LOCAL/service.pid"
  for _ in $(seq 1 $(( ${WEB_WAIT_S:-120} * 2 ))); do
    healthy && break
    kill -0 "$(cat "$LOCAL/service.pid")" 2> /dev/null || { echo "[web] service died:" >&2; tail -20 "$LOCAL/service.log" >&2; exit 1; }
    sleep 0.5
  done
  healthy || { echo "[web] service not healthy on $BASE" >&2; tail -20 "$LOCAL/service.log" >&2; exit 1; }
  echo "[web] service up on $BASE (pid $(cat "$LOCAL/service.pid"), store $LOCAL/web.sqlite)"
fi
$PY -m oellm_autoexp.rl.web.netem env --shell --proxy "$BASE" --dir "$LOCAL/netem_ca" > "$LOCAL/netem.env"
