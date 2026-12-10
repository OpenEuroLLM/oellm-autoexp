#!/bin/bash
# Copy a directory (e.g. a finished offline-web store) from JUPITER to MN5 when hpctransfer cannot
# open its own JUPITER logins (TOTP). It reuses the authenticated `ssh jupiter` control master and
# forwards this machine's ssh agent to it, as hpctransfer does (-R socket; no extra session).
# Then it starts ONE detached job on the JUPITER login node, which splits files larger than PART
# and rsyncs the pieces in parallel (STREAMS outbound connections to the BSC transfer nodes, not
# mux sessions). The job is polled with one short ssh call per POLL_S seconds; MN5 joins the
# pieces and checks sha256. No data passes through this machine.
#
#   scripts/posttrain/rl/web/jupiter_to_mn5.sh <jupiter_dir> <mn5_dir> [STREAMS=16] [PART=2G]
#
# Env: J_HOST (jupiter), MN_HOST (marenostrum_new), MN_USER (eit847786), J_TMP (JUPITER local
#      scratch for the pieces, default /tmp), POLL_S (60).
# The JUPITER control master is shared by every agent and sshd allows ~10 sessions on it: this
# script holds at most one at a time and never for long. 12 MB/s per stream was measured.
set -euo pipefail
SRC=${1:?jupiter dir}
DST=${2:?mn5 dir}
STREAMS=${3:-16}
PART=${4:-2G}
J=${J_HOST:-jupiter}
M=${MN_HOST:-marenostrum_new}
MU=${MN_USER:-eit847786}
TAG=jx_$$_$RANDOM
SOCK=/tmp/hpct_$TAG.sock
WORK=${J_TMP:-/tmp}/$TAG
: "${SSH_AUTH_SOCK:?needs an ssh agent with the MN5 key}"
ssh -O check "$J" > /dev/null 2>&1 || { echo "no '$J' control master (log in once interactively)" >&2; exit 1; }
ssh -o StreamLocalBindUnlink=yes -O forward -R "$SOCK:$SSH_AUTH_SOCK" "$J"
cleanup() { ssh -O cancel -R "$SOCK:$SSH_AUTH_SOCK" "$J" 2> /dev/null || true; }
trap cleanup EXIT
ssh "$M" "mkdir -p '$DST/.pieces'"

# the detached job (one short session to write + start it)
ssh "$J" "mkdir -p '$WORK' && cat > '$WORK/job.sh' && chmod +x '$WORK/job.sh' && \
  (setsid nohup '$WORK/job.sh' > '$WORK/job.log' 2>&1 < /dev/null &) && echo started" <<EOF
#!/bin/bash
set -uo pipefail
export SSH_AUTH_SOCK='$SOCK'
RSH="ssh -o BatchMode=yes -o IdentitiesOnly=no -o StrictHostKeyChecking=accept-new -o Compression=no -o ServerAliveInterval=30"
cd '$SRC' || exit 1
P='$WORK/pieces'; mkdir -p "\$P"
LIMIT_K=\$(( \$(numfmt --from=iec '$PART') / 1024 ))
find . -type f -size -\${LIMIT_K}k -print0 > '$WORK/small.list'
rsync -a --from0 --files-from='$WORK/small.list' --mkpath -e "\$RSH" . '$MU@transfer1.bsc.es:$DST/' || { echo FAIL small > '$WORK/status'; exit 1; }
: > "\$P/big.list"
while IFS= read -r -d '' f; do
  name=\$(echo "\${f#./}" | sed 's|/|%|g')
  echo "\$name" >> "\$P/big.list"
  sha256sum "\$f" | sed 's|  \./|  |' > "\$P/\$name.sha256" &
  split -b '$PART' -d -a 3 "\$f" "\$P/\$name."
  wait
done < <(find . -type f -size +\$(( LIMIT_K - 1 ))k -print0)
i=0; fail=0
for piece in "\$P"/*; do
  while [ "\$(jobs -rp | wc -l)" -ge '$STREAMS' ]; do sleep 1; done
  i=\$((i + 1))
  rsync -a --partial -e "\$RSH" "\$piece" "$MU@transfer\$(( i % 4 + 1 )).bsc.es:$DST/.pieces/" || echo "\$piece" >> '$WORK/failed' &
done
wait
if [ -s '$WORK/failed' ]; then  # one retry, serially
  while read -r piece; do rsync -a --partial -e "\$RSH" "\$piece" "$MU@transfer1.bsc.es:$DST/.pieces/" || fail=1; done < '$WORK/failed'
fi
[ \$fail = 0 ] && echo DONE > '$WORK/status' || echo FAIL pieces > '$WORK/status'
EOF

echo "[jx] job $TAG started on $J; polling every ${POLL_S:-60} s"
while true; do
  sleep "${POLL_S:-60}"
  st=$(ssh "$J" "cat '$WORK/status' 2> /dev/null; du -sh '$WORK/pieces' 2> /dev/null | cut -f1" 2> /dev/null || echo "poll-failed")
  echo "[jx] $(date +%H:%M:%S) ${st//$'\n'/ }"
  case "$st" in DONE*) break ;; FAIL*) echo "[jx] failed, see $J:$WORK/job.log" >&2; exit 1 ;; esac
done
echo "[jx] pieces sent; joining on MN5"
ssh "$M" "cd '$DST' && if [ -s .pieces/big.list ]; then while read -r name; do
    path=\$(echo \"\$name\" | sed 's|%|/|g'); mkdir -p \"\$(dirname \"\$path\")\"
    cat .pieces/\"\$name\".[0-9][0-9][0-9] > \"\$path\" && sha256sum -c .pieces/\"\$name\".sha256 || exit 1
  done < .pieces/big.list; fi && rm -rf .pieces && ls -la '$DST'"
ssh "$J" "rm -rf '$WORK'"
