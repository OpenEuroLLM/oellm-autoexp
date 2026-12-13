#!/bin/bash
# Stage the pi coding agent (@earendil-works/pi-coding-agent, MIT) + a node binary to MN5 (no node there, no internet):
#   bash scripts/posttrain/traces/stage_pi_mn5.sh [NODE_PREFIX]      # default: this workstation's nvm node v24
# -> $R/pi_node/{bin/node, lib/node_modules/@earendil-works/pi-coding-agent, VERSIONS}; tool_traces_job_mn5.sh and
# `tool_traces.py run --gen pi` find it through OELLM_PI_NODE / OELLM_PI_ROOT. Only these two paths are copied (not the
# user's ~/.pi config or other global packages).
set -euo pipefail
SRC=${1:-$HOME/.nvm/versions/node/v24.13.1}
HOST=${MN_HOST:-marenostrum_new}
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
PI=$SRC/lib/node_modules/@earendil-works/pi-coding-agent
[ -x "$SRC/bin/node" ] && [ -f "$PI/package.json" ] || { echo "no node / pi under $SRC"; exit 1; }
ssh "$HOST" "mkdir -p $R/pi_node/bin $R/pi_node/lib/node_modules/@earendil-works"
rsync -a --delete "$SRC/bin/node" "$HOST:$R/pi_node/bin/node"
rsync -a --delete "$PI/" "$HOST:$R/pi_node/lib/node_modules/@earendil-works/pi-coding-agent/"
printf 'node %s\npi %s\nsource %s\n' "$("$SRC/bin/node" --version)" \
  "$(python3 -c "import json;print(json.load(open('$PI/package.json'))['version'])")" "$SRC" | \
  ssh "$HOST" "cat > $R/pi_node/VERSIONS"
ssh "$HOST" "$R/pi_node/bin/node --version && $R/pi_node/bin/node $R/pi_node/lib/node_modules/@earendil-works/pi-coding-agent/dist/bundle/cli.js --version"
