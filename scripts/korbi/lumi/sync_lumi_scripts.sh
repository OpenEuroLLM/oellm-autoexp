#!/bin/bash
# Sync the LUMI runtime scripts (scripts/korbi/lumi/*.sh, *.py -> $B/ flat, no --delete) from the workstation.
set -euo pipefail
B=/scratch/project_465002530/poppelko_serve
cd "$(dirname "$0")/../../.."
rsync -a --exclude __pycache__ --exclude '*.pyc' scripts/korbi/lumi/ "lumi:$B/"
echo "synced scripts/korbi/lumi -> lumi:$B"
