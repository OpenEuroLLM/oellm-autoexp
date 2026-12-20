#!/bin/bash
# Push the local LUMI vLLM fork clone to LUMI and refresh the source squashfs (run from the workstation).
#   local:  ~/Work/Research/Projects/vllm-m5-rocm, branch lumi-gfx90a (committed; edits are made here)
#   remote: $B/src/vllm-m5 (git reset --hard to the pushed commit)
#           $B/sif/src_vllm_m5.sqfs, mounted over src/vllm-m5 by serve_lumi.sh (SQFS=1)
# Usage: bash scripts/korbi/lumi/sync_vllm_lumi.sh [BRANCH]
set -euo pipefail
B=/scratch/project_465002530/poppelko_serve
LOCAL=${LOCAL:-$HOME/Work/Research/Projects/vllm-m5-rocm}
BRANCH=${1:-lumi-gfx90a}
if [ -n "$(git -C "$LOCAL" status --porcelain)" ]; then
  echo "sync_vllm_lumi: uncommitted changes in $LOCAL; commit first:" >&2
  git -C "$LOCAL" status --short >&2
  exit 1
fi
REV=$(git -C "$LOCAL" rev-parse "$BRANCH")
RHEAD=$(ssh -o BatchMode=yes lumi "cd $B/src/vllm-m5 && git rev-parse HEAD 2>/dev/null || true")
BUNDLE=/tmp/vllm-m5-lumi.bundle
if [ -n "$RHEAD" ] && git -C "$LOCAL" cat-file -e "$RHEAD^{commit}" 2>/dev/null; then
  # incremental: the remote repo already has RHEAD, so only RHEAD..BRANCH is shipped
  git -C "$LOCAL" bundle create "$BUNDLE" "$RHEAD..$BRANCH" 2>&1 | tail -1
else
  git -C "$LOCAL" bundle create "$BUNDLE" "$BRANCH" 2>&1 | tail -1
fi
scp -q "$BUNDLE" "lumi:$BUNDLE"
ssh -o BatchMode=yes lumi "set -e
  cd $B/src/vllm-m5
  git fetch -q $BUNDLE $BRANCH
  git reset --hard -q FETCH_HEAD
  echo '$BRANCH $REV' > .LUMI_SYNC_REV
  git log --oneline -1
  cd $B
  mksquashfs src/vllm-m5 sif/src_vllm_m5.sqfs.tmp -noappend -no-xattrs -processors 16 -quiet -e build rust/target .git
  mv sif/src_vllm_m5.sqfs.tmp sif/src_vllm_m5.sqfs
  ls -la sif/src_vllm_m5.sqfs"
