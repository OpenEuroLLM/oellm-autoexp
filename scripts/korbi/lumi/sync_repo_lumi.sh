#!/bin/bash
# Code for the LUMI generation fleet (run from the workstation):
#   commit: $B/repo      = git archive of a COMMIT (production: every record's provenance maps to a commit)
#   wip:    $B/repo_wip  = the working tree of oellm_autoexp/ scripts/ config/ (smoke runs; may hold others' WIP)
#   bash scripts/korbi/lumi/sync_repo_lumi.sh commit [REV]    # default HEAD
#   bash scripts/korbi/lumi/sync_repo_lumi.sh wip
set -euo pipefail
B=/scratch/project_465002530/poppelko_serve
cd "$(dirname "$0")/../../.."
case "${1:?commit|wip}" in
commit)
  REV=$(git rev-parse "${2:-HEAD}")
  git archive --format=tar "$REV" oellm_autoexp scripts config pyproject.toml | \
    ssh lumi "set -e; rm -rf $B/repo.new; mkdir -p $B/repo.new; tar -x -C $B/repo.new; \
      echo '$REV clean (git archive) $(date -Is)' > $B/repo.new/SYNC_STAMP; \
      rm -rf $B/repo.old; [ -d $B/repo ] && mv $B/repo $B/repo.old; mv $B/repo.new $B/repo; rm -rf $B/repo.old; \
      cat $B/repo/SYNC_STAMP"
  ;;
wip)
  rsync -a --delete --exclude __pycache__ --exclude '*.pyc' oellm_autoexp scripts config pyproject.toml lumi:$B/repo_wip/
  echo "$(git rev-parse HEAD) + working tree (WIP, smoke only) $(date -Is)" | ssh lumi "cat > $B/repo_wip/SYNC_STAMP"
  ;;
*) sed -n 2,7p "$0"; exit 2 ;;
esac
