#!/bin/bash
# P0.1 of docs/nucleus_hybrid_posttraining/README.md: protect the WSD branch point of the main run and seed the anneal
# arms from it. Hard links only (cp -al): no data is copied, the source tree is only read. Login node is fine (a few
# seconds per 1.1 TB checkpoint). No Slurm action of any kind.
#
#   protect_branch_ckpt.sh protect
#       <MAIN_CKPT>/iter_<IT> -> <BRANCH>/iter_<IT> + its own tracker + seeded_from.json; then the directories of the
#       protected copy are made read-only (chmod a-w on DIRECTORIES only: the files are shared inodes with the main
#       run, so their modes are left alone). A pool restart / rolling-save rotation / rm in the main run's tree can
#       no longer remove the branch point: the protected names keep the inodes alive.
#   protect_branch_ckpt.sh seed <ARM_CKPT_DIR> [...]
#       <BRANCH>/iter_<IT> -> <ARM_CKPT_DIR>/iter_<IT> + tracker <IT>: each arm runs with load = save = its own dir
#       (anneal_base_mn5), so a restart resumes from the arm's own latest save, never from the branch point and never
#       from the main run. Refuses a target that already has a tracker (an arm's progress is never clobbered).
#   protect_branch_ckpt.sh verify [<DIR> ...]
#       file count + link count >= 2 + .metadata of <BRANCH> (default) or the given ckpt dirs.
#   DRY=1 ...      print the commands only
#
# Environment (defaults = the ambitious main run, stopped 2026-12-07 at 111,899):
#   IT=111899
#   MAIN_CKPT=/gpfs/scratch/ehpc533/hybrid_nucleus/production/kvshare_k_fresh35900_20261116/runs/v4b_learned/fork_bg_learned_62900/ckpt
#   BRANCH=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/branch_111899/ckpt     (= aux.branch_ckpt)
# A hard link needs source and target on one filesystem (both /gpfs/scratch here); cp -al fails otherwise, and the
# script stops (never falls back to a copy or symlinks).
set -euo pipefail

IT=${IT:-111899}
MAIN_CKPT=${MAIN_CKPT:-/gpfs/scratch/ehpc533/hybrid_nucleus/production/kvshare_k_fresh35900_20261116/runs/v4b_learned/fork_bg_learned_62900/ckpt}
BRANCH=${BRANCH:-/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/branch_${IT}/ckpt}
NAME=$(printf 'iter_%07d' "$IT")

run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
die() { echo "[protect] FATAL: $*" >&2; exit 1; }

check_src() {   # a complete checkpoint: .metadata present and the tracker at or past IT
  local dir=$1 src=$1/$NAME
  [ -f "$src/.metadata" ] || die "$src/.metadata missing (no complete checkpoint)"
  local tr=$dir/latest_checkpointed_iteration.txt
  [ -f "$tr" ] || die "$tr missing"
  local latest; latest=$(tr -dc 0-9 < "$tr")
  [ -n "$latest" ] && [ "$latest" -ge "$IT" ] || die "$tr = '$latest' < $IT (the save of $IT may be incomplete)"
}

link_tree() {   # src_ckpt_dir dst_ckpt_dir kind
  local src_dir=$1 dst=$2 kind=$3 src=$1/$NAME
  if [ -f "$dst/latest_checkpointed_iteration.txt" ]; then
    echo "[protect] $dst already has a tracker ($(cat "$dst/latest_checkpointed_iteration.txt")) -- left alone"
    return 0
  fi
  [ -e "$dst/$NAME" ] && die "$dst/$NAME exists without a tracker (interrupted run?) -- check and remove it by hand"
  [ -e "$dst/$NAME.partial" ] && die "$dst/$NAME.partial left over from an interrupted link -- remove it by hand"
  run mkdir -p "$dst"
  run cp -al "$src" "$dst/$NAME.partial"
  if [ "${DRY:-0}" != 1 ]; then
    local n_src n_dst
    n_src=$(find "$src" -type f | wc -l); n_dst=$(find "$dst/$NAME.partial" -type f | wc -l)
    [ "$n_src" -gt 0 ] && [ "$n_src" = "$n_dst" ] || die "file count $n_dst != $n_src in $dst/$NAME.partial"
    # same inodes = hard links, not copies (spot check of .metadata and one shard)
    [ "$(stat -c %i "$src/.metadata")" = "$(stat -c %i "$dst/$NAME.partial/.metadata")" ] || die "not a hard link"
  fi
  run mv "$dst/$NAME.partial" "$dst/$NAME"
  if [ "${DRY:-0}" = 1 ]; then
    echo "+ echo $IT > $dst/latest_checkpointed_iteration.txt"
  else
    echo "$IT" > "$dst/latest_checkpointed_iteration.txt"
    printf '{"kind": "%s", "iteration": %s, "source": "%s", "files": %s, "linked": "%s", "user": "%s"}\n' \
      "$kind" "$IT" "$src" "$(find "$dst/$NAME" -type f | wc -l)" "$(date -Is)" "$(id -un)" > "$dst/seeded_from.json"
  fi
  echo "[protect] $kind: $dst/$NAME <- $src"
}

verify() {
  local d rc=0
  for d in "$@"; do
    local c=$d/$NAME
    if [ ! -f "$c/.metadata" ]; then echo "[verify] $c: no .metadata"; rc=1; continue; fi
    local n nl
    n=$(find "$c" -type f | wc -l)
    nl=$(find "$c" -type f -links 1 | wc -l)
    echo "[verify] $c: $n files, $nl with link count 1 (expected 0 while the main run's copy exists), tracker $(cat "$d/latest_checkpointed_iteration.txt" 2>/dev/null || echo none)"
  done
  return $rc
}

mode=${1:-}
shift || true
case "$mode" in
  protect)
    check_src "$MAIN_CKPT"
    case "$BRANCH" in "$MAIN_CKPT"|"$MAIN_CKPT"/*) die "BRANCH must lie outside the main run's ckpt dir";; esac
    link_tree "$MAIN_CKPT" "$BRANCH" protect
    # read-only directories in the protected tree only (the main run's directories are not touched)
    if [ "${DRY:-0}" = 1 ]; then echo "+ find $BRANCH/$NAME -type d -exec chmod a-w {} +"
    else find "$BRANCH/$NAME" -type d -exec chmod a-w {} +; fi
    verify "$BRANCH"
    ;;
  seed)
    [ $# -ge 1 ] || die "usage: $0 seed <arm ckpt dir> [...]"
    check_src "$BRANCH"
    for dst in "$@"; do
      case "$dst" in "$BRANCH"|"$BRANCH"/*|"$MAIN_CKPT"|"$MAIN_CKPT"/*) die "refusing to seed into $dst";; esac
      link_tree "$BRANCH" "$dst" seed
      # cp -a copied the protected tree's read-only directory modes: the arm's own directories are writable again
      # (directories only; the files are shared inodes)
      if [ "${DRY:-0}" != 1 ] && [ -d "$dst/$NAME" ]; then find "$dst/$NAME" -type d -exec chmod u+w {} +; fi
    done
    ;;
  verify)
    if [ $# -eq 0 ]; then verify "$BRANCH"; else verify "$@"; fi
    ;;
  *)
    sed -n '2,24p' "$0"; exit 2 ;;
esac
