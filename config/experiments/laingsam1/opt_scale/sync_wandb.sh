#!/bin/bash
# Upload the offline wandb runs of one model size to wandb (entity openeurollm-project,
# project optimizer_scaling_laws, as set in the configs). Run on a login node, inside tmux.
#
#   bash sync_wandb.sh 100      # or 250, 500;  add --dry-run to only list what would be synced
#
# - Only finished runs: a run whose .wandb file changed in the last 60 min is skipped (it may still
#   be training); run the script again later to pick those up.
# - Already uploaded runs are skipped: wandb sync writes <run>.wandb.synced next to each uploaded
#   run, and this script skips runs that have it. Safe to rerun at any time.
# - Reads only; the training folders are not changed except for that .synced marker.
# - A job that was restarted has one offline run per attempt, so it appears as several wandb runs
#   with the same name (same as on LUMI).
set -u
SIZE=${1:?usage: bash sync_wandb.sh 100|250|500 [--dry-run]}
DRY=${2:-}
WANDB=/e/scratch/e-aif-2026sc04-211/users/slaing/venvs/autoexp/bin/wandb
SCR=/e/scratch/e-aif-2026sc04-211/users/slaing/experiments/opt_scale
PRJ=/e/project1/e-aif-2026sc04-211/users/slaing/experiments/opt_scale
case $SIZE in
  100) DIRS="$SCR/hyb100m $SCR/hyb100m_sweep $SCR/hyb100m_rescore $SCR/hyb100m_dataorder" ;;
  250) DIRS="$PRJ/hyb250m_sweep $PRJ/hyb250m_rescore $SCR/hyb250m_sweep $SCR/hyb250m_rescore" ;;
  500) DIRS="$PRJ/hyb500m_sweep $PRJ/hyb500m_rescore $SCR/hyb500m_sweep $SCR/hyb500m_rescore" ;;
  *) echo "size must be 100, 250 or 500"; exit 1 ;;
esac

LIST=$(mktemp)
for d in $DIRS; do
  [ -d "$d" ] || continue
  # offline runs whose .wandb file exists, is older than 60 min and has no .synced marker
  find "$d" -mindepth 4 -maxdepth 5 -name 'run-*.wandb' -mmin +60 2>/dev/null | while read -r f; do
    [ -e "$f.synced" ] || dirname "$f"
  done
done | sort -u > "$LIST"
N=$(wc -l < "$LIST")
BUSY=$(for d in $DIRS; do [ -d "$d" ] && find "$d" -mindepth 4 -maxdepth 5 -name 'run-*.wandb' -mmin -60 2>/dev/null; done | wc -l)
echo "$(date '+%F %T')  ${SIZE}M: $N runs to upload ($BUSY skipped: written in the last 60 min)"
if [ "$DRY" = "--dry-run" ]; then head -5 "$LIST"; [ "$N" -gt 5 ] && echo "..."; rm -f "$LIST"; exit 0; fi

i=0; fail=0
while read -r run; do
  i=$((i+1))
  name=$(echo "$run" | sed -E 's#.*/(hyb[^/]+)/wandb/.*#\1#')
  if "$WANDB" sync --entity openeurollm-project --project optimizer_scaling_laws --mark-synced "$run" > /dev/null 2>&1; then
    echo "[$i/$N] ok      $name"
  else
    echo "[$i/$N] FAILED  $name  ($run)"; fail=$((fail+1))
  fi
done < "$LIST"
rm -f "$LIST"
echo "$(date '+%F %T')  ${SIZE}M done: $((i-fail)) uploaded, $fail failed (rerun the script to retry failed ones)"
