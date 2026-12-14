#!/bin/bash
# Morning check for the jobs submitted on 2026-11-22 23:47-23:52 (rescore of the 0.95 grid + 100M 8x).
# Read only: prints status, changes nothing.   Usage:  bash morning_check.sh
L=/e/scratch/e-aif-2026sc04-211/users/slaing/logs
SINCE=2026-11-22T23:40

echo "=== 1. Queue now (by type and state)"
squeue -u "$USER" -h -o "%j %T" | awk '{n=$1; t="other"; if(n~/rescore.*score8x/)t="score8x"; else if(n~/rescore/)t="rescore"; else if(n~/stable8x/)t="stable8x"; else if(n~/cooldown8x/)t="cooldown8x"; print t, $2}' | sort | uniq -c

echo
echo "=== 2. Finished since $SINCE (by type and final state); anything not COMPLETED is listed below"
sacct -u "$USER" -S $SINCE -X -n -o jobname%90,state | awk '{n=$1; t="other"; if(n~/rescore.*score8x/)t="score8x"; else if(n~/rescore/)t="rescore"; else if(n~/stable8x/)t="stable8x"; else if(n~/cooldown8x/)t="cooldown8x"; print t, $2}' | grep -v -E "RUNNING|PENDING" | sort | uniq -c
sacct -u "$USER" -S $SINCE -X -n -o jobid,jobname%90,state,elapsed | grep -v -E "COMPLETED|RUNNING|PENDING|REQUEUED" | sed "s/^/   NOT OK: /"

echo
echo "=== 3. Rescore: how many of the 162 have a fixed-set score"
n=0; for f in $L/hyb100m_rescore_*_{beta,mom}0.95_bs*_score[124]x-*.out; do grep -q "on validation set" "$f" 2>/dev/null && n=$((n+1)); done
echo "   $n / 162 scored"

echo
echo "=== 4. 8x runs: loaded step (must be 6168 / 12336 at batch 128 / 3084 at batch 512), progress, lr, latest loss"
printf "   %-58s %-8s %-15s %-10s %s\n" setting loaded progress lr loss
for f in $(ls -t $L/hyb100m_sweep_*_stable8x-*.out 2>/dev/null | awk -F'-' '{k=$0; sub(/-[0-9]+\.out$/,"",k); if(!(k in s)){s[k]=1; print}}' | sort); do
  n=$(basename $f | sed -E 's/hyb100m_sweep_(.*)_stable8x-.*/\1/')
  ld=$(grep -m1 -oE "loaded checkpoint .* at iteration +[0-9]+" $f | grep -oE '[0-9]+$')
  ln=$(grep -E "iteration +[0-9]+/ +[0-9]+ \|" $f | tail -1)
  it=$(echo "$ln" | grep -oE "iteration +[0-9]+/ +[0-9]+" | tr -s ' ' | sed 's/iteration //')
  lr=$(echo "$ln" | grep -oE "learning rate: [0-9.E+-]+" | awk '{print $3}')
  lo=$(echo "$ln" | grep -oE "lm loss: [0-9.E+-]+" | awk '{print $3}')
  printf "   %-58s %-8s %-15s %-10s %s\n" "$n" "${ld:-?}" "${it:-not started}" "${lr:--}" "${lo:--}"
done

echo
echo "=== 5. 8x scores (fixed set)"
grep -H "on validation set" $L/hyb100m_rescore_*_score8x-*.out 2>/dev/null | sed -E 's#.*/hyb100m_rescore_(.*)_score8x-.*lm loss value: ([0-9.E+-]+).*#   \1  \2#' || true
[ -z "$(ls $L/hyb100m_rescore_*_score8x-*.out 2>/dev/null)" ] && echo "   none yet (expected around midday)"

echo
echo "=== 6. Monitors (should say python while anything is unfinished)"
for s in rs_adam rs_muon rs_muown x8_adam x8_muon x8_muown; do echo "   $s: $(tmux list-panes -t $s -F '#{pane_current_command}' 2>/dev/null || echo 'session gone')"; done
echo
echo "(REQUEUED = Slurm restarted the job itself on another node; harmless)"
echo "Good = section 2 has no NOT OK lines, section 4 'loaded' matches and lr equals the setting's lr."
