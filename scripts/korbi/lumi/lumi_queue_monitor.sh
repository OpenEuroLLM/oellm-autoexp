#!/bin/bash
B=/scratch/project_465002530/poppelko_serve
LOG=$B/lumi_queue_monitor.log
STATUS=$B/lumi_queue_status.txt
declare -A last
echo "$(date -Is) monitor start" >> "$LOG"
while true; do
  now=$(date -Is)
  sq=$(timeout 25 squeue -u poppelko -h -t PENDING,RUNNING -o '%i|%j|%T|%D|%Q|%S|%r' 2>/dev/null)
  rc=$?
  if [ $rc -ne 0 ]; then echo "$now squeue_failed rc=$rc" >> "$LOG"; sleep 60; continue; fi
  while IFS='|' read -r id name state nodes prio start reason; do
    [ -z "$id" ] && continue
    prev="${last[$id]:-}"
    if [ "$prev" != "$state" ]; then
      printf '%s %s %s state=%s nodes=%s prio=%s start=%s reason=%s\n' "$now" "$id" "$name" "$state" "$nodes" "$prio" "$start" "$reason" >> "$LOG"
      last[$id]="$state"
    fi
  done <<< "$sq"
  pend=$(printf '%s\n' "$sq" | awk -F'|' '$3=="PENDING"{n++} END{print n+0}')
  run=$(printf '%s\n' "$sq" | awk -F'|' '$3=="RUNNING"{n++} END{print n+0}')
  stdp=$(timeout 20 squeue -p standard-g -h -t PENDING -o '%T' 2>/dev/null | wc -l)
  stdr=$(timeout 20 squeue -p standard-g -h -t RUNNING -o '%T' 2>/dev/null | wc -l)
  states=$(timeout 15 sinfo -p standard-g -h -o '%t %D' 2>/dev/null | awk '{c[$1]+=$2} END{for(k in c) printf "%s=%s ",k,c[k]}')
  {
    echo "time=$now"
    echo "user_pending=$pend user_running=$run standard_g_pending=$stdp standard_g_running=$stdr"
    echo "standard_g_nodes=$states"
    printf '%s\n' "$sq" | awk -F'|' 'NF>=7{print "job="$1" name="$2" state="$3" nodes="$4" prio="$5" start="$6" reason="$7}'
  } > "$STATUS.tmp" && mv "$STATUS.tmp" "$STATUS"
  sleep 60
done
