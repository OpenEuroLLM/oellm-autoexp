#!/bin/bash
#SBATCH --account=project_465002530 --partition=standard-g --nodes=1 --gpus-per-node=8 --ntasks=1 --cpus-per-task=56 --mem=0 --time=12:00:00 --job-name=pk_synth -o /scratch/project_465002530/poppelko_serve/logs/synth_%A_%a.out
# LUMI generation fleet: one LUMI-G node per array element serves DS-V4.1-Flash (serve_lumi.sh, TP8+EP) and runs
# synthgen_run.py --url against it for ONE shard part of a typed plan (the MN5 interface: --plan --part --tasks).
# docs/nucleus_hybrid_posttraining/teacher_serving_lumi.md §7.
#
#   # production (placement.yaml must place every task x part on lumi), parts S00..S07:
#   sbatch --array=0-7 --export=ALL,TASKS=prob_math,PARTS=S00:S01:S02:S03:S04:S05:S06:S07 synthgen_lumi.sh
#   # smoke of any task (separate out_root under out_smoke/, never merged), short segment:
#   sbatch --array=0 --time=02:00:00 --export=ALL,MODE=smoke,TASKS=chat,PARTS=S00,SEGMENT_S=2400 synthgen_lumi.sh
#
# env: TASKS (comma list of plan task names), PARTS (colon list, element i = SLURM_ARRAY_TASK_ID i), MODE prod|smoke,
#      PLAN (repo-relative, default cool2t_v1), SEGMENT_S (default: until the allocation ends - margin),
#      CONC (client concurrency, default 256), MAXSEQS (server, default 256), MAXLEN (server, default 32768),
#      EAGER (serve_lumi.sh: 1 = --enforce-eager, the default; 0 = HIP/CUDA graphs),
#      SPEC_CONFIG_FILE (JSON file passed as --speculative-config, e.g. the DSpark config of §4.1),
#      CUDAGRAPH_JSON_FILE (JSON file passed as --compilation-config, e.g. the bounded capture grid of §4.1),
#      STARTUP_TIMEOUT_S (server readiness wait, default 10800 s; concurrent loads on Lustre can exceed 90 min),
#      MAXLEN (server max model length; default 98304 so longctx documents up to 56k tokens fit),
#      LIMIT (smoke: max items per task via -o tasks.N.target is not used; the segment bounds a smoke instead).
# ',' is reserved by sbatch --export: lists use ':' (PARTS) -- TASKS may use ':' too.
set -uo pipefail
B=/scratch/project_465002530/poppelko_serve
MODE=${MODE:-prod}; PLAN=${PLAN:-config/posttrain/synthgen/cool2t_v1.yaml}
# code: commit (default) = $B/repo (git archive of HEAD, sync_repo_lumi.sh commit); wip = $B/repo_wip (working tree)
CODE=${CODE:-commit}; R=$B/repo; [ "$CODE" = wip ] && R=$B/repo_wip
G=$B/env/gen
echo "code: $R ($(cat $R/SYNC_STAMP))"
TASKS=${TASKS:?TASKS}; TASKS=${TASKS//:/,}
IFS=: read -r -a PARTS_A <<< "${PARTS:?PARTS}"
PART=${PARTS_A[${SLURM_ARRAY_TASK_ID:-0}]}
CONC=${CONC:-256}
export MAXSEQS=${MAXSEQS:-256} UTIL=${UTIL:-0.95} MAXBT=${MAXBT:-1024} SQFS=${SQFS:-1}
export MAXLEN=${MAXLEN:-98304}
STARTUP_TIMEOUT_S=${STARTUP_TIMEOUT_S:-10800}
export VLLM_SAFETENSORS_PREFETCH_WINDOW=${VLLM_SAFETENSORS_PREFETCH_WINDOW:-2}
# pi harness runtime on LUMI (staged Node/pi + developer plugin packages); tool_pi is the tool runner here
export OELLM_PI_NODE=${OELLM_PI_NODE:-$B/pi_node/bin/node}
export OELLM_PI_ROOT=${OELLM_PI_ROOT:-$B/pi_node/lib/node_modules/@earendil-works/pi-coding-agent}
export OELLM_PI_PLUGINS=${OELLM_PI_PLUGINS:-$B/pi_node/lib/pi_plugins}
export OELLM_TOOL_CONFIG=${OELLM_TOOL_CONFIG:-config/posttrain/traces/tool_traces_v0_lumi.yaml}
export SYNTHGEN_SITE=lumi
STEM=$(basename "$PLAN" .yaml)
OUT=$B/out/$STEM; [ "$MODE" = smoke ] && OUT=$B/out_smoke/$STEM
[ -n "${OUT_TAG:-}" ] && OUT=${OUT}_${OUT_TAG}
echo "synth: mode $MODE plan $PLAN part $PART tasks $TASKS out $OUT node $(hostname) $(date)"

# placement rule (prod): every task x part must be placed on lumi
if [ "$MODE" = prod ]; then
  $G/bin/python - "$R/config/posttrain/synthgen/placement.yaml" "$PLAN" "$TASKS" "$PART" <<'EOF' || exit 3
import sys, yaml
pl, plan, tasks, part = sys.argv[1], sys.argv[2], sys.argv[3].split(","), sys.argv[4]
cfg = (yaml.safe_load(open(pl)).get("plans") or {}).get(plan) or {}
lumi = (cfg.get("sites") or {}).get("lumi") or {}
bad = [t for t in tasks if not (lumi.get(t) == "all" or part in (lumi.get(t) or []))]
if bad:
    sys.exit(f"placement: {bad} x {part} are not placed on lumi in {pl} (MODE=smoke for a test)")
print(f"placement ok: {tasks} x {part} on lumi")
EOF
fi

# LUMI copy of the plan: item pools + out_root on LUMI scratch (everything else unchanged).
# One private plan per array element: all elements used to write the same $STEM.$MODE.yaml concurrently,
# so readers could observe a truncated file and fail with "plan rewrite failed" (4/64 on 2026-12-30).
mkdir -p $B/plans $OUT
TAG=${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-local}}.${SLURM_ARRAY_TASK_ID:-0}
LPLAN=$B/plans/$STEM.$MODE.$TAG.yaml
LPLAN_TMP=$LPLAN.tmp.$$
trap 'rm -f "$LPLAN_TMP"' EXIT
sed -e "s#^  items: .*#  items: $B/data/_items_cool2t#" -e "s#^out_root: .*#out_root: $OUT#" "$R/$PLAN" > "$LPLAN_TMP"
grep -q "^  items: $B/data/_items_cool2t" "$LPLAN_TMP" && grep -q "^out_root: $OUT" "$LPLAN_TMP" || { echo "plan rewrite failed"; rm -f "$LPLAN_TMP"; exit 4; }
mv -f "$LPLAN_TMP" "$LPLAN"

# server (background, same allocation)
SERVE_ARGS=()
if [ -n "${SPEC_CONFIG_FILE:-}" ] && [ -r "$SPEC_CONFIG_FILE" ]; then
  SERVE_ARGS+=(--speculative-config "$(tr -d '\n' < "$SPEC_CONFIG_FILE")")
fi
if [ -n "${CUDAGRAPH_JSON_FILE:-}" ] && [ -r "$CUDAGRAPH_JSON_FILE" ]; then
  SERVE_ARGS+=(--compilation-config "$(tr -d '\n' < "$CUDAGRAPH_JSON_FILE")")
fi
SERVER_LOG=$B/logs/synth_${SLURM_JOB_ID}_server.out
PORT=8400 HOLD=0 SMOKE=0 MAXLEN=$MAXLEN bash $B/serve_lumi.sh ds41 "${SERVE_ARGS[@]}" > "$SERVER_LOG" 2>&1 &
SRV=$!
t0=$(date +%s)
until curl -s -m 5 localhost:8400/v1/models > /dev/null; do
  sleep 20
  kill -0 $SRV 2>/dev/null || { echo "server died: $SERVER_LOG"; exit 5; }
  if [ $(( $(date +%s) - t0 )) -gt "$STARTUP_TIMEOUT_S" ]; then
    echo "server not up after $((STARTUP_TIMEOUT_S / 60)) min: $SERVER_LOG"
    kill $SRV
    exit 6
  fi
done
echo "server up after $(( $(date +%s) - t0 )) s (maxlen $MAXLEN; log $SERVER_LOG)"

# generator (host python; runner synth and, for tool_pi, runner tool with an Apptainer sandbox inside)
SEG=${SEGMENT_S:-999999}
SITE=(--site lumi --placement-key "$PLAN"); [ "$MODE" = smoke ] && SITE=(--site any)
cd $R
PYTHONPATH=$R PY=$G/bin/python IFDEPS=$B/deps/posttrain_ifdeps REPO=$R $G/bin/python -u scripts/posttrain/traces/synthgen_run.py \
  --plan $LPLAN --part $PART --tasks "$TASKS" --teacher ds41flash --spec "" --url http://localhost:8400 --no-guard \
  --segment-s $SEG --end-margin-s 600 --concurrency $CONC --state-dir $OUT/_runs/lumi --group lumi_$MODE "${SITE[@]}"
RC=$?
echo "generator rc $RC $(date)"
pkill -TERM -u $USER -f "cli.main serve"; sleep 20; pkill -KILL -u $USER -f "VLLM::"; pkill -KILL -u $USER -f "cli.main serve"
wait $SRV 2>/dev/null
exit $RC
