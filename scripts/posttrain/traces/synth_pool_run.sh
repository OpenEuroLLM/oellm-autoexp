#!/bin/bash
# ONE pool run that serves the teacher on its own nodes and generates the first synthetic-data batch
# (docs/nucleus_hybrid_posttraining/synthetic_data.md). Submitted as a pool run, so it gets a run dir, a log,
# an rc file, queue priority and monitor coverage like every other run:
#
#   scripts/run_autoexp.py --no-monitor --pool <pool> -C <snapshot>/config \
#     --config-name experiments/korbi/posttrain/synth_gen_mn5 --yes
#
# Layout: 2 nodes, one task per node. Rank 0 runs the OpenAI frontend plus DP engines 0-3 and then the
# generators; rank 1 runs DP engines 4-7 with --headless. DP8 x EP shards the 296 GB of FP4 experts over the 8
# GPUs; the 203 GB Engram tables stay in host RAM (--engram-config cpu_offload).
#
# The engine entry point must be `vllm serve` (not the deprecated api_server shim, which parses --headless but
# never forwards it, so remote engines report headless=False and the head refuses them).
#
# Env: TEACHER, WORK (log/output dir), PORT, REPO (checkout the engines run from), ITEMS, CFG, sizes N_*.
set -uo pipefail
REPO=${REPO:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/autoexp_ptraces}
TEACHER=${TEACHER:-ds41flash}
WORK=${WORK:?set WORK}
PORT=${PORT:-8200}
MODELS=${MODELS:-/gpfs/projects/ehpc533/users/korbip/models}
SIF=${SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
ITEMS=${ITEMS:-$(dirname "$WORK")/items_v0}
CFG=${CFG:-$REPO/config/posttrain/traces/synth_v0.yaml}
WAIT_S=${WAIT_S:-5400}

NODELIST=${AUTOEXP_STEP_NODELIST:-${SLURM_JOB_NODELIST:-$(hostname -s)}}
HEAD=$(scontrol show hostnames "$NODELIST" 2>/dev/null | head -1)
HEAD=${HEAD:-$(hostname -s)}
RANK=${SLURM_NODEID:-0}
LOGD=$WORK/logs/pool.$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOGD"
echo "[synth] run ${AUTOEXP_RUN_ID:-?} node $(hostname -s) rank $RANK head $HEAD nodes $NODELIST log $LOGD"

eval "$(python3 - "$REPO/config/posttrain/traces/teachers.yaml" "$TEACHER" <<'EOF'
import shlex, sys, yaml
t = next(t for t in yaml.safe_load(open(sys.argv[1]))["teachers"] if t["name"] == sys.argv[2])
s = t["serve"]
lay = s.get("layout", {})
print(f"WEIGHTS={shlex.quote(s['weights'])}")
print(f"DP={int(lay.get('data_parallel_size', 1))} EP={int(bool(lay.get('enable_expert_parallel')))}")
print(f"ENGINE_ARGS={shlex.quote(' '.join(s.get('args', '').split()))}")
print("ENGINE_ENV=" + shlex.quote(" ".join(f"{k}={v}" for k, v in (s.get("env") or {}).items())))
EOF
)" || { echo "[synth] cannot read the teacher's serve block"; exit 2; }

module load singularity/4.1.5 2>/dev/null || true
PAR="--data-parallel-size $DP --data-parallel-size-local 4 --data-parallel-address $HEAD --data-parallel-rpc-port 13345"
[ "$EP" = 1 ] && PAR="$PAR --enable-expert-parallel"
[ "$RANK" -gt 0 ] && PAR="$PAR --data-parallel-start-rank $((RANK * 4)) --headless"
SERVE="cd $REPO && source scripts/korbi/vllm/setup_vllm_uv.sh && env $ENGINE_ENV \
  \$INFER_PY -m vllm.entrypoints.cli.main serve $MODELS/$WEIGHTS --served-model-name teacher \
  --host 0.0.0.0 --port $PORT --gpu-memory-utilization 0.90 $PAR $ENGINE_ARGS"

if [ "$RANK" -gt 0 ]; then
  echo "[synth] rank $RANK: headless engines $((RANK * 4))..$((RANK * 4 + 3))"
  exec singularity exec --nv -B /gpfs "$SIF" bash -c "$SERVE"
fi

echo "[synth] rank 0: serving on $HEAD:$PORT"
singularity exec --nv -B /gpfs "$SIF" bash -c "$SERVE" > "$LOGD/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; sleep 5; pkill -f "vllm.entrypoints.cli.main serve" 2>/dev/null' EXIT
URL="http://$HEAD:$PORT"
for i in $(seq 1 $((WAIT_S / 10))); do
  curl -sf -m 5 "$URL/v1/models" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "[synth] server died; tail:"; tail -30 "$LOGD/serve.log"; exit 3; }
  sleep 10
done
curl -sf -m 5 "$URL/v1/models" > /dev/null || { echo "[synth] server not up in ${WAIT_S}s"; tail -30 "$LOGD/serve.log"; exit 3; }
echo "[synth] server up after $((i * 10)) s"

REPO="$REPO" URL="$URL" WORK="$WORK" ITEMS="$ITEMS" CFG="$CFG" TEACHER="$TEACHER" \
  AUX="${TEACHER}_nothink" CONC="${CONC:-64}" N_NOTHINK="${N_NOTHINK:-64}" N_BRIDGE="${N_BRIDGE:-32}" \
  N_MTIF="${N_MTIF:-16}" N_SAFETY="${N_SAFETY:-32}" N_IDENTITY="${N_IDENTITY:-16}" \
  N_LEVELS="${N_LEVELS:-8}" N_CHAT="${N_CHAT:-16}" \
  bash "${BATCH:-$(cd "$(dirname "$0")" && pwd)/synth_batch_mn5.sh}" 2>&1 | tee "$LOGD/batch.log"
RC=${PIPESTATUS[0]}
echo "[synth] batch rc=$RC; logs in $LOGD"
exit "$RC"
