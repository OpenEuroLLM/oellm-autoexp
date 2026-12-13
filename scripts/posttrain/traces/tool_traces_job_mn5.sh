#!/bin/bash
# Multi-turn tool traces with ONE self-hosted teacher on N MareNostrum 5 nodes (docs/nucleus_hybrid_posttraining/
# tool_traces.md §7): the multi-node vLLM server of teacher_job_mn5.sh (same `serve:` block of teachers.yaml) + the
# three tool-trace generators as client processes on the head node. Prepared, NOT submitted. From a synced snapshot:
#
#   TEACHER=ds41flash WORK=/gpfs/scratch/ehpc533/hybrid_nucleus/traces/tool_v0 \
#     sbatch -A ehpc533 -q acc_ehpc -N 2 --gres=gpu:4 -c 80 -t 12:00:00 scripts/posttrain/traces/tool_traces_job_mn5.sh
#
# $WORK holds the items (make them once on a login node, CPU only):
#   python3 scripts/posttrain/traces/tool_traces.py fc-pool --n 60000 --sim 40000 --seed 0 --out $WORK/fc_items.jsonl
#   python3 scripts/posttrain/traces/tool_traces.py sessions --n 30000 --seed 0 --out $WORK/sessions_env.jsonl \
#       [--web-tasks $OELLM_RL_DATA/tool_envs/web_multihop_train.jsonl]
#   python3 scripts/posttrain/traces/tool_traces.py sessions --n 20000 --seed 1 --out $WORK/sessions_pi.jsonl
# Outputs: $WORK/<gen>_<teacher>_s<k>.jsonl (append-only, resumable: re-submit to continue), logs in $WORK/logs.
# GENS (default "fc env pi"), SHARDS per generator (default 2), CONC per process (default 96).
# pi needs node + the pi package on GPFS (no node on MN5): OELLM_PI_NODE / OELLM_PI_ROOT, default
# $R/pi_node/bin/node + $R/pi_node/lib/node_modules/@earendil-works/pi-coding-agent (scripts/posttrain/traces/
# stage_pi_mn5.sh). The env generator's web sessions need --web-store (WEB_STORE).
#SBATCH --job-name=tool_traces
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=%x_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
REPO=$(pwd)
R=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
TEACHER=${TEACHER:?set TEACHER (a name in teachers.yaml)}
WORK=${WORK:?set WORK}
CFG=${TEACHERS_YAML:-$REPO/config/posttrain/traces/teachers.yaml}
TCFG=${TOOL_CFG:-$REPO/config/posttrain/traces/tool_traces_v0.yaml}
MODELS=${MODELS:-/gpfs/projects/ehpc533/users/korbip/models}
PORT=${PORT:-8200}
GENS=${GENS:-fc env pi}
SHARDS=${SHARDS:-2}
CONC=${CONC:-96}
SIF=${SIF:-$R/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
export OELLM_PI_NODE=${OELLM_PI_NODE:-$R/pi_node/bin/node}
export OELLM_PI_ROOT=${OELLM_PI_ROOT:-$R/pi_node/lib/node_modules/@earendil-works/pi-coding-agent}

eval "$(python3 - "$CFG" "$TEACHER" <<'PY'
import shlex, sys, yaml
t = next(t for t in yaml.safe_load(open(sys.argv[1]))["teachers"] if t["name"] == sys.argv[2])
s = t["serve"]
lay = s.get("layout", {})
print(f"WEIGHTS={shlex.quote(s['weights'])}")
print(f"NEED_NODES={int(s['mn5_nodes'])}")
print(f"TP={int(lay.get('tensor_parallel_size', 1))} PP={int(lay.get('pipeline_parallel_size', 1))}")
print(f"DP={int(lay.get('data_parallel_size', 1))} EP={int(bool(lay.get('enable_expert_parallel')))}")
print(f"ENGINE_ARGS={shlex.quote(' '.join(s.get('args', '').split()))}")
print("ENGINE_ENV=" + shlex.quote(" ".join(f"{k}={v}" for k, v in (s.get("env") or {}).items())))
PY
)"
NODES=(${SLURM_JOB_NODELIST:+$(scontrol show hostnames "$SLURM_JOB_NODELIST")})
[ "${#NODES[@]}" -ge "$NEED_NODES" ] || { echo "need $NEED_NODES nodes, have ${#NODES[@]}"; exit 2; }
HEAD=${NODES[0]}
LOG=$WORK/logs/tool_$TEACHER.$SLURM_JOB_ID
mkdir -p "$LOG"

serve_cmd() {  # $1 = node rank (as teacher_job_mn5.sh)
  local r=$1 par
  if [ "$DP" -gt 1 ]; then
    par="--data-parallel-size $DP --data-parallel-size-local 4 --data-parallel-address $HEAD --data-parallel-rpc-port 13345"
    [ "$EP" = 1 ] && par="$par --enable-expert-parallel"
    [ "$r" -gt 0 ] && par="$par --data-parallel-start-rank $((r * 4)) --headless"
  else
    par="--tensor-parallel-size $TP --pipeline-parallel-size $PP"
    [ "$NEED_NODES" -gt 1 ] && par="$par --nnodes $NEED_NODES --node-rank $r --master-addr $HEAD"
    [ "$r" -gt 0 ] && par="$par --headless"
  fi
  echo "cd $REPO && source ${VLLM_SETUP:-scripts/korbi/vllm/setup_vllm_uv.sh} && env $ENGINE_ENV \
    \$INFER_PY -m vllm.entrypoints.openai.api_server --model $MODELS/$WEIGHTS --served-model-name teacher \
    --host 0.0.0.0 --port $PORT --gpu-memory-utilization 0.90 $par $ENGINE_ARGS"
}

module load singularity/4.1.5 2>/dev/null || true
for r in $(seq 0 $((NEED_NODES - 1))); do
  srun -N1 -n1 -w "${NODES[$r]}" --overlap singularity exec --nv -B /gpfs "$SIF" bash -c "$(serve_cmd "$r")" \
    > "$LOG/serve_node$r.log" 2>&1 &
done
URL="http://$HEAD:$PORT/v1"
for i in $(seq 1 720); do curl -sf "$URL/models" > /dev/null && break; sleep 5; done
curl -sf "$URL/models" > /dev/null || { echo "server did not come up"; tail -50 "$LOG/serve_node0.log"; exit 3; }
echo "server up at $URL after $((i * 5)) s"

PIDS=()
for gen in $GENS; do
  items=$WORK/fc_items.jsonl; [ "$gen" = fc ] || items=$WORK/sessions_$gen.jsonl
  extra=(); [ "$gen" = env ] && [ -n "${WEB_STORE:-}" ] && extra+=(--web-store "$WEB_STORE")
  for k in $(seq 0 $((SHARDS - 1))); do
    # node-local workspaces (sandbox), the training image's python (pandas etc. for the data tasks)
    srun -N1 -n1 -w "$HEAD" --overlap singularity exec -B /gpfs "$SIF" env PYTHONPATH="$REPO" \
      OELLM_PI_NODE="$OELLM_PI_NODE" OELLM_PI_ROOT="$OELLM_PI_ROOT" \
      python3 scripts/posttrain/traces/tool_traces.py run --gen "$gen" --items "$items" \
        --out "$WORK/${gen}_${TEACHER}_s$k.jsonl" --shard "$k/$SHARDS" --config "$TCFG" --teachers "$CFG" \
        --teacher "$TEACHER" --url "$TEACHER=$URL" --concurrency "$CONC" --workspace-root "/tmp/tool_ws_${gen}_$k" \
        --seed "$k" "${extra[@]}" > "$LOG/${gen}_s$k.log" 2>&1 &
    PIDS+=($!)
  done
done
wait "${PIDS[@]}"
python3 scripts/posttrain/traces/tool_traces.py stats --records "$WORK"/*_"$TEACHER"_s*.jsonl \
  --out "$LOG/stats.json" > /dev/null 2>&1 || true
echo "done; logs in $LOG"
