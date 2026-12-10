#!/bin/bash
# One teacher on N MareNostrum 5 nodes: a multi-node vLLM server + the generation worker(s) on the head
# node, reading/writing a shared work dir (docs/nucleus_hybrid_posttraining/teacher_traces.md §4).
# Prepared, NOT submitted. From a synced snapshot ($R/autoexp_traces):
#
#   TEACHER=ds41flash WORK=/gpfs/scratch/ehpc533/hybrid_nucleus/traces/gen_v0 \
#     sbatch -A ehpc533 -q acc_ehpc -N 2 --gres=gpu:4 -c 80 -t 12:00:00 scripts/posttrain/traces/teacher_job_mn5.sh
#
# Settings come from config/posttrain/traces/teachers.yaml (`serve:` of $TEACHER): weights dir, node count,
# layout (tensor x pipeline over --nnodes, or data-parallel x expert-parallel), engine flags, env.
# Engine env: VLLM_SETUP (default: our fork, scripts/korbi/vllm/setup_vllm_uv.sh). GLM-5.3, Kimi-K3.1-Pro
# and MiniMax-M3.1-Flash need upstream vLLM >= 0.34/0.35 (not on MN5 yet: offline wheels to build first).
# The generator runs in the same env (it only needs httpx/pyyaml + this repo); several generator processes
# (GEN_WORKERS) share the queue. Stop: the job ends at its time limit; the queue lease returns unfinished
# shards, and every sample written so far is kept (resume = submit again).
#SBATCH --job-name=traces_teacher
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --output=%x_%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
REPO=$(pwd)
TEACHER=${TEACHER:?set TEACHER (a name in teachers.yaml)}
WORK=${WORK:?set WORK (traces work dir with shards/)}
CFG=${TEACHERS_YAML:-$REPO/config/posttrain/traces/teachers.yaml}
MODELS=${MODELS:-/gpfs/projects/ehpc533/users/korbip/models}
PORT=${PORT:-8200}
GEN_WORKERS=${GEN_WORKERS:-2}
POLICY=${POLICY:-$REPO/config/posttrain/traces/policy_v0.yaml}
SIF=${SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}

eval "$(python3 - "$CFG" "$TEACHER" <<'EOF'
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
EOF
)"
NODES=(${SLURM_JOB_NODELIST:+$(scontrol show hostnames "$SLURM_JOB_NODELIST")})
[ "${#NODES[@]}" -ge "$NEED_NODES" ] || { echo "need $NEED_NODES nodes, have ${#NODES[@]}"; exit 2; }
HEAD=${NODES[0]}
LOG=$WORK/logs/$TEACHER.$SLURM_JOB_ID
mkdir -p "$LOG"
echo "teacher $TEACHER weights $MODELS/$WEIGHTS nodes ${NODES[*]} layout tp$TP pp$PP dp$DP ep$EP"

serve_cmd() {  # $1 = node rank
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

URL="http://$HEAD:$PORT"
for i in $(seq 1 720); do curl -sf "$URL/v1/models" > /dev/null && break; sleep 5; done
curl -sf "$URL/v1/models" > /dev/null || { echo "server did not come up"; tail -50 "$LOG/serve_node0.log"; exit 3; }
echo "server up at $URL after $((i * 5)) s"

GEN_PIDS=()
for w in $(seq 1 "$GEN_WORKERS"); do
  srun -N1 -n1 -w "$HEAD" --overlap singularity exec -B /gpfs "$SIF" env PYTHONPATH="$REPO" \
    python3 scripts/posttrain/traces/traces.py generate --work "$WORK" --teachers "$CFG" --only "$TEACHER" \
      --url "$TEACHER=$URL" --policy "$POLICY" --queue "$TEACHER" --max-items-inflight 1024 \
    > "$LOG/gen$w.log" 2>&1 &
  GEN_PIDS+=($!)
done
wait "${GEN_PIDS[@]}"  # generators exit when the queue is empty (the servers are killed with the job)
python3 "$REPO/scripts/posttrain/traces/traces.py" stats --work "$WORK" > "$LOG/stats.json" 2>&1 || true
echo "done; logs in $LOG"
