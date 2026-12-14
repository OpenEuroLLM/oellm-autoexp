#!/bin/bash
# Start ONE teacher inside an existing pool-host allocation (the buffer nodes of a training run), on N of its
# nodes, and wait until its OpenAI endpoint answers. The pool host job is reused read-only: we only add `srun
# --overlap` steps, so no Slurm job is changed, requeued or cancelled (AGENTS.md).
#
#   TEACHER=ds41flash POOL=/gpfs/scratch/ehpc533/hybrid_nucleus/pools/mn5_pool_e264 HOST=host003 \
#     NODES=as07r5b10,as07r5b11 PORT=8200 WORK=/gpfs/scratch/ehpc533/hybrid_nucleus/traces/gen_v0 \
#     bash scripts/posttrain/traces/teacher_serve_pool_mn5.sh
#
# Settings come from config/posttrain/traces/teachers.yaml (`serve:` of $TEACHER): weights dir under $MODELS,
# node count, layout (data-parallel x expert-parallel, or tensor x pipeline), engine flags, env. The engine is
# our fork (scripts/korbi/vllm/setup_vllm_uv.sh, $INFER_PY) — DeepSeek-V4.1 needs `--tokenizer-mode
# deepseek_v41` and `--engram-config`, which the fork has and the upstream 0.35 teacher env may not.
#
# The entry point must be `vllm serve`, not `-m vllm.entrypoints.openai.api_server`: the deprecated api_server
# shim parses `--headless` but never passes it to create_engine_config, so the remote DP engines report
# headless=False and the head refuses them ("Remote engine 6 must use --headless").
# REPO overrides the checkout the step runs in (useful when this script is staged outside the tree).
#
# Every node runs one `srun --jobid=<host job> --overlap -N1 -n1 -w <node>` step inside the SIF; rank 0 is the
# head (its hostname is the DP address). Logs: $WORK/logs/<teacher>.<stamp>/serve_node<r>.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
REPO=${REPO:-$(pwd)}
TEACHER=${TEACHER:?set TEACHER (a name in teachers.yaml)}
POOL=${POOL:?set POOL (the pool root)}
HOST=${HOST:?set HOST (the pool host, e.g. host003)}
NODES=${NODES:?set NODES (comma-separated free nodes of that host)}
PORT=${PORT:-8200}
WORK=${WORK:?set WORK (log dir parent)}
CFG=${TEACHERS_YAML:-$REPO/config/posttrain/traces/teachers.yaml}
MODELS=${MODELS:-/gpfs/projects/ehpc533/users/korbip/models}
SIF=${SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
WAIT_S=${WAIT_S:-3600}

eval "$(python3 - "$CFG" "$TEACHER" <<'EOF'
import shlex, sys, yaml
t = next(t for t in yaml.safe_load(open(sys.argv[1]))["teachers"] if t["name"] == sys.argv[2])
s = t["serve"]
lay = s.get("layout", {})
print(f"WEIGHTS={shlex.quote(s['weights'])}")
print(f"TP={int(lay.get('tensor_parallel_size', 1))} PP={int(lay.get('pipeline_parallel_size', 1))}")
print(f"DP={int(lay.get('data_parallel_size', 1))} EP={int(bool(lay.get('enable_expert_parallel')))}")
print(f"ENGINE_ARGS={shlex.quote(' '.join(s.get('args', '').split()))}")
print("ENGINE_ENV=" + shlex.quote(" ".join(f"{k}={v}" for k, v in (s.get("env") or {}).items())))
EOF
)"
JID=$(grep -oE 'SLURM_JOB_ID=[0-9]+' "$POOL/hosts/$HOST/info.env" | cut -d= -f2)
[ -n "$JID" ] || { echo "no SLURM_JOB_ID in $POOL/hosts/$HOST/info.env"; exit 2; }
IFS=, read -r -a NODE <<< "$NODES"
HEAD=${NODE[0]}
STAMP=$(date +%Y%m%d-%H%M%S)
LOG=$WORK/logs/$TEACHER.$STAMP
mkdir -p "$LOG"
echo "teacher $TEACHER weights $MODELS/$WEIGHTS job $JID nodes ${NODE[*]} dp$DP ep$EP tp$TP pp$PP port $PORT"

serve_cmd() {  # $1 = node rank
  local r=$1 par
  if [ "$DP" -gt 1 ]; then
    par="--data-parallel-size $DP --data-parallel-size-local 4 --data-parallel-address $HEAD --data-parallel-rpc-port 13345"
    [ "$EP" = 1 ] && par="$par --enable-expert-parallel"
    [ "$r" -gt 0 ] && par="$par --data-parallel-start-rank $((r * 4)) --headless"
  else
    par="--tensor-parallel-size $TP --pipeline-parallel-size $PP"
    [ "${#NODE[@]}" -gt 1 ] && par="$par --nnodes ${#NODE[@]} --node-rank $r --master-addr $HEAD"
    [ "$r" -gt 0 ] && par="$par --headless"
  fi
  echo "cd $REPO && source scripts/korbi/vllm/setup_vllm_uv.sh && env $ENGINE_ENV \
    \$INFER_PY -m vllm.entrypoints.cli.main serve $MODELS/$WEIGHTS --served-model-name teacher \
    --host 0.0.0.0 --port $PORT --gpu-memory-utilization 0.90 $par $ENGINE_ARGS"
}

module load singularity/4.1.5 2>/dev/null || true
for r in $(seq 0 $(( ${#NODE[@]} - 1 ))); do
  srun --jobid="$JID" --overlap -N1 -n1 -w "${NODE[$r]}" --gres=gpu:4 -c 160 \
    singularity exec --nv -B /gpfs "$SIF" bash -c "$(serve_cmd "$r")" > "$LOG/serve_node$r.log" 2>&1 &
done

URL="http://$HEAD:$PORT"
for i in $(seq 1 $((WAIT_S / 5))); do curl -sf "$URL/v1/models" > /dev/null && break; sleep 5; done
if ! curl -sf "$URL/v1/models" > /dev/null; then
  echo "server did not come up in ${WAIT_S}s; tail of node0:"; tail -40 "$LOG/serve_node0.log"; exit 3
fi
echo "server up at $URL after $((i * 5)) s (logs $LOG)"
