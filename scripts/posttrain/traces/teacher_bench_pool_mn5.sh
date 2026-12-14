#!/bin/bash
# Bench ONE teacher of teachers.yaml inside a pool run: serve it on this run's nodes, run bench_client.py at
# several concurrency levels, stop it. Engine and layout come from the teachers.yaml `serve:` block.
#
#   ENGINE=teacher TEACHER=minimax_m31flash WORK=... TAG=bench_minimax bash teacher_bench_pool_mn5.sh
#
# ENGINE=fork    -> our vLLM 0.32 fork (setup_vllm_uv.sh, $INFER_PY); DeepSeek-V4.1 validated there.
# ENGINE=teacher -> the upstream vLLM 0.35 teacher env (setup_vllm_teacher.sh, $TEACHER_PY); the engines that
#                   MiniMax / GLM / Kimi need (>= 0.34 / 0.35 architectures).
#
# Layout: layout.data_parallel_size > 1 -> DP x EP (one API server on rank 0, headless DP ranks elsewhere);
# otherwise tensor x pipeline with --nnodes/--node-rank/--master-addr. DSpark refuses pipeline parallelism, so
# SPEC=dspark5 is only valid on the DP path.
set -uo pipefail
REPO=${REPO:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/autoexp_ptraces}
TEACHER=${TEACHER:?set TEACHER (a name in teachers.yaml)}
WORK=${WORK:?set WORK}
PORT=${PORT:-8200}
ENGINE=${ENGINE:-fork}
LEVELS=${LEVELS:-8,32,64}
TOKENS=${TOKENS:-512}
TAG=${TAG:-bench_$TEACHER}
MODELS=${MODELS:-/gpfs/projects/ehpc533/users/korbip/models}
SIF=${SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
WAIT_S=${WAIT_S:-5400}
PY=${PY:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/autoexp_env/bin/python}

NODELIST=${AUTOEXP_STEP_NODELIST:-${SLURM_JOB_NODELIST:-$(hostname -s)}}
HEAD=$(scontrol show hostnames "$NODELIST" 2>/dev/null | head -1)
HEAD=${HEAD:-$(hostname -s)}
NNODES=$(scontrol show hostnames "$NODELIST" 2>/dev/null | wc -l)
[ "$NNODES" -ge 1 ] 2>/dev/null || NNODES=1
RANK=${SLURM_NODEID:-0}
LOGD=$WORK/logs/${TAG}.$(date +%Y%m%d-%H%M%S)
mkdir -p "$LOGD"
echo "[bench] $TEACHER engine $ENGINE rank $RANK/$NNODES head $HEAD nodes $NODELIST log $LOGD"

eval "$($PY - "$REPO/config/posttrain/traces/teachers.yaml" "$TEACHER" <<'EOF'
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
)" || { echo "[bench] cannot read the teacher's serve block"; exit 2; }

if [ "$ENGINE" = teacher ]; then
  SETUP='source scripts/korbi/vllm/setup_vllm_teacher.sh'; PYVAR='$TEACHER_PY'
  # 0.35 auto-enables NUMA binding on multi-NUMA nodes and then asserts that spawn's executable is its
  # numa_wrapper.sh; with the uv venv (/usr/bin/python3 base) that assert fires ("Executable was changed during
  # NUMA binding context"). NUMA binding buys nothing for a benchmark, so switch it off.
  ENGINE_ARGS="$ENGINE_ARGS --no-numa-bind"
else
  SETUP='source scripts/korbi/vllm/setup_vllm_uv.sh'; PYVAR='$INFER_PY'
fi

PAR=""
if [ "$DP" -gt 1 ]; then
  PAR="--data-parallel-size $DP --data-parallel-size-local 4 --data-parallel-address $HEAD --data-parallel-rpc-port 13345"
  [ "$EP" = 1 ] && PAR="$PAR --enable-expert-parallel"
  [ "$RANK" -gt 0 ] && PAR="$PAR --data-parallel-start-rank $((RANK * 4)) --headless"
else
  PAR="--tensor-parallel-size $TP --pipeline-parallel-size $PP"
  if [ "$NNODES" -gt 1 ]; then
    PAR="$PAR --nnodes $NNODES --node-rank $RANK --master-addr $HEAD"
    [ "$RANK" -gt 0 ] && PAR="$PAR --headless"
  fi
fi
SPEC_ARGS=""
case "${SPEC:-}" in
  "") ;;
  dspark5) SPEC_ARGS="--speculative-config '{\"method\":\"dspark\",\"num_speculative_tokens\":5,\"draft_sample_method\":\"probabilistic\",\"rejection_sample_method\":\"block\",\"enable_adaptive_verification\":true}'" ;;
  *) echo "[bench] unknown SPEC=$SPEC"; exit 2 ;;
esac
SERVE="cd $REPO && $SETUP && env $ENGINE_ENV $PYVAR -m vllm.entrypoints.cli.main serve $MODELS/$WEIGHTS \
  --served-model-name teacher --host 0.0.0.0 --port $PORT --gpu-memory-utilization 0.90 $PAR $SPEC_ARGS $ENGINE_ARGS"

module load singularity/4.1.5 2>/dev/null || true
if [ "$RANK" -gt 0 ]; then
  echo "[bench] rank $RANK: headless"
  exec singularity exec --nv -B /gpfs "$SIF" bash -c "$SERVE"
fi

echo "[bench] rank 0: serving $TEACHER on $HEAD:$PORT"
singularity exec --nv -B /gpfs "$SIF" bash -c "$SERVE" > "$LOGD/serve.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null; sleep 5; pkill -f "vllm.entrypoints.cli.main serve" 2>/dev/null' EXIT
URL="http://$HEAD:$PORT"
for i in $(seq 1 $((WAIT_S / 10))); do
  curl -sf -m 5 "$URL/v1/models" > /dev/null && break
  kill -0 $SERVER 2>/dev/null || { echo "[bench] server died; tail:"; tail -30 "$LOGD/serve.log"; exit 3; }
  sleep 10
done
curl -sf -m 5 "$URL/v1/models" > /dev/null || { echo "[bench] server not up in ${WAIT_S}s"; tail -30 "$LOGD/serve.log"; exit 3; }
echo "[bench] $TEACHER up after $((i * 10)) s"
"$PY" "$REPO/scripts/posttrain/infer/bench_client.py" --url "$URL" --tokenizer "$MODELS/$WEIGHTS" \
  --levels "$LEVELS" --max-tokens "$TOKENS" --out "$WORK/${TAG}.bench.json" 2>&1 | tee "$LOGD/bench.log"
RC=${PIPESTATUS[0]}
echo "[bench] rc=$RC -> $WORK/${TAG}.bench.json"
exit "$RC"
