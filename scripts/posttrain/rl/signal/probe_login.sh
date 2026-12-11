#!/bin/bash
# Pass-rate probe of a trained export on an MN5 login GPU (alogin2), inside the training image: one vLLM server
# (eager, DP1) + probe_pass_rate.py on GSM8K test and the arithmetic tasks of the GPU test. Run from the snapshot
# root, under flock on the GPU's lock file; detached by the caller.
#
#   GPU=0 bash scripts/posttrain/rl/signal/probe_login.sh <export> <workdir> [port]
set -uo pipefail
cd "$(dirname "$0")/../../../.."
EXP=${1:?export}; WORK=${2:?workdir}; PORT=${3:-8330}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
mkdir -p "$WORK"
module load singularity/4.1.5 > /dev/null 2>&1
SIF=$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif
PYP=$PWD:$PWD/submodules/Megatron-LM:$HYB/pylibs_rl
run() { singularity exec --env PYTHONPATH=$PYP --env HF_HUB_OFFLINE=1 --env TRITON_LIBCUDA_PATH=/.singularity.d/libs \
  --env CUDA_VISIBLE_DEVICES=${GPU:-0} --nv --bind /gpfs "$SIF" "$@"; }
[ -f "$WORK/gsm8k_test.jsonl" ] || run python3 scripts/posttrain/rl/signal/make_gsm8k_tasks.py "$WORK"
[ -f "$WORK/arith.jsonl" ] || run python3 scripts/posttrain/gpu_tests/make_math_tasks.py "$WORK/arith.jsonl" 256
run env RL_VLLM_DP=1 RL_VLLM_MAX_MODEL_LEN=${MAXLEN:-4096} RL_VLLM_GPU_MEM=${GPUMEM:-0.8} RL_VLLM_TRANSFER=oellm_disk \
  "RL_VLLM_EXTRA_ARGS=--enforce-eager" bash scripts/posttrain/rl/vllm_server.sh "$EXP" "$PORT" > "$WORK/vllm.log" 2>&1 &
SPID=$!
for _ in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break; kill -0 $SPID 2>/dev/null || break; sleep 5; done
if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
  for t in ${PROBE_SETS:-arith gsm8k_test}; do
    for think in ${PROBE_THINK:-0 1}; do
      TA=(); [ "$think" = 0 ] && TA=(--no-thinking)
      run python3 scripts/posttrain/rl/signal/probe_pass_rate.py --server "http://127.0.0.1:$PORT" --tokenizer "$EXP" \
        --tasks "$WORK/$t.jsonl" --n ${N:-64} --k 8 --max-tokens ${MAXTOK:-512} "${TA[@]}" --dump "$WORK/dump_${t}_think$think.jsonl" \
        ${PROBE_ARGS:-} > "$WORK/probe_${t}_think$think.log" 2>&1
      echo "[$t think=$think] $(grep PASS_RATE "$WORK/probe_${t}_think$think.log" || tail -2 "$WORK/probe_${t}_think$think.log")"
    done
  done
else
  echo "server failed"; tail -30 "$WORK/vllm.log"
fi
pkill -TERM -P $SPID 2>/dev/null; kill $SPID 2>/dev/null; sleep 3
echo PROBE_DONE
