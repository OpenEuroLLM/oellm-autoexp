#!/bin/bash
# Power-sampling plumbing on an MN5 login node GPU (no Slurm): a vLLM server on an oellm_ambitious export,
# (1) the prefix-cache probe with prefix caching ON and OFF (hit counters + exactness of the reuse),
# (2) power_sample_math.py through the OpenAI backend on a few MATH500 problems (tiny settings, caching off).
# POWER_MODES ["on off"] picks the server modes; CUDA_LAUNCH_BLOCKING=1 is passed through (crash location).
# Login nodes SIGKILL any process after 300 s CPU: keep it short (tiny exports only).
#
#   bash scripts/posttrain/sampling/login_power_check.sh <workdir> <export> [gpu]     (from the snapshot root)
#   -> <workdir>/check.log, probe_{on,off}.json, power.jsonl
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?login_power_check.sh <workdir> <export> [gpu]}
EXPORT=${2:?export dir}
GPU=${3:-3}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$WORK" "$LOCKS"
if [ ! -e /.singularity.d ]; then  # outer: hold the GPU lock, run this script inside the training image
  module load singularity/4.1.5 > /dev/null 2>&1
  exec flock "$LOCKS/gpu$GPU.lock" singularity exec --nv --bind /gpfs \
    --env "HF_HOME=$HYB/cache/hf,HF_HUB_OFFLINE=1,TRANSFORMERS_OFFLINE=1,TRITON_CACHE_DIR=$HYB/cache/triton" \
    --env "TRITON_LIBCUDA_PATH=/.singularity.d/libs,CUDA_VISIBLE_DEVICES=$GPU" \
    --env "PYTHONPATH=.:submodules/Megatron-LM:flash-linear-attention:submodules/cute_kernels:$HYB/pylibs_rl" \
    "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$0" "$@"
fi
INFER_PY=$( (source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null; echo "$INFER_PY") )  # it sets -e: subshell
source scripts/posttrain/evals/serve_vllm.sh  # wait_health
DATA=${POWER_DATA:-$(dirname "$WORK")/MATH500.json}
LOG=$WORK/check.log
VOCAB=$(python3 -c "import json; print(json.load(open('$EXPORT/config.json'))['vocab_size'])")
CLIP=(); [ "$VOCAB" -lt 100000 ] && CLIP=(--clip-vocab "$VOCAB")  # tiny export: prompt ids mod vocab
: > "$LOG"
note() { echo "$*" | tee -a "$LOG"; }

serve() {  # tag extra-args...
  local tag=$1; shift
  env ${CUDA_LAUNCH_BLOCKING:+CUDA_LAUNCH_BLOCKING=$CUDA_LAUNCH_BLOCKING} RL_VLLM_DP=1 RL_VLLM_TRANSFER=oellm_disk RL_VLLM_MAX_MODEL_LEN=4096 RL_VLLM_GPU_MEM=0.35 \
    RL_VLLM_EXTRA_ARGS="--max-logprobs 25 $*" \
    bash scripts/posttrain/rl/vllm_server.sh "$EXPORT" 8420 > "$WORK/server_$tag.log" 2>&1 &
  SPID=$!
  wait_health http://127.0.0.1:8420 600 "$SPID" >> "$LOG" 2>&1
}
stop() {  # the server and its engine process; wait until the GPU memory is free again
  pkill -TERM -P "$SPID" 2> /dev/null; kill "$SPID" 2> /dev/null
  for _ in $(seq 1 30); do kill -0 "$SPID" 2> /dev/null || break; sleep 1; done
  pkill -9 -P "$SPID" 2> /dev/null; kill -9 "$SPID" 2> /dev/null; wait "$SPID" 2> /dev/null; sleep 15
}

for mode in off on; do
  if [ $mode = on ]; then ARGS="--enable-prefix-caching"; else ARGS="--no-enable-prefix-caching"; fi
  case " ${POWER_MODES:-on off} " in *" $mode "*) ;; *) continue ;; esac
  if serve "$mode" $ARGS; then
    grep -iE "prefix caching|mamba_cache_mode|mamba cache mode|Disabling prefix" "$WORK/server_$mode.log" \
      | sed "s/^/[server $mode] /" | cut -c1-300 | tee -a "$LOG"
    note "== probe, prefix caching $mode"
    "$INFER_PY" scripts/posttrain/sampling/prefix_cache_probe.py --base-url http://127.0.0.1:8420/v1 \
      --model policy --tokenizer "$EXPORT" --out "$WORK/probe_$mode.json" "${CLIP[@]}" 2>&1 | tail -8 | tee -a "$LOG"
    if [ $mode = off ]; then  # prefix caching crashes the hybrid (power_sampling.md)
      note "== power sampling through the OpenAI backend"
      "$INFER_PY" scripts/posttrain/sampling/power_sample_math.py --data "$DATA" --n "${POWER_N:-3}" \
        --base-url http://127.0.0.1:8420/v1 --model policy --tokenizer "$EXPORT" \
        --methods greedy,temp1:2,lowtemp:2,power:2 --max-new-tokens 128 --block-size 32 --n-mcmc 3 \
        --concurrency 16 --out "$WORK/power.jsonl" "${CLIP[@]}" --time-limit 120 2>&1 | tail -3 | tee -a "$LOG"
    fi
  else
    note "SERVER FAIL prefix caching $mode"; tail -30 "$WORK/server_$mode.log" | tee -a "$LOG"
  fi
  stop
done
[ -f "$WORK/probe_on.json" ] && [ -f "$WORK/probe_off.json" ] && \
  "$INFER_PY" scripts/posttrain/sampling/prefix_cache_probe.py --compare "$WORK/probe_on.json" "$WORK/probe_off.json" \
  2>&1 | tee -a "$LOG"
note "done"
