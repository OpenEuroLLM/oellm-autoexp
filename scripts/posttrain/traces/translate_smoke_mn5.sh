#!/bin/bash
# Translation stage smoke on an MN5 login-node GPU (no Slurm): a small instruct model in vLLM (our fork env) as
# the translator, then `traces.py translate` on <rows.jsonl>. Short on purpose (login nodes: 300 s CPU limit).
#
#   flock $GL/gpu3.lock bash scripts/posttrain/traces/translate_smoke_mn5.sh <workdir> <rows.jsonl> <pool.jsonl> \
#       [model] [gpu] [langs...]
set -uo pipefail
cd "${REPO_DIR:-$(dirname "$0")/../../..}"
WORK=${1:?workdir}; ROWS=${2:?rows}; POOL=${3:?pool}
MODEL=${4:-/gpfs/projects/ehpc533/models/Qwen3-4B}
GPU=${5:-3}
shift 5 2>/dev/null || shift $#
LANGS=${*:-de fr}
PORT=${PORT:-8312}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
SIF=$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif
REPO=$(pwd)
mkdir -p "$WORK"
module load singularity/4.1.5 > /dev/null 2>&1
singularity exec --nv --bind /gpfs --env CUDA_VISIBLE_DEVICES=$GPU --env HF_HUB_OFFLINE=1 "$SIF" bash -c "
  cd $REPO && source scripts/korbi/vllm/setup_vllm_uv.sh > $WORK/setup.log 2>&1 &&
  exec \$INFER_PY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name translator --port $PORT \
    --max-model-len 8192 --gpu-memory-utilization 0.5 --enforce-eager --reasoning-parser qwen3" > "$WORK/server.log" 2>&1 &
trap 'pkill -f "[v]llm.entrypoints.openai.api_server --model $MODEL --served-model-name translator --port $PORT"' EXIT
for i in $(seq 1 90); do curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break; sleep 2; done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "server not up"; tail -30 "$WORK/server.log"; exit 1; }
echo "translator up after $((i * 2)) s"
python3 - "$WORK/translate.yaml" $LANGS <<'EOF'
import sys, yaml
yaml.safe_dump({"languages": sys.argv[2:], "reasoning": "keep", "sampling": {"temperature": 0.0, "max_tokens": 2048},
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}, open(sys.argv[1], "w"))
EOF
singularity exec --bind /gpfs --env PYTHONPATH=$REPO "$SIF" python3 scripts/posttrain/traces/traces.py translate \
  --rows "$ROWS" --out "$WORK/sft_xx.jsonl" --url "http://127.0.0.1:$PORT" --model translator \
  --config "$WORK/translate.yaml" --pool "$POOL" --concurrency 32
echo "translate exit $?"
