#!/bin/bash
# Check the trace pipeline's vLLM assumptions against our fork on an MN5 login-node GPU (no Slurm job):
# chat `n` samples, the reasoning field (qwen3 reasoning parser), hermes tool calls, completions with token-id
# prompts + prompt_logprobs (the student-NLL path), and a few full pipeline generation rounds (generate.py with
# a small pool). Short on purpose: the login nodes kill processes after 300 s CPU.
#
#   flock $GL/gpu3.lock bash scripts/posttrain/traces/vllm_api_probe_mn5.sh <workdir> [model] [gpu]
#   (from the snapshot root; GL=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks)
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?workdir}
MODEL=${2:-/gpfs/projects/ehpc533/models/Qwen3-0.6B}
GPU=${3:-3}
PORT=${PORT:-8311}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
mkdir -p "$WORK"
module load singularity/4.1.5 > /dev/null 2>&1
SIF=$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif
REPO=$(pwd)
singularity exec --nv --bind /gpfs --env CUDA_VISIBLE_DEVICES=$GPU --env HF_HUB_OFFLINE=1 "$SIF" bash -c "
  cd $REPO && source scripts/korbi/vllm/setup_vllm_uv.sh > $WORK/setup.log 2>&1 &&
  exec \$INFER_PY -m vllm.entrypoints.openai.api_server --model $MODEL --served-model-name probe --port $PORT \
    --max-model-len 4096 --gpu-memory-utilization 0.35 --enforce-eager --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser hermes" > "$WORK/server.log" 2>&1 &
SP=$!
trap 'kill $SP 2>/dev/null; pkill -f "[v]llm.entrypoints.openai.api_server --model $MODEL --served-model-name probe --port $PORT"' EXIT
for i in $(seq 1 90); do curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null && break; sleep 2; done
curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null || { echo "server not up"; tail -30 "$WORK/server.log"; exit 1; }
echo "server up after $((i * 2)) s"
singularity exec --bind /gpfs --env PYTHONPATH=$REPO "$SIF" python3 - "$PORT" "$MODEL" "$WORK" <<'EOF'
import asyncio, json, sys
from oellm_autoexp.traces.client import OpenAIClient
from oellm_autoexp.traces import nll
port, model, work = sys.argv[1:4]
url = f"http://127.0.0.1:{port}"

async def main():
    c = OpenAIClient(url, "probe")
    out = {}
    r = await c.chat([{"role": "user", "content": "What is 17*3? Put the final answer in \\boxed{}."}], n=3,
                     sampling={"temperature": 0.8, "max_tokens": 600, "seed": 1},
                     extra_body={"chat_template_kwargs": {"enable_thinking": True}})
    out["chat_n"] = len(r.choices)
    out["reasoning_field"] = [bool(ch.reasoning) for ch in r.choices]
    out["content"] = [ch.content[-80:] for ch in r.choices]
    out["raw_message_keys"] = sorted(r.choices[0].raw.get("message", {}).keys())
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    r = await c.chat([{"role": "user", "content": "Read notes.txt and summarize it."}], n=1,
                     sampling={"temperature": 0.6, "max_tokens": 600}, tools=tools)
    out["tool_calls"] = r.choices[0].tool_calls
    out["tool_finish"] = r.choices[0].finish_reason
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    msgs = [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "It is 4.", "reasoning_content": "2+2=4"}]
    ids, mask = nll.tokenize_with_mask(tok, msgs)
    out["nll"] = await nll.nll_vllm(c, ids, mask)
    raw = await c.completions(ids[:6], max_tokens=1, temperature=0.0, prompt_logprobs=0)
    out["prompt_logprobs_sample"] = raw["choices"][0]["prompt_logprobs"][:3]
    await c.aclose()
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(f"{work}/probe.json", "w"), indent=1, default=str)
asyncio.run(main())
EOF
echo "probe exit $?"
