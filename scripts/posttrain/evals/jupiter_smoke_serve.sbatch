#!/bin/bash
#SBATCH --job-name=chatevals_smoke
#SBATCH --account=e-sta-openeurollm
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=00:50:00
#SBATCH --output=/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2/evals/logs/smoke_%j.out
# Serving smoke for the chat evals on one JUPITER node (4x GH200): for each "MODEL_PATH:KIND" argument, start
# serve_vllm.sh, wait for /health, send chat completions (thinking on, raw content) + one raw /v1/completions
# request, report load time and decode tok/s (1 and 8 concurrent requests), stop the server.
#   cd ~/work/Projects/oellm-autoexp-hybrid
#   sbatch scripts/posttrain/evals/jupiter_smoke_serve.sbatch $J/hf_exports/<export>:oellm $J/models/<name>:ref
# Per-model serve settings ride in the environment (VLLM_TP / VLLM_DP / VLLM_EP / VLLM_MAX_MODEL_LEN ...;
# see serve_vllm.sh); sbatch exports the submitting shell's environment.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
source scripts/posttrain/evals/jupiter_vllm_env.sh || exit 1
source scripts/posttrain/evals/serve_vllm.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
LOGDIR=${OELLM_JUPITER_ROOT:-/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2}/evals/logs
PORT=${SMOKE_PORT:-18000}
rc=0
for spec in "$@"; do
  MODEL=${spec%:*}; KIND=${spec##*:}
  NAME=$(basename "$MODEL")
  SLOG=$LOGDIR/smoke_${SLURM_JOB_ID}_${NAME}_server.log
  echo "=== $NAME ($KIND) server log $SLOG"
  t0=$SECONDS
  bash scripts/posttrain/evals/serve_vllm.sh "$MODEL" "$PORT" "$KIND" > "$SLOG" 2>&1 &
  SPID=$!
  if ! wait_health "http://127.0.0.1:$PORT" "${SMOKE_LOAD_TIMEOUT:-2400}" "$SPID"; then
    tail -60 "$SLOG"; kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; rc=1; continue
  fi
  echo "[smoke] $NAME load_s=$((SECONDS - t0))"
  "$INFER_PY" - "http://127.0.0.1:$PORT/v1" "$NAME" <<'EOF' || rc=1
import concurrent.futures as cf, json, sys, time, urllib.request
base, name = sys.argv[1], sys.argv[2]

def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    return out, time.time() - t

chat = lambda q, n=512: {"model": name, "messages": [{"role": "user", "content": q}], "max_tokens": n,
                         "temperature": 0.6, "top_p": 0.95, "skip_special_tokens": False,
                         "chat_template_kwargs": {"enable_thinking": True}}
qs = ["What is 17 * 23? Think step by step, then give the final answer in \\boxed{}.",
      "Name the capital of Austria and one river that flows through it.",
      "Write a Python function that returns the n-th Fibonacci number."]
for q in qs:
    out, dt = post("/chat/completions", chat(q))
    c, u = out["choices"][0], out["usage"]
    print(f"[chat] {dt:.1f}s completion_tokens={u['completion_tokens']} tok/s={u['completion_tokens']/dt:.1f} "
          f"finish={c['finish_reason']} has_think_close={'</think>' in c['message']['content']}")
    print("  content:", json.dumps(c["message"]["content"][:600]), "...", json.dumps(c["message"]["content"][-300:]))
out, dt = post("/completions", {"model": name, "prompt": "The three largest cities of Germany are", "max_tokens": 48,
                                "temperature": 0.0})
print(f"[raw] {dt:.1f}s", json.dumps(out["choices"][0]["text"]))
# decode throughput: 8 concurrent long generations (ignore_eos so they all run the full length)
body = chat("Write a long story about a lighthouse keeper.", 1024)
body["ignore_eos"] = True
t = time.time()
with cf.ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(lambda _: post("/chat/completions", body)[0], range(8)))
dt = time.time() - t
tok = sum(o["usage"]["completion_tokens"] for o in outs)
print(f"[decode x8] {tok} tokens in {dt:.1f}s = {tok/dt:.1f} tok/s aggregate, {tok/8/dt:.1f} tok/s per request")
EOF
  kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
  pkill -u "$USER" -f "[v]llm.entrypoints.openai.api_server" 2>/dev/null; sleep 10
  echo "[smoke] server log tail:"; grep -E "Error|error|WARNING.*(fallback|not supported)|KV cache|Maximum concurrency" "$SLOG" | tail -15
done
exit $rc
