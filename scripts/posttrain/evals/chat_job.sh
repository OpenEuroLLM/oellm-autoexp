#!/bin/bash
# One MN5 pool job of a chat-eval launch (scripts/evals/chat_launch.py), inside the training image: the node-local
# vLLM fork install (setup_vllm_uv.sh), then chat_eval_node.sh with the settings of the launch's job JSON.
#   chat_job.sh <job.json>
set -euo pipefail
JOB=${1:?chat_job.sh <job.json>}
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source scripts/korbi/vllm/setup_vllm_uv.sh
[ -f SYNC_STAMP ] && echo "[chat_job] code: $(head -1 SYNC_STAMP)"
# job JSON -> env exports (serve settings) + the node script's argv
eval "$(python3 - "$JOB" <<'EOF'
import json, shlex, sys
j = json.load(open(sys.argv[1]))
for k, v in j.get("env", {}).items():
    print(f"export {k}={shlex.quote(str(v))}")
argv = [j["model"], j["kind"], j["label"], j["out_root"], j["data_dir"], ",".join(j["profiles"])] + list(j.get("args", []))
print("ARGV=(" + " ".join(shlex.quote(a) for a in argv) + ")")
EOF
)"
exec bash scripts/posttrain/evals/chat_eval_node.sh "${ARGV[@]}"
