#!/bin/bash
# The trainer-side extras of RL with Megatron-RL in the MN5 training image: openai / fastapi / uvicorn and their
# missing dependencies, installed --no-deps from the offline vLLM wheelhouse into $HYB/pylibs_rl (appended to the
# trainer's PYTHONPATH by config/experiments/korbi/posttrain/rl_ambitious_mn5.yaml), so no package of the image
# is shadowed. Run on an MN5 login node:  bash scripts/posttrain/rl/build_pylibs_rl.sh
set -euo pipefail
HYB=${OELLM_HYBRID_ENV:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019}
SIF=${SIF:-$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
D=$HYB/pylibs_rl
module load singularity/4.1.5 > /dev/null 2>&1 || true
singularity exec --bind /gpfs "$SIF" "$HYB/tools/uv" pip install --no-index --find-links "$HYB/wheels_vllm032" \
  --target "$D" --no-deps --python /usr/bin/python3 \
  openai httpx2 sniffio fastapi starlette uvicorn jiter h11 typing-inspection annotated-doc sse-starlette
singularity exec --env "PYTHONPATH=$HYB/retention:$HYB/pylibs_ep:$D" "$SIF" python3 -c \
  "from fastapi import FastAPI; from openai import AsyncOpenAI, DefaultAioHttpClient; import uvicorn; print('pylibs_rl OK')"
