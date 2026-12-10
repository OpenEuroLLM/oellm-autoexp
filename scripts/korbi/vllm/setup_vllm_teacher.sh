#!/bin/bash
# Source this inside the pinned MN5 training image: a SEPARATE vLLM 0.35.0 runtime for serving teacher models
# (GLM-5.3, MiniMax-M3.1-Flash, Kimi-K3.1-Pro; docs/nucleus_hybrid_posttraining/teacher_traces.md). It never
# touches our fork's runtime (setup_vllm_uv.sh, /tmp/oellm_vllm032_*): upstream vLLM from offline wheels
# ($OELLM_HYBRID_ENV/wheels_vllm035, pip download on the workstation), its own node-local venv WITHOUT the image's
# site packages (torch 2.14 of the wheels, not the image's), nothing from submodules/vllm on the path.
#
#   source scripts/korbi/vllm/setup_vllm_teacher.sh     -> $TEACHER_PY (python with vllm 0.35.0)
set -euo pipefail
OELLM_HYBRID_ENV=${OELLM_HYBRID_ENV:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019}
UV_BIN=${OELLM_UV_BIN:-$OELLM_HYBRID_ENV/tools/uv}
[ -x "$UV_BIN" ] || UV_BIN=$(command -v uv)
WHEELS=${TEACHER_WHEELS:-$OELLM_HYBRID_ENV/wheels_vllm035}
TEACHER_RUNTIME=${TEACHER_RUNTIME:-/tmp/oellm_vllm035_teacher_$(ls "$WHEELS" | sha256sum | cut -c1-12)}
mkdir -p "$TEACHER_RUNTIME"
export UV_CACHE_DIR=$TEACHER_RUNTIME/uv-cache
export TEACHER_PY=$TEACHER_RUNTIME/.venv/bin/python
exec 8> "$TEACHER_RUNTIME/.setup.lock"
flock 8
if [ ! -f "$TEACHER_RUNTIME/.installed" ]; then
  "$UV_BIN" venv --python /usr/bin/python3 "$TEACHER_RUNTIME/.venv" > "$TEACHER_RUNTIME/install.log" 2>&1
  "$UV_BIN" pip install --no-index --find-links "$WHEELS" --python "$TEACHER_PY" 'vllm==0.35.0' \
    >> "$TEACHER_RUNTIME/install.log" 2>&1 || { tail -40 "$TEACHER_RUNTIME/install.log"; exit 1; }
  touch "$TEACHER_RUNTIME/.installed"
fi
flock -u 8
exec 8>&-
# the image exports PYTHONPATH entries (Megatron, our fork's pylibs): none of them may shadow upstream vLLM
unset PYTHONPATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLASHINFER_WORKSPACE_BASE=$TEACHER_RUNTIME  # FlashInfer JIT cache next to the runtime, not in $HOME
# remote-code modules (Kimi's tokenizer) and HF caches: writable, node-local (the image's default is read-only)
export HF_HOME=${TEACHER_HF_HOME:-$TEACHER_RUNTIME/hf}
