#!/bin/bash
# Source this inside the pinned MN5 training image: a SEPARATE runtime for Mistral 5 Flash Preview
# (mistralai/NemoChonk-Flash-422B-A24B-Preview) on Mistral's vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview
# @ 16916ca8d, "precompiled" wheel = the fork's Python + the upstream vLLM kernels of 5443de9e9; built on the
# workstation by scripts/korbi/vllm/fetch_mistral_wheels.sh). It never touches our fork's runtime (setup_vllm_uv.sh)
# or the vLLM 0.35 teacher runtime (setup_vllm_teacher.sh): offline wheels from $OELLM_HYBRID_ENV/wheels_mistral,
# its own node-local venv WITHOUT the image's site packages, nothing from submodules/vllm on the path.
# Docs: docs/nucleus_hybrid_posttraining/teacher_mistral5flash.md.
#
#   source scripts/korbi/vllm/setup_vllm_mistral.sh     -> $MISTRAL_PY (python with the Mistral vLLM fork)
set -euo pipefail
OELLM_HYBRID_ENV=${OELLM_HYBRID_ENV:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019}
UV_BIN=${OELLM_UV_BIN:-$OELLM_HYBRID_ENV/tools/uv}
[ -x "$UV_BIN" ] || UV_BIN=$(command -v uv)
WHEELS=${MISTRAL_WHEELS:-$OELLM_HYBRID_ENV/wheels_mistral}
MISTRAL_VLLM=${MISTRAL_VLLM:-vllm==0.1.dev1+g16916ca8d.precompiled}
MISTRAL_RUNTIME=${MISTRAL_RUNTIME:-/tmp/oellm_vllm_mistral5_$(ls "$WHEELS" | sha256sum | cut -c1-12)}
mkdir -p "$MISTRAL_RUNTIME"
export UV_CACHE_DIR=$MISTRAL_RUNTIME/uv-cache
export MISTRAL_PY=$MISTRAL_RUNTIME/.venv/bin/python
exec 8> "$MISTRAL_RUNTIME/.setup.lock"
flock 8
if [ ! -f "$MISTRAL_RUNTIME/.installed" ]; then
  "$UV_BIN" venv --python /usr/bin/python3 "$MISTRAL_RUNTIME/.venv" > "$MISTRAL_RUNTIME/install.log" 2>&1
  # the pinned resolution (requirements_mistral5.txt, uv pip compile on the workstation) keeps the env exact
  "$UV_BIN" pip install --no-index --find-links "$WHEELS" --python "$MISTRAL_PY" \
    -r "$WHEELS/requirements_mistral5.txt" >> "$MISTRAL_RUNTIME/install.log" 2>&1 \
    || { tail -40 "$MISTRAL_RUNTIME/install.log"; exit 1; }
  "$MISTRAL_PY" -c "import vllm, mistral_common; print('vllm', vllm.__version__, 'mistral_common', mistral_common.__version__)" \
    >> "$MISTRAL_RUNTIME/install.log" 2>&1 || { tail -40 "$MISTRAL_RUNTIME/install.log"; exit 1; }
  touch "$MISTRAL_RUNTIME/.installed"
fi
flock -u 8
exec 8>&-
# the image exports PYTHONPATH entries (Megatron, our fork's pylibs): none of them may shadow this vLLM
unset PYTHONPATH
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export FLASHINFER_WORKSPACE_BASE=$MISTRAL_RUNTIME   # FlashInfer / Triton JIT caches node-local, not in $HOME
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$MISTRAL_RUNTIME/triton}
export HF_HOME=${MISTRAL_HF_HOME:-$MISTRAL_RUNTIME/hf}
