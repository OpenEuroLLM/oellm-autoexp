#!/bin/bash
# vLLM 0.32.0 (upstream aarch64 wheel) + our fork's Python files on JUPITER's GH200 nodes, bare host (no container),
# plus the chat-eval harness' graders. Source it from the repo root of the JUPITER checkout
# (~/work/Projects/oellm-autoexp-hybrid, updated only via ./sync_to_jupiter.sh):
#
#   source scripts/posttrain/evals/jupiter_vllm_env.sh          # login node first (internet): installs, then activates
#   source scripts/posttrain/evals/jupiter_vllm_env.sh          # compute node: activates (no internet needed)
#
# Exports INFER_PY (the venv python), PYTHONPATH (fork overlay, repo root, FLA fork), offline HF / NLTK settings.
#
# Layout under J=$OELLM_JUPITER_ROOT (default hybrid_moe_bsc2 on /e/data1):
#   $J/envs/vllm032_oellm             uv venv, python 3.12: vllm==0.32.0 + its torch, math-verify, lm_eval, ...
#   $J/envs/vllm_overlay/<id>/vllm    the stock vllm package as hard links, our fork's .py files on top (rsync writes
#                                     new inodes, so the venv's stock files stay untouched); <id> = hash of the fork's
#                                     Python tree, so a resync makes a new overlay and running jobs keep theirs
#   $J/envs/nltk_data                 punkt / punkt_tab (+ index.xml for the offline nltk downloader)
#   $J/envs/hf_home                   HF_HOME of the eval jobs
# The overlay is what scripts/korbi/vllm/setup_vllm_uv.sh does on MN5 (tar of submodules/vllm/vllm minus *.so onto
# the installed package): the oellm_ambitious model is Python + Triton, so the stock compiled ops serve it.
# Triton compiles its launcher stubs with gcc: `module load GCC` (the host has no gcc on PATH otherwise).
_oellm_env_main() {
  local J=${OELLM_JUPITER_ROOT:-/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2}
  local ENV=$J/envs/vllm032_oellm
  local REPO=$PWD
  if [ ! -d "$REPO/submodules/vllm/vllm" ] || [ ! -d "$REPO/flash-linear-attention/fla" ]; then
    echo "[jupiter_vllm_env] run from the repo root (submodules/vllm, flash-linear-attention missing in $REPO)" >&2
    return 1
  fi
  module load GCC >/dev/null 2>&1 || true
  command -v gcc >/dev/null || echo "[jupiter_vllm_env] WARNING: no gcc on PATH (Triton cannot build launchers)" >&2
  export CC=${CC:-$(command -v gcc)}
  local UV=${OELLM_UV_BIN:-$(command -v uv || true)}
  [ -n "$UV" ] || UV=$J/envs/tools/uv
  mkdir -p "$J/envs"
  exec 8> "$J/envs/.vllm032_oellm.lock"
  flock 8
  if [ ! -f "$ENV/.installed" ]; then
    if ! curl -s -m 10 -o /dev/null https://pypi.org/simple/; then
      echo "[jupiter_vllm_env] $ENV not installed and no internet here: source this once on a login node" >&2
      flock -u 8; return 1
    fi
    if [ ! -x "$UV" ]; then
      mkdir -p "$J/envs/tools"
      curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$J/envs/tools" INSTALLER_NO_MODIFY_PATH=1 sh
      UV=$J/envs/tools/uv
    fi
    export UV_CACHE_DIR=$J/envs/.uv-cache UV_PYTHON_INSTALL_DIR=$J/envs/python
    [ -x "$ENV/bin/python" ] || "$UV" venv --python 3.12 --seed "$ENV" || { flock -u 8; return 1; }
    "$UV" pip install --python "$ENV/bin/python" 'vllm==0.32.0' \
      'math-verify[antlr4_13_2]' sympy 'lm_eval==0.4.13' langdetect nltk immutabledict requests datasets \
      huggingface_hub || { flock -u 8; return 1; }
    "$ENV/bin/python" - "$J/envs/nltk_data" <<'EOF' || { flock -u 8; return 1; }
import os, sys, urllib.request, nltk
d = sys.argv[1]
for p in ("punkt", "punkt_tab"):
    assert nltk.download(p, download_dir=d, quiet=True), p
# index.xml lets scripts/korbi/vllm/sitecustomize.py point nltk's downloader at a local file (no GitHub fetch offline)
urllib.request.urlretrieve(nltk.downloader.Downloader.DEFAULT_URL, os.path.join(d, "index.xml"))
EOF
    touch "$ENV/.installed"
  fi
  # overlay of the fork's Python tree (+ the sitecustomize of the MN5 setup) for this checkout
  local SRC_ID
  SRC_ID=$(cd "$REPO/submodules/vllm" && find vllm \( -name '*.py' -o -name '*.json' \) -print0 | LC_ALL=C sort -z \
    | xargs -0 cat | sha256sum | cut -c1-16)
  local OVL=$J/envs/vllm_overlay/$SRC_ID
  if [ ! -f "$OVL/.ready" ]; then
    local STOCK
    STOCK=$("$ENV/bin/python" -c 'import importlib.util as u; print(u.find_spec("vllm").submodule_search_locations[0])') \
      || { flock -u 8; return 1; }
    rm -rf "$OVL.tmp" && mkdir -p "$OVL.tmp"
    cp -al "$STOCK" "$OVL.tmp/vllm"
    rsync -r --exclude='*.so' --exclude=__pycache__ "$REPO/submodules/vllm/vllm/" "$OVL.tmp/vllm/"
    cp "$REPO/scripts/korbi/vllm/sitecustomize.py" "$OVL.tmp/sitecustomize.py"
    echo "$SRC_ID $(git -C "$REPO/submodules/vllm" rev-parse HEAD 2>/dev/null)" > "$OVL.tmp/SOURCE_ID"
    rm -rf "$OVL" && mv "$OVL.tmp" "$OVL" && touch "$OVL/.ready"
  fi
  flock -u 8
  exec 8>&-
  export INFER_PY=$ENV/bin/python OELLM_VLLM_OVERLAY=$OVL
  export PATH=$ENV/bin:$PATH
  export PYTHONPATH=$OVL:$REPO:$REPO/flash-linear-attention${OELLM_EXTRA_PYTHONPATH:+:$OELLM_EXTRA_PYTHONPATH}
  export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=1800
  # node-local FlashInfer JIT cache (a shared one loaded half-written .so files on MN5)
  export FLASHINFER_WORKSPACE_BASE=${FLASHINFER_WORKSPACE_BASE:-/tmp/oellm_flashinfer_${USER}}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/oellm_triton_${USER}}
  export HF_HOME=${OELLM_EVAL_HF_HOME:-$J/envs/hf_home}
  export HF_HUB_CACHE=$HF_HOME/hub HF_DATASETS_CACHE=$HF_HOME/datasets HF_ALLOW_CODE_EVAL=1
  export NLTK_DATA=$J/envs/nltk_data TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=${OELLM_CPU_THREADS:-8} VLLM_LOGGING_LEVEL=${VLLM_LOGGING_LEVEL:-INFO}
  # compute nodes have no internet: never let HF / vLLM try the hub (OELLM_ONLINE=1 on a login node to download)
  if [ "${OELLM_ONLINE:-0}" != 1 ]; then
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_EVALUATE_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  fi
  echo "[jupiter_vllm_env] INFER_PY=$INFER_PY overlay=$OVL"
}
_oellm_env_main || return 1 2>/dev/null || exit 1
unset -f _oellm_env_main
