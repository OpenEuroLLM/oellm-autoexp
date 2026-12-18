#!/bin/bash
# LUMI login node: python env for the gfx90a vLLM build (torch 2.14.0+rocm7.2, vLLM deps, triton_kernels src, rust).
set -euo pipefail
B=/scratch/project_465002530/poppelko_serve
export UV_CACHE_DIR=$B/.uvcache UV_PYTHON_INSTALL_DIR=$B/python UV_LINK_MODE=copy
UV=$B/bin/uv; V=$B/env/vllm_m5; S=$B/src/vllm-m5
[ -x $V/bin/python ] || $UV venv -q --python 3.12 $V
PY=$V/bin/python
$UV pip install -q --python $PY torch==2.14.0 --index-url https://download.pytorch.org/whl/rocm7.2
$PY -c "import torch; print(torch.__version__, torch.version.hip)"
$UV pip freeze --python $PY | grep -i -E "^(torch|triton|pytorch)" 
# build + runtime deps (torch pins removed so uv never swaps the ROCm wheel)
grep -v -E "^torch" $S/requirements/build/cuda.txt > $B/req_build.txt
grep -v -E "^(torch|xgrammar)" $S/requirements/common.txt > $B/req_common.txt
$UV pip install -q --python $PY -r $B/req_build.txt -r $B/req_common.txt "numba==0.65.0" timm datasets peft \
   --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/rocm7.2 \
   --constraint <(echo "torch==2.14.0+rocm7.2")
$UV pip install -q --python $PY "xgrammar==0.2.9" --no-deps || echo "xgrammar skipped"
$UV pip freeze --python $PY | grep -i -E "^(torch|triton|pytorch|transformers|mistral)" 
# triton_kernels source at the pin of cmake/external_projects/triton_kernels.cmake
TAG=$(grep -o 'TRITON_KERNELS_TAG "[0-9a-f]*"' $S/cmake/external_projects/triton_kernels.cmake | head -1 | cut -d'"' -f2)
mkdir -p $B/deps; cd $B/deps
[ -d triton-$TAG ] || (curl -sL https://codeload.github.com/ROCm/triton/tar.gz/$TAG | tar xz)
ls -d $B/deps/triton-$TAG/python/triton_kernels/triton_kernels
# rust (setuptools-rust frontend)
export RUSTUP_HOME=$B/rust/rustup CARGO_HOME=$B/rust/cargo
[ -x $CARGO_HOME/bin/cargo ] || (curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path >/dev/null)
$CARGO_HOME/bin/cargo --version
echo SETUP_DONE
