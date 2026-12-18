#!/bin/bash
#SBATCH --account=project_465002530 --partition=small --nodes=1 --ntasks=1 --cpus-per-task=64 --mem=224G --time=04:00:00 --job-name=pk_vbuild -o /scratch/project_465002530/poppelko_serve/logs/build_%j.out
# Editable build of the gfx90a vLLM fork (src/vllm-m5) into env/vllm_m5, inside the ROCm 7.2.4 dev image.
set -euo pipefail
B=/scratch/project_465002530/poppelko_serve
S=$B/src/vllm-m5; V=$B/env/vllm_m5
SIF=$B/sif/rocm-dev-7.2.4.sif
TAG=$(grep -o 'TRITON_KERNELS_TAG "[0-9a-f]*"' $S/cmake/external_projects/triton_kernels.cmake | head -1 | cut -d'"' -f2)
curl -sS -m 10 -o /dev/null -w "internet: %{http_code}\n" https://pypi.org/simple/ || echo "no internet"
date
singularity exec -B /pfs,/scratch,/appl $SIF bash -c "
set -euo pipefail
export PATH=$V/bin:$B/rust/cargo/bin:/opt/rocm/bin:\$PATH RUSTUP_HOME=$B/rust/rustup CARGO_HOME=$B/rust/cargo
export ROCM_PATH=/opt/rocm ROCM_HOME=/opt/rocm HIP_PATH=/opt/rocm
export PYTORCH_ROCM_ARCH=gfx90a GPU_ARCHS=gfx90a VLLM_TARGET_DEVICE=rocm MAX_JOBS=\${MAX_JOBS:-56} NVCC_THREADS=1
export TRITON_KERNELS_SRC_DIR=$B/deps/triton-$TAG/python/triton_kernels/triton_kernels
export UV_CACHE_DIR=$B/.uvcache SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0rc1+lumi.gfx90a
export CCACHE_DISABLE=1 CMAKE_BUILD_PARALLEL_LEVEL=\$MAX_JOBS
which hipcc; hipcc --version | head -2; cargo --version
cd $S
# amdsmi (ROCm platform detection) from the image
[ -d /opt/rocm/share/amd_smi ] && $B/bin/uv pip install --python $V/bin/python /opt/rocm/share/amd_smi 2>&1 | tail -2 || true
$B/bin/uv pip install --python $V/bin/python --no-build-isolation --no-deps -e . -v 2>&1 | tail -80
$V/bin/python -c 'import vllm, vllm._C; print(\"vllm\", vllm.__version__)'
"
date
echo BUILD_DONE
