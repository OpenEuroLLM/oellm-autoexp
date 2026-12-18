#!/bin/bash
#SBATCH --account=project_465002530 --partition=dev-g --nodes=1 --gpus-per-node=1 --ntasks=1 --cpus-per-task=7 --mem=60G --time=00:45:00 --job-name=pk_gtest -o /scratch/project_465002530/poppelko_serve/logs/gtest_%j.out
# Single-GCD checks: vllm import, platform, kernel unit tests. Usage: sbatch gpu_test.sh [python args...]
B=/scratch/project_465002530/poppelko_serve; V=$B/env/vllm_m5; SIF=$B/sif/rocm-dev-7.2.4.sif
cd $B/src/vllm-m5
singularity exec -B /pfs,/scratch,/appl $SIF env VLLM_ROCM_USE_AITER=0 TRITON_CACHE_DIR=$B/cache/triton HF_HOME=$B/cache/hf \
  $V/bin/python -c "
import torch, vllm
from vllm.platforms import current_platform as p
print('vllm', vllm.__version__, 'platform', p.device_name, p.is_rocm(), p.get_device_capability())
from vllm.platforms.rocm import on_gfx90a; print('gfx90a', on_gfx90a())
import vllm._C_stable_libtorch, vllm._moe_C_stable_libtorch, vllm._rocm_C
from vllm.utils.import_utils import has_triton_kernels, get_triton_kernels_version
print('triton_kernels', has_triton_kernels(), get_triton_kernels_version())
"
for t in "$@"; do
  echo "=== $t"
  singularity exec -B /pfs,/scratch,/appl $SIF env VLLM_ROCM_USE_AITER=0 TRITON_CACHE_DIR=$B/cache/triton $V/bin/python $t
done
