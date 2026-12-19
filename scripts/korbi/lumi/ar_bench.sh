#!/bin/bash
#SBATCH --account=project_465002530 --partition=small-g --nodes=1 --gpus-per-node=8 --ntasks=1 --cpus-per-task=56 --mem=200G --time=00:30:00 --job-name=pk_arb -o /scratch/project_465002530/poppelko_serve/logs/arb_%j.out
B=/scratch/project_465002530/poppelko_serve; V=$B/env/vllm_m5; SIF=$B/sif/rocm-dev-7.2.4.sif
cd $B/src/vllm-m5
rocm-smi --showtopotype 2>/dev/null | head -14; rocm-smi --showtopohops 2>/dev/null | head -14
for extra in ${EXTRAS:-""}; do
  echo "=== env: ${extra:-default}"
  singularity exec -B /pfs,/scratch,/appl $SIF env VLLM_ROCM_USE_AITER=0 VLLM_ROCM_GFX90A_CUSTOM_AR=1 $extra \
    $V/bin/python -m torch.distributed.run --nproc-per-node 8 $B/ar_bench.py ${MODES:-rccl,rccl_graph,custom} 2>&1 | grep -v -E "^W2026|null\)|Warning|warn"
done
