#!/bin/bash
# Short GPU smoke test of every method on an MN5 login node's own H100s (no Slurm), detached. The login nodes kill
# a process after 300 s of CPU time, so this trains a few steps on a small subset only (throughput + no crash).
# Holds the per-GPU flock of the shared login-GPU convention while it runs.
#
#   bash scripts/posttrain/latent/login_smoke.sh <gpu> <method> <workdir> [extra train args]   (snapshot root)
set -uo pipefail
cd "$(dirname "$0")/../../.."
GPU=${1:?gpu}; METHOD=${2:?method}; WORK=${3:?workdir}; shift 3
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LATENT=${LATENT:-/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/latent}
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$WORK" "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
setsid nohup flock "$LOCKS/gpu$GPU.lock" singularity exec --nv --bind /gpfs \
  --env PYTHONPATH=$PWD --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env CUDA_VISIBLE_DEVICES=$GPU \
  --env OMP_NUM_THREADS=4 --env TOKENIZERS_PARALLELISM=false \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" \
  python -m oellm_autoexp.latent.train --method "$METHOD" --model "$LATENT/models/Llama-3.2-1B" --data "$LATENT/data" \
  --out "$WORK" --train-limit 2560 --epochs 0.5 --epochs2 0.5 --eval-every 0 --log-every 5 --eval-limit 64 "$@" \
  > "$WORK/smoke.log" 2>&1 < /dev/null &
echo "started $METHOD on GPU $GPU (pid $!), log $WORK/smoke.log"
