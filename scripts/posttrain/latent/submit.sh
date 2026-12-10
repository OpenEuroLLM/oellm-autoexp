#!/bin/bash
# Submit scripts/posttrain/latent/job.sh as a new job on MN5's interactive GPU node alogin3 (qos acc_interactive:
# 1 running job per user, 2 h, cpu=80). Slurm there demands 20 CPUs per GPU and counts both hyperthreads, so
# 4 GPUs (80 CPUs = 160 processors) violate QOSMaxCpuPerJobLimit forever: 2 GPUs + 40 CPUs is the maximum.
# Run from the snapshot root on the login node.
#
#   bash scripts/posttrain/latent/submit.sh <plan file> [extra sbatch args, e.g. --dependency=afterany:<id>]
set -euo pipefail
cd "$(dirname "$0")/../../.."
PLAN=$(realpath "${1:?submit.sh <plan file>}")
shift
LATENT=${LATENT:-/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/latent}
mkdir -p "$LATENT/slurm"
sbatch --account=ehpc533 --qos=acc_interactive --partition=accinteractive --nodes=1 --ntasks=1 \
  --cpus-per-task=$((20 * ${GPUS:-2})) --gres=gpu:${GPUS:-2} --time=${JOB_TIME:-02:00:00} --job-name=latent_$(basename "$PLAN" .plan) \
  --chdir="$PWD" --output="$LATENT/slurm/%x_%j.out" "$@" scripts/posttrain/latent/job.sh "$PLAN"
