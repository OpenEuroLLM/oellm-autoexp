#!/bin/bash
# One MN5 Slurm job (1 node, up to 4 H100; acc_interactive allows 2) that trains several latent-reasoning runs side by side.
#
#   sbatch [...] scripts/posttrain/latent/job.sh <plan file>      (submit with scripts/posttrain/latent/submit.sh)
#
# Plan file: one run per line, "<gpu list> <run name> <extra train.py args...>", e.g.
#   0,1 rim_l1b   --method rim --epochs 2 --epochs2 1
#   2   cot_l1b   --method cot --epochs 3
# GPU lists with more than one GPU run with torchrun; a first argument "@atf_train" runs that module instead. Runs live in $LATENT/runs/<name>; a run with a DONE file is
# skipped, an unfinished one resumes from its ckpt/last.pt (train.py saves and exits 0 when --time-budget is
# reached), so the same plan can simply be submitted again. Run from the snapshot root.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"  # Slurm runs a spooled copy of this script
PLAN=${1:?job.sh <plan file>}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LATENT=${LATENT:-/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/latent}
MODEL=${MODEL:-$LATENT/models/Llama-3.2-1B}
SIF=$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif
BUDGET=${TIME_BUDGET:-6000}   # training seconds per job (2 h limit - final eval - startup)
module load singularity/4.1.5 > /dev/null 2>&1
export HF_HOME=$HYB/cache/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$PWD
echo "job ${SLURM_JOB_ID:-local} on $(hostname) $(date -Is) snapshot $(head -1 SYNC_STAMP 2>/dev/null)"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
port=29500
pids=()
while read -r gpus name rest; do
  [[ -z "${gpus:-}" || "$gpus" == \#* ]] && continue
  out=$LATENT/runs/$name
  [ -f "$out/DONE" ] && { echo "skip $name (DONE)"; continue; }
  [ -n "${ONLY:-}" ] && [[ ",$ONLY," != *",$name,"* ]] && continue
  mkdir -p "$out"
  n=$(echo "$gpus" | tr ',' '\n' | wc -l)
  mod=train   # "@atf_train ..." as the first argument selects another module (single GPU)
  if [[ "$rest" == @* ]]; then mod=${rest%% *}; mod=${mod#@}; rest=${rest#* }; fi
  if [ "$n" -gt 1 ]; then
    launcher=(torchrun --standalone --nproc_per_node "$n" --master_port $port -m oellm_autoexp.latent.$mod)
  else
    launcher=(python -m oellm_autoexp.latent.$mod)
  fi
  port=$((port + 1))
  echo "start $name on GPUs $gpus: $rest"
  # flock: never two jobs on one run dir (a later job of the same plan waits / skips while one trains it)
  flock -n "$out/.lock" true || { echo "skip $name (locked by another job)"; continue; }
  flock -n "$out/.lock" singularity exec --nv --bind /gpfs \
    --env PYTHONPATH=$PYTHONPATH --env HF_HOME=$HF_HOME --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 \
    --env OMP_NUM_THREADS=$OMP_NUM_THREADS --env TOKENIZERS_PARALLELISM=false --env CUDA_VISIBLE_DEVICES=$gpus \
    --env NCCL_IB_DISABLE=1 --env NCCL_NVLS_ENABLE=0 \
    "$SIF" "${launcher[@]}" --model "$MODEL" --data "$LATENT/data" --out "$out" --time-budget "$BUDGET" $rest \
    >> "$out/train.log" 2>&1 &
  pids+=($!)
done < "$PLAN"
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=$?; done
echo "all runs exited (last rc $rc) $(date -Is)"
for d in $(awk '!/^#/ && NF {print $2}' "$PLAN"); do
  printf '%-28s %s\n' "$d" "$( [ -f "$LATENT/runs/$d/DONE" ] && echo DONE || tail -1 "$LATENT/runs/$d/train.log" 2>/dev/null | cut -c1-150)"
done
