# English, Finnish, and French loss for the 230m consolidated keep-accents runs.
# Run from oellm-autoexp. Rho 70, 80, and 90 only, one job per checkpoint on disk.
# Same language prefixes and train_iters=1 as 230m_langval.yaml. The token map is
# the keep-accents file, which that yaml does not set.
#
#   bash config/experiments/swagatam/alps/engram_scaling/validation/run_230m_acc.sh

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_langval
ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/output
PATTERN='LENLELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
MAP=/capstor/scratch/cscs/swagatam/engram_token_map_256k_keep_accents.npy

steps_of() {
  local ckpt=$1 name
  for name in "$ckpt"/iter_*; do
    [[ -d "$name" ]] || continue
    echo "$((10#${name##*/iter_}))"
  done | sort -n
}

for spec in \
  "rho90 88 172860" \
  "rho80 76 432374" \
  "rho70 68 605310"
do
  set -- $spec
  stage=$1 experts=$2 table=$3
  train_job="engram_230m_2b3_cons_acc_E${experts}_${stage}_N1_clariden"
  ckpt="${ROOT}/${train_job}/ckpt"
  if [[ ! -d "$ckpt" ]]; then
    echo "skip ${train_job}: no checkpoint dir" >&2
    continue
  fi
  while IFS= read -r step; do
    uv run python scripts/run_autoexp.py --config-name "$CFG" --submit-and-exit -y \
      "stage=${stage}" \
      "aux.experts=${experts}" \
      "aux.table=${table}" \
      "aux.ckpt_step=${step}" \
      "aux.train_job=${train_job}" \
      "backend.megatron.hybrid_layer_pattern=${PATTERN}" \
      "backend.megatron.engram_token_map=${MAP}"
  done < <(steps_of "$ckpt")
done
