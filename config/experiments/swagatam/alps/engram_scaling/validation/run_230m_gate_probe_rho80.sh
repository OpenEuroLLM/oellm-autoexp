# Gate probe for rho 80, English-major and Finnish-major, every checkpoint on disk.
# Run from oellm-autoexp. Does not submit a checkpoint that is not there.
#
# Four sources, 512 packed sequences (2,097,152 tokens) each, same prefix at
# every step. Per-token gates land in output/validation/<job>/gates/.
#
#   bash config/experiments/swagatam/alps/engram_scaling/validation/run_230m_gate_probe_rho80.sh

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_gate_probe
ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/output
PATTERN='LENLELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
MAP=/capstor/scratch/cscs/swagatam/engram_token_map_256k_keep_accents.npy
STAGE=rho80
EXPERTS=76
TABLE=432374

steps_of() {
  local ckpt=$1 name
  for name in "$ckpt"/iter_*; do
    [[ -d "$name" ]] || continue
    echo "$((10#${name##*/iter_}))"
  done | sort -n
}

for prefix in \
  engram_230m_2b3_cons_acc \
  engram_230m_2b3_cons_acc_fien
do
  train_job="${prefix}_E${EXPERTS}_${STAGE}_N1_clariden"
  ckpt="${ROOT}/${train_job}/ckpt"
  if [[ ! -d "$ckpt" ]]; then
    echo "skip ${train_job}: no checkpoint dir" >&2
    continue
  fi
  while IFS= read -r step; do
    echo "submit ${train_job} step ${step}"
    uv run python scripts/run_autoexp.py --config-name "$CFG" --submit-and-exit -y \
      "stage=${STAGE}" \
      "aux.experts=${EXPERTS}" \
      "aux.table=${TABLE}" \
      "aux.ckpt_step=${step}" \
      "aux.train_job=${train_job}" \
      "backend.megatron.hybrid_layer_pattern=${PATTERN}" \
      "backend.megatron.engram_token_map=${MAP}"
  done < <(steps_of "$ckpt")
done
