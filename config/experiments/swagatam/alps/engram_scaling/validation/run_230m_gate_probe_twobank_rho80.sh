# Gate probe for the two-bank rho 80 model, every checkpoint on disk.
# Run from oellm-autoexp. Same four sources and 512-sequence cap as the
# one-bank probe. Each Engram layer is written separately
# ({set}_layer3_*.pt and {set}_layer38_*.pt).
#
#   bash config/experiments/swagatam/alps/engram_scaling/validation/run_230m_gate_probe_twobank_rho80.sh

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_gate_probe
ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/output
PATTERN='LENLELE*ELELELE*ELELELE*ELELELE*ELELENLE*ELELELE*ELELELE*ELELELE*ELELELE*E'
MAP=/capstor/scratch/cscs/swagatam/engram_token_map_256k.npy
STAGE=rho80
EXPERTS=76
TABLE=216120
train_job="engram_230m_2b3_E${EXPERTS}_${STAGE}_N1_clariden"
ckpt="${ROOT}/${train_job}/ckpt"

if [[ ! -d "$ckpt" ]]; then
  echo "skip ${train_job}: no checkpoint dir" >&2
  exit 1
fi

for name in "$ckpt"/iter_*; do
  [[ -d "$name" ]] || continue
  echo "$((10#${name##*/iter_}))"
done | sort -n | while IFS= read -r step; do
  echo "submit ${train_job} step ${step}"
  uv run python scripts/run_autoexp.py --config-name "$CFG" --submit-and-exit -y \
    "stage=${STAGE}" \
    "aux.experts=${EXPERTS}" \
    "aux.table=${TABLE}" \
    "aux.ckpt_step=${step}" \
    "aux.train_job=${train_job}" \
    "backend.megatron.hybrid_layer_pattern=${PATTERN}" \
    "backend.megatron.engram_token_map=${MAP}"
done
