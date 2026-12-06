# English, Finnish, and French loss for the 230m/2.3B Engram runs.
# Run from oellm-autoexp. One job per checkpoint that exists on disk.
# Eval logs go to output/validation/. WandB is offline in the config.
#
#   cons   one Engram layer, compressed token map, steps 500..10500 and 10842
#          230m_2b3_consolidated.yaml
#   base   two Engram layers, same token map, plus rho100 with no Engram layer
#          230m_2b3.yaml
#          Checkpoints are not every 500 steps. The script submits only iter_* dirs.
#
# The eval config forces train_iters=1. Skip-train builds that tiny index and does
# not read it; the language prefixes carry the loss.

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_langval
ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/output
ONE_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
TWO_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELENLE*ELELELE*ELELELE*ELELELE*ELELELE*E'
NO_N='LELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'

steps_of() {
  local ckpt=$1 name
  for name in "$ckpt"/iter_*; do
    [[ -d "$name" ]] || continue
    echo "$((10#${name##*/iter_}))"
  done | sort -n
}

launch_family() {
  local prefix=$1 pattern=$2
  shift 2
  local spec stage experts table step train_job ckpt
  for spec in "$@"; do
    set -- $spec
    stage=$1 experts=$2 table=$3
    train_job="${prefix}_E${experts}_${stage}_N1_clariden"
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
        "backend.megatron.hybrid_layer_pattern=${pattern}"
    done < <(steps_of "$ckpt")
  done
}

launch_family engram_230m_2b3_cons "$ONE_N" \
  "rho90 88 172860" \
  "rho80 76 432374" \
  "rho70 68 605310" \
  "rho55 56 864758" \
  "rho40 40 1210794"

launch_family engram_230m_2b3 "$TWO_N" \
  "rho90 88 86390" \
  "rho80 76 216120" \
  "rho70 68 302588" \
  "rho55 56 432350" \
  "rho40 40 605324"

# Pure MoE. The pattern builds no tables; 262144 is the unused schema default.
launch_family engram_230m_2b3 "$NO_N" \
  "rho100 96 262144"
