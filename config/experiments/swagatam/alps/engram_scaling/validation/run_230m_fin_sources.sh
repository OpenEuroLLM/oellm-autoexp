# Finnish loss on two sources, separately, for every 230m variant at step 10842.
# Run from oellm-autoexp. 14 jobs: consolidated rho 40/55/70/80/90, two-table
# rho 40/55/70/80/90/100, keep-accents consolidated rho 70/80/90.
#
#   bash config/experiments/swagatam/alps/engram_scaling/validation/run_230m_fin_sources.sh

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_langval_fin_sources
ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/output
STEP=10842
ONE_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
TWO_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELENLE*ELELELE*ELELELE*ELELELE*ELELELE*E'
NO_N='LELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
MAP_ACC=/capstor/scratch/cscs/swagatam/engram_token_map_256k_keep_accents.npy

launch() {
  local prefix=$1 pattern=$2 token_map=$3 stage=$4 experts=$5 table=$6
  local train_job="${prefix}_E${experts}_${stage}_N1_clariden"
  local ckpt="${ROOT}/${train_job}/ckpt/iter_$(printf '%07d' "$STEP")"
  if [[ ! -d "$ckpt" ]]; then
    echo "skip ${train_job}: no iter ${STEP}" >&2
    return
  fi
  local args=(
    --config-name "$CFG" --submit-and-exit -y
    "stage=${stage}"
    "aux.experts=${experts}"
    "aux.table=${table}"
    "aux.ckpt_step=${STEP}"
    "aux.train_job=${train_job}"
    "backend.megatron.hybrid_layer_pattern=${pattern}"
  )
  if [[ -n "$token_map" ]]; then
    args+=("backend.megatron.engram_token_map=${token_map}")
  fi
  uv run python scripts/run_autoexp.py "${args[@]}"
}

launch engram_230m_2b3_cons "$ONE_N" "" rho90 88 172860
launch engram_230m_2b3_cons "$ONE_N" "" rho80 76 432374
launch engram_230m_2b3_cons "$ONE_N" "" rho70 68 605310
launch engram_230m_2b3_cons "$ONE_N" "" rho55 56 864758
launch engram_230m_2b3_cons "$ONE_N" "" rho40 40 1210794

launch engram_230m_2b3 "$TWO_N" "" rho90 88 86390
launch engram_230m_2b3 "$TWO_N" "" rho80 76 216120
launch engram_230m_2b3 "$TWO_N" "" rho70 68 302588
launch engram_230m_2b3 "$TWO_N" "" rho55 56 432350
launch engram_230m_2b3 "$TWO_N" "" rho40 40 605324
launch engram_230m_2b3 "$NO_N" "" rho100 96 262144

launch engram_230m_2b3_cons_acc "$ONE_N" "$MAP_ACC" rho90 88 172860
launch engram_230m_2b3_cons_acc "$ONE_N" "$MAP_ACC" rho80 76 432374
launch engram_230m_2b3_cons_acc "$ONE_N" "$MAP_ACC" rho70 68 605310
