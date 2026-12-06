# The five 230m language-eval jobs that never entered the queue.
# Run from oellm-autoexp. Do not rerun run_230m_langs.sh; the other nine are already running.
#
#   bash config/experiments/swagatam/alps/engram_scaling/validation/run_230m_langs_remaining.sh

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_langval_langs
STEP=10842
ONE_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
TWO_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELENLE*ELELELE*ELELELE*ELELELE*ELELELE*E'
NO_N='LELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
MAP_ACC=/capstor/scratch/cscs/swagatam/engram_token_map_256k_keep_accents.npy

launch() {
  local prefix=$1 pattern=$2 token_map=$3 stage=$4 experts=$5 table=$6
  local train_job="${prefix}_E${experts}_${stage}_N1_clariden"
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

launch engram_230m_2b3 "$TWO_N" "" rho40 40 605324
launch engram_230m_2b3 "$NO_N" "" rho100 96 262144
launch engram_230m_2b3_cons_acc "$ONE_N" "$MAP_ACC" rho90 88 172860
launch engram_230m_2b3_cons_acc "$ONE_N" "$MAP_ACC" rho80 76 432374
launch engram_230m_2b3_cons_acc "$ONE_N" "$MAP_ACC" rho70 68 605310
