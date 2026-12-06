# English, Finnish, and French loss for every finished 100m_1b Engram arm,
# at steps 1000, 2000, 3000, 4000, and 4819. Same three prefixes for every job.
# Run from oellm-autoexp. WandB is offline in the config.
#
# Families:
#   cons          one Engram layer, no token map          100m_1b_consolidated.yaml
#   cons_tok      one Engram layer, compressed token map  100m_1b_consolidated_tokenmap.yaml
#   cons_tok_acc  one Engram layer, compressed map, accents kept
#                                                    100m_1b_cons_tok_keep_accents.yaml
#   base          two Engram layers, no token map, plus rho100
#                                                    100m_1b.yaml
#
# Consolidated rho 40/55/70/80/90 at step 4819 are already submitted, and skipped here.
# That is 100 new jobs (105 points minus those 5).

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/rho40_langval
STEPS=(1000 2000 3000 4000 4819)
ONE_N='LENLELE*ELELELE*ELELELE*ELELELE*E'
TWO_N='LENLELE*ELELELE*ENLELELE*ELELELE*E'
NO_N='LELELE*ELELELE*ELELELE*ELELELE*E'
MAP=/capstor/scratch/cscs/swagatam/engram_token_map_256k.npy
MAP_ACC=/capstor/scratch/cscs/swagatam/engram_token_map_256k_keep_accents.npy

# prefix, pattern, token map (empty = none), then rho/experts/table rows
launch_family() {
  local prefix=$1 pattern=$2 token_map=$3
  shift 3
  local spec stage experts table step train_job
  for spec in "$@"; do
    set -- $spec
    stage=$1 experts=$2 table=$3
    for step in "${STEPS[@]}"; do
      if [[ "$prefix" == "engram_100m_1b_cons" && "$step" == "4819" ]]; then
        echo "skip ${prefix}_E${experts}_${stage} step ${step} (already submitted)"
        continue
      fi
      train_job="${prefix}_E${experts}_${stage}_N1_clariden"
      args=(
        --config-name "$CFG" --submit-and-exit -y
        "stage=${stage}"
        "aux.experts=${experts}"
        "aux.table=${table}"
        "aux.ckpt_step=${step}"
        "aux.train_job=${train_job}"
        "backend.megatron.hybrid_layer_pattern=${pattern}"
      )
      if [[ -n "$token_map" ]]; then
        args+=("backend.megatron.engram_token_map=${token_map}")
      fi
      uv run python scripts/run_autoexp.py "${args[@]}"
    done
  done
}

launch_family engram_100m_1b_cons "$ONE_N" "" \
  "rho90 88 76778" \
  "rho80 76 192098" \
  "rho70 68 268994" \
  "rho55 56 384290" \
  "rho40 40 538074"

launch_family engram_100m_1b_cons_tok "$ONE_N" "$MAP" \
  "rho90 88 76778" \
  "rho80 76 192098" \
  "rho70 68 268994" \
  "rho55 56 384290" \
  "rho40 40 538074"

launch_family engram_100m_1b_cons_tok_acc "$ONE_N" "$MAP_ACC" \
  "rho90 88 76778" \
  "rho80 76 192098" \
  "rho70 68 268994" \
  "rho55 56 384290" \
  "rho40 40 538074"

launch_family engram_100m_1b "$TWO_N" "" \
  "rho90 88 38328" \
  "rho80 76 95988" \
  "rho70 68 134402" \
  "rho55 56 192104" \
  "rho40 40 268994"

# Pure MoE, no Engram layer. Table size is the schema default; the pattern builds no tables.
launch_family engram_100m_1b "$NO_N" "" \
  "rho100 96 262144"
