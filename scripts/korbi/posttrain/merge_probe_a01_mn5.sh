#!/bin/bash
# Probe A0.1 (docs/nucleus_hybrid_posttraining/README.md §3.2): merge the ambitious main run's HF exports
# 95k / 100k / 105k / 110k and score the merges on the seven fixed validation sets. The stages of
# config/experiments/korbi/posttrain/merge_probe_a01_mn5.yaml, one MN5 node each:
#
#   merge_probe_a01_mn5.sh merge <uniform|linear>   merge_hf.py -> $A01_ROOT/exports/<name>, check_export,
#                                                   the identity view, <name>/.downstream_ready (the gate of
#                                                   scripts/evals/launch.py: the fast panel)
#   merge_probe_a01_mn5.sh subsets                  seeded subsets of the 7 fixed validation sets
#                                                   (make_valid_subset: 64 x 4096; long_64k 32 x 65536)
#   merge_probe_a01_mn5.sh valid <uniform|linear|ref110k>
#                                                   paired_valid_check (the HF model on the samples Megatron's
#                                                   fixed validation builds) on every subset
#
# Settings come from the environment (the config's backend.env):
#   A01_ROOT        output root (exports/, views/identity/, valid_subsets/, valid/<model>/)
#   A01_EXPORTS     the main run's HF exports (inputs; read only)
#   A01_STEM        export name stem; inputs are <stem>_<step>
#   A01_STEPS       "95000,100000,105000,110000" (oldest first)
#   A01_RUN_CONFIG  the main run's resolved config (seed / BOS / document masking of the fixed sets)
#   A01_VALID_DATA  the fixed validation sets (<set>_text_document)
set -euo pipefail
cd "$(dirname "$0")/../../.."
: "${A01_ROOT:?}" "${A01_EXPORTS:?}" "${A01_STEM:?}" "${A01_STEPS:?}" "${A01_RUN_CONFIG:?}" "${A01_VALID_DATA:?}"
IFS=, read -r -a steps <<< "$A01_STEPS"
first=$((steps[0] / 1000))k
last=$((steps[${#steps[@]} - 1] / 1000))k
merged_name() { echo "${A01_STEM}_a01_$1_${first}_${last}"; }
SETS=(all web_en multilingual code math reasoning long_64k)
set_len() { [ "$1" = long_64k ] && echo 65536 || echo 4096; }
set_samples() { [ "$1" = long_64k ] && echo 32 || echo 64; }
subset_prefix() { echo "$A01_ROOT/valid_subsets/$1-sub$(set_samples "$1")/$1_text_document"; }

stage=${1:?stage: merge | subsets | valid}
case "$stage" in
  merge)
    arm=${2:?merge <uniform|linear>}
    name=$(merged_name "$arm")
    out=$A01_ROOT/exports/$name
    view=$A01_ROOT/views/identity/$name
    inputs=()
    for s in "${steps[@]}"; do
      d=${A01_STEM}_$s
      [ -f "$A01_EXPORTS/$d/.downstream_ready" ] || { echo "[a01] input $A01_EXPORTS/$d not ready" >&2; exit 2; }
      inputs+=("$d")
    done
    mkdir -p "$A01_ROOT/exports" "$A01_ROOT/views/identity"
    # merge_hf.py: a no-op on a finished merge, redoes an interrupted one (<out>.partial)
    python scripts/model_merging/merge_hf.py --root "$A01_EXPORTS" --out "$out" --weights "$arm" "${inputs[@]}"
    python -m oellm_autoexp.hf_export.check_export "$out"
    [ -d "$view" ] || python submodules/oellm-eval/containers/prepare_base_model_view.py \
      --source "$out" --out "$view" --template identity
    touch "$out/.downstream_ready"
    echo "[a01] $out ready (view $view)" ;;
  subsets)
    for set in "${SETS[@]}"; do
      dst=$(subset_prefix "$set")
      [ -f "$dst.idx" ] && continue
      python -m oellm_autoexp.hf_export.make_valid_subset --samples "$(set_samples "$set")" \
        --seq-len "$(set_len "$set")" --seed 0 "$A01_VALID_DATA/${set}_text_document=$dst"
    done
    touch "$A01_ROOT/valid_subsets/.subsets_done" ;;
  valid)
    model=${2:?valid <uniform|linear|ref110k>}
    case "$model" in
      ref*) dir=$A01_EXPORTS/${A01_STEM}_${steps[${#steps[@]} - 1]} ;;
      *) dir=$A01_ROOT/exports/$(merged_name "$model") ;;
    esac
    [ -f "$dir/.downstream_ready" ] || { echo "[a01] $dir not ready" >&2; exit 2; }
    mkdir -p "$A01_ROOT/valid/$model"
    status=0
    for set in "${SETS[@]}"; do  # long_64k last: the 64k-token segments are the OOM risk
      res=$A01_ROOT/valid/$model/$set.json
      [ -f "$res" ] && continue
      python -m oellm_autoexp.hf_export.paired_valid_check --model-dir "$dir" --config "$A01_RUN_CONFIG" \
        --prefix "$(subset_prefix "$set")" --seq-len "$(set_len "$set")" --gpu-mem-gib 54 --engram-tables-cpu \
        --out "$res" || { echo "[a01] $model / $set failed" >&2; status=1; }
    done
    exit $status ;;
  *) echo "[a01] unknown stage $stage" >&2; exit 2 ;;
esac
