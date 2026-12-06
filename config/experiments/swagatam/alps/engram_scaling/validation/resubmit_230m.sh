# Resubmit 230m language evals that do not yet have English, Finnish, and French
# losses. Run from oellm-autoexp. A finished run is one whose stdout contains all
# three "validation-<lang> loss" lines. A job id still in the queue is left alone.
#
#   bash config/experiments/swagatam/alps/engram_scaling/validation/resubmit_230m.sh
#   DRY_RUN=1 bash .../resubmit_230m.sh
#
# Finished runs took 14 to 34 minutes. The wall is 2 hours.

set -euo pipefail

CFG=experiments/swagatam/alps/engram_scaling/validation/230m_langval
ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/output
VALID=${ROOT}/validation
ONE_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
TWO_N='LENLELE*ELELELE*ELELELE*ELELELE*ELELENLE*ELELELE*ELELELE*ELELELE*ELELELE*E'
NO_N='LELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*ELELELE*E'
DRY_RUN=${DRY_RUN:-0}

queued_ids=$(squeue -u "${USER}" -h -o %i 2>/dev/null || true)

steps_of() {
  local ckpt=$1 name
  for name in "$ckpt"/iter_*; do
    [[ -d "$name" ]] || continue
    echo "$((10#${name##*/iter_}))"
  done | sort -n
}

finished() {
  local dir=$1
  local files=("${dir}"/logs/stdout-*.log)
  [[ -e ${files[0]} ]] || return 1
  grep -q "validation-eng loss" "${files[@]}" \
    && grep -q "validation-fin loss" "${files[@]}" \
    && grep -q "validation-fra loss" "${files[@]}"
}

still_queued() {
  local dir=$1 file id
  local files=("${dir}"/logs/stdout-*.log)
  [[ -e ${files[0]} ]] || return 1
  for file in "${files[@]}"; do
    id=$(basename "$file")
    id=${id#stdout-}
    id=${id%.log}
    if [[ -n "$queued_ids" ]] && grep -qx "$id" <<<"$queued_ids"; then
      return 0
    fi
  done
  return 1
}

submit=0
skip_done=0
skip_queue=0

launch_family() {
  local prefix=$1 pattern=$2
  shift 2
  local spec stage experts table step train_job ckpt name eval_dir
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
      name="${train_job}_langval_s${step}"
      eval_dir="${VALID}/${name}"
      if finished "$eval_dir"; then
        skip_done=$((skip_done + 1))
        continue
      fi
      if still_queued "$eval_dir"; then
        echo "queued ${name}"
        skip_queue=$((skip_queue + 1))
        continue
      fi
      echo "resubmit ${name}"
      submit=$((submit + 1))
      if [[ "$DRY_RUN" == "1" ]]; then
        continue
      fi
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

launch_family engram_230m_2b3 "$NO_N" \
  "rho100 96 262144"

echo "done=${skip_done} queued=${skip_queue} resubmit=${submit}"
