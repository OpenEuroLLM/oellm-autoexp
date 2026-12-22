#!/usr/bin/env bash
# OpenEuroLLM 32B (b1_conservative60k_100k_tensorwise) on JUPITER: WSM checkpoint merges and
# Megatron -> HF conversion, with the code pins the published openeurollm/oellm-32b branches were
# produced with. See docs/checkpoint_merging.md ("Reproducing the 32B merges").
#
#   scripts/oellm32b_checkpoints.sh setup                    # pinned runtime, merge tool, tokenizers
#   scripts/oellm32b_checkpoints.sh merge <window> <iter>... # submit merges (DRY=1: plan + layout check)
#   scripts/oellm32b_checkpoints.sh convert-merged <window>  # convert every merge of that window
#   scripts/oellm32b_checkpoints.sh convert <glob>           # convert raw checkpoints, e.g. iter_0656000
#   scripts/oellm32b_checkpoints.sh status
#
# Every step only submits Slurm jobs and returns; re-running a step skips outputs that already exist.
# Run convert-merged once the merge jobs of that window have finished.
set -euo pipefail

REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUN_DIR=${RUN_DIR:-/e/scratch/e-ext-2025e02-108/oellm_32b_dense_b1}
SRC_CKPTS=${SRC_CKPTS:-$RUN_DIR/b1_conservative60k_100k_tensorwise/training_ckpts/checkpoints}
SRC_CFG=${SRC_CFG:-$RUN_DIR/oellm_32b_dense_b1_conservative60k_100k_tensorwise/logs/current.yaml}
WORK=${WORK:-/e/scratch/e-ext-2025e02-108/$USER/oellm-32b}
RUNTIME=${RUNTIME:-/e/project1/e-sta-openeurollm/$USER/oellm-32b-runtime} # code trees: project1, not scratch (small-file I/O)
SIF=${SIF:-/e/project1/e-sta-openeurollm/container/MegatronTraining-JUPITER-bridge-bridge_aarch64_202605191331.sif}
ACCOUNT=${ACCOUNT:-e-sta-openeurollm}
PARTITION=${PARTITION:-booster}
QOS=${QOS:-normal}
MAX_JOBS=${MAX_JOBS:-16}
# Optional: skip checkpoints already published as complete branches of this Hub repo.
HF_REPO_ID=${HF_REPO_ID:-}

LABEL=b1-conservative60k-100k-tensorwise # HF branch prefix
# Checkpoint spacing the merge window counts in. The published i4000 series is GRID=4000 TAG=i4000.
GRID=${GRID:-2000}
TAG=${TAG:-}
MERGE_LABEL=b1c$TAG # merge series prefix under $WORK/merged
STYLE=linear

# Megatron-LM tree the published conversions ran against (fork branch oellm/v0.19-jitsev1-diag-lr-resume).
# Its megatron/core/dist_checkpointing is identical to the training pin c9cf7e84 (oellm/v0.19-b1-tweo).
MEGATRON_REPO=https://github.com/OpenEuroLLM/NVIDIA-Megatron-LM.git
MEGATRON_COMMIT=e6d2aa72b416d8f6aa500df924e47747695134ae
# Megatron-Bridge: this repository's submodule pin, patched with container/megatron/patch_bridge_lazy_imports.py.
BRIDGE_REPO=https://github.com/NVIDIA-NeMo/Megatron-Bridge.git
BRIDGE_COMMIT=$(git -C "$REPO_ROOT" ls-tree HEAD submodules/Megatron-Bridge | awk '{print $3}')
# NVIDIA Megatron-LM PR #5114 as merged.
WSM_URL=https://raw.githubusercontent.com/NVIDIA/Megatron-LM/636a02299d20b95afa696af14c625a1398714578/tools/checkpoint/weighted_merge.py
WSM_SHA256=1d9230ce0aada5f3abc78bc8f6a9241a3f3437770f972a218d7c0424346589a7
# Converted checkpoints carry this tokenizer; any published branch has it.
TOKENIZER_BRANCH=${LABEL}_iter_0656000

TOKDIR=$REPO_ROOT/oellm_autoexp/postprocess/resources/megatron_bridge/tokenizers/openeurollm

die() { echo "error: $*" >&2; exit 1; }

checkout() { # <url> <commit> <dir>
  if [ "$(git -C "$3" rev-parse HEAD 2>/dev/null)" = "$2" ]; then echo "$3 at ${2:0:12}"; return; fi
  rm -rf "$3"; mkdir -p "$3"
  git -C "$3" init -q
  git -C "$3" fetch -q --depth 1 "$1" "$2"
  git -C "$3" checkout -q FETCH_HEAD
  echo "$3 at ${2:0:12}"
}

hf_get() { # <repo> <revision> <dir> <file>...
  local repo=$1 rev=$2 dir=$3; shift 3
  uv run --quiet --no-project --with huggingface_hub python3 - "$repo" "$rev" "$dir" "$@" <<'EOF'
import sys
from huggingface_hub import hf_hub_download
repo, rev, d, *files = sys.argv[1:]
for f in files:
    print(hf_hub_download(repo, f, revision=rev, local_dir=d))
EOF
}

setup() {
  mkdir -p "$RUNTIME/submodules" "$WORK"
  checkout "$MEGATRON_REPO" "$MEGATRON_COMMIT" "$RUNTIME/submodules/Megatron-LM"
  if [ ! -f "$RUNTIME/submodules/Megatron-Bridge/.patched" ] || \
     [ "$(git -C "$RUNTIME/submodules/Megatron-Bridge" rev-parse HEAD 2>/dev/null)" != "$BRIDGE_COMMIT" ]; then
    checkout "$BRIDGE_REPO" "$BRIDGE_COMMIT" "$RUNTIME/submodules/Megatron-Bridge"
    python3 "$REPO_ROOT/container/megatron/patch_bridge_lazy_imports.py" \
      "$RUNTIME/submodules/Megatron-Bridge/src/megatron/bridge/models" | tail -1
    touch "$RUNTIME/submodules/Megatron-Bridge/.patched"
  fi
  if ! echo "$WSM_SHA256  $RUNTIME/weighted_merge.py" | sha256sum -c --status 2>/dev/null; then
    curl -fsSL -o "$RUNTIME/weighted_merge.py" "$WSM_URL"
    echo "$WSM_SHA256  $RUNTIME/weighted_merge.py" | sha256sum -c
  fi
  hf_get openeurollm/tokenizer-256k main "$TOKDIR/tokenizer-256k" tokenizer.json tokenizer.model
  hf_get openeurollm/oellm-32b "$TOKENIZER_BRANCH" "$TOKDIR/oellm-32b" tokenizer.json tokenizer.model
  echo "runtime ready: $RUNTIME"
}

require_setup() {
  [ -f "$RUNTIME/weighted_merge.py" ] && [ -f "$RUNTIME/submodules/Megatron-Bridge/.patched" ] && \
    [ -f "$TOKDIR/oellm-32b/tokenizer.json" ] || die "run '$0 setup' first"
}

merge() { # <window> <iter>...
  [ $# -ge 2 ] || die "usage: $0 merge <window> <iter>..."
  local window=$1; shift
  local ends=(); for i in "$@"; do ends+=(--end-iteration "$i"); done
  python3 "$REPO_ROOT/scripts/merge_checkpoints.py" \
    --checkpoints-dir "$SRC_CKPTS" --output-dir "$WORK/merged" \
    --run-label "$MERGE_LABEL" --min-iteration-interval "$GRID" \
    --window "$window" "${ends[@]}" --merge-style $STYLE \
    --merge-tool "$RUNTIME/weighted_merge.py" --megatron-root "$RUNTIME/submodules/Megatron-LM" \
    --container-image "$SIF" --singularity-bind /e \
    --account "$ACCOUNT" --partition "$PARTITION" --gres gpu:4 \
    --nodes 1 --ntasks-per-node 8 --cpus-per-task 16 --time-limit 00:30:00 ${DRY:+--dry-run}
}

convert_common() { # <run label> <checkpoints dir> <pattern> <time limit> <group size> [extra args]
  local label=$1 ckpts=$2 pattern=$3 tl=$4 gs=$5; shift 5
  python3 "$REPO_ROOT/scripts/mass_convert_checkpoints.py" \
    --run-label "$label" --checkpoints-dir "$ckpts" --checkpoint-pattern "$pattern" \
    --training-config "$SRC_CFG" --output-dir "$WORK/hf" \
    --container-image "$SIF" --singularity-bind /e \
    --singularity-bind "$RUNTIME:/workspace/oellm-autoexp" \
    --bridge-root /workspace/oellm-autoexp/submodules/Megatron-Bridge \
    --hf-model openeurollm/oellm-32b --vocab-size 262144 \
    --tokenizer openeurollm/tokenizer-256k --derive-hf-arch qwen3 --max-shard-size 5GB \
    ${HF_REPO_ID:+--hf-repo-id "$HF_REPO_ID"} \
    --account "$ACCOUNT" --partition "$PARTITION" --qos "$QOS" \
    --gpu-binding gres --cpus-per-task 64 --time-limit "$tl" \
    --group-size "$gs" --max-concurrent-jobs "$MAX_JOBS" ${DRY:+--dry-run} "$@"
}

case "${1:-}" in
  setup) setup ;;
  merge) shift; require_setup; merge "$@" ;;
  convert-merged)
    [ $# -eq 2 ] || die "usage: $0 convert-merged <window>"
    require_setup
    s=$WORK/merged/${MERGE_LABEL}_wsm$2_$STYLE/checkpoints
    [ -d "$s" ] || die "no merges at $s"
    convert_common "$LABEL-wsm$2-$STYLE${TAG:+-$TAG}" "$s" 'iter_*' 00:45:00 1 ;;
  convert)
    [ $# -eq 2 ] || die "usage: $0 convert <checkpoint glob, e.g. iter_0656000>"
    require_setup
    convert_common "$LABEL" "$SRC_CKPTS" "$2" 01:30:00 2 ;;
  status) squeue --me -o '%.10i %.40j %.8T %.10M %R' ;;
  *) sed -n '2,13p' "$0"; exit 1 ;;
esac
