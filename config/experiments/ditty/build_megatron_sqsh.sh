#!/bin/bash
# Build a read-only squashfs image of the pinned Megatron-LM submodule for ditty_4b_lumi.yaml,
# which mounts it at /opt/megatron. Rebuild (and update the path in the config) after every
# Megatron bump. Run on a login node from the repo root: bash config/experiments/ditty/build_megatron_sqsh.sh
set -euo pipefail

REPO=$(git rev-parse --show-toplevel)
M=$REPO/submodules/Megatron-LM
SIF=${SIF:-/flash/project_462001516/containers/staging/MegatronTrainingLumi_x86_64_fa9516.sif}
OUT_DIR=${OUT_DIR:-/flash/project_462001516/containers/staging}

COMMIT=$(git -C "$REPO" ls-tree HEAD submodules/Megatron-LM | awk '{print $3}')  # the pinned commit
SHORT=${COMMIT:0:8}
OUT=$OUT_DIR/megatron-$SHORT.sqsh
[ -e "$OUT" ] && { echo "$OUT already exists"; exit 1; }

B=$(mktemp -d "${TMPDIR:-/tmp}/megatron-sqsh.XXXXXX")
trap 'rm -rf "$B"' EXIT
mkdir "$B/megatron"

# Only tracked files of the pinned commit, never the working tree.
git -C "$M" archive "$COMMIT" | tar -x -C "$B/megatron"
git -C "$M" log -1 --format="%H %cd %s" "$COMMIT" > "$B/megatron/MEGATRON_COMMIT"

# Rank 0 runs `make` on the dataset helpers at startup; the image is read-only, so ship the
# compiled helper, newer than helpers.cpp so make has nothing to do. Also precompile .pyc files.
singularity exec --bind "$B" "$SIF" sh -c "
  make -C $B/megatron/megatron/core/datasets >/dev/null &&
  make -q -C $B/megatron/megatron/core/datasets &&
  python3 -m compileall -q -j 8 $B/megatron/megatron $B/megatron/pretrain_gpt.py >/dev/null 2>&1"

# Files in the image are owned by root, so everyone needs read access (LUMI's default umask is 007).
chmod -R a+rX,go-w "$B/megatron"
mksquashfs "$B/megatron" "$OUT" -all-root -noappend -quiet
chmod 444 "$OUT"
echo "Built $OUT from $(cat "$B/megatron/MEGATRON_COMMIT")"
