#!/bin/bash
# Workstation side of the Mistral 5 Flash serving env (setup_vllm_mistral.sh; teacher_mistral5flash.md §2):
#   1. build the Mistral vLLM fork as a wheel WITHOUT compiling: VLLM_USE_PRECOMPILED takes the kernels of the
#      upstream base commit's nightly wheel (wheels.vllm.ai/<commit>, the README's Hopper path). setup.py needs a
#      CUDA torch only to pick the version suffix; a CPU torch with torch.version.cuda faked is enough (no nvcc).
#   2. resolve the full env (py3.12, manylinux_2_28 x86_64) constrained to the versions already in MN5's
#      wheels_vllm035 (same torch 2.14.0 / flashinfer 0.7.6.post1 stack), download only the missing wheels;
#   3. on MN5: wheels_mistral = hard links of the reused wheels_vllm035 files + the new ones + the pinned
#      requirements_mistral5.txt.
# Disk: ~0.6 GB under $B (deleted with CLEAN=1). MN5 has no internet; this runs on the workstation.
#
#   bash scripts/korbi/vllm/fetch_mistral_wheels.sh            # all steps
set -euo pipefail
B=${B:-$HOME/mistral_build}
FORK_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git
FORK_SHA=${FORK_SHA:-16916ca8d880553d3fa46e40715654c1b6d2f2c3}
BASE=${BASE:-5443de9e975463966b139b7d0432f074b3f0cfc2}           # VLLM_PRECOMPILED_WHEEL_COMMIT of the README
UP=vllm-0.35.0rc1.dev1031+g5443de9e9-cp311-abi3-manylinux_2_28_x86_64.whl
MN5=${MN5:-marenostrum_new}
ENV=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
mkdir -p "$B" && cd "$B"

# 1. fork wheel
[ -d src ] || git clone -q --depth 1 "$FORK_REPO" src
[ "$(git -C src rev-parse HEAD)" = "$FORK_SHA" ] || { echo "fork HEAD is not $FORK_SHA"; exit 1; }
[ -f "$UP" ] || curl -sfL -o "$UP" "https://wheels.vllm.ai/$BASE/${UP/+/%2B}"
[ -d venv ] || uv venv -q -p 3.12 venv
uv pip install -q --python venv/bin/python 'setuptools>=78.1.1,<81' 'setuptools-rust>=1.9,<1.14' 'setuptools-scm>=8' \
  wheel jinja2 'packaging>=24.2' cmake ninja pip
uv pip install -q --python venv/bin/python 'torch==2.14.0' --index-url https://download.pytorch.org/whl/cpu
SP=$(venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
cat > "$SP/zz_fake_cuda.pth" <<'EOF'
import os; exec("try:\n import torch.version as _v\n if os.environ.get('FAKE_TORCH_CUDA'): _v.cuda=os.environ['FAKE_TORCH_CUDA']\nexcept Exception: pass")
EOF
mkdir -p out
(cd src && FAKE_TORCH_CUDA=13.0 VLLM_MAIN_CUDA_VERSION=13.0 VLLM_TARGET_DEVICE=cuda VLLM_USE_PRECOMPILED=1 \
  VLLM_PRECOMPILED_WHEEL_LOCATION="$B/$UP" ../venv/bin/python -m pip wheel -q --no-deps --no-build-isolation -w "$B/out" .)
W=$(ls out/vllm-*.whl)

# 2. resolve against the MN5 wheel set, download the rest
ssh -o BatchMode=yes "$MN5" "ls $ENV/wheels_vllm035" 2>/dev/null | grep '\.whl$' > mn5_wheels035.txt
python3 - <<'EOF'
out = set()
for l in open("mn5_wheels035.txt"):
    n, v = l.strip().split("-")[:2]
    if n.lower().replace("_", "-") not in ("mistral-common", "vllm"):
        out.add(f"{n.replace('_', '-')}=={v}")
open("constraints.txt", "w").write("\n".join(sorted(out)) + "\n")
EOF
printf 'vllm @ file://%s/%s\nmistral_common[image]==2.0.0rc1\nrunai-model-streamer\n' "$B" "$W" > req.in
for _ in $(seq 1 20); do   # drop the constraints the fork outgrew (pynvvideocodec, setuptools, huggingface-hub)
  err=$(uv pip compile -q req.in -c constraints.txt --python-version 3.12 --python-platform x86_64-manylinux_2_28 \
        --prerelease=if-necessary-or-explicit -o req.txt 2>&1) && break
  pk=$(echo "$err" | tr '\n' ' ' | grep -o -E '([a-z0-9_.-]+)==[0-9][^ ,]*, we can conclude' | head -1 | sed 's/==.*//')
  [ -n "$pk" ] || { echo "$err"; exit 1; }
  echo "constraint dropped: $pk"; grep -v -i "^$pk==" constraints.txt > c2; mv c2 constraints.txt
done
python3 - <<'EOF'
have = set()
for l in open("mn5_wheels035.txt"):
    n, v = l.strip().split("-")[:2]
    have.add((n.lower().replace("_", "-").replace(".", "-"), v))
miss, reuse = [], []
for l in open("req.txt"):
    l = l.strip()
    if "==" not in l or l.startswith("#"):
        continue
    n, v = l.split("==", 1)
    n, v = n.split("[")[0].strip(), v.split(";")[0].strip()
    key = (n.lower().replace("_", "-").replace(".", "-"), v)
    (reuse if key in have else miss).append(f"{n}=={v}")
open("missing.txt", "w").write("\n".join(miss) + "\n")
open("reuse.txt", "w").write("\n".join(reuse) + "\n")
print(f"{len(reuse)} reused from wheels_vllm035, {len(miss)} new: {miss}")
EOF
rm -rf extra && mkdir -p extra
pip download -q --no-deps --only-binary=:all: --python-version 3.12 --implementation cp --pre \
  --platform manylinux_2_28_x86_64 --platform manylinux_2_17_x86_64 --platform manylinux2014_x86_64 \
  --platform linux_x86_64 -d extra -r missing.txt
cp "$W" extra/
sed "s#^vllm @ file://.*#vllm==$(basename "$W" | cut -d- -f2)#" req.txt > extra/requirements_mistral5.txt
(cd extra && sha256sum *.whl > SHA256SUMS)

# 3. MN5: hard links of the reused wheels + the new files
ssh -o BatchMode=yes "$MN5" "set -e; mkdir -p $ENV/wheels_mistral; cd $ENV/wheels_vllm035; \
  for f in *.whl; do ln -f \"\$f\" $ENV/wheels_mistral/ 2>/dev/null || cp -p \"\$f\" $ENV/wheels_mistral/; done"
rsync -a extra/ "$MN5:$ENV/wheels_mistral/"
ssh -o BatchMode=yes "$MN5" "cd $ENV/wheels_mistral && sha256sum -c --quiet SHA256SUMS && echo WHEELS_OK \$(ls *.whl | wc -l) \$(du -sh . | cut -f1)"
[ -n "${CLEAN:-}" ] && rm -rf "$B"
echo done
