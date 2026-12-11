#!/usr/bin/env bash
# Install the optional deps of the official instruction checkers (rl/rewards/ifeval_official) on MN5:
# langdetect / emoji / syllapy wheels (pure Python; nltk is in the training image) + nltk data
# (punkt, punkt_tab, stopwords, averaged_perceptron_tagger_eng). Run on the workstation (internet);
# it builds the wheels, ships them and installs with the image's python into $DEST/pylibs.
# Use in jobs:  PYTHONPATH=$DEST/pylibs:$PYTHONPATH  OELLM_NLTK_DATA=$DEST/nltk_data
#   bash scripts/posttrain/data/install_if_deps_mn5.sh
set -euo pipefail
DEST=${DEST:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/posttrain_ifdeps}
SIF=${SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
MN5_HOST=${MN5_HOST:-marenostrum_new}
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
python -m pip wheel -q --no-deps -w "$TMP/wheels" langdetect==1.0.9 emoji==2.16.0 syllapy==0.8.0 six
python -m pip install -q --target "$TMP/nltk_py" nltk
PYTHONPATH="$TMP/nltk_py" python - "$TMP/nltk_data" <<'PY'
import sys, nltk
for p in ("punkt", "punkt_tab", "stopwords", "averaged_perceptron_tagger_eng"):
    assert nltk.download(p, download_dir=sys.argv[1], quiet=True), p
PY
find "$TMP/nltk_data" -name '*.zip' -delete
ssh "$MN5_HOST" "mkdir -p $DEST"
rsync -a "$TMP/wheels" "$TMP/nltk_data" "$MN5_HOST:$DEST/"
ssh "$MN5_HOST" "module load singularity/4.1.5 >/dev/null 2>&1; singularity exec $SIF python -m pip install -q --no-index --no-deps --target $DEST/pylibs $DEST/wheels/*.whl 2>&1 | grep -v -i notice || true
singularity exec --env PYTHONPATH=$DEST/pylibs,OELLM_NLTK_DATA=$DEST/nltk_data,NLTK_DATA=$DEST/nltk_data $SIF python -c 'import nltk, langdetect, emoji, syllapy; nltk.data.find(\"tokenizers/punkt_tab\"); nltk.data.find(\"corpora/stopwords\"); print(\"ifdeps ok\", nltk.__version__, emoji.__version__)'"
