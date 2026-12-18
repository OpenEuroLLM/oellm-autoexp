#!/bin/bash
# Fetch a Hugging Face model through LUMI (internet, key-based ssh, no TOTP) to MN5 (no internet), verify, clean up.
# Written for Mistral 5 Flash Preview (teacher_mistral5flash.md §4); any pinned HF repo works.
#
# Run from the WORKSTATION (its ssh agent holds the key BSC's data movers accept; it is forwarded to LUMI only for
# the transfer step). Steps, each resumable:
#   bash scripts/korbi/models/fetch_model_lumi.sh download   # LUMI: detached snapshot_download (pinned revision)
#   bash scripts/korbi/models/fetch_model_lumi.sh status     # LUMI: download progress / DONE marker
#   bash scripts/korbi/models/fetch_model_lumi.sh transfer   # LUMI -> transfer1-4.bsc.es, parallel per-file rsync
#                                                            #   (keeps the ssh session open: run it in background)
#   bash scripts/korbi/models/fetch_model_lumi.sh verify     # MN5: sizes + sha256 vs the HF LFS oids -> VERIFIED
#   bash scripts/korbi/models/fetch_model_lumi.sh cleanup    # LUMI: delete the copy (shared quota ~99 % full),
#                                                            #   only after verify wrote <MN5 dir>/.VERIFIED
set -euo pipefail
REPO=${REPO:-mistralai/NemoChonk-Flash-422B-A24B-Preview}
REV=${REV:-418b84aa0a1f4c912fe220f544f515a44b259389}
NAME=${NAME:-$(basename "$REPO")}
LUMI=${LUMI:-lumi}
LROOT=${LROOT:-/scratch/project_465002530/poppelko_models}
MN5=${MN5:-marenostrum_new}
MN5_USER=${MN5_USER:-eit847786}
MDIR=${MDIR:-/gpfs/projects/ehpc533/users/korbip/models/$NAME}
MOVERS=${MOVERS:-transfer1.bsc.es transfer2.bsc.es transfer3.bsc.es transfer4.bsc.es}
STREAMS=${STREAMS:-8}
LDIR=$LROOT/$NAME

case "${1:-}" in
download)
  ssh -o BatchMode=yes "$LUMI" "set -e; mkdir -p $LROOT; cd $LROOT
    [ -x .venv/bin/python ] && .venv/bin/python -c 'import huggingface_hub' 2>/dev/null || { rm -rf .venv; ${PYTHON:-/usr/bin/python3.11} -m venv .venv && .venv/bin/pip -q install 'huggingface_hub>=0.30' hf_transfer; }
    printf '%s\n' 'Downloads of public HF models for transfer to MN5 (korbip / poppelko). Each <name>/ is deleted once' \
      'its MN5 copy is verified (scripts/korbi/models/fetch_model_lumi.sh in oellm-autoexp-hybrid).' > README
    cat > dl_$NAME.py <<EOF
import json, time
from huggingface_hub import HfApi, snapshot_download
t0 = time.time()
p = snapshot_download('$REPO', revision='$REV', local_dir='$LDIR', max_workers=16)
info = HfApi().model_info('$REPO', revision='$REV', files_metadata=True)
files = {s.rfilename: {'size': s.size, 'sha256': (s.lfs.sha256 if s.lfs else None)} for s in info.siblings}
json.dump({'repo': '$REPO', 'revision': '$REV', 'files': files, 'seconds': time.time() - t0},
          open('$LROOT/$NAME.manifest.json', 'w'), indent=1)
open('$LROOT/$NAME.DONE', 'w').write(str(time.time() - t0))
print('done', p, time.time() - t0)
EOF
    HF_HUB_ENABLE_HF_TRANSFER=1 HF_HOME=$LROOT/.hf setsid nohup .venv/bin/python dl_$NAME.py > $NAME.dl.log 2>&1 < /dev/null &
    echo started"
  ;;
status)
  ssh -o BatchMode=yes "$LUMI" "cd $LROOT; ls $NAME.DONE 2>/dev/null; tail -2 $NAME.dl.log; du -sh $NAME 2>/dev/null; \
    lfs quota -hp 465002530 /scratch 2>/dev/null | tail -1 || true"
  ;;
transfer)
  # agent forwarding (-A): LUMI's own keys are for another BSC account; the workstation agent holds ours
  ssh -A -o BatchMode=yes "$LUMI" "set -e; cd $LDIR; test -f $LROOT/$NAME.DONE
    ssh -o BatchMode=yes $MN5_USER@${MOVERS%% *} 'mkdir -p $MDIR'
    movers=($MOVERS); i=0
    find . -type f ! -path './.cache/*' -printf '%s %P\n' | sort -rn | while read -r _ f; do
      echo \"\${movers[\$((i % \${#movers[@]}))]} \$f\"; i=\$((i + 1)); done > $LROOT/$NAME.xfer_plan
    xargs -P $STREAMS -L 1 sh -c 'rsync -a --partial --relative \"\$1\" $MN5_USER@\"\$0\":$MDIR/ && echo ok \$1' \
      < $LROOT/$NAME.xfer_plan > $LROOT/$NAME.xfer.log 2>&1
    echo transferred \$(grep -c '^ok ' $LROOT/$NAME.xfer.log) of \$(wc -l < $LROOT/$NAME.xfer_plan) files"
  scp -q "$LUMI:$LROOT/$NAME.manifest.json" "/tmp/$NAME.manifest.json"
  scp -q "/tmp/$NAME.manifest.json" "$MN5:$MDIR/.manifest.json"
  ;;
verify)
  # per-file sha256 on a data mover (the login nodes SIGKILL after 300 s CPU), 4 files at a time
  ssh -o BatchMode=yes "$MN5_USER@${MOVERS%% *}" "cd $MDIR && python3 - <<'EOF'
import hashlib, json, os
from concurrent.futures import ThreadPoolExecutor
m = json.load(open('.manifest.json'))['files']
def check(item):
    f, meta = item
    if not os.path.exists(f):
        return f, 'missing'
    if os.path.getsize(f) != meta['size']:
        return f, f'size {os.path.getsize(f)} != {meta[\"size\"]}'
    if meta.get('sha256'):
        h = hashlib.sha256()
        with open(f, 'rb') as fh:
            for b in iter(lambda: fh.read(64 << 20), b''):
                h.update(b)
        if h.hexdigest() != meta['sha256']:
            return f, 'sha256 mismatch'
    return f, 'ok'
with ThreadPoolExecutor(4) as ex:
    res = list(ex.map(check, sorted(m.items())))
bad = [r for r in res if r[1] != 'ok']
print(len(res) - len(bad), 'ok;', bad or 'no problems')
if not bad:
    open('.VERIFIED', 'w').write(json.dumps({'files': len(res), 'bytes': sum(v['size'] for v in m.values())}))
EOF"
  ;;
cleanup)
  ssh -o BatchMode=yes "$MN5" "test -f $MDIR/.VERIFIED" || { echo "no $MDIR/.VERIFIED: not deleting"; exit 1; }
  ssh -o BatchMode=yes "$LUMI" "rm -rf $LDIR $LROOT/.hf && echo deleted $LDIR; du -sh $LROOT"
  ;;
*) sed -n 2,16p "$0"; exit 2 ;;
esac
