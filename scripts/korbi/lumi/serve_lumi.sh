#!/bin/bash
#SBATCH --account=project_465002530 --partition=dev-g --nodes=1 --gpus-per-node=8 --ntasks=1 --cpus-per-task=56 --mem=0 --time=02:00:00 --job-name=pk_serve -o /scratch/project_465002530/poppelko_serve/logs/serve_%x_%j.out
# One vLLM server per LUMI-G node (8 MI250X GCDs, TP8) for a teacher model.
#   sbatch -J ds41 serve_lumi.sh ds41 [extra vllm args]      DeepSeek-V4.1-Flash-1214
#   sbatch -J m5f  serve_lumi.sh m5f  [extra vllm args]      Mistral 5 Flash Preview (NemoChonk-Flash-422B-A24B)
# SMOKE=1: run smoke_client.py against the server, then exit.
# EAGER=1 (default) adds --enforce-eager; the measured throughputs assume EAGER=0 (HIP graphs).
# With graphs, host RSS grows ~0.3 GB per worker per captured graph during capture (see
# docs/nucleus_hybrid_posttraining/teacher_serving_lumi.md §4.1); the default 512-token grid is near the node limit.
set -uo pipefail
B=/scratch/project_465002530/poppelko_serve
V=$B/env/vllm_m5; SIF=$B/sif/rocm-dev-7.2.4.sif
WHICH=${1:?ds41|m5f}; shift || true
PORT=${PORT:-8400}
case $WHICH in
ds41)
  M=$B/models/DeepSeek-V4.1-Flash-1214
  ARGS=(--tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 --tool-call-parser deepseek_v41
        --enable-auto-tool-choice --language-model-only --kv-cache-dtype fp8
        --engram-config '{"cpu_offload":true}' --max-model-len ${MAXLEN:-32768}
        --enable-expert-parallel --max-num-batched-tokens ${MAXBT:-4096}) ;;
m5f)
  M=$B/models/NemoChonk-Flash-422B-A24B-Preview
  ARGS=(--tokenizer-mode mistral --config-format mistral --load-format mistral
        --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice
        --kv-cache-dtype bfloat16 --limit-mm-per-prompt '{"image":0}' --max-model-len ${MAXLEN:-32768}
        --api-server-count ${APISERVERS:-4}) ;;
*) echo "unknown model $WHICH"; exit 2 ;;
esac
EAGER=${EAGER:-1}; [ "$EAGER" = 1 ] && ARGS+=(--enforce-eager)
# Sliding-window safetensors prefetch: 2 files ahead, matching the loader order; without it the default
# whole-file prefetch starts all 48 shards at once and stretches DeepSeek cold loads to ~35-40 min.
export VLLM_SAFETENSORS_PREFETCH_WINDOW=${VLLM_SAFETENSORS_PREFETCH_WINDOW:-2}
mkdir -p $B/cache/$SLURM_JOB_ID
export SINGULARITYENV_PREPEND_PATH=$V/bin
ENVV=(VLLM_ROCM_USE_AITER=0 HF_HOME=$B/cache/hf TRITON_CACHE_DIR=$B/cache/triton VLLM_CACHE_ROOT=$B/cache/vllm
      HSA_NO_SCRATCH_RECLAIM=1 VLLM_ENGINE_READY_TIMEOUT_S=3600 VLLM_HANDSHAKE_TIMEOUT_MINS=45
      PYTORCH_HIP_ALLOC_CONF=expandable_segments:True NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
      OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false)
# squashfs images of env / python / src (mk_sqfs.sh), mounted over their real paths: Python imports
# from Lustre take ~15 min per job otherwise. SQFS=0 uses the plain Lustre trees (after source edits).
P=/pfs/lustrep3/scratch/project_465002530/poppelko_serve
BINDS=(-B /pfs,/scratch,/appl,/var/spool/slurmd)
if [ "${SQFS:-1}" = 1 ] && [ -f $B/sif/src_vllm_m5.sqfs ]; then
  BINDS+=(-B $B/sif/env_vllm_m5.sqfs:$P/env/vllm_m5:image-src=/ -B $B/sif/python.sqfs:$P/python:image-src=/
          -B $B/sif/src_vllm_m5.sqfs:$P/src/vllm-m5:image-src=/)
fi
echo "node $(hostname) model $M args ${ARGS[*]} $* binds ${BINDS[*]}"; date
setsid singularity exec "${BINDS[@]}" $SIF env "${ENVV[@]}" \
  $V/bin/python -m vllm.entrypoints.cli.main serve $M --served-model-name teacher \
  --tensor-parallel-size 8 --port $PORT --gpu-memory-utilization ${UTIL:-0.92} \
  --max-num-seqs ${MAXSEQS:-128} --no-enable-prefix-caching --safetensors-load-strategy ${LOAD_STRATEGY:-prefetch} "${ARGS[@]}" "$@" &
SRV=$!
if [ "${HOLD:-0}" = 1 ]; then
  # HOLD=1: keep the allocation; when the server exits, restart it with the extra args in
  # $B/ctl/$SLURM_JOB_ID.args (one line; env assignments via $B/ctl/$SLURM_JOB_ID.env). Stop: touch $B/ctl/$SLURM_JOB_ID.stop
  mkdir -p $B/ctl; C=$B/ctl/$SLURM_JOB_ID
  # touch $C.restart: kill the whole server process group (then the .args restart applies)
  ( while true; do
      if [ -f $C.restart ]; then rm -f $C.restart; P=$(cat $C.pid 2>/dev/null)
        [ -n "$P" ] && { kill -TERM -- -$P 2>/dev/null; sleep 20; kill -KILL -- -$P 2>/dev/null; }
        # stragglers outside the group (engine / workers / API servers hold the pinned Engram host memory)
        pkill -KILL -u $USER -f 'VLLM::' 2>/dev/null; pkill -KILL -u $USER -f 'cli.main serve' 2>/dev/null
        for _ in $(seq 30); do pgrep -u $USER -f 'VLLM::|cli.main serve' >/dev/null || break; sleep 2; done; fi
      [ -f $C.stop ] && break; sleep 5; done ) &
  while true; do
    echo $SRV > $C.pid
    wait $SRV; echo "server exited $(date)"
    [ -f $C.stop ] && break
    until [ -f $C.args ] || [ -f $C.stop ]; do sleep 10; done
    [ -f $C.stop ] && break
    pkill -KILL -u $USER -f 'VLLM::' 2>/dev/null; sleep 3
    EXTRA=$(cat $C.args); rm -f $C.args; ENV2=(); [ -f $C.env ] && read -r -a ENV2 < $C.env
    echo "restart with: $EXTRA env: ${ENV2[*]}"; date
    eval "set -- $EXTRA"
    setsid singularity exec "${BINDS[@]}" $SIF env "${ENVV[@]}" "${ENV2[@]}"       $V/bin/python -m vllm.entrypoints.cli.main serve $M --served-model-name teacher       --tensor-parallel-size 8 --port $PORT --gpu-memory-utilization ${UTIL:-0.92}       --max-num-seqs ${MAXSEQS:-128} --no-enable-prefix-caching --safetensors-load-strategy ${LOAD_STRATEGY:-prefetch} "${ARGS[@]}" "$@" &
    SRV=$!
  done
elif [ "${SMOKE:-0}" = 1 ]; then
  until curl -s localhost:$PORT/v1/models >/dev/null; do sleep 15; kill -0 $SRV 2>/dev/null || { echo "server died"; exit 1; }; done
  date; echo SERVER_UP
  singularity exec -B /pfs,/scratch $SIF $V/bin/python $B/smoke_client.py --url http://localhost:$PORT --which $WHICH ${CLIENT_ARGS:-}
  kill $SRV; wait $SRV
else
  wait $SRV
fi
