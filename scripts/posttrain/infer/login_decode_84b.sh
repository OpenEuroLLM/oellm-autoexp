#!/bin/bash
# The 84B decode baseline on an MN5 login node's 4 H100 (no Slurm): one vllm_server.sh server (DP4 x EP4, its
# default fast settings: UVA Engram, w8a16 fp8 experts, vLLM FULL_DECODE_ONLY graphs) + bench_client.py at a few
# concurrencies, then the server is stopped and its /dev/shm tables removed. Holds all four per-GPU flocks.
#
#   bash scripts/posttrain/infer/login_decode_84b.sh <hf export> <out dir> [levels] [max tokens]   (snapshot root)
#   -> <out>/server.log, <out>/bench.txt / bench.json, <out>/cpu.txt (per-process CPU seconds at each point)
#
# Login nodes SIGKILL every process after 300 s of CPU time (hard RLIMIT_CPU). The engine processes spend most
# of it on loading (page-cache prefetch, UVA staging) and CUDA graph capture, so the capture list is kept short
# (DECODE84_CAPTURE, default 25 sizes up to 1024; a level of C requests runs C/4 rows per DP rank, which is in
# the list for C = 1, 256 and 1024, so those levels run the same graphs as the full list) and prefix caching is off
# (bench prompts repeat; RL_VLLM_PREFIX_CACHING=1 to turn it on). The Engram tables are staged into /dev/shm
# beforehand by stage_uva_tables.py processes (an engine worker that stages them runs out of CPU time) and removed
# at the end (DECODE84_KEEP_SHM=1 keeps them for a rerun). cpu.txt shows the margin left.
set -uo pipefail
cd "${DECODE84_ROOT:-$(dirname "$0")/../../..}"  # DECODE84_ROOT: the snapshot root when run from a copy
EXPORT=${1:?login_decode_84b.sh <export> <out> [levels] [max tokens]}
OUT=${2:?out dir}
LEVELS=${3:-1,256,1024}
MAXTOK=${4:-256}
CAPTURE=${DECODE84_CAPTURE:-1,2,4,8,16,24,32,48,64,80,96,128,160,192,224,256,288,320,384,448,512,640,768,896,1024}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
PORT=${DECODE84_PORT:-8377}
CLIENT=${DECODE84_CLIENT:-scripts/posttrain/infer/bench_client.py}  # unseeded requests, as RL samples
mkdir -p "$OUT" "$LOCKS"
module load singularity/4.1.5 > /dev/null 2>&1
INNER=$OUT/inner.sh
cat > "$INNER" <<EOF
set -uo pipefail
cd "$PWD"
source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
set +e
cpu() { echo "== \$1 \$(date +%T)" >> "$OUT/cpu.txt"; ps -u \$(id -u) -o pid,cputimes,etimes,rss,args --sort=-cputimes \
  | grep -E "[V]LLM|[v]llm|[E]ngineCore|[p]ython" | cut -c1-150 | head -12 >> "$OUT/cpu.txt"; }
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_LOGGING_LEVEL=INFO RL_VLLM_TRANSFER=\${RL_VLLM_TRANSFER:-oellm_disk}
export RL_VLLM_PREFIX_CACHING=\${RL_VLLM_PREFIX_CACHING:-0}
export RL_VLLM_COMPILATION='{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[$CAPTURE]}'
T0=\$SECONDS
# the Engram tables staged by processes of their own (one per table), so no engine worker pays that CPU time
export OELLM_ENGRAM_UVA_KEEP=1
NT=\$("\$INFER_PY" scripts/posttrain/infer/stage_uva_tables.py "$EXPORT" --count 2>/dev/null | tail -1)
for ((t = 0; t < \${NT:-0}; t++)); do
  "\$INFER_PY" scripts/posttrain/infer/stage_uva_tables.py "$EXPORT" --only \$t 2>&1 | grep -v Warn | tail -1 | tee -a "$OUT/cpu.txt"
done
echo "tables staged after \$((SECONDS - T0)) s" | tee -a "$OUT/cpu.txt"
bash scripts/posttrain/rl/vllm_server.sh "$EXPORT" $PORT --max-model-len 8192 > "$OUT/server.log" 2>&1 &
SPID=\$!
up=0
while kill -0 \$SPID 2>/dev/null; do
  curl -sf -m 5 http://127.0.0.1:$PORT/health > /dev/null 2>&1 && { up=1; break; }
  sleep 5
done
echo "server up=\$up after \$((SECONDS - T0)) s" | tee -a "$OUT/cpu.txt"
cpu ready
if [ \$up = 1 ]; then
  "\$INFER_PY" $CLIENT --unseeded --url http://127.0.0.1:$PORT --tokenizer "$EXPORT" \
    --levels 4 --max-tokens 16 --temperature 1.0 > "$OUT/warmup.txt" 2>&1  # first-request JIT / prefill paths
  cpu warm
  for c in ${LEVELS//,/ }; do
    "\$INFER_PY" $CLIENT --unseeded --url http://127.0.0.1:$PORT --tokenizer "$EXPORT" \
      --levels \$c --max-tokens $MAXTOK --temperature 1.0 --out "$OUT/bench_c\$c.json" 2>&1 | tee -a "$OUT/bench.txt"
    cpu "after C=\$c"
  done
fi
kill \$SPID 2>/dev/null; sleep 10; pkill -P \$SPID 2>/dev/null
[ "\${DECODE84_KEEP_SHM:-0}" = 1 ] || rm -f /dev/shm/oellm_engram_* 2>/dev/null  # 166 GB of a shared login node
echo "decode84 done"
EOF
setsid nohup flock "$LOCKS/gpu0.lock" flock "$LOCKS/gpu1.lock" flock "$LOCKS/gpu2.lock" flock "$LOCKS/gpu3.lock" \
  singularity exec --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1 --env TRITON_CACHE_DIR=$HYB/cache/triton \
  --env TRITON_LIBCUDA_PATH=/.singularity.d/libs --env CC=gcc-13 --env CXX=g++-13 --env OMP_NUM_THREADS=8 \
  --env NCCL_IB_DISABLE=1 --nv --bind /gpfs "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" \
  bash "$INNER" > "$OUT/run.log" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), out $OUT"
