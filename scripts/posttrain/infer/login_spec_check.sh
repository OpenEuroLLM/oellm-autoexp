#!/bin/bash
# Speculative-decoding checks of oellm_ambitious on an MN5 login node's own H100s (alogin2), inside the training
# image, detached from ssh. GPUs 0 and 1 by default (per-GPU flock: other agents share the login GPUs).
#
#   bash scripts/posttrain/infer/login_spec_check.sh <workdir> <export|build> [steps]     (from the snapshot root)
#     steps: comma list of kernel,greedy,oracle,mtp,dp2 (default kernel,greedy,oracle,mtp)
#   -> <workdir>/spec_run.log, <workdir>/results.txt
#
# build   (as the export argument) make_spec_tiny.py: a tiny export with a wide router + a random MTP depth
# kernel  test_ckda_spec_kernel.py (the multi-token CKDA recurrence vs FLA's one-token decode kernel)
# greedy  spec_decode_check.py run --spec none (GPU 0) and --spec ngram (GPU 1), CUDA graphs on, then compare
#         (identical greedy tokens, decode logprobs == prefill re-scoring, temperature-1 logprobs too)
# oracle  --spec oracle: drafts = the reference (none) run's continuation, half of them corrupted at a random
#         position (every accepted length 1..k+1 occurs); greedy must stay identical to the reference
# mtp     --spec mtp (the oellm_ambitious_mtp drafter, random weights: acceptance ~0, proves the plumbing)
# dp2     the oracle run with DP2 + EP over both GPUs (the RL server layout), eager
# logprob regression test (spec_dense: every expert routed, fp32, eager): none / ngram_gpu / repeat (always k drafts:
#         constant rejections) / oracle, T = 0 and 1, 12 x 192 tokens each; every returned sampled-token logprob must
#         equal prefill re-scoring within 0.5 nats (LOGPROB_TOL; the no-spec run's own decode-vs-prefill floor is up to 0.18: TF32 chunk-kernel prefill vs fp32 recurrent decode)
# SPEC_NGRAM: the greedy step's proposer (default ngram; ngram_gpu keeps async scheduling)
# SPEC_ENV: extra "VAR=value ..." exported for every run (e.g. OELLM_DECODE_KERNELS_OFF=mhc_split)
# SPEC_EXTRA: more spec_decode_check.py run flags for every run (e.g. "--eager --max-batched 4096 --long-every 0")
set -uo pipefail
cd "$(dirname "$0")/../../.."
WORK=${1:?login_spec_check.sh <workdir> <export|build> [steps]}
EXPORT=${2:?export dir or build}
STEPS=${3:-kernel,greedy,oracle,mtp}
GPUS=${SPEC_GPUS:-0,1}
G0=${GPUS%,*}
G1=${GPUS#*,}
HYB=/gpfs/projects/ehpc533/users/korbip/hybrid_v019
LOCKS=/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain_gpu_tests/gpulocks
mkdir -p "$WORK" "$LOCKS"
[ "$EXPORT" = build ] && EXPORT=$WORK/tiny/spec_bf16 && BUILD=1 || BUILD=0
module load singularity/4.1.5 > /dev/null 2>&1
export HF_HOME=$HYB/cache/hf TRITON_CACHE_DIR=$HYB/cache/triton TORCHINDUCTOR_CACHE_DIR=$HYB/cache/inductor
export TRITON_LIBCUDA_PATH=/.singularity.d/libs HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CXX=g++-13 CC=gcc-13 OMP_NUM_THREADS=8 NCCL_IB_DISABLE=1 NCCL_NVLS_ENABLE=0
ENVS=()
for v in HF_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR TRITON_LIBCUDA_PATH HF_HUB_OFFLINE TRANSFORMERS_OFFLINE CXX CC \
         OMP_NUM_THREADS NCCL_IB_DISABLE NCCL_NVLS_ENABLE; do
  ENVS+=(--env "$v=${!v}")
done
C=scripts/posttrain/infer/spec_decode_check.py
# the model's switches: vllm_server.sh's defaults (RL rollout server)
cat > "$WORK/inner.sh" <<EOF
set -uo pipefail
cd "$PWD"
source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
set +e  # the setup script sets -e; a failed check must not end the run
export OELLM_MHC_IMPL=triton OELLM_LOCAL_EXPERT_LOAD=1 OELLM_ENGRAM_DECODE_IMPL=batched OELLM_FUSION_IMPL=triton
export OELLM_ENGRAM_TABLES=\${OELLM_ENGRAM_TABLES:-uva} OELLM_DECODE_KERNELS=triton VLLM_LOGGING_LEVEL=WARNING
export VLLM_USE_FLASHINFER_SAMPLER=\${VLLM_USE_FLASHINFER_SAMPLER:-0}  # no FlashInfer JIT build per runtime
${SPEC_ENV:+export $SPEC_ENV}
R=$WORK/results.txt
: > \$R
trap 'echo "inner.sh exit \$? (line \$LINENO)" >> \$R' EXIT
step() { [[ ",$STEPS," == *",\$1,"* ]]; }
if [ $BUILD = 1 ] && [ ! -f $EXPORT/config.json ]; then
  CUDA_VISIBLE_DEVICES=$G0 "\$INFER_PY" scripts/posttrain/infer/make_spec_tiny.py $WORK/tiny > $WORK/build.log 2>&1
  tail -2 $WORK/build.log >> \$R
fi
if step kernel; then
  CUDA_VISIBLE_DEVICES=$G0 "\$INFER_PY" scripts/posttrain/infer/test_ckda_spec_kernel.py > $WORK/kernel.log 2>&1
  grep -E "CKDA_SPEC|max" $WORK/kernel.log >> \$R
fi
RUN="$C run --model $EXPORT --sampled ${SPEC_EXTRA:-}"
if step greedy || step oracle || step mtp || step dp2; then
  echo "== reference (no speculative decoding) + ngram" >> \$R
  CUDA_VISIBLE_DEVICES=$G0 "\$INFER_PY" \$RUN --spec none --out $WORK/none.json > $WORK/none.log 2>&1 &
  P0=\$!
  if step greedy; then
    CUDA_VISIBLE_DEVICES=$G1 "\$INFER_PY" \$RUN --spec ${SPEC_NGRAM:-ngram} --k 3 --out $WORK/ngram.json > $WORK/ngram.log 2>&1
  fi
  wait \$P0
  grep -h "^\[" $WORK/none.log >> \$R
  if step greedy; then
    grep -h "^\[" $WORK/ngram.log >> \$R
    "\$INFER_PY" $C compare $WORK/none.json $WORK/ngram.json >> \$R 2>&1
  fi
fi
if step oracle || step mtp; then
  echo "== oracle drafts + MTP drafter" >> \$R
  if step oracle; then
    CUDA_VISIBLE_DEVICES=$G1 "\$INFER_PY" \$RUN --spec oracle --k 3 --oracle-ref $WORK/none.json \
      --out $WORK/oracle.json > $WORK/oracle.log 2>&1 &
    P1=\$!
  fi
  if step mtp; then
    CUDA_VISIBLE_DEVICES=$G0 "\$INFER_PY" \$RUN --spec mtp --k 2 --out $WORK/mtp.json > $WORK/mtp.log 2>&1
  fi
  [ -n "\${P1:-}" ] && wait \$P1
  for s in oracle mtp; do
    step \$s || continue
    grep -h "^\[" $WORK/\$s.log >> \$R || tail -30 $WORK/\$s.log >> \$R
    [ -f $WORK/\$s.json ] && "\$INFER_PY" $C compare $WORK/none.json $WORK/\$s.json >> \$R 2>&1
  done
fi
if step dp2; then
  echo "== oracle drafts, DP2 + EP, eager" >> \$R
  CUDA_VISIBLE_DEVICES=$G0,$G1 "\$INFER_PY" \$RUN --spec oracle --k 3 --oracle-ref $WORK/none.json --dp 2 --eager \
    --out $WORK/oracle_dp2.json > $WORK/oracle_dp2.log 2>&1
  grep -h "^\[" $WORK/oracle_dp2.log >> \$R || tail -30 $WORK/oracle_dp2.log >> \$R
  [ -f $WORK/oracle_dp2.json ] && "\$INFER_PY" $C compare $WORK/none.json $WORK/oracle_dp2.json >> \$R 2>&1
fi
if step logprob; then
  echo "== logprob regression (spec_dense, fp32)" >> \$R
  D=$WORK/tiny/spec_dense
  # fp32 Triton dots in IEEE precision (tl.dot defaults to TF32 for fp32 inputs: fused MoE, attention), so decode,
  # verify and prefill agree to fp32 noise instead of TF32 noise
  export TRITON_F32_DEFAULT=\${TRITON_F32_DEFAULT:-ieee}
  L="$C run --model \$D --dtype float32 --eager --max-batched 2048 --max-tokens 192 --sampled --tol \${LOGPROB_TOL:-0.5}"
  CUDA_VISIBLE_DEVICES=$G0 "\$INFER_PY" \$L --spec none --out $WORK/lp_none.json > $WORK/lp_none.log 2>&1 &
  P0=\$!
  CUDA_VISIBLE_DEVICES=$G1 "\$INFER_PY" \$L --spec ngram_gpu --k 3 --out $WORK/lp_ngramg.json > $WORK/lp_ngramg.log 2>&1
  wait \$P0
  CUDA_VISIBLE_DEVICES=$G0 "\$INFER_PY" \$L --spec repeat --k 3 --out $WORK/lp_repeat.json > $WORK/lp_repeat.log 2>&1 &
  P0=\$!
  CUDA_VISIBLE_DEVICES=$G1 "\$INFER_PY" \$L --spec oracle --k 3 --oracle-ref $WORK/lp_none.json --out $WORK/lp_oracle.json \
    > $WORK/lp_oracle.log 2>&1
  wait \$P0
  for s in none ngramg repeat oracle; do grep -h "SPEC_CHECK\|counters" $WORK/lp_\$s.log >> \$R || tail -20 $WORK/lp_\$s.log >> \$R; done
  for s in ngramg repeat oracle; do
    "\$INFER_PY" $C compare $WORK/lp_none.json $WORK/lp_\$s.json --tol \${LOGPROB_TOL:-0.5} 2>&1 | grep -v decode_vs >> \$R
  done
fi
echo DONE >> \$R
EOF
setsid nohup flock "$LOCKS/gpu$G0.lock" flock "$LOCKS/gpu$G1.lock" singularity exec "${ENVS[@]}" --nv --bind /gpfs \
  "$HYB/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif" bash "$WORK/inner.sh" \
  > "$WORK/spec_run.log" 2>&1 < /dev/null &
echo "started on $(hostname) (pid $!), log $WORK/spec_run.log"
