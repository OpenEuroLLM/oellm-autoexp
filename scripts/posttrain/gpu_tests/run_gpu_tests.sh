#!/bin/bash
# GPU tests of the post-training stack on ONE 4-GPU node, inside the MN5 training image
# (config/experiments/korbi/posttrain/posttrain_gpu_tests_mn5.yaml; fits the 2 h of MN5's interactive
# GPU node alogin3, qos acc_interactive):
#
#   run_gpu_tests.sh <workdir> [suites]      suites: comma list of refit,rl,sft (default all)
#
# refit  the vLLM in-place refit of oellm_ambitious (vllm/distributed/weight_transfer/oellm_engine.py) on tiny
#        random exports (vllm_parity.build_tiny: mHC, Engram per-stream gates, V layers; bf16 and fp8 experts):
#        a server on GPU 1 (DP1, CUDA graphs on) / GPUs 2-3 (DP2 + EP), refit_check.py on GPU 0 pushes perturbed
#        weights over NCCL and from disk; the refitted server must score like a fresh server started on the
#        perturbed weights (same kernels): prefill / decode logprobs and greedy tokens.
# refit_mtp  the MTP drafter refit (not in the default list): REFIT_MTP_EXPORT=<an export with mtp.*> (the drafter
#        track's tiny MTP export) served with MTP speculative decoding (k = REFIT_MTP_K, default 2) on
#        REFIT_MTP_SERVER_GPU (1); refit_check.py --mtp on REFIT_MTP_CHECK_GPU (0) pushes perturbed weights incl.
#        mtp.* (NCCL, then disk) and compares greedy tokens + spec-decode counters with a fresh server on
#        REFIT_MTP_FRESH_GPU (3). REFIT_MTP_GPU_MEM (0.5) for both servers (shared login GPUs: e.g. 0.08).
# rl     end to end: a tiny Megatron model with every layer kind of the main run (tiny_ambitious_args.sh) is
#        pretrained 4 steps on mock data (pretrain_hybrid.py, GPUs 0-1), exported (export_ambitious), served (GPUs 2-3, DP2 + EP);
#        train_rl.py with --rl-inference-backend vllm then (a) pushes once by disk -- the pushed tensors must
#        equal the export (compare_push_export.py) -- and (b) runs 3 GRPO iterations with NCCL pushes on a local
#        math task file (oellm_autoexp.rl OellmMathAgent). Mode ngu (RL_MODES="... ngu"): NCCL pushes with NGU
#        (async-lite carry-over), ngu_anchor advantages, DAPO overlong shaping, the Kimi length reward
#        and token_mean loss aggregation on hash_coin rewards (docs/nucleus_hybrid_posttraining/rl_algorithms.md).
#        GPUs: RL_TRAIN_GPUS (0,1) / RL_SERVER_GPUS (2,3) / RL_SERVER_DP (2); the server may share a trainer GPU.
# sft    scripts/posttrain/sft/sft_smoke.sh (the ChatML SFT path on the same tiny model).
# rlval  RL validation on the rl suite's tiny model (rl_validation_suite.sh; RLVAL_SUITES="allon robust resume
#        async"): everything on at once, vLLM server / sandbox / weight-push failures, checkpoint-resume, full async
#        RL. Runs the rl suite's preparation; RL_MODES=none skips its own modes.
# anneal scripts/posttrain/anneal/masked_anneal_smoke.sh (masked chat documents in a pretraining blend; not in the
#        default suite list).
# chatpack scripts/posttrain/anneal/chat_packing_smoke.sh (chat-aware packing plans: whole conversations; not in the
#        default suite list).
#
# Every check prints a line "<NAME> PASS|FAIL ..."; the summary is GPU_TESTS PASS|FAIL.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
PYTHONPATH=$(echo "${PYTHONPATH:-}" | tr ':' '\n' | sed "s#^\([^/]\)#$ROOT/\1#; s#^\.\$#$ROOT#" | paste -sd:)
export PYTHONPATH CC=${CC:-gcc} CXX=${CXX:-g++}
WORK=${1:?run_gpu_tests.sh <workdir> [suites]}
SUITES=${2:-refit,rl,sft}
mkdir -p "$WORK"
TOK=${OELLM_AGENT_TOKENIZER:-/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent}
# the refit check's NCCL sender runs in vLLM's environment (whose torch loads NCCL 2.29.7): load the image's
# library like the servers (vllm_server.sh VLLM_NCCL_SO_PATH) and the trainer do
[ -e /usr/lib/x86_64-linux-gnu/libnccl.so.2 ] && export MEGATRON_RL_NCCL_SO=$(readlink -f /usr/lib/x86_64-linux-gnu/libnccl.so.2)
export OELLM_AGENT_TOKENIZER=$TOK
RESULTS=$WORK/results.txt
: > "$RESULTS"
note() { echo "$*" | tee -a "$RESULTS"; }
nvidia-smi -L

wait_health() {  # url pid log
  [ "$2" = 0 ] && { cat "$3"; return 1; }
  for _ in $(seq 1 240); do
    curl -sf "$1/health" > /dev/null && return 0
    kill -0 "$2" 2> /dev/null || { tail -60 "$3"; return 1; }
    sleep 5
  done
  tail -60 "$3"; return 1
}

start_server() {  # model gpus port dp log [env...]
  local model=$1 gpus=$2 port=$3 dp=$4 log=$5; shift 5
  if curl -s -m 3 "http://127.0.0.1:$port/health" > /dev/null; then  # a leftover server would answer instead
    echo "port $port is busy (a leftover server?)" > "$log"; echo 0; return
  fi
  env CUDA_VISIBLE_DEVICES=$gpus RL_VLLM_DP=$dp RL_VLLM_MAX_MODEL_LEN=4096 RL_VLLM_GPU_MEM=0.5 "$@" \
    bash scripts/posttrain/rl/vllm_server.sh "$model" "$port" > "$log" 2>&1 &
  echo $!
}

stop_server() {  # the server and its engine / worker processes
  [ "$1" = 0 ] && return
  pkill -TERM -P "$1" 2> /dev/null; kill "$1" 2> /dev/null; wait "$1" 2> /dev/null; sleep 5
}

report_check() {  # log tag: its REFIT_CHECK lines, or a FAIL with the log's tail when it printed none
  if grep -q REFIT_CHECK "$1"; then
    grep REFIT_CHECK "$1" | sed "s/^/[$2] /" | tee -a "$RESULTS"
  else
    note "REFIT FAIL $2: no result ($1)"; tail -25 "$1"
  fi
}

# ------------------------------------------------------------------ refit_mtp
if [[ ",$SUITES," == *",refit_mtp,"* ]]; then
  note "== refit_mtp"
  ( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null; echo "$INFER_PY" > "$WORK/infer_py" )
  INFER_PY=$(cat "$WORK/infer_py")
  EXP=${REFIT_MTP_EXPORT:?REFIT_MTP_EXPORT}
  MTP_PROMPTS=()
  [ -f "$(dirname "$EXP")/prompts.json" ] && MTP_PROMPTS=(--mtp-prompts "$(dirname "$EXP")/prompts.json")
  # both servers (the check's fresh one inherits this environment): MTP spec decode, no prefix caching, bf16 experts
  MENVS=(OELLM_MOE_FP8= RL_VLLM_PREFIX_CACHING=0 RL_VLLM_MAX_MODEL_LEN=1024 RL_VLLM_GPU_MEM=${REFIT_MTP_GPU_MEM:-0.5}
         REFIT_FRESH_GPU_MEM=${REFIT_MTP_GPU_MEM:-0.5} REFIT_FRESH_MAX_MODEL_LEN=1024
         "RL_VLLM_EXTRA_ARGS=--max-num-seqs 16 --speculative-config {\"method\":\"mtp\",\"num_speculative_tokens\":${REFIT_MTP_K:-2}}")
  for mode in nccl disk; do
    PORT=8312; [ $mode = disk ] && PORT=8313
    LOG=$WORK/vllm_mtp_$mode.log
    PID=$(start_server "$EXP" "${REFIT_MTP_SERVER_GPU:-1}" $PORT 1 "$LOG" "${MENVS[@]}" RL_VLLM_TRANSFER=oellm_$mode)
    if wait_health http://127.0.0.1:$PORT "$PID" "$LOG"; then
      CHK=$WORK/refit_mtp_$mode.log
      ( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
        env "${MENVS[@]}" CUDA_VISIBLE_DEVICES=${REFIT_MTP_CHECK_GPU:-0} "$INFER_PY" scripts/posttrain/rl/gpu_tests/refit_check.py \
          --export "$EXP" --server http://127.0.0.1:$PORT --mode $mode --workers 1 --fresh-gpu "${REFIT_MTP_FRESH_GPU:-3}" \
          --fresh-port 8397 --sync-dir "$WORK/refit_sync_mtp" --mtp "${MTP_PROMPTS[@]}" ) > "$CHK" 2>&1
      grep REFIT_INFO "$CHK" | tee -a "$RESULTS"
      report_check "$CHK" "mtp $mode"
    else
      note "REFIT FAIL mtp $mode: server did not start ($LOG)"
    fi
    stop_server "$PID"
  done
fi

# ------------------------------------------------------------------ sandbox probe (MN5 compute node)
# which isolation the RL tool sandbox gets here (user / net / pid namespaces, Landlock, bwrap, apptainer)
note "== sandbox probe"
python3 -m oellm_autoexp.rl.sandbox --probe > "$WORK/sandbox_probe.txt" 2>&1 \
  && note "SANDBOX_PROBE done: $(tr '\n' ' ' < "$WORK/sandbox_probe.txt" | cut -c1-300)" \
  || { note "SANDBOX_PROBE FAIL"; cat "$WORK/sandbox_probe.txt"; }

# ------------------------------------------------------------------ refit
if [[ ",$SUITES," == *",refit,"* ]]; then
  note "== refit"
  # the vLLM runtime's python (node-local venv over the image) builds the tiny exports and runs the checks
  ( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null; echo "$INFER_PY" > "$WORK/infer_py" )
  INFER_PY=$(cat "$WORK/infer_py")
  ( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
    CUDA_VISIBLE_DEVICES=0 "$INFER_PY" scripts/posttrain/gpu_tests/make_tiny_exports.py "$WORK/tiny" ) \
    2>&1 | tail -5
  for variant in ${REFIT_VARIANTS:-vlayer_bf16 vlayer_fp8}; do
    EXP=$WORK/tiny/$variant
    [ -f "$EXP/config.json" ] || { note "REFIT FAIL $variant: no export"; continue; }
    # the server's settings; the check gets them too, so the fresh server it starts runs the same kernels
    ENVS=(OELLM_TEST_VARIANT=$variant)
    [ "$variant" = vlayer_fp8 ] && ENVS+=(OELLM_MOE_FP8=w8a16 OELLM_MOE_FP8_DIRECT=1)
    # REFIT_SERVER_ENV: more server env (word-split), e.g. OELLM_MOE_FP4=nvfp4m (fp4_serving.md)
    ENVS+=(${REFIT_SERVER_ENV:-})
    # dp1 with CUDA graphs (the derived weight copies must be refreshed in place), dp2 eager (EP over 2 GPUs)
    for layout in "1 1 graphs" "2,3 2 eager"; do
      set -- $layout
      GPUS=$1 DP=$2 MODE=$3
      FRESH=3; [ "$DP" = 2 ] && FRESH=1  # the fresh server on the perturbed export: a GPU the server leaves free
      EXTRA=""
      [ "$MODE" = eager ] && EXTRA="--enforce-eager"
      LOG=$WORK/vllm_${variant}_dp$DP.log
      PID=$(start_server "$EXP" "$GPUS" 8310 "$DP" "$LOG" "${ENVS[@]}" RL_VLLM_TRANSFER=oellm_nccl \
            "RL_VLLM_EXTRA_ARGS=$EXTRA")
      if wait_health http://127.0.0.1:8310 "$PID" "$LOG"; then
        CHK=$WORK/refit_${variant}_dp$DP.log
        ( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
          env "${ENVS[@]}" CUDA_VISIBLE_DEVICES=0 "$INFER_PY" scripts/posttrain/rl/gpu_tests/refit_check.py --export "$EXP" \
            --server http://127.0.0.1:8310 --mode nccl --workers "$DP" --fresh-gpu "$FRESH" \
            --sync-dir "$WORK/refit_sync_$variant" --hf ) > "$CHK" 2>&1
        report_check "$CHK" "$variant dp$DP"
      else
        note "REFIT FAIL $variant dp$DP: server did not start ($LOG)"
      fi
      stop_server "$PID"
    done
    # disk transfer (one layout)
    LOG=$WORK/vllm_${variant}_disk.log
    PID=$(start_server "$EXP" 1 8311 1 "$LOG" "${ENVS[@]}" RL_VLLM_TRANSFER=oellm_disk)
    if wait_health http://127.0.0.1:8311 "$PID" "$LOG"; then
      CHK=$WORK/refit_${variant}_disk.log
      ( source scripts/korbi/vllm/setup_vllm_uv.sh > /dev/null
        env "${ENVS[@]}" CUDA_VISIBLE_DEVICES=0 "$INFER_PY" scripts/posttrain/rl/gpu_tests/refit_check.py --export "$EXP" \
          --server http://127.0.0.1:8311 --mode disk --sync-dir "$WORK/refit_sync_$variant" --fresh-gpu 3 \
          --fresh-port 8398 ) > "$CHK" 2>&1
      report_check "$CHK" "$variant disk"
    else
      note "REFIT FAIL $variant disk: server did not start ($LOG)"
    fi
    stop_server "$PID"
  done
fi

# ------------------------------------------------------------------ rl
if [[ ",$SUITES," == *",rl,"* ]] || [[ ",$SUITES," == *",rlval,"* ]]; then
  note "== rl"
  source scripts/posttrain/gpu_tests/tiny_ambitious_args.sh
  # the main run's code-path switches (its config's backend.env), as sft_smoke.sh sets them
  export ENGRAM_SPARSE_GRAD=${ENGRAM_SPARSE_GRAD:-1} ENGRAM_STEP_LOOKUP=${ENGRAM_STEP_LOOKUP:-1}
  export ENGRAM_STEP_GROUP=${ENGRAM_STEP_GROUP:-1} MHC_FUSED_READ=${MHC_FUSED_READ:-1}
  export ANGULAR_MUOWN_COMPACT_CKPT=${ANGULAR_MUOWN_COMPACT_CKPT:-1}
  export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-8}
  RLW=$WORK/rl
  mkdir -p "$RLW"
  COMMON=("${TINY_MODEL_ARGS[@]}" --tokenizer-model "$TOK" --seq-length 2048 --micro-batch-size 1
          --lr 1e-5 --min-lr 1e-5 --lr-decay-style constant --log-interval 1 --eval-iters 0 --eval-interval 1000000
          --distributed-timeout-minutes 20 --no-load-rng)
  RL_TRAIN_GPUS=${RL_TRAIN_GPUS:-0,1} RL_SERVER_GPUS=${RL_SERVER_GPUS:-2,3} RL_SERVER_DP=${RL_SERVER_DP:-2}
  NTRAIN=$(echo "$RL_TRAIN_GPUS" | tr ',' '\n' | wc -l)
  # 1. a tiny checkpoint (4 steps on mock data)
  CUDA_VISIBLE_DEVICES=$RL_TRAIN_GPUS torchrun --standalone --nproc-per-node $NTRAIN submodules/Megatron-LM/pretrain_hybrid.py \
    "${COMMON[@]}" --mock-data --global-batch-size 4 --train-iters 4 --save "$RLW/ckpt" --save-interval 4 \
    > "$RLW/pretrain.log" 2>&1
  CKPT=$RLW/ckpt/iter_0000004
  if [ -d "$CKPT" ]; then note "RL_PRETRAIN PASS"; else note "RL_PRETRAIN FAIL ($RLW/pretrain.log)"; tail -40 "$RLW/pretrain.log"; fi
  # 2. its HF export (the run's args as the exporter's config yaml) + the chat template
  python3 scripts/posttrain/gpu_tests/args_to_config_yaml.py "$RLW/config.yaml" "${COMMON[@]}"
  python3 -m oellm_autoexp.hf_export.export_ambitious --ckpt-dir "$CKPT" --config "$RLW/config.yaml" \
    --out-dir "$RLW/export" --tokenizer "$TOK" > "$RLW/export.log" 2>&1 \
    && note "RL_EXPORT PASS" || { note "RL_EXPORT FAIL ($RLW/export.log)"; tail -30 "$RLW/export.log"; }
  # 3. a vLLM server on GPUs 2-3, the tasks file, train_rl with a disk push, then NCCL pushes
  python3 scripts/posttrain/gpu_tests/make_math_tasks.py "$RLW/tasks.jsonl" 256
  cat > "$RLW/envs.yaml" <<EOF
- agent_type: OellmMathAgent
  agent_args:
    tasks_path: $RLW/tasks.jsonl
  weight: 1.0
EOF
  # mode ngu: the same tasks with a test-only pseudo-random 0/1 reward (mixed, all-failed and all-solved groups)
  python3 -c "import json,sys; [print(json.dumps({**json.loads(l), 'verifier': {'type': 'hash_coin', 'rate': 0.25}})) for l in open(sys.argv[1])]" \
    "$RLW/tasks.jsonl" > "$RLW/tasks_hash.jsonl"
  cat > "$RLW/envs_ngu.yaml" <<EOF
- agent_type: OellmMathAgent
  agent_args:
    env_id: hash_math
    tasks_path: $RLW/tasks_hash.jsonl
  weight: 1.0
  reward_shaping: {overlong_buffer: 256, length_penalty_coef: 0.1}
EOF
  LOG=$RLW/vllm.log
  for MODE in ${RL_MODES:-disk nccl}; do
    [ "$MODE" = none ] && continue
    PORT=8320; [ "$MODE" = nccl ] && PORT=8321; [ "$MODE" = ngu ] && PORT=8322
    [ "$MODE" = replay_full ] && PORT=8323; [ "$MODE" = replay_threshold ] && PORT=8324
    [ "$MODE" = async ] && PORT=8325; [ "$MODE" = tldr ] && PORT=8326
    PUSH=$MODE; [ "$MODE" != disk ] && PUSH=nccl
    # replay_*: the server records the routed experts (all / those with a selection margin < RL_REPLAY_TAU)
    SRV_ENV=()
    [[ "$MODE" == replay_* ]] && SRV_ENV=(OELLM_ROUTING_REPLAY=${MODE#replay_} OELLM_ROUTING_REPLAY_TAU=${RL_REPLAY_TAU:-0.02})
    # tldr: the untrained model writes no insight JSON; a fixed test insight exercises the hint / SFT paths
    TRAIN_ENV=(); [ "$MODE" = tldr ] && TRAIN_ENV=(MEGATRON_RL_TLDR_TEST_INSIGHT="Re-check the arithmetic.")
    # RL_SERVER_ENV / RL_TRAIN_ARGS (word-split): e.g. OELLM_MOE_FP4=nvfp4m / --qat-format nvfp4m (fp4_serving.md)
    SRV_ENV+=(${RL_SERVER_ENV:-})
    PID=$(start_server "$RLW/export" $RL_SERVER_GPUS $PORT $RL_SERVER_DP "$LOG.$MODE" RL_VLLM_TRANSFER=oellm_$PUSH "${SRV_ENV[@]}")
    if ! wait_health http://127.0.0.1:$PORT "$PID" "$LOG.$MODE"; then note "RL_SERVER FAIL $MODE"; stop_server "$PID"; continue; fi
    # disk: logprobs from full logits; nccl: through the Liger fused head (--rl-fused-logprobs)
    # disk: the reference model path (KL 0.001, reference weights from --pretrained-checkpoint);
    # nccl: the production settings (no KL, so no reference model)
    ITERS=1 FUSED=(--grpo-kl-beta 0.001 --pretrained-checkpoint "$RLW/ckpt") ENVS_YAML=$RLW/envs.yaml
    [ "$MODE" != disk ] && ITERS=3 FUSED=(--liger-fused-linear-cross-entropy --rl-fused-logprobs --output-z-loss-coeff 0
                                          --grpo-kl-beta 0.0)
    # ngu: NGU p 0.75 (cap 16 samples, one round per collection -> carry-over, staleness 1), anchored advantages
    # without std normalization, token_mean loss, packing, the env yaml's overlong / Kimi length shaping (no
    # overlong filter: the untrained model's completions are almost all truncated, the filter would zero them)
    [ "$MODE" = ngu ] && ITERS=4 ENVS_YAML=$RLW/envs_ngu.yaml FUSED+=(--grpo-ngu-p 0.75 --grpo-ngu-max-samples 16
      --grpo-ngu-rounds-per-collection 1 --grpo-ngu-staleness 1 --grpo-dynamic-sampling-max-draws 3
      --grpo-advantage-mode ngu_anchor --no-grpo-adv-std-norm --grpo-loss-aggregation token_mean
      --grpo-clamp-eps-lower 0.2 --grpo-clamp-eps-upper 0.28 --rl-importance-sampling-truncation-coef 2.0
      --rl-use-sequence-packing)
    # replay_*: routing replay in the old-logprob and training passes, plus the same pi_old forward without
    # replay (--rl-routing-replay-compare) to measure the engine/trainer logprob mismatch both ways
    [[ "$MODE" == replay_* ]] && ITERS=2 FUSED+=(--rl-use-sequence-packing --rl-routing-replay on
      --rl-routing-replay-compare --rl-routing-replay-tau ${RL_REPLAY_TAU:-0.02})
    # async: 64-token segments, deadline once 75 % of the groups are done with carry-over, marker-gated abort
    # after 160 tokens (the random model never writes </think> / \boxed), dynamic sampling, hash_coin rewards
    [ "$MODE" = async ] && ITERS=3 ENVS_YAML=$RLW/envs_ngu.yaml FUSED+=(--rl-use-sequence-packing
      --grpo-filter-groups-with-same-reward --rl-generation-segment-tokens 64 --rl-collection-deadline-frac 0.75
      --rl-deadline-carry --rl-abort-after-tokens 160)
    # tldr: RLTL;DR sequential attempts + insight generation (64-token budget) + positive-ratio filtering
    [ "$MODE" = tldr ] && ITERS=2 ENVS_YAML=$RLW/envs_ngu.yaml FUSED+=(--rl-use-sequence-packing --rl-tldr
      --rl-tldr-insight-tokens 64 --grpo-positive-ratio-filter 0.75)
    env "${TRAIN_ENV[@]}" CUDA_VISIBLE_DEVICES=$RL_TRAIN_GPUS torchrun --standalone --nproc-per-node $NTRAIN submodules/Megatron-LM/train_rl.py \
      "${COMMON[@]}" --load "$RLW/ckpt" --no-load-optim --finetune --perform-rl-step \
      --langrl-env-config "$ENVS_YAML" --grpo-prompts-per-step 8 --grpo-group-size 4 --grpo-iterations 1 \
      --global-batch-size 32 --train-iters "$ITERS" --inference-max-seq-length 256 \
      --rl-default-temperature 1.0 --rl-inference-logprobs-is-correction \
      --rl-inference-backend vllm --rl-vllm-endpoints "http://127.0.0.1:$PORT $RL_SERVER_DP" --rl-vllm-weight-sync "$PUSH" \
      --rl-vllm-sync-dir "$RLW/push_$MODE" --rl-vllm-sync-keep 4 --rl-vllm-tokenizer "$RLW/export" \
      --rl-vllm-packed-buffer-mb 64 --moe-router-bias-update-rate 0.0 --engram-lr-mult 0.0 "${FUSED[@]}" ${RL_TRAIN_ARGS:-} \
      > "$RLW/train_rl_$MODE.log" 2>&1
    RC=$?
    grep -E "vLLM weights pushed|rl/|reward" "$RLW/train_rl_$MODE.log" | tail -8
    PUSHES=$(grep -c "vLLM weights pushed" "$RLW/train_rl_$MODE.log")
    if [ $RC -eq 0 ] && [ "$PUSHES" -ge "$ITERS" ]; then note "RL_TRAIN PASS $MODE ($PUSHES pushes)"; else
      note "RL_TRAIN FAIL $MODE rc=$RC pushes=$PUSHES ($RLW/train_rl_$MODE.log)"; tail -40 "$RLW/train_rl_$MODE.log"; fi
    if [ "$MODE" = ngu ]; then  # one 'RL collection' line per collection, with the NGU / length metrics
      grep -o "RL collection .*" "$RLW/train_rl_$MODE.log" | tee -a "$RESULTS"
      NCOLL=$(grep -c "RL collection" "$RLW/train_rl_$MODE.log")
      [ "$NCOLL" -ge "$ITERS" ] && grep -q "ngu_samples_generated" "$RLW/train_rl_$MODE.log" \
        && note "RL_NGU PASS ($NCOLL collections)" || note "RL_NGU FAIL ($NCOLL collections, $RLW/train_rl_$MODE.log)"
    fi
    if [ "$MODE" = async ] || [ "$MODE" = tldr ]; then
      grep -o "RL collection .*" "$RLW/train_rl_$MODE.log" | grep -oE "(deadline|tldr|ngu_carried|num_samples|num_groups|infra)[a-z_]*=[^ ]*" \
        | paste -sd' ' | sed "s/^/[$MODE] /" | tee -a "$RESULTS"
    fi
    if [[ "$MODE" == replay_* ]]; then  # mismatch with replay (mean_abs_logprob_diff) vs without (noreplay_)
      grep -o "RL collection .*" "$RLW/train_rl_$MODE.log" | grep -oE "(noreplay_)?mean_abs_logprob_diff=[^ ]*|replay_[a-z_0-9]*=[^ ]*|(noreplay_)?mean_inf_train_prob_abs_diff=[^ ]*" \
        | paste -sd' ' | sed "s/^/[$MODE] /" | tee -a "$RESULTS"
      python3 - "$RLW/train_rl_$MODE.log" "$MODE" <<'PY' | tee -a "$RESULTS"
import re, sys
text = open(sys.argv[1]).read()
rep = [float(x) for x in re.findall(r" mean_abs_logprob_diff=([0-9.e+-]+)", text)]
plain = [float(x) for x in re.findall(r"noreplay_mean_abs_logprob_diff=([0-9.e+-]+)", text)]
forced = re.findall(r"replay_forced_fraction=([0-9.e+-]+)", text)
ok = rep and plain and len(rep) == len(plain) and sum(rep) <= sum(plain) and forced
print(f"RL_REPLAY {'PASS' if ok else 'FAIL'} {sys.argv[2]}: |logp_old - logp_inf| with replay {rep} vs without {plain}, forced fraction {forced}")
PY
    fi
    if [ "$MODE" = disk ]; then
      FIRST=$(ls -d "$RLW"/push_disk/v* 2> /dev/null | head -1)
      python3 scripts/posttrain/rl/gpu_tests/compare_push_export.py "$FIRST" "$RLW/export" | tail -12 | tee -a "$RESULTS"
    fi
    stop_server "$PID"
  done
fi

# ------------------------------------------------------------------ rlval
if [[ ",$SUITES," == *",rlval,"* ]]; then
  source scripts/posttrain/gpu_tests/rl_validation_suite.sh
fi

# ------------------------------------------------------------------ sft
if [[ ",$SUITES," == *",sft,"* ]]; then
  note "== sft"
  if [ -f scripts/posttrain/sft/sft_smoke.sh ]; then
    bash scripts/posttrain/sft/sft_smoke.sh "$WORK/sft" 2>&1 | grep -E "SFT_SMOKE" | tee -a "$RESULTS"
  else
    note "SFT_SMOKE FAIL: scripts/posttrain/sft/sft_smoke.sh missing"
  fi
fi

# ------------------------------------------------------------------ anneal (masked chat documents in a blend)
if [[ ",$SUITES," == *",anneal,"* ]]; then
  note "== anneal"
  bash scripts/posttrain/anneal/masked_anneal_smoke.sh "$WORK/anneal" 2>&1 | grep -E "MASKED_ANNEAL_SMOKE" | tee -a "$RESULTS"
fi
if [[ ",$SUITES," == *",chatpack,"* ]]; then
  note "== chatpack"
  bash scripts/posttrain/anneal/chat_packing_smoke.sh "$WORK/chatpack" 2>&1 | tee "$WORK/chatpack.log" \
    | grep -E "CHAT_PACKING_SMOKE" | tee -a "$RESULTS"
fi

echo "=========================================="
cat "$RESULTS"
if grep -qE "FAIL|SOME FAILED" "$RESULTS"; then echo "GPU_TESTS FAIL"; exit 1; fi
echo "GPU_TESTS PASS"
