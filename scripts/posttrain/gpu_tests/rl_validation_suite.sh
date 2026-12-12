# Sourced by run_gpu_tests.sh after its rl suite (which builds $RLW/{ckpt,export,tasks*.jsonl}, defines COMMON,
# start_server, stop_server, wait_health, note): the RL validation suites of
# docs/nucleus_hybrid_posttraining/rl_validation.md on the tiny model.
#
#   allon   everything on in one train_rl run: sandbox service + offline web (replay proxy, netem_test store) +
#           three envs (math with NGU + deadline carry-over, synthetic file-system tool use through the remote
#           sandbox, offline-web search QA) + routing replay (threshold) + segmented generation + prefix-cache
#           affinity + NCCL pushes; the sandbox service is killed during collection 2 and restarted (its episodes
#           must turn into dropped infra_error rollouts, not a crash); vLLM prefix-cache hits are read from /metrics
#   robust  two vLLM servers: one is killed during collection 1 (requests move to the other one, the server leaves
#           the pool), a weight push fails once by injection (retried), the killed server is restarted and rejoins
#           at the next push
#   resume  RL checkpoint-resume: run A saves at iteration 2 (NGU carry-over + deadline-cut completions in
#           flight), run B resumes from it; the RL state digest B restores must equal A's at iteration 2
#   async   full async RL (OELLM_RL_ASYNC_MAX_AHEAD=1) vs the same run synchronous: staleness, overlap, s/iteration
#
# Env: RLVAL_SUITES (allon robust resume async), RLVAL_WEB_STORE (netem_test), GPUs as in the rl suite.

RLVAL_WEB_STORE=${RLVAL_WEB_STORE:-/gpfs/scratch/ehpc533/hybrid_nucleus/posttrain/rl/web/netem_test}
VLW=$RLW/val
mkdir -p "$VLW"

# common train_rl invocation: rlval_train <tag> <endpoints spec> <iters> <env yaml> [extra args...]
rlval_train() {
  local tag=$1 eps=$2 iters=$3 envs=$4; shift 4
  CUDA_VISIBLE_DEVICES=$RL_TRAIN_GPUS torchrun --standalone --nproc-per-node $NTRAIN submodules/Megatron-LM/train_rl.py \
    "${COMMON[@]}" --perform-rl-step --langrl-env-config "$envs" --grpo-prompts-per-step 8 --grpo-group-size 4 \
    --grpo-iterations 1 --global-batch-size 32 --train-iters "$iters" --inference-max-seq-length 256 \
    --rl-default-temperature 1.0 --rl-inference-logprobs-is-correction --rl-inference-backend vllm \
    --rl-vllm-endpoints "$eps" --rl-vllm-weight-sync "${PUSHMODE:-nccl}" --rl-vllm-sync-dir "$VLW/push_$tag" \
    --rl-vllm-tokenizer "$RLW/export" --rl-vllm-packed-buffer-mb 64 --moe-router-bias-update-rate 0.0 \
    --engram-lr-mult 0.0 --liger-fused-linear-cross-entropy --rl-fused-logprobs --output-z-loss-coeff 0 \
    --grpo-kl-beta 0.0 --rl-use-sequence-packing "$@" > "$VLW/train_$tag.log" 2>&1
}

rlval_check_train() {  # tag iters rc
  local log=$VLW/train_$1.log pushes
  pushes=$(grep -c "vLLM weights pushed" "$log")
  if [ "$3" -eq 0 ] && [ "$pushes" -ge "$2" ]; then note "RLVAL_TRAIN PASS $1 ($pushes pushes)"; return 0; fi
  note "RLVAL_TRAIN FAIL $1 rc=$3 pushes=$pushes ($log)"; tail -40 "$log"; return 1
}

collection_metric() {  # log key -> one value per collection line
  grep -o "RL collection .*" "$1" | grep -oE " $2=[^ ]*" | cut -d= -f2 | paste -sd' '
}

NGU_ARGS=(--grpo-ngu-p 0.75 --grpo-ngu-max-samples 16 --grpo-ngu-rounds-per-collection 1 --grpo-ngu-staleness 1
          --grpo-dynamic-sampling-max-draws 3 --grpo-advantage-mode ngu_anchor --no-grpo-adv-std-norm
          --grpo-loss-aggregation token_mean --grpo-clamp-eps-lower 0.2 --grpo-clamp-eps-upper 0.28
          --rl-importance-sampling-truncation-coef 2.0)
DEADLINE_ARGS=(--rl-generation-segment-tokens 64 --rl-collection-deadline-frac 0.75 --rl-deadline-carry)

for SUITE in ${RLVAL_SUITES:-allon robust resume async}; do
case $SUITE in
# ------------------------------------------------------------------ everything on
allon)
  note "== rlval allon"
  WEBDIR=/tmp/rlval_web_$$ WEBPORT=${RLVAL_WEB_PORT:-8775} SBXPORT=${RLVAL_SBX_PORT:-8410}
  OELLM_PY=python3 bash scripts/posttrain/rl/web/stage_and_serve.sh "$RLVAL_WEB_STORE" "$WEBDIR" "$WEBPORT" \
    > "$VLW/web.log" 2>&1 && note "RLVAL_WEB PASS ($(tail -1 "$VLW/web.log" | cut -c1-120))" \
    || { note "RLVAL_WEB FAIL ($VLW/web.log)"; tail -20 "$VLW/web.log"; }
  SBX_CONFIG=$(python3 -m oellm_autoexp.rl.web.netem env --proxy "http://127.0.0.1:$WEBPORT" --dir "$WEBDIR/netem_ca" \
    --compact --assume-files)
  SBX_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
  sbx_start() {
    OELLM_RL_SANDBOX_TOKEN=$SBX_TOKEN python3 -m oellm_autoexp.rl.sandbox_service serve --host 127.0.0.1 \
      --port "$SBXPORT" --max-concurrency 16 --root "/tmp/rlval_ws_$$" --sandbox-config "$SBX_CONFIG" \
      >> "$VLW/sandbox.log" 2>&1 &
    SBX_PID=$!
    for _ in $(seq 1 30); do curl -sf "http://127.0.0.1:$SBXPORT/health" > /dev/null && return 0; sleep 1; done
    return 1
  }
  sbx_start && note "RLVAL_SANDBOX up: $(curl -sf http://127.0.0.1:$SBXPORT/health | cut -c1-160)" \
    || { note "RLVAL_SANDBOX FAIL ($VLW/sandbox.log)"; tail -20 "$VLW/sandbox.log"; }
  ( umask 077; echo "http://127.0.0.1:$SBXPORT $SBX_TOKEN" > "$VLW/sandbox_endpoints" )
  python3 -m oellm_autoexp.rl.synth_fs --n 128 --seed 1 --out "$VLW/synth_fs.jsonl" > /dev/null
  python3 - "$VLW/search_qa.jsonl" <<'PY'
import json, sys
qa = [("What is the capital of France? Search the web.", "Paris"), ("Who wrote Hamlet? Search the web.", "William Shakespeare"),
      ("What is the chemical symbol of gold? Search the web.", "Au"), ("In which year did World War II end? Search the web.", "1945")]
with open(sys.argv[1], "w") as f:
    for i in range(64):
        q, a = qa[i % len(qa)]
        f.write(json.dumps({"id": f"wqa{i}", "prompt": q + " Give the answer in <answer></answer> tags.",
                            "verifier": {"type": "answer", "exact": [a]}}) + "\n")
PY
  cat > "$VLW/envs_allon.yaml" <<EOF
- agent_type: OellmMathAgent
  agent_args: {env_id: hash_math, tasks_path: $RLW/tasks_hash.jsonl}
  weight: 0.5
  reward_shaping: {overlong_buffer: 64}
- agent_type: OellmToolUseAgent
  agent_args:
    env_id: tool_fs
    tasks_path: $VLW/synth_fs.jsonl
    tools: [fs, exec]
    episode: {max_turns: 3, max_context_tokens: 2048, max_tokens_per_turn: 128, max_tool_output_chars: 2000}
    sandbox: {backend: auto, timeout_s: 20, cpu_time_s: 20, memory_mb: 1024, workspace_root: /tmp/rlval_local_ws_$$}
    tokenizer_path: $RLW/export
  weight: 0.25
- agent_type: OellmToolUseAgent
  agent_args:
    env_id: tool_web
    tasks_path: $VLW/search_qa.jsonl
    tools: [web, exec]
    web_url: http://127.0.0.1:$WEBPORT
    episode: {max_turns: 3, max_context_tokens: 2048, max_tokens_per_turn: 128, max_tool_output_chars: 2000}
    sandbox: {backend: auto, timeout_s: 20, cpu_time_s: 20, memory_mb: 1024, workspace_root: /tmp/rlval_local_ws_$$}
    tokenizer_path: $RLW/export
  weight: 0.25
EOF
  LOG=$VLW/vllm_allon.log
  PID=$(start_server "$RLW/export" $RL_SERVER_GPUS 8331 $RL_SERVER_DP "$LOG" RL_VLLM_TRANSFER=oellm_nccl \
        OELLM_ROUTING_REPLAY=threshold OELLM_ROUTING_REPLAY_TAU=0.02)
  if wait_health http://127.0.0.1:8331 "$PID" "$LOG"; then
    pc() { curl -s http://127.0.0.1:8331/metrics | grep -E "^vllm:prefix_cache_(hits|queries)_total" \
           | awk '{s[$1]+=$2} END {for (k in s) printf "%s=%d ", k, s[k]}'; }
    PC0=$(pc)
    # kill the sandbox service once collection 2 is running, restart it 10 s later (rl_node.sh restarts it too)
    ( for _ in $(seq 1 600); do grep -q "Collecting rollouts, Iteration 2" "$VLW/train_allon.log" 2> /dev/null && break; sleep 1; done
      sleep 1; kill -9 $SBX_PID 2> /dev/null; echo "sandbox killed $(date +%T)" >> "$VLW/sandbox.log"; sleep 40
      OELLM_RL_SANDBOX_TOKEN=$SBX_TOKEN python3 -m oellm_autoexp.rl.sandbox_service serve --host 127.0.0.1 \
        --port "$SBXPORT" --max-concurrency 16 --root "/tmp/rlval_ws_$$" --sandbox-config "$SBX_CONFIG" \
        >> "$VLW/sandbox.log" 2>&1 & echo $! > "$VLW/sandbox2.pid"; echo "sandbox restarted $(date +%T)" >> "$VLW/sandbox.log"
    ) &
    KILLER=$!
    ( export OELLM_RL_SANDBOX_ENDPOINTS="@$VLW/sandbox_endpoints" OELLM_RL_TOKENIZER="$RLW/export"
      rlval_train allon "http://127.0.0.1:8331 $RL_SERVER_DP" 4 "$VLW/envs_allon.yaml" --load "$RLW/ckpt" \
        --no-load-optim --finetune "${NGU_ARGS[@]}" --rl-generation-segment-tokens 64 --rl-collection-deadline-frac 0.875 \
        --rl-deadline-carry --rl-routing-replay on --rl-routing-replay-tau 0.02 )
    RC=$?
    rlval_check_train allon 4 $RC
    PC1=$(pc)
    note "[allon] prefix cache before: $PC0 after: $PC1"
    for k in ngu_samples_generated deadline_cut_samples deadline_resumed_samples replay_forced_fraction replay_flip_rate \
             infra_error_samples mean_raw_reward num_groups; do
      note "[allon] $k: $(collection_metric "$VLW/train_allon.log" $k)"
    done
    python3 - "$VLW/train_allon.log" "$PC0" "$PC1" <<'PY' | tee -a "$RESULTS"
import re, sys
text, pc0, pc1 = open(sys.argv[1]).read(), sys.argv[2], sys.argv[3]
def tot(s, key):
    m = re.search(key + r"_total(\{[^}]*\})?=(\d+)", s)
    return int(m.group(2)) if m else 0
hits = tot(pc1, "hits") - tot(pc0, "hits")
queries = tot(pc1, "queries") - tot(pc0, "queries")
envs = set(re.findall(r"WeightedMultiTask distribution: .*?per_agent=(.*)", text)[:1])
infra = sum(float(x) for x in re.findall(r" infra_error_samples=([0-9.]+)", text))
checks = {
    "three envs emitted groups": all(f"{e}_ngu_give_up_rate" in text for e in ("hash_math", "tool_fs", "tool_web")),
    "ngu": "ngu_samples_generated" in text,
    "deadline": "deadline_cut_samples" in text,
    "replay": "replay_forced_fraction" in text,
    "prefix cache hits": hits > 0,
    "sandbox kill -> infra_error rollouts dropped": infra > 0,
}
print(f"RL_ALLON {'PASS' if all(checks.values()) else 'FAIL'}: " + ", ".join(f"{k}={v}" for k, v in checks.items())
      + f" (prefix cache: {hits} of {queries} queried tokens hit, infra_error samples {infra:.0f})")
PY
    kill $KILLER 2> /dev/null
  else
    note "RLVAL_SERVER FAIL allon"
  fi
  stop_server "$PID"
  kill $SBX_PID $(cat "$VLW/sandbox2.pid" 2> /dev/null) 2> /dev/null
  [ -f "$WEBDIR/service.pid" ] && kill "$(cat "$WEBDIR/service.pid")" 2> /dev/null
  ;;
# ------------------------------------------------------------------ failover / failing push / restart
robust)
  note "== rlval robust"
  # the NCCL push group needs distinct GPUs for trainer rank 0 and every server worker (NCCL refuses duplicate GPUs):
  # RLVAL_ROBUST_PUSH=nccl needs a third GPU (e.g. RL_TRAIN_GPUS=2,3 RLVAL_FAILOVER_GPUS="1 3"); the default disk push
  # runs both servers on the rl suite's server GPU (gpu-mem 0.25 each), started one after the other
  RPUSH=${RLVAL_ROBUST_PUSH:-disk}
  read -r GA GB <<< "${RLVAL_FAILOVER_GPUS:-${RL_SERVER_GPUS##*,} ${RL_SERVER_GPUS##*,}}"
  start_b() { start_server "$RLW/export" "$GB" 8342 1 "$VLW/vllm_robust_b.log" RL_VLLM_TRANSFER=oellm_$RPUSH RL_VLLM_GPU_MEM=0.25; }
  PA=$(start_server "$RLW/export" "$GA" 8341 1 "$VLW/vllm_robust_a.log" RL_VLLM_TRANSFER=oellm_$RPUSH RL_VLLM_GPU_MEM=0.25)
  wait_health http://127.0.0.1:8341 "$PA" "$VLW/vllm_robust_a.log" > /dev/null
  PB=$(start_b)
  if wait_health http://127.0.0.1:8341 "$PA" "$VLW/vllm_robust_a.log" && wait_health http://127.0.0.1:8342 "$PB" "$VLW/vllm_robust_b.log"; then
    ( for _ in $(seq 1 600); do grep -q "Collecting rollouts, Iteration 1" "$VLW/train_robust.log" 2> /dev/null && break; sleep 0.5; done
      sleep 1; pkill -KILL -P "$PB"; kill -9 "$PB"; echo "killed server B $(date +%T)" >> "$VLW/robust_events.log"
      for _ in $(seq 1 600); do grep -q "Collecting rollouts, Iteration 2" "$VLW/train_robust.log" 2> /dev/null && break; sleep 0.5; done
      start_b > "$VLW/robust_b2.pid"; echo "restarted server B $(date +%T)" >> "$VLW/robust_events.log"
    ) &
    KILLER=$!
    # collection 1 loses server 1 mid-flight (requests move to server 0); v2 skips it; push v3 fails once on server 0
    # (injected) and is retried;
    # restarted when collection 2 starts, it rejoins ~1.5 min later (keep the run short: the login node's 300 s CPU
    # limit kills a trainer rank that busy-waits in collectives for long)
    ( export OELLM_RL_TEST_FAIL_PUSH=3:0 OELLM_RL_VLLM_PROBE_TIMEOUT=5 PUSHMODE=$RPUSH
      rlval_train robust "http://127.0.0.1:8341 1,http://127.0.0.1:8342 1" 6 "$RLW/envs_ngu.yaml" --load "$RLW/ckpt" \
        --no-load-optim --finetune "${NGU_ARGS[@]}" )
    RC=$?
    rlval_check_train robust 6 $RC
    cat "$VLW/robust_events.log" | tee -a "$RESULTS"
    grep -E "leaves the generation pool|rejoins the generation pool|vLLM weight push v[0-9]+: \[" "$VLW/train_robust.log" \
      | sed 's/^.*\(vLLM .*\)$/\1/' | cut -c1-220 | head -12 | tee -a "$RESULTS"
    note "[robust] vllm_servers_live: $(collection_metric "$VLW/train_robust.log" vllm_servers_live)"
    note "[robust] vllm_requests_retried: $(collection_metric "$VLW/train_robust.log" vllm_requests_retried)"
    python3 - "$VLW/train_robust.log" <<'PY' | tee -a "$RESULTS"
import re, sys
t = open(sys.argv[1]).read()
live = [int(float(x)) for x in re.findall(r" vllm_servers_live=([0-9.]+)", t)]
checks = {"injected push failure retried": "injected push failure" in t and "push attempt 1" in t,
          "server dropped": "leaves the generation pool" in t, "requests retried": "vllm_requests_retried" in t,
          "pool shrank to 1": 1 in live, "server rejoined": "rejoins the generation pool" in t}
print(f"RL_ROBUST {'PASS' if all(checks.values()) else 'FAIL'}: " + ", ".join(f"{k}={v}" for k, v in checks.items())
      + f" (live servers per collection {live})")
PY
    kill $KILLER 2> /dev/null
  else
    note "RLVAL_SERVER FAIL robust"
  fi
  stop_server "$PA"; stop_server "$(cat "$VLW/robust_b2.pid" 2> /dev/null || echo 0)"; stop_server "$PB"
  ;;
# ------------------------------------------------------------------ checkpoint-resume
resume)
  note "== rlval resume"
  LOG=$VLW/vllm_resume.log
  PID=$(start_server "$RLW/export" $RL_SERVER_GPUS 8351 $RL_SERVER_DP "$LOG" RL_VLLM_TRANSFER=oellm_nccl)
  if wait_health http://127.0.0.1:8351 "$PID" "$LOG"; then
    rm -rf "$VLW/resume_ckpt"
    EPS="http://127.0.0.1:8351 $RL_SERVER_DP"
    RARGS=("${NGU_ARGS[@]}" "${DEADLINE_ARGS[@]}" --save "$VLW/resume_ckpt" --save-interval 2)
    ( export OELLM_RL_STATE_DIGEST=1; rlval_train resume_a "$EPS" 4 "$RLW/envs_ngu.yaml" --load "$RLW/ckpt" \
      --no-load-optim --finetune "${RARGS[@]}" )
    rlval_check_train resume_a 4 $?
    # B: A's iteration-2 checkpoint (A also saved 4), own save dir
    RARGS_B=("${NGU_ARGS[@]}" "${DEADLINE_ARGS[@]}" --save "$VLW/resume_ckpt_b" --save-interval 2 --ckpt-step 2)
    rm -rf "$VLW/resume_ckpt_b"
    ( export OELLM_RL_STATE_DIGEST=1; rlval_train resume_b "$EPS" 4 "$RLW/envs_ngu.yaml" --load "$VLW/resume_ckpt" \
      "${RARGS_B[@]}" )
    rlval_check_train resume_b 2 $?
    grep -hoE "RL state (saved|restored|digest) .*" "$VLW/train_resume_a.log" "$VLW/train_resume_b.log" | cut -c1-260 | tee -a "$RESULTS"
    python3 - "$VLW/train_resume_a.log" "$VLW/train_resume_b.log" <<'PY' | tee -a "$RESULTS"
import re, sys
a, b = open(sys.argv[1]).read(), open(sys.argv[2]).read()
saved = re.findall(r"RL state saved to \S*iter_0000002\S*: digest (\w+) \((.*?)\)", a)
dig_a = re.findall(r"RL state digest 2: (\w+)", a)
restored = re.findall(r"RL state restored from \S+: digest (\w+)", b)
dig_b = re.findall(r"RL state digest 2: (\w+)", b)
carried = bool(saved) and ("pending=0" not in saved[0][1] or "cut=0" not in saved[0][1])
ok = saved and restored and dig_a and dig_b and saved[0][0] == restored[0] == dig_a[0] == dig_b[0]
print(f"RL_RESUME {'PASS' if ok else 'FAIL'}: saved {saved[:1]} restored {restored[:1]} "
      f"digest@2 A {dig_a[:1]} B {dig_b[:1]}; carry-over in flight at the save: {carried}; "
      f"B started at iteration 2: {'iteration        3/' in b}")
PY
  else
    note "RLVAL_SERVER FAIL resume"
  fi
  stop_server "$PID"
  ;;
# ------------------------------------------------------------------ full async RL
async)
  note "== rlval async"
  LOG=$VLW/vllm_async.log
  PID=$(start_server "$RLW/export" $RL_SERVER_GPUS 8361 $RL_SERVER_DP "$LOG" RL_VLLM_TRANSFER=oellm_nccl)
  if wait_health http://127.0.0.1:8361 "$PID" "$LOG"; then
    EPS="http://127.0.0.1:8361 $RL_SERVER_DP"
    ITERS=${RLVAL_ASYNC_ITERS:-8}
    rlval_train sync "$EPS" "$ITERS" "$RLW/envs_ngu.yaml" --load "$RLW/ckpt" --no-load-optim --finetune \
      --inference-max-seq-length 512
    rlval_check_train sync "$ITERS" $?
    ( export OELLM_RL_ASYNC_MAX_AHEAD=1; rlval_train async "$EPS" "$ITERS" "$RLW/envs_ngu.yaml" --load "$RLW/ckpt" \
      --no-load-optim --finetune --inference-max-seq-length 512 )
    rlval_check_train async "$ITERS" $?
    for k in async_staleness_max async_staleness_mean async_wait_s async_gen_s async_overlap_s vllm_push_paused_s; do
      note "[async] $k: $(collection_metric "$VLW/train_async.log" $k)"
    done
    python3 - "$VLW/train_sync.log" "$VLW/train_async.log" <<'PY' | tee -a "$RESULTS"
import re, sys
def times(path):
    t = open(path).read()
    ms = [float(x) for x in re.findall(r"elapsed time per iteration \(ms\): ([0-9.]+)", t)]
    return ms[2:] or ms, t  # skip warm-up iterations
s, _ = times(sys.argv[1]); a, at = times(sys.argv[2])
stale = [int(float(x)) for x in re.findall(r" async_staleness_max=([0-9.]+)", at)]
pi = [float(x) for x in re.findall(r"pi_over_pi_old[^0-9]*([0-9.]+)", at)]
ok = bool(s and a and stale) and max(stale) <= 1
ms = lambda v: sum(v) / len(v) if v else float("nan")  # noqa: E731
print(f"RL_ASYNC {'PASS' if ok else 'FAIL'}: s/iteration sync {ms(s)/1e3:.2f} async {ms(a)/1e3:.2f} "
      f"(x{ms(s)/max(ms(a), 1e-9):.2f}), staleness per collection {stale}, pi/pi_old {pi[-3:]}")
PY
  else
    note "RLVAL_SERVER FAIL async"
  fi
  stop_server "$PID"
  ;;
esac
done
