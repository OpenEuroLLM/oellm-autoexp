#!/bin/bash
# Per-node entry of an RL job (one srun task per node, inside the training image): the first
# RL_TRAIN_NODES nodes run the Megatron GRPO trainer (train_rl.py under torchrun), the remaining nodes
# one vLLM rollout server each. All arguments are passed to train_rl.py.
#
# Environment (set by config/experiments/korbi/posttrain/rl_ambitious_mn5.yaml):
#   RL_TRAIN_NODES      trainer nodes (node ids 0 .. RL_TRAIN_NODES-1; MASTER_ADDR is node 0)
#   RL_VLLM_MODEL       HF export the servers start from (the trainer's initial weights)
#   RL_RUN_DIR          shared run directory: endpoints file, done marker, server logs
#   RL_VLLM_PORT        server port (default 8300)
#   RL_SERVER_WAIT_S    how long the trainer waits for all servers (default 3600)
#   RL_SANDBOX          1 (default): a sandbox service next to every vLLM server runs the episode workspaces,
#                       the model's tool commands and the workspace verifiers (oellm_autoexp/rl/sandbox_service.py);
#                       0: tools run on the trainer (single-node debugging only)
#   RL_SANDBOX_PORT     service port (default 8400)
#   RL_SANDBOX_CONCURRENCY  commands running at once per node (default 32)
#   RL_SANDBOX_CPUS     cores of the service + every sandboxed command (default last:32 of the node's cores)
#   RL_SANDBOX_CONFIG   JSON SandboxConfig overrides of the service, e.g. '{"allow_connect_ports": [8765],
#                       "env": {"http_proxy": "http://127.0.0.1:8765"}}' (isolation is the service's, not the env's)
#   RL_VLLM_CPUS        optional taskset core list for the vLLM server (default: unpinned)
#   RL_WEB_STORE        optional offline-web store dir (GPFS): staged + served on every rollout node before the
#                       sandbox service (failure ends the step); RL_SANDBOX_CONFIG defaults to its netem settings
#   RL_ROLLOUT_NODE_HOOK  optional bash command started in the background on every rollout node before the
#                       services (e.g. a node-local web proxy); killed at the end
# The trainer gets --rl-vllm-endpoints @$RL_RUN_DIR/vllm_endpoints.<job>_<step> (one "url workers" per line) and
# OELLM_RL_SANDBOX_ENDPOINTS=@$RL_RUN_DIR/sandbox_endpoints.<job>_<step> (one "url token" per line, mode 600).
set -uo pipefail
cd "$(dirname "$0")/../../.."
NODE=${SLURM_NODEID:?}
NNODES=${SLURM_NNODES:?}
TRAIN=${RL_TRAIN_NODES:?}
RUN=${RL_RUN_DIR:?}
PORT=${RL_VLLM_PORT:-8300}
SERVERS=$(( NNODES - TRAIN ))
# per job step: a retry (new step) never reads the servers of an earlier attempt
STEP_TAG=${SLURM_JOB_ID:-local}_${SLURM_STEP_ID:-0}
ENDPOINTS=$RUN/vllm_endpoints.$STEP_TAG
SBX_ENDPOINTS=$RUN/sandbox_endpoints.$STEP_TAG
SANDBOX=${RL_SANDBOX:-1}
SBX_PORT=${RL_SANDBOX_PORT:-8400}
DONE=$RUN/trainer_done.$STEP_TAG
mkdir -p "$RUN/vllm_logs"
[ "$SERVERS" -ge 1 ] || { echo "[rl_node] $NNODES nodes, $TRAIN trainer nodes: no node left for vLLM" >&2; exit 2; }

start_sandbox() {  # the service of this node; the token stays in this node's environment + the 600 endpoints file
  OELLM_RL_SANDBOX_TOKEN=$SBX_TOKEN python -m oellm_autoexp.rl.sandbox_service serve --port "$SBX_PORT" \
    --max-concurrency "${RL_SANDBOX_CONCURRENCY:-32}" --cpus "${RL_SANDBOX_CPUS:-last:32}" \
    ${RL_SANDBOX_CONFIG:+--sandbox-config "$RL_SANDBOX_CONFIG"} >> "$SBX_LOG" 2>&1 &
  SBX_PID=$!
}

if [ "$NODE" -ge "$TRAIN" ]; then
  # ---- rollout server node
  LOG=$RUN/vllm_logs/$(hostname).log
  HOOK_PID=
  if [ -n "${RL_ROLLOUT_NODE_HOOK:-}" ]; then
    bash -c "$RL_ROLLOUT_NODE_HOOK" > "$RUN/vllm_logs/$(hostname).hook.log" 2>&1 &
    HOOK_PID=$!
  fi
  # offline web (docs/nucleus_hybrid_posttraining/network_emulation.md): stage the store and start the replay
  # proxy before the sandbox service; a node that cannot serve it fails the step instead of running unproxied.
  # The sandbox isolation settings (proxy port + CA env) come from the netem tool unless RL_SANDBOX_CONFIG is set.
  if [ -n "${RL_WEB_STORE:-}" ]; then
    bash scripts/posttrain/rl/web/stage_and_serve.sh "$RL_WEB_STORE" \
      > "$RUN/vllm_logs/$(hostname).web.log" 2>&1 || { echo "[rl_node] offline web failed, see $RUN/vllm_logs/$(hostname).web.log" >&2; exit 1; }
    if [ -z "${RL_SANDBOX_CONFIG:-}" ]; then
      RL_SANDBOX_CONFIG=$(python -m oellm_autoexp.rl.web.netem env --proxy http://127.0.0.1:8765 \
        --dir /tmp/oellm_rl_web/netem_ca --compact --assume-files) || { echo "[rl_node] netem env failed" >&2; exit 1; }
    fi
    echo "[rl_node] offline web up (store $RL_WEB_STORE); sandbox config $RL_SANDBOX_CONFIG"
  fi
  SBX_PID=
  if [ "$SANDBOX" = 1 ]; then
    SBX_LOG=$RUN/vllm_logs/$(hostname).sandbox.log
    SBX_TOKEN=$(python -c 'import secrets; print(secrets.token_hex(24))')
    start_sandbox
  fi
  VLLM_PIN=()
  [ -n "${RL_VLLM_CPUS:-}" ] && VLLM_PIN=(taskset -c "$RL_VLLM_CPUS")
  "${VLLM_PIN[@]}" bash scripts/posttrain/rl/vllm_server.sh "${RL_VLLM_MODEL:?}" "$PORT" > "$LOG" 2>&1 &
  PID=$!
  for _ in $(seq 1 720); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 $PID 2> /dev/null || { echo "[rl_node] vLLM died, see $LOG" >&2; tail -40 "$LOG" >&2; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "[rl_node] vLLM not healthy, $LOG" >&2; exit 1; }
  ADDR=$(hostname)
  if [ "$SANDBOX" = 1 ]; then
    curl -sf "http://127.0.0.1:$SBX_PORT/health" > /dev/null || {
      echo "[rl_node] sandbox service not healthy, see $SBX_LOG" >&2; tail -40 "$SBX_LOG" >&2; kill $PID; exit 1; }
    # umask alone is not enough on GPFS dirs with default ACLs (the group would inherit read access)
    ( umask 077; flock 9; echo "http://$ADDR:$SBX_PORT $SBX_TOKEN" >> "$SBX_ENDPOINTS"; chmod 600 "$SBX_ENDPOINTS"
    ) 9> "$SBX_ENDPOINTS.lock"
    echo "[rl_node] sandbox service http://$ADDR:$SBX_PORT up: $(curl -sf "http://127.0.0.1:$SBX_PORT/health")"
  fi
  ( flock 9; echo "http://$ADDR:$PORT ${RL_VLLM_DP:-4}" >> "$ENDPOINTS" ) 9> "$ENDPOINTS.lock"
  echo "[rl_node] server http://$ADDR:$PORT up"
  # serve until the trainer is done; a dead sandbox service is restarted on the same port and token (its open
  # workspaces are lost: those episodes end with infra_error, new ones are routed as before). A dead vLLM server is
  # restarted too (up to RL_VLLM_RESTARTS times): meanwhile the trainer generates on the other servers; the restarted
  # one reports its export's weight version, so the next push re-initializes and refits it and it rejoins the pool
  # (megatron/rl/vllm/weight_sync.py, docs/nucleus_hybrid_posttraining/rl_validation.md)
  RESTARTS=0 VLLM_RESTARTS=0
  while [ ! -e "$DONE" ]; do
    if ! kill -0 $PID 2> /dev/null; then
      VLLM_RESTARTS=$(( VLLM_RESTARTS + 1 ))
      [ "$VLLM_RESTARTS" -le "${RL_VLLM_RESTARTS:-3}" ] || { echo "[rl_node] vLLM died $VLLM_RESTARTS times, giving up" >&2; break; }
      echo "[rl_node] vLLM died (restart $VLLM_RESTARTS), see $LOG" >&2
      rm -f /dev/shm/oellm_engram_* 2> /dev/null
      "${VLLM_PIN[@]}" bash scripts/posttrain/rl/vllm_server.sh "${RL_VLLM_MODEL:?}" "$PORT" >> "$LOG" 2>&1 &
      PID=$!
    fi
    if [ -n "$SBX_PID" ] && ! kill -0 "$SBX_PID" 2> /dev/null; then
      RESTARTS=$(( RESTARTS + 1 ))
      echo "[rl_node] sandbox service died (restart $RESTARTS), see $SBX_LOG" >&2
      [ "$RESTARTS" -le 20 ] && start_sandbox || SBX_PID=
    fi
    sleep 15
  done
  kill $PID ${SBX_PID:-} ${HOOK_PID:-} 2> /dev/null; wait $PID 2> /dev/null
  rm -f /dev/shm/oellm_engram_* 2> /dev/null
  exit 0
fi

# ---- trainer node
if [ "$NODE" -eq 0 ]; then rm -f "$DONE"; fi
WAIT=${RL_SERVER_WAIT_S:-3600}
for _ in $(seq 1 $(( WAIT / 10 ))); do
  [ -s "$ENDPOINTS" ] && [ "$(wc -l < "$ENDPOINTS")" -ge "$SERVERS" ] && break
  sleep 10
done
[ "$(wc -l < "$ENDPOINTS" 2> /dev/null || echo 0)" -ge "$SERVERS" ] || {
  echo "[rl_node] only $(wc -l < "$ENDPOINTS" 2> /dev/null || echo 0) of $SERVERS vLLM servers after ${WAIT}s" >&2; exit 1; }
echo "[rl_node] $SERVERS servers: $(tr '\n' ' ' < "$ENDPOINTS")"
if [ "$SANDBOX" = 1 ]; then
  # the sandbox services register before their vLLM server, so they are all there by now
  for _ in $(seq 1 30); do
    [ "$(wc -l < "$SBX_ENDPOINTS" 2> /dev/null || echo 0)" -ge "$SERVERS" ] && break
    sleep 10
  done
  [ "$(wc -l < "$SBX_ENDPOINTS" 2> /dev/null || echo 0)" -ge "$SERVERS" ] || {
    echo "[rl_node] only $(wc -l < "$SBX_ENDPOINTS" 2> /dev/null || echo 0) of $SERVERS sandbox services" >&2; exit 1; }
  export OELLM_RL_SANDBOX_ENDPOINTS="@$SBX_ENDPOINTS"
  echo "[rl_node] $SERVERS sandbox services: $(cut -d' ' -f1 "$SBX_ENDPOINTS" | tr '\n' ' ')"
fi
torchrun --nnodes "$TRAIN" --nproc-per-node "${SLURM_GPUS_ON_NODE:-4}" --node-rank "$NODE" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --max-restarts 0 --tee 3 \
  submodules/Megatron-LM/train_rl.py "$@" --rl-inference-backend vllm --rl-vllm-endpoints "@$ENDPOINTS"
RC=$?
if [ "$NODE" -eq 0 ]; then touch "$DONE"; fi
exit $RC
