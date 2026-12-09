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
# The trainer gets --rl-vllm-endpoints @$RL_RUN_DIR/vllm_endpoints.<job>_<step> (one "url workers" per line).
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
DONE=$RUN/trainer_done.$STEP_TAG
mkdir -p "$RUN/vllm_logs"
[ "$SERVERS" -ge 1 ] || { echo "[rl_node] $NNODES nodes, $TRAIN trainer nodes: no node left for vLLM" >&2; exit 2; }

if [ "$NODE" -ge "$TRAIN" ]; then
  # ---- rollout server node
  LOG=$RUN/vllm_logs/$(hostname).log
  bash scripts/posttrain/rl/vllm_server.sh "${RL_VLLM_MODEL:?}" "$PORT" > "$LOG" 2>&1 &
  PID=$!
  for _ in $(seq 1 720); do
    curl -sf "http://127.0.0.1:$PORT/health" > /dev/null && break
    kill -0 $PID 2> /dev/null || { echo "[rl_node] vLLM died, see $LOG" >&2; tail -40 "$LOG" >&2; exit 1; }
    sleep 5
  done
  curl -sf "http://127.0.0.1:$PORT/health" > /dev/null || { echo "[rl_node] vLLM not healthy, $LOG" >&2; exit 1; }
  ADDR=$(hostname)
  ( flock 9; echo "http://$ADDR:$PORT ${RL_VLLM_DP:-4}" >> "$ENDPOINTS" ) 9> "$ENDPOINTS.lock"
  echo "[rl_node] server http://$ADDR:$PORT up"
  # serve until the trainer is done (or the server dies)
  while [ ! -e "$DONE" ] && kill -0 $PID 2> /dev/null; do sleep 15; done
  kill $PID 2> /dev/null; wait $PID 2> /dev/null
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
torchrun --nnodes "$TRAIN" --nproc-per-node "${SLURM_GPUS_ON_NODE:-4}" --node-rank "$NODE" \
  --master-addr "$MASTER_ADDR" --master-port "$MASTER_PORT" --max-restarts 0 --tee 3 \
  submodules/Megatron-LM/train_rl.py "$@" --rl-inference-backend vllm --rl-vllm-endpoints "@$ENDPOINTS"
RC=$?
if [ "$NODE" -eq 0 ]; then touch "$DONE"; fi
exit $RC
