#!/usr/bin/env bash
# Full interconnect check across the allocation: per-GPU matmul throughput plus a world-wide
# all-reduce and all-to-all, printing the slowest GPUs and nodes (scripts/korbi/pool/node_bench.py).
#
# Why: a 2x slower step time with an unchanged config points at one slow GPU, NIC or switch path, not
# at the model. The per-node probe (probe_nodes_individual.sh) rules out dead links and refused GRES;
# this rules out SLOW ones, which look identical from sysfs (port ACTIVE, no error counters).
#
# Run it on an IDLE allocation: a competing 256-node init depresses the measured bus bandwidth and
# would hide the very node that is slow.
#
# Usage:
#   bash run_node_bench.sh --job 48871798                 # every node of the job
#   bash run_node_bench.sh --job 48871798 --nodes 32      # only the first 32 nodes
#   bash run_node_bench.sh --job 48871798 --exclude as02r1b08
#
# Exit codes: 0 bench completed, 2 no such job / no nodes, 4 the bench failed.
set -uo pipefail

R=${R:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019}
SIF=${SIF:-$R/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
BENCH=${BENCH:-$R/node_bench.py}
JOB=""
NNODES=0
EXCLUDE=""
PORT=29500
TIMEOUT=1800

while [ $# -gt 0 ]; do
  case "$1" in
    --job) JOB=$2; shift 2;;
    --nodes) NNODES=$2; shift 2;;
    --exclude) EXCLUDE=$2; shift 2;;
    --port) PORT=$2; shift 2;;
    --timeout) TIMEOUT=$2; shift 2;;
    -h|--help) sed -n '2,22p' "$0"; exit 0;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

[ -n "$JOB" ] || { echo "need --job <slurm job id>"; exit 2; }
[ -f "$BENCH" ] || { echo "no bench script at $BENCH"; exit 2; }

mapfile -t NODES < <(scontrol show hostnames "$(squeue -h -j "$JOB" -o "%N" 2>/dev/null)" 2>/dev/null | sort)
[ ${#NODES[@]} -gt 0 ] || { echo "job $JOB holds no nodes"; exit 2; }
if [ -n "$EXCLUDE" ]; then
  IFS=',' read -r -a drop <<< "$EXCLUDE"
  keep=()
  for n in "${NODES[@]}"; do
    skip=0
    for d in "${drop[@]}"; do [ "$n" = "$d" ] && skip=1; done
    [ "$skip" = 0 ] && keep+=("$n")
  done
  NODES=("${keep[@]}")
fi
[ "$NNODES" -gt 0 ] && NODES=("${NODES[@]:0:$NNODES}")
COUNT=${#NODES[@]}
[ "$COUNT" -ge 2 ] || { echo "need at least 2 nodes, got $COUNT"; exit 2; }

LIST=$(printf '%s,' "${NODES[@]}"); LIST=${LIST%,}
MASTER=${NODES[0]}
echo "[$(date +%H:%M:%S)] node_bench on $COUNT node(s) of job $JOB (master $MASTER, $((COUNT*4)) ranks)"

# Inside the allocation as a STEP (--jobid): a bare srun would submit a new job, and MN5 rejects
# --mem there ("You cannot submit a job requesting memory parameters"). The probe script does the
# same thing, and memory follows --cpus-per-task on this machine.
timeout --signal=KILL "$TIMEOUT" srun --overlap --jobid="$JOB" --mpi=pmix -w "$LIST" -N "$COUNT" \
    --ntasks-per-node=1 --cpus-per-task=160 --job-name=nodebench \
    singularity exec --nv --bind /gpfs "$SIF" bash -c \
    "torchrun --nnodes=$COUNT --nproc-per-node=4 --node-rank=\$SLURM_NODEID \
        --master-addr=$MASTER --master-port=$PORT $BENCH" 2>&1 | grep -E "node_bench|Error|error|NCCL WARN" | tail -20
rc=${PIPESTATUS[0]}
echo "[$(date +%H:%M:%S)] node_bench finished rc=$rc"
exit $(( rc == 0 ? 0 : 4 ))
