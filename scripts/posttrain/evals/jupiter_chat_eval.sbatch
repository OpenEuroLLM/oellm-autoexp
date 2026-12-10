#!/bin/bash
#SBATCH --job-name=chatevals
#SBATCH --account=e-sta-openeurollm
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --time=03:00:00
#SBATCH --output=/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2/evals/logs/chatevals_%j.out
# Chat evals of one model on one JUPITER node (4x GH200). --time must stay <= 12:00:00 (QOS rejects more).
#   cd ~/work/Projects/oellm-autoexp-hybrid     # synced with ./sync_to_jupiter.sh
#   sbatch [--time=..] scripts/posttrain/evals/jupiter_chat_eval.sbatch MODEL_PATH KIND LABEL PROFILES [chat_eval args]
# e.g. sbatch ... $J/models/Qwen3-30B-A3B-Thinking-2507 ref qwen3_30b_a3b_thinking_2507 thinking
#      sbatch ... $J/hf_exports/ambitious_v4b_fork_bg_fp8_105000 oellm amb_105000 base
# Results: $J/evals/chat/LABEL/PROFILE/{summary.md,summary.json,<task>/...}; data: $J/evals/data/chat_v1.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
J=${OELLM_JUPITER_ROOT:-/e/data1/datasets/playground/mmlaion/oellm/production/hybrid_moe_bsc2}
source scripts/posttrain/evals/jupiter_vllm_env.sh || exit 1
MODEL=${1:?MODEL_PATH}; KIND=${2:?KIND}; LABEL=${3:?LABEL}; PROFILES=${4:?PROFILES}
shift 4
export TMPDIR=/tmp
bash scripts/posttrain/evals/chat_eval_node.sh "$MODEL" "$KIND" "$LABEL" "$J/evals/chat" \
  "${CHAT_EVAL_DATA:-$J/evals/data/chat_v1}" "$PROFILES" "$@"
