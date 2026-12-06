#!/bin/bash
#SBATCH --account=a0248
#SBATCH --job-name=export_100m_tok_acc_hf
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=72
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --output=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/config/experiments/swagatam/alps/runs/export_100m_tok_acc_hf-%j.log
#SBATCH --error=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp/config/experiments/swagatam/alps/runs/export_100m_tok_acc_hf-%j.log

# Consolidated tok_acc runs, one Engram bank, keep-accents token map.
# On disk when this was written (18 complete checkpoints, no rho 100):
#   engram_100m_1b_cons_tok_acc_E40_rho40  iters 1000 2000 3000 4000
#   engram_100m_1b_cons_tok_acc_E56_rho55  iters 1000 2000 3000 4000
#   engram_100m_1b_cons_tok_acc_E68_rho70  iters 1000 2000 3000 4000
#   engram_100m_1b_cons_tok_acc_E76_rho80  iters 1000 2000 3000
#   engram_100m_1b_cons_tok_acc_E88_rho90  iters 1000 2000 3000
# The shell script globs every engram_100m_1b*tok_acc* run, so a later rho is included.
# Each checkpoint is exported, then check_hf_export and megatron_parity.
# A checkpoint whose check log and parity JSON already passed is skipped.
# Needs /capstor/scratch/cscs/swagatam/engram_token_map_256k_keep_accents.npy.

ROOT=/capstor/store/cscs/swissai/a0248/users/swagatam/oellm-autoexp
srun --environment="$ROOT/container/alps/nemo-26.08.toml" --cpus-per-task=72 \
  bash "$ROOT/config/experiments/swagatam/alps/runs/export_100m_tok_acc_hf.sh"
