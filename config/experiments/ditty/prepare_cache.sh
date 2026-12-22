#!/bin/bash
#SBATCH -A project_462001516
#SBATCH -c 32
#SBATCH --mem=240G
#SBATCH --gpus-per-node=1
#SBATCH -t 01:30:00
#SBATCH -J debug-cache-preparation
#SBATCH -o logs/%x%j.log
#SBATCH -p dev-g

set -xeuo pipefail
module purge
module load Local-LAIF lumi-aif-singularity-bindings

SIF="/flash/project_462001516/containers/staging/MegatronTrainingLumi_x86_64.sif"
VENV_DIR="/scratch/project_462001516/users/tauberto/oellm-autoexp/cacheprepvenv"

MEGATRON_DIR="/scratch/project_462001516/users/tauberto/oellm-autoexp/submodules/Megatron-LM"
DATA_PATH="/flash/project_462001516/ditty/flag-mix-decont-lumi.txt"
PER_DATASET_SEQUENCES_PATH="/flash/project_462001516/ditty/ditty-sequences.json"

SEQ_LENGTH=4096
GLOBAL_BATCH_SIZE=4096
MICRO_BATCH_SIZE=1
MODEL_PARAMS="4k"
# prod
DATA_CACHE_PATH="/flash/project_462001516/ditty/cache"  # same folder as data_cache_path in config/backend/megatron/ditty/data/
WORLD_SIZE=2048  # 256 * 8
TRAIN_TOKENS=15000000000000 # 15 TT

# test
# DATA_CACHE_PATH="/flash/project_462001516/ditty/cache/test"  # same folder as data_cache_path in config/backend/megatron/ditty/data/
# WORLD_SIZE=8  # 256 * 8
# TRAIN_TOKENS=$((SEQ_LENGTH * GLOBAL_BATCH_SIZE * 15))

TRAIN_ITERS=$(((TRAIN_TOKENS + SEQ_LENGTH * GLOBAL_BATCH_SIZE - 1) / (SEQ_LENGTH * GLOBAL_BATCH_SIZE)))
TOKENIZER_MODEL=/scratch/project_465002530/cache/huggingface/hub/models--openeurollm--tokenizer-256k/snapshots/c4e908629f1355e327acfb54ac262e28211060a6
#export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK  # This doesnt seem to do anything for cache build

cd "$MEGATRON_DIR"
export PYTHONPATH="$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"

# echo "checking megatron path" 
# srun singularity exec $SIF python3 -c 'import megatron.core.datasets.utils as u; print(u.__file__)'
# srun singularity exec $SIF python3 -c 'import megatron.core.datasets.indexed_dataset as d; print(d.__file__)'
# srun singularity exec $SIF python3 -c 'from megatron.core.datasets.indexed_dataset import _IndexReader; print(_IndexReader)'

# NOTE run only once
# srun singularity exec --env PYTHONPATH=$MEGATRON_DIR $SIF python3 tools/build_sequences_per_dataset.py --data-args-path "$DATA_PATH" --per-dataset-sequences-path "$PER_DATASET_SEQUENCES_PATH"

srun singularity exec --bind "/boot/","/pfs/","${oc.env:PWD}","/scratch/","/flash/","/flash/project_462001516/ditty/megatron-8f23f3ae.sqsh:/opt/megatron" --env PYTHONPATH=/opt/megatron $SIF python3 tools/prepare_cache.py \
  --data-args-path "$DATA_PATH" \
  --prepare-cache-world-size "$WORLD_SIZE" \
  --per-dataset-sequences-path  "$PER_DATASET_SEQUENCES_PATH"\
  --data-cache-path "$DATA_CACHE_PATH" \
  --split 998,2,0 \
  --tokenizer-type HuggingFaceTokenizer \
  --tokenizer-model "$TOKENIZER_MODEL" \
  --seq-length "$SEQ_LENGTH" \
  --micro-batch-size "$MICRO_BATCH_SIZE" \
  --global-batch-size "$GLOBAL_BATCH_SIZE" \
  --train-iters "$TRAIN_ITERS" \
  --eval-interval 2000 \
  --eval-iters 100 \
  --num-dataset-builder-threads $((SLURM_CPUS_PER_TASK / 2)) \
  --max-position-embeddings "$SEQ_LENGTH" \
  --num-layers 36 \
  --hidden-size 2560 \
  --num-attention-heads 32
