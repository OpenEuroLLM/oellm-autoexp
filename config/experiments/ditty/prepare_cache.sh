#!/bin/bash
#SBATCH -A project_462001516
#SBATCH -c 32
#SBATCH --mem=240G
#SBATCH --gpus-per-node=1
#SBATCH -t 24:00:00
#SBATCH -J ditty-4b-cache-preparation
#SBATCH -o /flash/project_462001516/ditty/ditty_4b_lumi/%x-%j.log
#SBATCH -p small-g
# Test mode (cache/test, 15 steps): CACHE_MODE=test sbatch -p dev-g -t 00:30:00 prepare_cache.sh

set -xeuo pipefail
umask 0007  # the cache is shared: keep it group-readable and -writable
module purge
module load Local-LAIF lumi-aif-singularity-bindings

# Same container and Megatron image as config/experiments/ditty/ditty_4b_lumi.yaml.
SIF="/flash/project_462001516/containers/staging/MegatronTrainingLumi_x86_64_fa9516.sif"
MEGATRON_SQSH="/flash/project_462001516/containers/staging/megatron-3a83debf.sqsh"

DATA_PATH="/flash/project_462001516/ditty/flag-mix-decont-lumi.txt"
PER_DATASET_SEQUENCES_PATH="/flash/project_462001516/ditty/ditty-sequences.json"

# These must match the production config, or training does not find the cache: the cache files are
# named by a hash of seed, sequence length, split, tokenizer and the number of samples, which follow
# from the global batch size, train iters, eval interval and eval iters.
SEQ_LENGTH=4096
GLOBAL_BATCH_SIZE=5120
MICRO_BATCH_SIZE=1
EVAL_INTERVAL=2000
EVAL_ITERS=20
MODEL_PARAMS="4k"
if [[ "${CACHE_MODE:-prod}" == test ]]; then
  DATA_CACHE_PATH="/flash/project_462001516/ditty/cache/test"
  WORLD_SIZE=8  # 1 * 8
  TRAIN_TOKENS=$((SEQ_LENGTH * GLOBAL_BATCH_SIZE * 15))
else
  DATA_CACHE_PATH="/flash/project_462001516/ditty/cache"  # same folder as data_cache_path in config/backend/megatron/ditty/data/
  WORLD_SIZE=2560  # 320 * 8
  TRAIN_TOKENS=15000000000000 # 15 TT
fi

TRAIN_ITERS=$(((TRAIN_TOKENS + SEQ_LENGTH * GLOBAL_BATCH_SIZE - 1) / (SEQ_LENGTH * GLOBAL_BATCH_SIZE)))
TOKENIZER_MODEL=/scratch/project_465002530/cache/huggingface/hub/models--openeurollm--tokenizer-256k/snapshots/c4e908629f1355e327acfb54ac262e28211060a6
#export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK  # This doesnt seem to do anything for cache build

BINDS="/boot/,/pfs/,/scratch/,/flash/,$MEGATRON_SQSH:/opt/megatron:image-src=/"

# echo "checking megatron path"
# srun singularity exec --bind "$BINDS" --env PYTHONPATH=/opt/megatron $SIF python3 -c 'import megatron.core.datasets.utils as u; print(u.__file__)'

# NOTE run only once
# srun singularity exec --bind "$BINDS" --env PYTHONPATH=/opt/megatron $SIF python3 /opt/megatron/tools/build_sequences_per_dataset.py --data-args-path "$DATA_PATH" --per-dataset-sequences-path "$PER_DATASET_SEQUENCES_PATH"

srun singularity exec --bind "$BINDS" --env PYTHONPATH=/opt/megatron $SIF python3 /opt/megatron/tools/prepare_cache.py \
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
  --eval-interval "$EVAL_INTERVAL" \
  --eval-iters "$EVAL_ITERS" \
  --num-dataset-builder-threads $((SLURM_CPUS_PER_TASK / 2)) \
  --max-position-embeddings "$SEQ_LENGTH" \
  --num-layers 36 \
  --hidden-size 2560 \
  --num-attention-heads 32
