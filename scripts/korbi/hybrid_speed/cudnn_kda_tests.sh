#!/bin/bash
# cuDNN sm90 KDA (megatron/core/ssm/cudnn_kda.py): equivalence tests vs fla + the 64k benchmark, on one H100 node:
#   aux.bench="bash scripts/korbi/hybrid_speed/cudnn_kda_tests.sh"
set -u
export CUDNN_FRONTEND_CAKE_CACHE_DIR=${CUDNN_FRONTEND_CAKE_CACHE_DIR:-/gpfs/scratch/ehpc533/hybrid_nucleus/cache/cudnn_cake}
status=0
(cd submodules/Megatron-LM && python -m pytest -p no:cacheprovider -o addopts="" -q -rfEs -s tests/unit_tests/ssm/test_cudnn_kda.py) || status=$?
python scripts/korbi/hybrid_speed/bench_cudnn_kda.py || status=$?
exit $status
