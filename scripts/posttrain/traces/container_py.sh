#!/bin/bash
# The training image's python (numpy / pyarrow / yaml) for short CPU workers on the MN5 login, where the autoexp env
# has no numpy: cool2t_items.py --py scripts/posttrain/traces/container_py.sh. PYTHONPATH is passed into the image
# (it resets PYTHONPATH otherwise); /gpfs is visible inside. Override the image with $OELLM_SIF.
command -v singularity >/dev/null 2>&1 || module load singularity/4.1.5 >/dev/null 2>&1
SIF=${OELLM_SIF:-/gpfs/projects/ehpc533/users/korbip/hybrid_v019/container/MegatronTraining-hybrid-ep_x86_64_202610161948.sif}
exec singularity exec --env PYTHONPATH="${PYTHONPATH:-}" "$SIF" python "$@"
