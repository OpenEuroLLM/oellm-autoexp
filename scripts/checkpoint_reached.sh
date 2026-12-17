#!/bin/sh
# Succeeds iff the Megatron checkpoints dir $1 has finished saving iteration $2,
# i.e. its latest_checkpointed_iteration.txt (written only after a save completes)
# holds exactly $2.
#
# Used as job.finish_condition for runs that stop at --exit-interval before
# --train-iters (config/sweep/multilingual_scaling/data_order/). The default
# auto_restart finish_condition looks for a save at train_iters, which such runs
# never reach, so a relaunched sweep would resubmit them and Megatron would keep
# training past the exit point (it only exits again at the next multiple of
# --exit-interval).
#
# Usage: checkpoint_reached.sh <checkpoints_dir> <iteration>
[ "$#" -eq 2 ] || exit 1
f="$1/latest_checkpointed_iteration.txt"
[ -f "$f" ] || exit 1
[ "$(tr -d '[:space:]' < "$f")" = "$2" ]
