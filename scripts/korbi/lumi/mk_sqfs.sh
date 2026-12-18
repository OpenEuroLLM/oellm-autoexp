#!/bin/bash
# squashfs images of the venv, the python install and the vLLM source (Lustre small-file imports take ~15 min per job)
set -e; B=/scratch/project_465002530/poppelko_serve; cd $B
for x in "env/vllm_m5 env_vllm_m5" "python python" "src/vllm-m5 src_vllm_m5"; do set -- $x
  mksquashfs $1 sif/$2.sqfs.tmp -noappend -no-xattrs -processors 16 -quiet -e build rust/target .git && mv sif/$2.sqfs.tmp sif/$2.sqfs && echo done $2; done
echo SQFS_DONE
