# Running Megatron from a squashfs image (LUMI)

Importing Megatron from `/scratch` makes ~7k Lustre metadata requests per rank, at startup and
again at the first checkpoint save. Packing Megatron into one squashfs file cuts this by ~90%.
See also: https://docs.lumi-supercomputer.eu/storage/formats/FUSE/#squashfs

Run everything from the oellm-autoexp repo root.

```bash
# Replace with your container
SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t213-20261203_155213/lumi-multitorch-plus-u24r72f21m50t213-20261203_155213.sif
```

## 1. Build the dataset helpers (fresh clone or Megatron update)
The image is read-only, so Megatron's C++ dataset helpers must be compiled before packing:
```bash
singularity exec --bind /pfs,/scratch --pwd "$PWD" $SIF \
  make -C "$PWD/submodules/Megatron-LM/megatron/core/datasets"
```

## 2. Build the image
```bash
mkdir -p sqfs
mksquashfs submodules/Megatron-LM sqfs/megatron.sqsh -processors 4 -e .git -no-xattrs -noappend
```
- `-e .git`: leave out git metadata
- `-no-xattrs`: leave out Lustre file attributes (not needed in the image)
- `-noappend`: overwrite an existing image instead of adding to it

## 3. Test it
```bash
singularity exec --pwd / --env PYTHONPATH=/opt/megatron \
  --bind "$PWD/sqfs/megatron.sqsh:/opt/megatron:image-src=/" $SIF \
  python -c "import megatron.core, megatron.core.datasets.helpers_cpp as h; print(megatron.core.__file__, h.__file__)"
```
Both paths should start with `/opt/megatron/`.

## 4. Use it in your experiment config
Edit container config, or if editing experiment config add the image to the **full** bind list (Hydra replaces lists, so all default binds must be repeated),
and point the launcher and `PYTHONPATH` at the image, otherwise Megatron is still loaded from Lustre:
```yaml
container:
  bind:
    [
      # ...all default binds from config/container/lumi.yaml...
      "${oc.env:PWD}/sqfs/megatron.sqsh:/opt/megatron:image-src=/",
    ]

backend:
  launcher_script: /opt/megatron/pretrain_gpt.py
  env:
    # so Python looks for Megatron in the image, not in submodules/Megatron-LM
    PYTHONPATH: "/opt/megatron:."
```
- Set `PYTHONPATH` under `backend.env`, not `slurm.env`: the default
  `backend.env.PYTHONPATH` (`.:submodules/Megatron-LM`) is passed with `singularity exec --env`
  and overrides anything exported via `slurm.env`.
- The value replaces the default as a whole: `/opt/megatron` = the image, `.` = the repo root
  (kept as in the default), and `submodules/Megatron-LM` (the Lustre checkout) is left out.
- With `launcher_script: /opt/megatron/pretrain_gpt.py` Python already looks in `/opt/megatron`
  first (the script's own folder), so the launcher alone loads Megatron from the image; the
  `PYTHONPATH` line makes it explicit and also covers scripts outside `/opt/megatron`.

## Rebuild when Megatron changes
The image is a snapshot: edits to `submodules/Megatron-LM` (including patch scripts) only take effect
after rerunning steps 1–2. For quick iterative development on 1–2 nodes, running from the Lustre
checkout is fine; use the image for multi-node runs.

A new container only needs a rebuild if its Python version changes: the compiled dataset helper
(`helpers_cpp.cpython-312-...so`) only loads under the Python version it was built with (3.12 here).
After switching containers, rerun the step 3 test with the new container to confirm.

## Squash other submodules
This tutorial shows how to squash Megatron but the same applies to other submodules for multi-node runs. 