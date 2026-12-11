#!/usr/bin/env python3
"""Stage an oellm_ambitious export's Engram tables into /dev/shm before the vLLM server starts.

With OELLM_ENGRAM_TABLES=uva the first engine rank to need a table copies it from the export into a node-shared
memory file (vllm oellm_uva_table._stage, ~80 GB per 84B table) and every rank maps it; an existing staged file
with its ``.done`` marker is reused. On an MN5 login node (300 s CPU per process) that copy can push an engine
worker over the limit, so this stages the tables in processes of their own (one table per call with --only):
the same file names (the sha1 key of UvaTable), the same copy routine. Start the server with
OELLM_ENGRAM_UVA_KEEP=1 (vllm_server.sh then keeps /dev/shm/oellm_engram_*).

    python stage_uva_tables.py <export> [--only i]      # (vLLM runtime: $INFER_PY)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os

_DTYPES = {"BF16": "torch.bfloat16", "F32": "torch.float32", "F16": "torch.float16"}
_SIZES = {"BF16": 2, "F32": 4, "F16": 2}


def tables(export: str) -> list[tuple[str, str, int, int, str]]:
    """(tensor name, shard path, data offset, bytes, UvaTable key) of every Engram table."""
    from vllm.model_executor.models.oellm_ambitious import _safetensors_location

    with open(os.path.join(export, "model.safetensors.index.json")) as f:
        names = sorted(n for n in json.load(f)["weight_map"] if n.endswith("mixer.table"))
    out = []
    for name in names:
        path, offset, meta = _safetensors_location(export, name)
        shape = tuple(meta["shape"])
        ident = f"{os.path.realpath(path)}:{name}"
        key = hashlib.sha1(f"{ident}:{shape}:{_DTYPES[meta['dtype']]}".encode()).hexdigest()[:16]
        nbytes = _SIZES[meta["dtype"]]
        for s in shape:
            nbytes *= s
        out.append((name, path, offset, nbytes, key))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("export")
    ap.add_argument("--only", type=int, default=None, help="stage only table i (one table per process)")
    ap.add_argument("--count", action="store_true", help="print the number of tables and exit")
    a = ap.parse_args()
    ts = tables(a.export)
    if a.count:
        print(len(ts))
        return
    from vllm.model_executor.layers.oellm_uva_table import _stage

    for i, (name, path, offset, nbytes, key) in enumerate(ts):
        if a.only is not None and i != a.only:
            continue
        dst = _stage(path, offset, nbytes, key)
        print(f"staged {name}: {nbytes / 1e9:.1f} GB -> {dst}", flush=True)


if __name__ == "__main__":
    main()
