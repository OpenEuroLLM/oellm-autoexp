"""Launcher wrapper around /opt/megatron/pretrain_gpt.py that frees GPTDataset.indices.

Problem: for every shard and split, Megatron builds an int32 arange over the
shard's documents (blended_megatron_dataset_builder.py, `indexed_indices =
numpy.arange(...)`) and keeps it as GPTDataset.indices on every rank, even when
the dataset indices are loaded from --data-cache-path. With a large blend (FLAG
mix: 452 shards, ~22e9 documents) that is ~42 GiB per rank, which never gets
used after dataset construction. 8 ranks/node then exceed host memory: OOM
kills, pinned-memory failures and segfaults at the first step, worse with
dataloader workers (fork copy-on-write).

Fix: drop `indices` right after each GPTDataset.__init__. After __init__ it is
only read by _get_num_tokens_per_epoch, which runs during the index build
(inside __init__) or with --dataloader-defer-npy-index-mmap; do not combine
this wrapper with that flag. --dataloader-fast-cache-load never builds the
array, so the wrapper is a no-op there.

Measured on 1 LUMI node, full FLAG mix, cache hit: host RSS per rank
~65 GB (OOM, job 24584813) -> 5.8 GB, training runs (job 24585591).

Use as the launcher script:
  backend.launcher_script=<repo>/scripts/pretrain_gpt_free_indices.py
"""
import os
import runpy
import sys

sys.path.insert(0, "/opt/megatron")

from megatron.core.datasets import gpt_dataset as _gd  # noqa: E402

_orig_init = _gd.GPTDataset.__init__
_freed = {"n": 0, "bytes": 0}


def _init_and_free_indices(self, *args, **kwargs):
    _orig_init(self, *args, **kwargs)
    if getattr(self.config, "defer_npy_index_mmap", False):
        return  # __len__ still needs self.indices in that mode
    indices = getattr(self, "indices", None)
    if indices is not None:
        _freed["n"] += 1
        _freed["bytes"] += indices.nbytes
        self.indices = None
        if os.environ.get("RANK", "0") == "0" and (
            _freed["n"] in (1, 10, 100) or _freed["n"] % 500 == 0
        ):
            print(
                f"[free_indices] rank 0 freed {_freed['n']} GPTDataset.indices arrays, "
                f"{_freed['bytes'] / 1024**3:.1f} GiB total",
                flush=True,
            )


_gd.GPTDataset.__init__ = _init_and_free_indices

sys.argv[0] = "/opt/megatron/pretrain_gpt.py"
runpy.run_path("/opt/megatron/pretrain_gpt.py", run_name="__main__")
