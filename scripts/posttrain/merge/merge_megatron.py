#!/usr/bin/env python3
"""Weighted average of Megatron ``fsdp_dtensor`` checkpoints, read directly (no HF export per input), streamed chunk
by chunk; or the online weight average a checkpoint carries (Megatron --weight-avg-shape). Output: a Megatron
checkpoint (loadable with --load + --finetune / --no-load-optim --no-load-rng, exportable with export_ambitious) or
directly an HF export through the existing exporter. docs/nucleus_hybrid_posttraining/cooldown_schedule.md §3 / §6.

    merge_megatron.py --inputs <ckpt>/iter_0112300 <ckpt>/iter_0112350 ... --weights 0.354,0.259,0.178,0.145,0.065 \\
        --out <dir>                                    # -> <dir>/iter_<last>/ + latest_checkpointed_iteration.txt
    merge_megatron.py --inputs ... --weights linear --out <export dir> --format hf --config <run config yaml> \\
        --tokenizer <tok> [--expert-dtype fp8]        # export_ambitious.convert on the merged tensors, no merged ckpt
    merge_megatron.py --from-weight-avg <ckpt>/iter_0112495 --out <dir> [--format hf ...]

Inputs are iteration directories (or load directories: their latest_checkpointed_iteration.txt), OLDEST FIRST.
--weights: uniform | linear | a,b,c,... (unnormalized allowed), the merge_weights.py output for decay-emulating
merges (1-sqrt, floor). Only the model (``model.*``) is merged; the optimizer state is skipped.

Arithmetic (as merge_hf.py): every element is sum_i w_i x_i accumulated in float64 in input order
(acc = x_1.double() * w_1; acc += x_i.double() * w_i), divided once by sum(w) and rounded once to the stored dtype
(the fp32 main weights; bf16 / fp32 tensors keep their dtype). Integer / bool tensors are copied from the last input.
--from-weight-avg reads ``weight_avg.<key>`` (the accumulator: sum c_j theta_j in its fp32 / fp64) and divides it
by the sum of the weights in ``weight_avg_state``; with --weight-avg-dtype fp64 this is bit-identical to the
offline merge of the saves at the snapshot iterations with the same weights (tests: cooldown_smoke.sh).

Memory: tensors are processed per saved chunk (one rank's shard of a tensor, the DCP storage unit), in batches of
--batch-gb of output (float64 accumulator + one input's chunks), so a 623M x 64 Engram table never sits in memory
whole; reads of a batch run in --threads threads per checkpoint file. The output keeps the LAST input's chunk layout
(the same as the inputs' when they were saved at one world size; other layouts are read by overlap, correctly but
with more I/O). Megatron output: every non-optimizer item of the last input (args, iteration, scheduler, rng) is
copied byte-for-byte, so Megatron loads it like the original (with --no-load-optim; the merged point has no
optimizer state of its own). Written to <dir>/iter_X.partial, renamed when complete; MERGE_INFO.json records the
inputs, weights and update_scale (merge_weights.py).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import io
import json
import logging
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner, DefaultSavePlanner
from torch.distributed.checkpoint.metadata import (
    BytesStorageMetadata,
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import (
    LoadItemType,
    LoadPlan,
    SavePlan,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)
from torch.distributed.checkpoint.planner_helpers import (
    _create_read_item_for_byteio,
    create_read_items_for_chunk_list,
)

LOGGER = logging.getLogger("merge_megatron")
MODEL = "model."
AVG = "weight_avg."
AVG_STATE = "weight_avg_state"
warnings.filterwarnings("ignore", message="torch.distributed is disabled")


def narrow_tensor_by_index(t, offsets, sizes):
    """t[o0:o0+s0, o1:o1+s1, ...] (a view)."""
    for d, (o, s) in enumerate(zip(offsets, sizes)):
        if o != 0 or s != t.size(d):
            t = t.narrow(d, int(o), int(s))
    return t


# ---------------------------------------------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------------------------------------------
class CachedReader(dcp.FileSystemReader):
    """FileSystemReader with the metadata read once and the requests of a read grouped per file, files in threads
    (each request writes a disjoint destination slice)."""

    def __init__(self, path, threads: int = 8):
        super().__init__(str(path))
        self.threads = max(1, threads)
        self._md = None

    def read_metadata(self, *args, **kwargs):
        if self._md is None:
            self._md = super().read_metadata(*args, **kwargs)
        return self._md

    def read_data(self, plan, planner):
        per_file = {}
        for item in plan.items:
            per_file.setdefault(self.storage_data[item.storage_index].relative_path, []).append(item)
        if self.threads == 1 or len(per_file) == 1 or any(i.type == LoadItemType.BYTE_IO for i in plan.items):
            return super().read_data(plan, planner)

        def one(items):
            items.sort(key=lambda it: self.storage_data[it.storage_index].offset)
            dcp.FileSystemReader.read_data(self, dataclasses.replace(plan, items=items), planner).wait()

        with ThreadPoolExecutor(self.threads) as ex:
            list(ex.map(one, per_file.values()))
        fut = torch.futures.Future()
        fut.set_result(None)
        return fut


class _RegionLoadPlanner(DefaultLoadPlanner):
    """Reads boxes (fqn, offsets, sizes) of saved tensors into given buffers, whatever the saved chunking; bytes
    items (fqn, None) are returned raw (not unpickled)."""

    def __init__(self, regions, byte_keys=()):
        super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)
        self.regions = regions  # [(fqn, offsets, sizes, buffer)]
        self.byte_keys = list(byte_keys)
        self.raw = {}

    def set_up_planner(self, state_dict, metadata=None, is_coordinator=False):
        self.state_dict, self.metadata, self.is_coordinator = {}, metadata, is_coordinator
        self._bufs = {}

    def create_local_plan(self):
        items = []
        md = self.metadata.state_dict_metadata
        for fqn, offsets, sizes, buf in self.regions:
            chunk = ChunkStorageMetadata(offsets=torch.Size(offsets), sizes=torch.Size(sizes))
            self._bufs[(fqn, tuple(offsets))] = buf
            items += create_read_items_for_chunk_list(fqn, md[fqn], [chunk])
        for fqn in self.byte_keys:
            items.append(_create_read_item_for_byteio(MetadataIndex(fqn), 0, MetadataIndex(fqn), 0, 0))
        return LoadPlan(items)

    def load_bytes(self, read_item, value):
        self.raw[read_item.dest_index.fqn] = value.read()

    def resolve_tensor(self, read_item):
        buf = self._bufs[(read_item.dest_index.fqn, tuple(read_item.dest_index.offset))]
        return narrow_tensor_by_index(buf, read_item.dest_offsets, read_item.lengths)

    def commit_tensor(self, read_item, tensor):
        pass


def resolve_iter_dir(p) -> Path:
    p = Path(p)
    tracker = p / "latest_checkpointed_iteration.txt"
    if tracker.exists():
        return p / f"iter_{int(tracker.read_text().strip()):07d}"
    return p


class Checkpoint:
    def __init__(self, path, threads=8):
        self.path = resolve_iter_dir(path)
        if not (self.path / ".metadata").exists():
            raise SystemExit(f"error: {self.path}: no DCP .metadata (not an fsdp_dtensor checkpoint?)")
        self.reader = CachedReader(self.path, threads)
        self.md = self.reader.read_metadata().state_dict_metadata

    def tensors(self, prefix):
        return {k: v for k, v in self.md.items() if k.startswith(prefix) and isinstance(v, TensorStorageMetadata)}

    def read(self, regions, dtype=None):
        """[(fqn, offsets, sizes)] -> tensors (the saved dtype unless dtype is given)."""
        bufs = [torch.empty(tuple(s), dtype=dtype or self.md[f].properties.dtype) for f, _, s in regions]
        if regions:
            planner = _RegionLoadPlanner([(f, o, s, b) for (f, o, s), b in zip(regions, bufs)])
            dcp.load({}, storage_reader=self.reader, planner=planner, no_dist=True)
        return bufs

    def read_bytes(self, keys):
        planner = _RegionLoadPlanner([], keys)
        dcp.load({}, storage_reader=self.reader, planner=planner, no_dist=True)
        return planner.raw


def iteration_of(path: Path) -> int:
    name = Path(path).name
    return int(name.split("_")[-1]) if name.startswith("iter_") else 0


# ---------------------------------------------------------------------------------------------------------------
# the merge
# ---------------------------------------------------------------------------------------------------------------
def parse_weights(spec, n):
    if spec == "uniform":
        w = [1.0] * n
    elif spec == "linear":
        w = [float(i + 1) for i in range(n)]
    else:
        w = [float(x) for x in spec.split(",")]
        if len(w) != n:
            raise SystemExit(f"error: {len(w)} weights for {n} inputs")
    if min(w) < 0 or sum(w) <= 0:
        raise SystemExit(f"error: weights must be non-negative with a positive sum: {w}")
    return w


class Merger:
    """merged(fqn chunks) for the model keys: a weighted merge of inputs, or a checkpoint's online average."""

    def __init__(self, inputs: list[Checkpoint], weights=None, from_avg: bool = False):
        self.inputs, self.ref = inputs, inputs[-1]
        self.from_avg = from_avg
        if from_avg:
            if AVG_STATE not in self.ref.md:
                raise SystemExit(f"error: {self.ref.path} has no weight_avg_state (not saved with --weight-avg-shape)")
            st = self.ref.read([(AVG_STATE, (0,), tuple(self.ref.md[AVG_STATE].size))], torch.float64)[0]
            if int(st[0]) != 1:
                raise SystemExit(f"error: unknown weight_avg_state format {float(st[0])}")
            self.weight_sum, self.avg_count = float(st[2]), int(st[3])
            if self.avg_count == 0 or self.weight_sum <= 0:
                raise SystemExit(f"error: {self.ref.path}: the accumulator holds no snapshot yet")
            self.avg_done = int(round(float(st[4:].sum())))
            self.weights = None
        else:
            self.weights = list(weights)
            self.total = sum(self.weights)
        self.keys = self.ref.tensors(MODEL)
        if from_avg:
            missing = [k for k in self.keys if AVG + k[len(MODEL):] not in self.ref.md
                       and self.keys[k].properties.dtype.is_floating_point]
            if missing:
                raise SystemExit(f"error: {len(missing)} model keys without weight_avg.* (e.g. {missing[:3]})")
        else:
            for c in inputs[:-1]:
                miss = [k for k in self.keys if k not in c.md]
                if miss:
                    raise SystemExit(f"error: {c.path} lacks {len(miss)} model keys (e.g. {miss[:3]})")
                bad = [k for k in self.keys if tuple(c.md[k].size) != tuple(self.keys[k].size)]
                if bad:
                    raise SystemExit(f"error: {c.path}: shape mismatch for {bad[:3]}")

    def chunks(self, fqn):
        return sorted(self.keys[fqn].chunks, key=lambda c: tuple(c.offsets))

    def merge(self, regions):
        """[(fqn, offsets, sizes)] of model keys -> merged tensors in each key's stored dtype."""
        out = [None] * len(regions)
        flt = [i for i, (f, _, _) in enumerate(regions) if self.keys[f].properties.dtype.is_floating_point]
        other = [i for i in range(len(regions)) if i not in set(flt)]
        if other:  # integer / bool: the last input's values
            for i, t in zip(other, self.ref.read([regions[i] for i in other])):
                out[i] = t
        if not flt:
            return out
        fregs = [regions[i] for i in flt]
        if self.from_avg:
            avg = self.ref.read([(AVG + f[len(MODEL):], o, s) for f, o, s in fregs], torch.float64)
            for i, a, (f, _, _) in zip(flt, avg, fregs):
                out[i] = (a / self.weight_sum).to(self.keys[f].properties.dtype)
            return out
        acc = None
        for c, w in zip(self.inputs, self.weights):
            xs = c.read(fregs)
            if acc is None:
                acc = [x.to(torch.float64) * w for x in xs]
            else:
                for a, x in zip(acc, xs):
                    a.add_(x.to(torch.float64) * w)
            del xs
        for i, a, (f, _, _) in zip(flt, acc, fregs):
            out[i] = (a / self.total).to(self.keys[f].properties.dtype)
        return out


def batches(items, nbytes_of, limit):
    cur, size = [], 0
    for it in items:
        b = nbytes_of(it)
        if cur and size + b > limit:
            yield cur
            cur, size = [], 0
        cur.append(it)
        size += b
    if cur:
        yield cur


def _nbytes(sizes):
    n = 1
    for s in sizes:
        n *= int(s)
    return 8 * n  # the float64 accumulator


# ---------------------------------------------------------------------------------------------------------------
# Megatron output
# ---------------------------------------------------------------------------------------------------------------
class _MergeSavePlanner(DefaultSavePlanner):
    def __init__(self, merger: Merger, batch_bytes: int, extra_tensors: dict, extra_bytes: dict):
        super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)
        self.merger, self.batch_bytes = merger, batch_bytes
        self.extra_tensors, self.extra_bytes = extra_tensors, extra_bytes  # fqn -> tensor / raw bytes
        self.order, self.cache, self.done, self.emitted = [], {}, 0, set()

    def set_up_planner(self, state_dict, storage_meta=None, is_coordinator=False):
        self.state_dict, self.is_coordinator = {}, is_coordinator

    def create_local_plan(self):
        items = []
        for fqn, md in self.merger.keys.items():
            for ch in self.merger.chunks(fqn):
                items.append(WriteItem(
                    index=MetadataIndex(fqn, ch.offsets), type=WriteItemType.SHARD,
                    tensor_data=TensorWriteData(chunk=ChunkStorageMetadata(ch.offsets, ch.sizes),
                                                properties=TensorProperties(dtype=md.properties.dtype),
                                                size=md.size)))
                self.order.append((fqn, tuple(ch.offsets), tuple(ch.sizes)))
        for fqn, t in self.extra_tensors.items():
            items.append(WriteItem(
                index=MetadataIndex(fqn, torch.Size([0] * t.dim())), type=WriteItemType.TENSOR,
                tensor_data=TensorWriteData(chunk=ChunkStorageMetadata(torch.Size([0] * t.dim()), t.size()),
                                            properties=TensorProperties(dtype=t.dtype), size=t.size())))
        for fqn in self.extra_bytes:
            items.append(WriteItem(index=MetadataIndex(fqn), type=WriteItemType.BYTE_IO))
        self.pos = {r[:2]: i for i, r in enumerate(self.order)}
        self.plan = SavePlan(items)
        return self.plan

    def finish_plan(self, new_plan):
        # the order the writer resolves the items in (the final plan's): batches follow it
        plan = super().finish_plan(new_plan)
        sizes = {r[:2]: r for r in self.order}
        order = [sizes[k] for k in ((i.index.fqn, tuple(i.index.offset)) for i in plan.items
                                    if i.type != WriteItemType.BYTE_IO) if k in sizes]
        if len(order) == len(self.order):
            self.order = order
            self.pos = {r[:2]: i for i, r in enumerate(self.order)}
        return plan

    def _fill(self, start):
        todo = [r for r in self.order[start:] if r[:2] not in self.cache and r[:2] not in self.emitted]
        regs = next(batches(todo, lambda r: _nbytes(r[2]), self.batch_bytes))
        t0 = time.time()
        for r, t in zip(regs, self.merger.merge(regs)):
            self.cache[r[:2]] = t
        self.done += len(regs)
        LOGGER.info("merged %d/%d chunks (%.1f s, last %s)", self.done, len(self.order), time.time() - t0, regs[-1][0])

    def resolve_data(self, write_item):
        fqn = write_item.index.fqn
        if write_item.type == WriteItemType.BYTE_IO:
            return io.BytesIO(self.extra_bytes[fqn])
        if fqn in self.extra_tensors:
            return self.extra_tensors[fqn]
        key = (fqn, tuple(write_item.index.offset))
        if key not in self.cache:
            self._fill(self.pos[key])
        self.emitted.add(key)
        return self.cache.pop(key)


def write_megatron(merger: Merger, out: Path, batch_bytes: int, info: dict, model_only: bool = False) -> Path:
    ref = merger.ref
    it = iteration_of(ref.path)
    final = out / f"iter_{it:07d}"
    if final.exists():
        LOGGER.info("%s exists: nothing to do", final)
        return final
    part = out / f"iter_{it:07d}.partial"
    if part.exists():
        shutil.rmtree(part)
    part.mkdir(parents=True)
    keep = ("args", "iteration", "checkpoint_version")
    other = {k: v for k, v in ref.md.items()
             if not k.startswith((MODEL, AVG, "optimizer")) and k != AVG_STATE
             and (not model_only or k in keep)}
    byte_keys = [k for k, v in other.items() if isinstance(v, BytesStorageMetadata)]
    tens = {k: v for k, v in other.items() if isinstance(v, TensorStorageMetadata)}
    extra_bytes = ref.read_bytes(byte_keys) if byte_keys else {}
    extra_tensors = dict(zip(tens, ref.read([(k, (0,) * len(v.size), tuple(v.size)) for k, v in tens.items()])))
    planner = _MergeSavePlanner(merger, batch_bytes, extra_tensors, extra_bytes)
    writer = dcp.FileSystemWriter(str(part), single_file_per_rank=True, thread_count=1)
    t0 = time.time()
    dcp.save({}, storage_writer=writer, planner=planner, no_dist=True)
    (part / "MERGE_INFO.json").write_text(json.dumps({**info, "seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
    os.replace(part, final)
    (out / "latest_checkpointed_iteration.txt").write_text(f"{it}\n")
    LOGGER.info("wrote %s (%d model keys, %d other items) in %.1f s", final, len(merger.keys),
                len(extra_bytes) + len(extra_tensors), time.time() - t0)
    return final


# ---------------------------------------------------------------------------------------------------------------
# HF output: the exporter reads the merged tensors through a storage reader
# ---------------------------------------------------------------------------------------------------------------
class MergedReader(CachedReader):
    """A StorageReader over the last input whose model tensors are the merged ones (computed per read plan)."""

    def __init__(self, merger: Merger, batch_bytes: int):
        super().__init__(merger.ref.path, threads=1)
        self.merger, self.batch_bytes = merger, batch_bytes

    def read_data(self, plan, planner):
        tensor_items = [i for i in plan.items if i.type != LoadItemType.BYTE_IO]
        if len(tensor_items) != len(plan.items):
            raise ValueError("MergedReader serves tensors only")
        md = self.merger.keys
        need = {}
        for item in tensor_items:
            fqn = item.storage_index.fqn
            if fqn not in md:
                raise KeyError(f"{fqn} is not a model tensor")
            off = tuple(item.storage_index.offset)
            sizes = next(tuple(c.sizes) for c in md[fqn].chunks if tuple(c.offsets) == off)
            need[(fqn, off)] = sizes
        regs = [(f, o, s) for (f, o), s in need.items()]
        merged = {}
        for b in batches(regs, lambda r: _nbytes(r[2]), self.batch_bytes):
            for r, t in zip(b, self.merger.merge(b)):
                merged[r[:2]] = t
        for item in tensor_items:
            src = narrow_tensor_by_index(merged[(item.storage_index.fqn, tuple(item.storage_index.offset))],
                                         item.storage_offsets, item.lengths)
            dst = planner.resolve_tensor(item).detach()
            dst.copy_(src)
            planner.commit_tensor(item, dst)
        fut = torch.futures.Future()
        fut.set_result(None)
        return fut


@contextlib.contextmanager
def merged_model_keys(merger: Merger, batch_bytes: int):
    """Point oellm_autoexp.hf_export.fsdp_dtensor.model_keys (the exporter's entry) at the merged tensors."""
    from oellm_autoexp.hf_export import fsdp_dtensor as fd

    orig = fd.model_keys

    def model_keys(ckpt_dir):
        reader = MergedReader(merger, batch_bytes)
        out = {}
        for key, entry in reader.read_metadata().state_dict_metadata.items():
            if key.startswith(fd.PREFIX) and isinstance(entry, TensorStorageMetadata) and "_extra_state" not in key:
                out[key[len(fd.PREFIX):]] = (key, tuple(entry.size), entry.properties.dtype)
        return reader, out

    fd.model_keys = model_keys
    try:
        yield
    finally:
        fd.model_keys = orig


def write_hf(merger, out: Path, batch_bytes, config, tokenizer, dtype, engram_table_dtype, expert_dtype, info):
    from oellm_autoexp.hf_export import export_ambitious

    if out.exists():
        LOGGER.info("%s exists: nothing to do", out)
        return out
    part = out.with_name(out.name + ".partial")
    if part.exists():
        shutil.rmtree(part)
    t0 = time.time()
    with merged_model_keys(merger, batch_bytes):
        export_ambitious.convert(merger.ref.path, config, part, tokenizer, dtype, engram_table_dtype, expert_dtype)
    (part / "MERGE_INFO.json").write_text(json.dumps({**info, "seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
    os.replace(part, out)
    LOGGER.info("HF export %s in %.1f s", out, time.time() - t0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--inputs", nargs="+", help="iteration (or load) dirs, oldest first")
    src.add_argument("--from-weight-avg", help="a checkpoint saved with --weight-avg-shape: its averaged model")
    ap.add_argument("--weights", default="uniform", help="uniform | linear | a,b,c,... (merge_weights.py)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=["megatron", "hf"], default="megatron")
    ap.add_argument("--model-only", action="store_true", help="megatron: keep only args / iteration / version")
    ap.add_argument("--batch-gb", type=float, default=2.0, help="output chunks per batch (float64 GB)")
    ap.add_argument("--threads", type=int, default=8, help="files read in parallel per input")
    ap.add_argument("--config", type=Path, help="hf: the run's resolved config yaml (export_ambitious)")
    ap.add_argument("--tokenizer", type=Path)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--engram-table-dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--expert-dtype", default="bf16", choices=["bf16", "fp8"])
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.from_weight_avg:
        ins = [Checkpoint(a.from_weight_avg, a.threads)]
        merger = Merger(ins, from_avg=True)
        info = {"from_weight_avg": str(ins[0].path), "weight_sum": merger.weight_sum, "snapshots": merger.avg_count}
    else:
        ins = [Checkpoint(p, a.threads) for p in a.inputs]
        w = parse_weights(a.weights, len(ins))
        merger = Merger(ins, w)
        info = {"inputs": [str(c.path) for c in ins], "weights": w,
                "update_scale": [sum(w[i:]) / sum(w) for i in range(1, len(w))]}
    batch_bytes = int(a.batch_gb * 2**30)
    if a.format == "megatron":
        write_megatron(merger, a.out, batch_bytes, info, a.model_only)
    else:
        if a.config is None:
            raise SystemExit("error: --format hf needs --config")
        write_hf(merger, a.out, batch_bytes, a.config, a.tokenizer, a.dtype, a.engram_table_dtype,
                 a.expert_dtype, info)
    return 0


if __name__ == "__main__":
    sys.exit(main())
