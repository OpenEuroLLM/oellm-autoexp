"""scripts/posttrain/merge/merge_megatron.py on synthetic fsdp_dtensor-like DCP checkpoints (CPU): chunked model
tensors (row shards as a multi-rank save writes them), byte items, optimizer keys, an online-average accumulator."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
dcp = pytest.importorskip("torch.distributed.checkpoint")
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner  # noqa: E402
from torch.distributed.checkpoint.metadata import (  # noqa: E402
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
)
from torch.distributed.checkpoint.planner import SavePlan, TensorWriteData, WriteItem, WriteItemType  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("merge_megatron", ROOT / "scripts" / "posttrain" / "merge" / "merge_megatron.py")
mm = importlib.util.module_from_spec(spec)
sys.modules["merge_megatron"] = mm
spec.loader.exec_module(mm)
narrow_tensor_by_index = mm.narrow_tensor_by_index


class _Writer(DefaultSavePlanner):
    """Write full tensors as the given row chunks (offsets, sizes) + byte objects, like a multi-rank save."""

    def __init__(self, tensors, objects):
        super().__init__(flatten_state_dict=False, flatten_sharded_tensors=False)
        self.tensors, self.objects = tensors, objects

    def set_up_planner(self, state_dict, storage_meta=None, is_coordinator=False):
        self.state_dict, self.is_coordinator = {}, is_coordinator

    def create_local_plan(self):
        items = []
        for fqn, (t, chunks) in self.tensors.items():
            for off, size in chunks:
                items.append(WriteItem(index=MetadataIndex(fqn, torch.Size(off)), type=WriteItemType.SHARD,
                                       tensor_data=TensorWriteData(
                                           chunk=ChunkStorageMetadata(torch.Size(off), torch.Size(size)),
                                           properties=TensorProperties(dtype=t.dtype), size=t.size())))
        for fqn in self.objects:
            items.append(WriteItem(index=MetadataIndex(fqn), type=WriteItemType.BYTE_IO))
        self.plan = SavePlan(items)
        return self.plan

    def resolve_data(self, wi):
        if wi.type == WriteItemType.BYTE_IO:
            b = io.BytesIO()
            torch.save(self.objects[wi.index.fqn], b)
            b.seek(0)
            return b
        t, _ = self.tensors[wi.index.fqn]
        return narrow_tensor_by_index(t, wi.index.offset, wi.tensor_data.chunk.sizes).clone()


def rows(n, cuts):
    """Row chunks of an [n, ...] tensor at the given cut points."""
    b = [0, *cuts, n]
    return [(lo, hi - lo) for lo, hi in zip(b, b[1:]) if hi > lo]


def save(path, tensors, objects):
    path.mkdir(parents=True)
    dcp.save({}, storage_writer=dcp.FileSystemWriter(str(path), single_file_per_rank=True, thread_count=1),
             planner=_Writer(tensors, objects), no_dist=True)
    return path


def model(seed, cuts=(3, 7)):
    g = torch.Generator().manual_seed(seed)
    out = {}
    for name, shape in (("embedding.word_embeddings.weight", (11, 6)), ("decoder.layers.0.table", (13, 4)),
                        ("decoder.layers.0.norm.weight", (6,))):
        t = torch.randn(*shape, generator=g)
        out[f"model.module.{name}"] = (t, [((lo,) + (0,) * (t.dim() - 1), (n,) + tuple(t.shape[1:]))
                                           for lo, n in rows(shape[0], [c for c in cuts if c < shape[0]])])
    out["model.module.decoder.layers.0.bias16"] = (torch.randn(5, generator=g).bfloat16(), [((0,), (5,))])
    out["model.module.decoder.layers.0.ids"] = (torch.arange(4), [((0,), (4,))])
    out["optimizer.0.state.x.exp_avg"] = (torch.randn(3, generator=g), [((0,), (3,))])
    out["rng_state.torch"] = (torch.arange(8, dtype=torch.uint8), [((0,), (8,))])
    return out


OBJECTS = {"args": {"lr": 1e-3, "pattern": "*E"}, "iteration": 30, "checkpoint_version": 3.0,
           "optimizer.0.param_groups": [1, 2]}


def reference(models, w, key):
    acc = None
    for m, c in zip(models, w):
        x = m[key][0].to(torch.float64) * c
        acc = x if acc is None else acc + x
    return (acc / sum(w)).to(models[-1][key][0].dtype)


def load_all(path):
    c = mm.Checkpoint(path)
    keys = list(c.tensors(""))
    return {k: c.read([(k, (0,) * len(c.md[k].size), tuple(c.md[k].size))])[0] for k in keys}, c


def test_merge_to_megatron_exact(tmp_path):
    models = [model(s) for s in range(3)]
    models[0] = {**models[0]}
    # an input saved at another world size: other row chunks (read by overlap)
    models[0] = {k: (t, rows(t.shape[0], [5]) if t.dim() and k.startswith("model.") and t.shape[0] > 5 else ch)
                 for k, (t, ch) in models[0].items()}
    models[0] = {k: (t, [((lo,) + (0,) * (t.dim() - 1), (n,) + tuple(t.shape[1:])) for lo, n in ch]
                     if ch and isinstance(ch[0][0], int) else ch) for k, (t, ch) in models[0].items()}
    for i, m in enumerate(models):
        save(tmp_path / f"run/iter_{10 * (i + 1):07d}", m, OBJECTS)
    w = [0.5, 0.3, 0.2]
    ins = [str(tmp_path / f"run/iter_{10 * (i + 1):07d}") for i in range(3)]
    assert mm.main(["--inputs", *ins, "--weights", ",".join(map(str, w)), "--out", str(tmp_path / "out"),
                    "--batch-gb", "1e-6", "--threads", "2"]) == 0
    assert (tmp_path / "out/latest_checkpointed_iteration.txt").read_text().strip() == "30"
    got, c = load_all(tmp_path / "out")
    for k in models[0]:
        if k.startswith("optimizer"):
            assert k not in got
        elif k.endswith("ids") or k.startswith("rng"):
            assert torch.equal(got[k], models[-1][k][0])
        else:
            ref = reference(models, w, k)
            assert got[k].dtype == ref.dtype and torch.equal(got[k], ref), k
    # the output keeps the last input's chunking; byte items copied verbatim, optimizer bytes dropped
    assert len(c.md["model.module.decoder.layers.0.table"].chunks) == 3
    raw = c.read_bytes(["args", "iteration", "checkpoint_version"])
    tl = lambda b: torch.load(io.BytesIO(b), weights_only=False)  # noqa: E731
    assert tl(raw["args"]) == OBJECTS["args"] and tl(raw["iteration"]) == 30
    assert "optimizer.0.param_groups" not in c.md
    info = json.loads((tmp_path / "out/iter_0000030/MERGE_INFO.json").read_text())
    assert info["weights"] == w and len(info["update_scale"]) == 2
    # re-run on a finished merge: no-op
    assert mm.main(["--inputs", *ins, "--weights", "uniform", "--out", str(tmp_path / "out")]) == 0


def test_from_weight_avg_and_reader(tmp_path):
    models = [model(s) for s in range(3)]
    w = [0.25, 0.5, 0.25]
    last = dict(models[-1])
    acc_sum = 0.0
    for k, (t, ch) in models[-1].items():
        if k.startswith("model.") and t.is_floating_point():
            acc = None
            for m, c in zip(models, w):  # the online accumulator: acc += x.double() * c, oldest first
                x = m[k][0].to(torch.float64) * c
                acc = x if acc is None else acc.add_(x)
            last["weight_avg." + k[len("model."):]] = (acc, ch)
    for c in w:
        acc_sum += c
    last["weight_avg_state"] = (torch.tensor([1.0, 123.0, acc_sum, 3.0, 1.0, 1.0, 1.0], dtype=torch.float64),
                                [((0,), (7,))])
    save(tmp_path / "avg/iter_0000030", last, OBJECTS)
    for i, m in enumerate(models):
        save(tmp_path / f"run/iter_{10 * (i + 1):07d}", m, OBJECTS)
    assert mm.main(["--from-weight-avg", str(tmp_path / "avg/iter_0000030"), "--out", str(tmp_path / "o1")]) == 0
    ins = [str(tmp_path / f"run/iter_{10 * (i + 1):07d}") for i in range(3)]
    assert mm.main(["--inputs", *ins, "--weights", ",".join(map(repr, w)), "--out", str(tmp_path / "o2")]) == 0
    a, ca = load_all(tmp_path / "o1")
    b, _ = load_all(tmp_path / "o2")
    assert not any(k.startswith("weight_avg") for k in ca.md)
    for k in b:
        assert torch.equal(a[k], b[k]), k  # online accumulator == offline merge, bit for bit
    # the exporter's path: a dcp.load of full model tensors through MergedReader
    merger = mm.Merger([mm.Checkpoint(p) for p in ins], w)
    reader = mm.MergedReader(merger, batch_bytes=64)
    tmpl = {k: torch.empty(v.size, dtype=v.properties.dtype) for k, v in merger.keys.items()}
    dcp.load(tmpl, storage_reader=reader, no_dist=True)
    for k in tmpl:
        assert torch.equal(tmpl[k], b[k]), k


def test_errors(tmp_path):
    save(tmp_path / "a/iter_0000010", model(0), OBJECTS)
    with pytest.raises(SystemExit):
        mm.main(["--from-weight-avg", str(tmp_path / "a/iter_0000010"), "--out", str(tmp_path / "o")])
    with pytest.raises(SystemExit):
        mm.main(["--inputs", str(tmp_path / "a/iter_0000010"), "--weights", "1,2", "--out", str(tmp_path / "o")])
