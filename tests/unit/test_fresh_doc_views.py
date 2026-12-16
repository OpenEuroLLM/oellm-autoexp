"""scripts/posttrain/anneal/fresh_doc_views.py (P0.2): the replayed consumed-document set equals what Megatron's own
sampler + BlendedDataset + GPTDataset serve for the first K steps of a phase, packing plans move the consumed set to
the plan's segments, and the views keep exactly the unconsumed training-split documents.

Ground truth is black-box: every document is filled with one token that encodes (dataset, document), so the
documents of a served sample are read off its tokens. Needs torch + the Megatron submodule (CPU only).
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "submodules" / "Megatron-LM"))
pytest.importorskip("megatron.core.datasets.gpt_dataset")
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder  # noqa: E402
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig  # noqa: E402
from megatron.core.datasets.indexed_dataset import DType, IndexedDatasetBuilder  # noqa: E402
from megatron.core.datasets.utils import compile_helpers  # noqa: E402

SCRIPT = ROOT / "scripts" / "posttrain" / "anneal" / "fresh_doc_views.py"
spec = importlib.util.spec_from_file_location("fresh_doc_views", SCRIPT)
fdv = importlib.util.module_from_spec(spec)
sys.modules["fresh_doc_views"] = fdv
spec.loader.exec_module(fdv)
sys.path.insert(0, str(ROOT / "scripts" / "flag_decontam"))
from common import Index  # noqa: E402

BOS, EOD, BASE = 1, 2, 10
SEQ, GBS, PHASE, TRAIN_ITERS, REF_DP = 32, 16, 10, 40, 8
CONSUMED_TO = 25                       # K = 15 steps of the phase consumed


def tok(ds: int, doc: int) -> int:
    return BASE + 1000 * ds + doc


def decode(t: int):
    return (t - BASE) // 1000, (t - BASE) % 1000


class _Tok:
    bos, eod, pad, vocab_size = BOS, EOD, 0, 4000
    unique_identifiers = {"class": "stub"}


def _build(root, add_bos: bool):
    compile_helpers()
    rng = np.random.default_rng(1)
    view_root = root / "stages" / "s3"
    prefixes = []
    for i, (ndoc, maxlen) in enumerate([(300, 40), (120, 90), (60, 12)]):
        prefix = str(view_root / "coll" / f"ds{i}" / "shard_0000_text_document")
        os.makedirs(os.path.dirname(prefix), exist_ok=True)
        b = IndexedDatasetBuilder(prefix + ".bin", dtype=DType.optimal_dtype(4000))
        for j in range(ndoc):
            n = int(rng.integers(2, maxlen))
            b.add_document(np.full(n, tok(i, j)), [n])   # no EOD: every token names its document
        b.finalize(prefix + ".idx")
        prefixes.append(prefix)
    weights = [0.5, 0.3, 0.2]
    mix = root / "mix.txt"
    mix.write_text("\n".join(f"{w} {p}" for w, p in zip(weights, prefixes)) + "\n")
    config = GPTDatasetConfig(
        random_seed=1234, sequence_length=SEQ, blend=(prefixes, weights), split="90,10,0",
        tokenizer=_Tok(), reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
        create_attention_mask=False, inter_document_masking=True, add_bos=add_bos,
        path_to_cache=str(root / "cache"))
    n_train = (TRAIN_ITERS - PHASE) * GBS
    train, _, _ = BlendedMegatronDatasetBuilder(GPTDataset, [n_train, 8, 8], lambda: True, config).build()
    phase = dict(name="p", datamix=str(mix), seq=SEQ, gbs=GBS, start=PHASE, end=TRAIN_ITERS, ref_dp=REF_DP,
                 ref_mbs=1, consumed_to=CONSUMED_TO, view_root=str(view_root), out_root=str(root / "fresh" / "s3"))
    return dict(root=root, train=train, prefixes=prefixes, cache=str(root / "cache"), phase=phase)


@pytest.fixture(scope="module", params=[False, True], ids=["no_bos", "add_bos"])
def blend(tmp_path_factory, request):
    return _build(tmp_path_factory.mktemp("fdv"), request.param) | {"add_bos": request.param}


def megatron_served(blend, start=PHASE, stop=CONSUMED_TO):
    """Blended indices Megatron's own sampler serves in the steps from checkpoints [start, stop)."""
    from megatron.training.datasets.data_samplers import MegatronPretrainingReferenceLayoutSampler

    s = MegatronPretrainingReferenceLayoutSampler(
        None, total_samples=len(blend["train"]), consumed_samples=0, micro_batch_size=GBS,
        global_batch_size=GBS, data_parallel_rank=0, data_parallel_size=1, data_sharding=True,
        reference_dp_size=REF_DP, reference_micro_batch_size=1)
    it = iter(s)
    return [list(next(it)) for _ in range(stop - start)]


def truth(blend, samples):
    """{ds: set(doc)} read off Megatron's served tokens (owned tokens = 'tokens'; with add_bos a sample that ends
    with a document's BOS owns that document's first position: its label names the document)."""
    out: dict[int, set] = {}
    for b in samples:
        item = blend["train"][int(b)]
        toks = item["tokens"].numpy()
        for t in np.unique(toks):
            if t >= BASE:
                ds, doc = decode(int(t))
                out.setdefault(ds, set()).add(doc)
        if blend["add_bos"] and toks[-1] == BOS:
            ds, doc = decode(int(item["labels"].numpy()[-1]))
            out.setdefault(ds, set()).add(doc)
    return out


def replay(blend, plans=()):
    entry, stream, native, served = fdv.replay_phase(blend["phase"], blend["cache"], list(plans))
    return {ds: set(fdv.consumed_of(stream, ds, native, served).tolist()) for ds in range(len(entry.prefixes))}, entry


def test_replayed_consumed_set_equals_megatron(blend):
    steps = megatron_served(blend)
    flat = [b for s in steps for b in s]
    # the sampler replay is Megatron's sampler, step by step
    entry, sampler, _ = fdv.open_phase(blend["phase"], blend["cache"])
    assert np.array_equal(fdv.consumed_blended(sampler, PHASE, CONSUMED_TO), np.sort(flat))
    got, _ = replay(blend)
    want = truth(blend, flat)
    for ds in range(3):
        assert got[ds] == want.get(ds, set()), ds
    assert sum(len(v) for v in got.values()) > 50                      # a real test: many documents consumed
    # the next step's samples are not all in the set (the set is the first K steps, not everything)
    nxt = truth(blend, megatron_served(blend, PHASE, CONSUMED_TO + 1)[-1])
    assert any(not nxt[ds] <= got[ds] for ds in nxt)


def test_packing_plan_moves_the_consumed_set(blend, tmp_path):
    got, entry = replay(blend)
    steps = megatron_served(blend)
    flat = [int(b) for s in steps for b in s]
    # a consumed sample whose documents nobody else consumed, and an unconsumed document of dataset 0
    per_sample = {b: truth(blend, [b]) for b in flat}
    others = {}
    for b, d in per_sample.items():
        for ds, docs in d.items():
            for doc in docs:
                others.setdefault((ds, doc), set()).add(b)
    victim = next(b for b, d in per_sample.items()
                  if all(others[(ds, doc)] == {b} for ds, docs in d.items() for doc in docs))
    unused = next(doc for doc in range(250) if doc not in got[0])
    plan = tmp_path / "plan" / "ck0000010_0000040"
    plan.mkdir(parents=True)
    arrays = dict(slot_bidx=np.array([victim], np.int64), slot_seq=np.array([0], np.int64),
                  seq_ptr=np.array([0, 1], np.int64), seg_ds=np.array([0], np.int16),
                  seg_doc=np.array([unused], np.int64), seg_off=np.array([0], np.int32),
                  seg_len=np.array([SEQ + 1], np.int32), seg_group=np.array([0], np.int32))
    for k, v in arrays.items():
        np.save(plan / f"{k}.npy", v)
    (plan / "meta.json").write_text(json.dumps({"format": 1, "blend_md5": entry.blend_md5, "seq_length": SEQ,
                                                "from_ckpt": PHASE, "to_ckpt": TRAIN_ITERS}))
    with_plan, _ = replay(blend, fdv.plan_dirs([str(tmp_path / "plan")]))
    assert unused in with_plan[0]
    for ds, docs in per_sample[victim].items():
        assert not (docs & with_plan[ds]), "the replaced sample's own documents are no longer consumed"
    rest = {ds: got[ds] - per_sample[victim].get(ds, set()) for ds in got}
    for ds in got:
        assert with_plan[ds] - ({unused} if ds == 0 else set()) == rest[ds]


def test_views_keep_exactly_the_unconsumed_training_documents(blend):
    phase = dict(blend["phase"])
    phase["out_root"] = str(blend["root"] / f"fresh_{int(blend['add_bos'])}" / "s3")
    args = ["--data-cache-path", blend["cache"], "--plans",
            "--phase", ",".join(f"{k}={v}" for k, v in phase.items())]
    assert fdv.main(args) == 0
    got, entry = replay(blend)
    for ds, prefix in enumerate(entry.prefixes):
        src = Index(prefix + ".idx")
        out = os.path.join(phase["out_root"], os.path.relpath(prefix, phase["view_root"]))
        view = Index(out + ".idx")
        n = src.seq_count
        n_train = int(round(0.9 * n))                        # --split 90,10,0 by sequence (one per document here)
        kept = sorted(set(range(n_train)) - got[ds])
        assert np.array_equal(np.asarray(view.pointers), np.asarray(src.pointers)[kept])
        assert np.array_equal(np.asarray(view.lengths), np.asarray(src.lengths)[kept])
        assert os.path.samefile(out + ".bin", prefix + ".bin")    # hard link, no copy
        meta = json.load(open(out + ".fresh.json"))
        assert meta["consumed"] == len(got[ds]) and meta["held_out"] == n - n_train and meta["kept"] == len(kept)
    rep = (Path(phase["out_root"]) / "fresh_report.tsv").read_text().splitlines()
    assert len(rep) == 1 + len(entry.prefixes)
    # rerun: shards already written are skipped (resumable)
    assert fdv.main(args) == 0
    # long-document views: only documents >= min tokens
    assert fdv.main(args + ["--min-doc-tokens", "40", "--out-suffix=-long"]) == 0
    prefix = entry.prefixes[1]
    view = Index(os.path.join(phase["out_root"] + "-long", os.path.relpath(prefix, phase["view_root"])) + ".idx")
    assert len(view.lengths) and (np.asarray(view.lengths) >= 40).all()


def test_main_preset_up_to_the_decay_start():
    """--preset main --consumed-to N: phase 2 consumed to N, the plan windows that start below N, optional out tag."""
    d = fdv.main_preset(125000, "-125000")
    p1, p2 = d["phases"]
    assert p2["consumed_to"] == 125000 and p1["consumed_to"] == 23691
    assert [p.rsplit("_g", 1)[1] for p in d["plans"]] == ["51000", "61000", "71000", "81000", "91000", "101000",
                                                         "111000", "121000"]
    assert p2["out_root"].endswith("/v8ml-fresh-125000/s3") and p1["out_root"].endswith("/v8ml-fresh-125000/s1")
    assert fdv.PRESETS["main_111899"]["phases"][1]["consumed_to"] == 111899      # the preset itself is unchanged
