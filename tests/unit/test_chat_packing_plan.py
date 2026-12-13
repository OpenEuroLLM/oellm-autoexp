"""Chat-aware packing plans for the single-phase anneal (scripts/posttrain/anneal/build_chat_packing_plan.py,
docs/nucleus_hybrid_posttraining/anneal_packing.md) on a tiny real Megatron blend: two text datasets (one
single-epoch = the filler source, one multi-epoch) + two masked chat datasets (.lossmask sidecars, multi-turn,
a few conversations longer than a sequence).

Checked: no conversation is cut (every chat segment starts at its BOS and is whole or ends after a complete
assistant turn), every conversation start of the phase is placed exactly once, text samples are untouched,
no padding, the filler comes only from undrawn samples of single-epoch text datasets, per-dataset chat tokens
are conserved, the build is deterministic and chunked == one shot, and Megatron's PackingPlanDataset serves
exactly the plan (tokens, cu_seqlens, loss weights = the sidecar's for the whole conversation, per-token
dataset ids) -- more loss tokens than without the plan, never fewer per chat slot set.

Needs torch + the Megatron submodule (CPU only), e.g. ~/.miniconda3/envs/oellm/bin/python -m pytest.
"""

from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "submodules", "Megatron-LM"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "korbi", "cross_doc_seqs"))
sys.path.insert(0, os.path.join(ROOT, "scripts", "posttrain", "anneal"))

pytest.importorskip("megatron.core.datasets.gpt_dataset")
from megatron.core.datasets.blended_megatron_dataset_builder import BlendedMegatronDatasetBuilder  # noqa: E402
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig  # noqa: E402
from megatron.core.datasets.indexed_dataset import DType, IndexedDatasetBuilder  # noqa: E402
from megatron.core.datasets.loss_mask_sidecar import LossMaskWriter  # noqa: E402
from megatron.core.datasets.packing_plan import PackingPlanDataset, wrap_with_packing_plans  # noqa: E402
from megatron.core.datasets.utils import compile_helpers  # noqa: E402

import build_chat_packing_plan as bcp  # noqa: E402
from cds_data import BlendStream, SamplerGeometry, StepSampler, find_cache_entry, read_blend  # noqa: E402

BOS, EOD, VOCAB = 1, 2, 5000
SEQ, GBS, PHASE, TRAIN_ITERS, REF_DP = 64, 16, 10, 40, 8
C = SEQ + 1


class _Tok:
    bos, eod, pad, vocab_size = BOS, EOD, 0, VOCAB
    unique_identifiers = {"class": "stub"}


def _conversation(rng, long=False, no_turn=False):
    """tokens + levels of a multi-turn chat document: (prompt 0s, answer 1s) x turns, EOD (level 1)."""
    toks, lev = [], []
    turns = int(rng.integers(3, 6)) if long else int(rng.integers(1, 4))
    for t in range(turns):
        p = int(rng.integers(3, 25 if long else 12))
        a = int(rng.integers(2, 15 if long else 8))
        if no_turn:
            p, a = 80, 0
        toks += list(rng.integers(3, VOCAB, p))
        lev += [0] * p
        toks += list(rng.integers(3, VOCAB, a))
        lev += [1] * a
    toks.append(EOD)
    lev.append(0 if no_turn else 1)
    return toks, lev


@pytest.fixture(scope="module")
def blend(tmp_path_factory):
    compile_helpers()
    d = tmp_path_factory.mktemp("chatpack")
    rng = np.random.default_rng(0)
    prefixes = []
    # ds0: big single-epoch text (the filler source), ds1: small text (several epochs), ds2/ds3: masked chat
    for i, (kind, ndoc) in enumerate([("text", 2500), ("text", 40), ("chat", 400), ("chat", 300)]):
        prefix = str(d / f"{kind}{i}")
        b = IndexedDatasetBuilder(prefix + ".bin", dtype=DType.optimal_dtype(VOCAB))
        w = LossMaskWriter(prefix) if kind == "chat" else None
        for j in range(ndoc):
            if kind == "text":
                n = int(rng.integers(2, 120))
                doc = list(rng.integers(3, VOCAB, n - 1)) + [EOD]
            else:
                doc, lev = _conversation(rng, long=(j % 37 == 5), no_turn=(i == 3 and j % 20 == 11))
                w.add_document(lev)
            b.add_document(np.array(doc), [len(doc)])
        b.finalize(prefix + ".idx")
        if w is not None:
            w.finalize()
        prefixes.append(prefix)
    weights = [0.45, 0.15, 0.25, 0.15]
    mix = d / "mix.txt"
    mix.write_text("\n".join(f"{w} {p}" for w, p in zip(weights, prefixes)) + "\n")
    config = GPTDatasetConfig(
        random_seed=1234, sequence_length=SEQ, blend=(prefixes, weights), split="98,2,0",
        tokenizer=_Tok(), reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
        create_attention_mask=False, inter_document_masking=True, add_bos=True, loss_mask_sidecar=True,
        path_to_cache=str(d / "cache"))
    n_train = (TRAIN_ITERS - PHASE) * GBS
    train, _, _ = BlendedMegatronDatasetBuilder(GPTDataset, [n_train, 8, 8], lambda: True, config).build()
    return dict(dir=d, mix=str(mix), prefixes=prefixes, cache=str(d / "cache"), train=train)


def _build(blend, out, *extra):
    argv = ["--data-args-path", blend["mix"], "--data-cache-path", blend["cache"], "--seq-length", str(SEQ),
            "--global-batch-size", str(GBS), "--train-iters", str(TRAIN_ITERS), "--phase-start", str(PHASE),
            "--ref-dp", str(REF_DP), "--ref-mbs", "1", "--out", str(out), "--window", "7", "--lookahead", "6",
            *extra]
    return bcp.main(argv)


def _load(out):
    plans = sorted(p for p in glob.glob(os.path.join(str(out), "ck*_*")) if ".tmp" not in p)
    z = [{k: np.load(os.path.join(p, k + ".npy")) for k in
          ("slot_bidx", "slot_seq", "seq_ptr", "seg_ds", "seg_doc", "seg_off", "seg_len")} for p in plans]
    stats = [json.load(open(os.path.join(p, "stats.json"))) for p in plans]
    return plans, z, stats


@pytest.fixture(scope="module")
def built(blend, tmp_path_factory):
    out = tmp_path_factory.mktemp("plan")
    assert _build(blend, out) == 0
    return out


def _replay(blend):
    _, prefixes = read_blend(blend["mix"])
    entry = find_cache_entry(blend["cache"], prefixes, SEQ)
    geo = SamplerGeometry(total_samples=entry.size, global_batch_size=GBS, phase_start=PHASE, ref_dp=REF_DP,
                          ref_mbs=1)
    return entry, StepSampler(geo), BlendStream(entry)


def test_turn_cut():
    w = np.array([0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1], np.float32)
    assert bcp.turn_cut(w, 11) == 11
    assert bcp.turn_cut(w, 10) == 9
    assert bcp.turn_cut(w, 8) == 4  # inside the second answer: back to the end of the first
    assert bcp.turn_cut(w, 3) == 0
    assert bcp.turn_cut(np.zeros(5, np.float32), 5) == 0


def test_plan_replaces_exactly_the_chat_slots(blend, built):
    entry, sampler, stream = _replay(blend)
    chat = np.array([bcp.has_sidecar(p) for p in entry.prefixes])
    want = []
    for ck in range(PHASE, TRAIN_ITERS):
        b = sampler.step_after(ck)
        want += b[chat[np.asarray(stream.dataset_index[b])]].tolist()
    _, z, _ = _load(built)
    got = np.concatenate([x["slot_bidx"] for x in z])
    assert sorted(got.tolist()) == sorted(want) and len(set(got.tolist())) == len(got)


def test_no_conversation_cut_and_every_start_placed_once(blend, built):
    entry, sampler, stream = _replay(blend)
    chat = [d for d, p in enumerate(entry.prefixes) if bcp.has_sidecar(p)]
    lens = {d: stream.tokens[d].lengths for d in chat}
    side = {d: bcp.Sidecar(entry.prefixes[d], stream.tokens[d]) for d in chat}
    starts = {}  # (ds, doc) -> occurrences started in the phase
    for ck in range(PHASE, TRAIN_ITERS):
        for b in sampler.step_after(ck).tolist():
            ds, pieces = stream.pieces(b)
            if ds in chat:
                for doc, off, _ in pieces:
                    if off == 0:
                        starts[(ds, doc)] = starts.get((ds, doc), 0) + 1
    _, z, stats = _load(built)
    placed = {}
    truncated = 0
    for x in z:
        assert (np.add.reduceat(x["seg_len"].astype(np.int64), x["seq_ptr"][:-1]) == C).all()  # no padding
        for ds, doc, off, n in zip(x["seg_ds"].tolist(), x["seg_doc"].tolist(), x["seg_off"].tolist(),
                                   x["seg_len"].tolist()):
            if ds not in chat:
                continue
            assert off == 0, "a chat segment must start at its BOS"
            full = int(lens[ds][doc]) + 1
            if n != full:  # truncated: only at the end of a complete assistant turn
                w = np.r_[0.0, side[ds].doc_weights(doc)]
                assert full > C and w[n - 1] > 0 and w[n] == 0
                truncated += 1
            placed[(ds, doc)] = placed.get((ds, doc), 0) + 1
    tot = {k: sum(s[k] for s in stats) for k in ("convs_arrived", "convs_placed", "convs_dropped_long",
                                                  "convs_truncated", "chat_slots")}
    left = stats[-1]["convs_left_at_end"]
    assert tot["convs_arrived"] == sum(starts.values())
    assert tot["convs_placed"] + tot["convs_dropped_long"] + left == tot["convs_arrived"]
    assert tot["convs_truncated"] == truncated > 0 and tot["convs_dropped_long"] >= 1  # the no-turn one
    for k, n in placed.items():
        assert n <= starts[k]
    assert sum(placed.values()) == tot["convs_placed"]


def test_filler_only_undrawn_single_epoch_text(blend, built):
    entry, _, stream = _replay(blend)
    counts = np.bincount(np.asarray(stream.dataset_index), minlength=4)
    _, z, stats = _load(built)
    filler = sum(s["filler_tokens"] for s in stats)
    assert 0 < filler
    fill = set()
    for x in z:
        for ds, doc in zip(x["seg_ds"].tolist(), x["seg_doc"].tolist()):
            assert ds != 1, "multi-epoch text dataset used as filler"
            if ds == 0:
                fill.add(doc)
    # the filler documents are those of ds0's undrawn samples
    undrawn = set()
    for dsi in range(int(counts[0]), int(counts[0]) + 200):
        undrawn |= {doc for doc, _, _ in stream.dataset_pieces(0, dsi)}
    assert fill <= undrawn


def test_chat_tokens_conserved_per_dataset(built):
    _, _, stats = _load(built)
    tot = {}
    for s in stats:
        tot = bcp.merge_stats(tot, {k: s[k] for k in ("conv_tokens_arrived", "conv_tokens_placed",
                                                      "tokens_truncated", "tokens_dropped_long")})
    assert tot["conv_tokens_placed"] + tot["tokens_truncated"] + tot["tokens_dropped_long"] + \
        stats[-1]["tokens_left_at_end"] == tot["conv_tokens_arrived"]
    # whole conversations by their start ~ the chat samples' own tokens (start ownership moves continuations)
    owned = sum(sum(s["per_ds_owned_tokens"].values()) for s in stats)
    assert abs(tot["conv_tokens_arrived"] - owned) / owned < 0.1
    placed = bcp.merge_stats({}, {"p": {}})["p"]
    for s in stats:
        placed = bcp.merge_stats({"p": placed}, {"p": s["per_ds_placed_tokens"]})["p"]
    assert sum(placed.values()) == tot["conv_tokens_placed"] and set(placed) == {"2", "3"}


def test_deterministic_and_chunked_equals_one_shot(blend, built, tmp_path):
    assert _build(blend, tmp_path / "again") == 0
    rc = _build(blend, tmp_path / "chunked", "--max-cpu-s", "0")
    n = 1
    while rc == 3:
        rc = _build(blend, tmp_path / "chunked", "--max-cpu-s", "0")
        n += 1
    assert rc == 0 and n > 2
    _, ref, _ = _load(built)
    for other in ("again", "chunked"):
        _, z, _ = _load(tmp_path / other)
        assert len(z) == len(ref)
        for a, b in zip(ref, z):
            assert all(np.array_equal(a[k], b[k]) for k in a)


def test_megatron_serves_the_plan(blend, built):
    entry, _, stream = _replay(blend)
    plans, z, _ = _load(built)
    train = blend["train"]
    meta = json.load(open(os.path.join(plans[0], "meta.json")))
    g = meta["geometry"]
    from types import SimpleNamespace

    args = SimpleNamespace(packing_plan_path=[str(built)], packing_plan_boundaries="doc", packing_plan_at_end="exit",
                           global_batch_size=g["global_batch_size"], data_sampler_reference_dp_size=g["ref_dp"],
                           data_sampler_reference_micro_batch_size=g["ref_mbs"],
                           data_sampler_reference_global_batch_size=None, train_iters=TRAIN_ITERS,
                           phase_transition_iterations=[PHASE], iteration=PHASE)
    ds = wrap_with_packing_plans(train, args)
    assert isinstance(ds, PackingPlanDataset) and args.packing_plan_end_iteration == TRAIN_ITERS
    chat = [d for d, p in enumerate(entry.prefixes) if bcp.has_sidecar(p)]
    side = {d: bcp.Sidecar(entry.prefixes[d], stream.tokens[d]) for d in chat}
    loss_plan = loss_orig = 0.0
    for x in z:
        for slot, b in enumerate(x["slot_bidx"].tolist()):
            s = int(x["slot_seq"][slot])
            lo, hi = int(x["seq_ptr"][s]), int(x["seq_ptr"][s + 1])
            segs = list(zip(x["seg_ds"][lo:hi].tolist(), x["seg_doc"][lo:hi].tolist(), x["seg_off"][lo:hi].tolist(),
                            x["seg_len"][lo:hi].tolist()))
            text = np.concatenate([stream.read(d, c, o, n, BOS) for d, c, o, n in segs])
            got = ds[b]
            assert np.array_equal(got["tokens"].numpy(), text[:-1]) and np.array_equal(got["labels"].numpy(), text[1:])
            # weights: whole conversations carry their sidecar weights, text 1
            w = np.concatenate([np.r_[0.0, side[d].doc_weights(c)][:n] if d in chat else np.ones(n)
                                for d, c, o, n in segs])
            np.testing.assert_allclose(got["loss_mask"].numpy(), w[1:])
            tid = np.repeat([d for d, _, _, _ in segs], [n for _, _, _, n in segs])[1:]
            assert got["token_dataset_id"].tolist() == tid.tolist()
            cu = got["cu_seqlens"].numpy()
            parts = np.array([n for *_, n in segs])
            parts[-1] -= 1
            parts = parts[parts > 0]
            assert cu[: len(parts) + 1].tolist() == np.r_[0, np.cumsum(parts)].tolist()
            loss_plan += float((got["loss_mask"].numpy() * np.isin(tid, chat)).sum())
            loss_orig += float(train[b]["loss_mask"].numpy().sum())
    # an unplanned (text) sample is served unchanged (+ its dataset id per token)
    planned = set(np.concatenate([x["slot_bidx"] for x in z]).tolist())
    other = next(i for i in range(len(train)) if i not in planned)
    ref, got = train[other], ds[other]
    assert all(np.array_equal(np.asarray(got[k]), np.asarray(ref[k])) for k in ref)
    assert got["token_dataset_id"].tolist() == [int(ref["dataset_id"])] * SEQ
    assert loss_plan > loss_orig


def test_check_script_passes(blend, built, capsys):
    import check_chat_packing_plan as ccp

    rc = ccp.main(["--plan", str(built), "--data-args-path", blend["mix"], "--data-cache-path", blend["cache"],
                   "--bos-id", str(BOS), "--eod-id", str(EOD), "--vocab-size", str(VOCAB), "--samples", "40"])
    out = capsys.readouterr().out
    assert rc == 0 and "CHECK_CHAT_PACKING_PLAN PASS" in out, out


# ------------------------------------------------------------------------- related-document groups
@pytest.fixture(scope="module")
def blend_g(tmp_path_factory):
    """The same layout + related-document groups on chat dataset 2: groups of 3 conversations (docs 0..149), and
    groups of 8 longer ones (docs 150..197, together > a sequence: split at conversation boundaries)."""
    compile_helpers()
    d = tmp_path_factory.mktemp("chatpack_g")
    rng = np.random.default_rng(1)
    prefixes = []
    for i, (kind, ndoc) in enumerate([("text", 2500), ("text", 40), ("chat", 400), ("chat", 300)]):
        prefix = str(d / f"{kind}{i}")
        b = IndexedDatasetBuilder(prefix + ".bin", dtype=DType.optimal_dtype(VOCAB))
        w = LossMaskWriter(prefix) if kind == "chat" else None
        for j in range(ndoc):
            if kind == "text":
                n = int(rng.integers(2, 120))
                doc = list(rng.integers(3, VOCAB, n - 1)) + [EOD]
            else:
                doc, lev = _conversation(rng, long=(j % 37 == 5))
                w.add_document(lev)
            b.add_document(np.array(doc), [len(doc)])
        b.finalize(prefix + ".idx")
        if w is not None:
            w.finalize()
        prefixes.append(prefix)
    gids = [f"g{j // 3}" if j < 150 else (f"big{j // 8}" if j < 198 else None) for j in range(400)]
    assert bcp.write_doc_groups(prefixes[2], gids) == 198
    weights = [0.45, 0.15, 0.25, 0.15]
    mix = d / "mix.txt"
    mix.write_text("\n".join(f"{w} {p}" for w, p in zip(weights, prefixes)) + "\n")
    config = GPTDatasetConfig(
        random_seed=1234, sequence_length=SEQ, blend=(prefixes, weights), split="98,2,0",
        tokenizer=_Tok(), reset_position_ids=False, reset_attention_mask=False, eod_mask_loss=False,
        create_attention_mask=False, inter_document_masking=True, add_bos=True, loss_mask_sidecar=True,
        path_to_cache=str(d / "cache"))
    n_train = (TRAIN_ITERS - PHASE) * GBS
    train, _, _ = BlendedMegatronDatasetBuilder(GPTDataset, [n_train, 8, 8], lambda: True, config).build()
    out = d / "plan"
    assert _build(dict(mix=str(mix), cache=str(d / "cache")), out) == 0
    return dict(dir=d, mix=str(mix), prefixes=prefixes, cache=str(d / "cache"), train=train, gids=gids, plan=out)


def test_groups_packed_adjacent_with_one_attention_segment(blend_g):
    _, z, stats = _load(blend_g["plan"])
    gids = blend_g["gids"]
    split_hi = int(round(0.98 * 400))
    placed = {}
    seen_units = 0
    for p in sorted(glob.glob(os.path.join(str(blend_g["plan"]), "ck*_*"))):
        grp = np.load(os.path.join(p, "seg_group.npy"))
        x = {k: np.load(os.path.join(p, k + ".npy")) for k in ("seq_ptr", "seg_ds", "seg_doc", "seg_len")}
        for s in range(len(x["seq_ptr"]) - 1):
            lo, hi = int(x["seq_ptr"][s]), int(x["seq_ptr"][s + 1])
            runs = {}
            for j in range(lo, hi):
                runs.setdefault(int(grp[j]), []).append(j)
            for members in runs.values():
                assert members == list(range(members[0], members[-1] + 1)), "a unit's segments are adjacent"
                ds = x["seg_ds"][members].tolist()
                docs = x["seg_doc"][members].tolist()
                if len(members) > 1:
                    seen_units += 1
                    assert set(ds) == {2} and len({gids[c] for c in docs}) == 1 and None not in {gids[c] for c in docs}
                    assert docs == sorted(docs), "group members in document order"
                    assert int(x["seg_len"][members].sum()) <= C
                for d, c in zip(ds, docs):
                    if d == 2 and gids[c] is not None:
                        assert c < split_hi, "a member outside the training split was pulled in"
                        placed[c] = placed.get(c, 0) + 1
    assert seen_units > 10
    tot = {k: sum(s[k] for s in stats) for k in ("groups_arrived", "group_members_pulled", "group_members_skipped",
                                                  "group_chunks")}
    assert tot["groups_arrived"] > 0 and tot["group_chunks"] > tot["groups_arrived"]  # the big groups were split
    # a member pulled early with its group is skipped at its own start (once per occurrence)
    assert 0 < tot["group_members_skipped"] <= tot["group_members_pulled"]
    assert sum(placed.values()) <= tot["groups_arrived"] * 8


def test_groups_served_by_megatron_in_group_mode(blend_g):
    from types import SimpleNamespace

    plans, z, _ = _load(blend_g["plan"])
    meta = json.load(open(os.path.join(plans[0], "meta.json")))
    assert meta["boundaries"] == "group" and meta["grouped_datasets"] == [2]
    args = SimpleNamespace(packing_plan_path=[str(blend_g["plan"])], packing_plan_boundaries="group",
                           packing_plan_at_end="exit", global_batch_size=GBS, data_sampler_reference_dp_size=REF_DP,
                           data_sampler_reference_micro_batch_size=1, data_sampler_reference_global_batch_size=None,
                           train_iters=TRAIN_ITERS, phase_transition_iterations=[PHASE], iteration=PHASE)
    ds = wrap_with_packing_plans(blend_g["train"], args)
    checked = 0
    for p, x in zip(plans, z):
        grp = np.load(os.path.join(p, "seg_group.npy"))
        for slot, b in enumerate(x["slot_bidx"].tolist()):
            s = int(x["slot_seq"][slot])
            lo, hi = int(x["seq_ptr"][s]), int(x["seq_ptr"][s + 1])
            g = grp[lo:hi]
            if len(set(g.tolist())) == hi - lo:
                continue  # no group in this sequence
            ln = x["seg_len"][lo:hi].astype(np.int64)
            parts = np.add.reduceat(ln, np.nonzero(np.r_[True, g[1:] != g[:-1]])[0])
            parts[-1] -= 1
            parts = parts[parts > 0]
            cu = ds[b]["cu_seqlens"].numpy()
            assert cu[: len(parts) + 1].tolist() == np.r_[0, np.cumsum(parts)].tolist()
            assert len(parts) < hi - lo
            checked += 1
    assert checked > 5


def test_text_stream_skips_chat_slots(blend, tmp_path):
    """extract_doc_stream --skip-chat: the text-plan pipeline sees only the text samples (disjoint from the chat
    plan's), so both plan sets can be loaded together."""
    import extract_doc_stream
    from cds_data import load_stream

    def run(out, *extra):
        old = sys.argv
        sys.argv = ["x", "--data-args-path", blend["mix"], "--data-cache-path", blend["cache"], "--seq-length",
                    str(SEQ), "--global-batch-size", str(GBS), "--train-iters", str(TRAIN_ITERS), "--phase-start",
                    str(PHASE), "--ref-dp", str(REF_DP), "--ref-mbs", "1", "--from-ckpt", "12", "--steps", "4",
                    "--chunk", "4", "--out", str(out), *extra]
        try:
            extract_doc_stream.main()
        finally:
            sys.argv = old
        name = os.listdir(os.path.join(str(out), "stream"))[0]
        return load_stream(os.path.join(str(out), "stream", name))[0]

    full = run(tmp_path / "full")
    text = run(tmp_path / "text", "--skip-chat")
    entry, _, stream = _replay(blend)
    chat = np.array([bcp.has_sidecar(p) for p in entry.prefixes])
    keep = ~chat[np.asarray(stream.dataset_index[np.asarray(full["slot_bidx"])])]
    assert 0 < keep.sum() < len(keep)
    assert np.array_equal(np.asarray(text["slot_bidx"]), np.asarray(full["slot_bidx"])[keep])


def test_check_script_passes_with_groups(blend_g, capsys):
    import check_chat_packing_plan as ccp

    rc = ccp.main(["--plan", str(blend_g["plan"]), "--data-args-path", blend_g["mix"], "--data-cache-path",
                   blend_g["cache"], "--bos-id", str(BOS), "--eod-id", str(EOD), "--vocab-size", str(VOCAB),
                   "--samples", "40", "--boundaries", "group"])
    out = capsys.readouterr().out
    assert rc == 0 and "CHECK_CHAT_PACKING_PLAN PASS" in out and "joined to the previous one" in out, out
