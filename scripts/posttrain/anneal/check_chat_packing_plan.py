#!/usr/bin/env python3
"""Check chat-aware packing plans (build_chat_packing_plan.py) against the run's real datasets, through Megatron
(docs/nucleus_hybrid_posttraining/anneal_packing.md §4):

    check_chat_packing_plan.py --plan <plan dir> --data-args-path <mix> --data-cache-path <cache> \\
        --tokenizer <training tokenizer> [--samples 64]

1. wrap_with_packing_plans with the plans' geometry: blend hash, geometry, contiguous coverage of the phase.
2. Per window: the plan's slots are exactly the window's chat samples (sampler replay); every sequence is
   seq + 1 tokens (no padding); every chat segment starts at its conversation's BOS and is the whole conversation
   or ends after a complete assistant turn (only conversations longer than a sequence).
3. Random planned samples (--samples per window) served by PackingPlanDataset == the plan's segments read from the
   .bin (tokens, labels, cu_seqlens), loss_mask == the sidecar weights of the whole conversations (text 1),
   token_dataset_id == the segments' datasets; random text samples == the BlendedDataset's (+ their dataset id).
4. Loss tokens on the sampled chat slots: plan vs plain packing (the same slots without the plan).
Prints "ok ..." / "FAIL ..." lines and CHECK_CHAT_PACKING_PLAN PASS / FAIL.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "korbi", "cross_doc_seqs"))
sys.path.insert(0, HERE)
import build_chat_packing_plan as bcp  # noqa: E402
from cds_data import BlendStream, SamplerGeometry, StepSampler, find_cache_entry, read_blend  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--data-args-path", required=True)
    ap.add_argument("--data-cache-path", required=True)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--bos-id", type=int, default=None)
    ap.add_argument("--eod-id", type=int, default=None)
    ap.add_argument("--vocab-size", type=int, default=262144)
    ap.add_argument("--samples", type=int, default=64, help="planned samples served through Megatron per window")
    ap.add_argument("--boundaries", choices=("doc", "group"), default="group",
                    help="--packing-plan-boundaries of the run (group: related-document groups share a segment)")
    a = ap.parse_args(argv)

    from cds_megatron import MegatronBlend
    from megatron.core.datasets.packing_plan import PackingPlanDataset, wrap_with_packing_plans

    bos, eod, vocab = a.bos_id, a.eod_id, a.vocab_size
    if a.tokenizer:
        from transformers import AutoTokenizer

        hf = AutoTokenizer.from_pretrained(a.tokenizer)
        bos, eod, vocab = hf.bos_token_id, hf.eos_token_id, len(hf)
    fails = []

    def check(ok, what):
        print(("ok   " if ok else "FAIL ") + what, flush=True)
        if not ok:
            fails.append(what)

    plans = sorted(p for p in glob.glob(os.path.join(a.plan, "ck*_*")) if ".tmp" not in os.path.basename(p))
    assert plans, f"no plan directories in {a.plan}"
    metas = [json.load(open(os.path.join(p, "meta.json"))) for p in plans]
    seq = metas[0]["seq_length"]
    C = seq + 1
    g = metas[0]["geometry"]
    _, prefixes = read_blend(a.data_args_path)
    entry = find_cache_entry(a.data_cache_path, prefixes, seq, blend_md5=metas[0]["blend_md5"])
    blended = MegatronBlend(entry, bos, eod, vocab).blended(a.data_args_path)
    from megatron.core.datasets.gpt_dataset import _open_loss_weights

    for d in range(len(prefixes)):  # the anneal reads the sidecars (--dataloader-loss-mask-sidecar)
        gpt = blended.datasets[d]
        if bcp.has_sidecar(prefixes[d]) and getattr(gpt, "_loss_weights", None) is None:
            gpt._loss_weights = _open_loss_weights(prefixes[d], gpt.dataset, gpt._bos)
    phases = [g["phase_start"]] + ([g["next_phase"]] if g.get("next_phase") else [])
    start = min(m["from_ckpt"] for m in metas)
    args = SimpleNamespace(
        packing_plan_path=[a.plan], packing_plan_boundaries=a.boundaries, packing_plan_at_end="exit",
        global_batch_size=g["global_batch_size"], data_sampler_reference_dp_size=g["ref_dp"],
        data_sampler_reference_micro_batch_size=g["ref_mbs"], data_sampler_reference_global_batch_size=g["ref_gbs"],
        train_iters=g["train_iters"], phase_transition_iterations=phases, iteration=start)
    ds = wrap_with_packing_plans(blended, args)
    end = max(m["to_ckpt"] for m in metas)
    check(isinstance(ds, PackingPlanDataset) and ds.token_dataset_ids, "wrap_with_packing_plans: plans + token ids")
    check(args.packing_plan_end_iteration == end, f"plans cover {start}..{end} contiguously")

    geo = SamplerGeometry(total_samples=entry.size, global_batch_size=g["global_batch_size"],
                          phase_start=g["phase_start"], ref_dp=g["ref_dp"], ref_mbs=g["ref_mbs"], ref_gbs=g["ref_gbs"])
    sampler, stream = StepSampler(geo), BlendStream(entry)
    chat = np.array([bcp.has_sidecar(p) for p in prefixes])
    chat_ids = np.nonzero(chat)[0]
    side = {int(d): bcp.Sidecar(prefixes[d], stream.tokens[d]) for d in chat_ids}
    rng = np.random.default_rng(0)
    loss_plan = loss_plain = 0.0
    n_served = 0
    for p, m in zip(plans, metas):
        name = os.path.basename(p)
        z = {k: np.load(os.path.join(p, k + ".npy")) for k in
             ("slot_bidx", "slot_seq", "seq_ptr", "seg_ds", "seg_doc", "seg_off", "seg_len", "seg_group")}
        n_joined = int((np.diff(z["seg_group"]) == 0).sum())
        if n_joined:
            print(f"     {name}: {n_joined} conversations joined to the previous one (related-document groups)")
        want = []
        for ck in range(m["from_ckpt"], m["to_ckpt"]):
            b = sampler.step_after(ck)
            want.append(b[chat[np.asarray(stream.dataset_index[b])]])
        want = np.sort(np.concatenate(want))
        check(np.array_equal(want, z["slot_bidx"]), f"{name}: plan slots == the window's {len(want)} chat samples")
        lens = np.add.reduceat(z["seg_len"].astype(np.int64), z["seq_ptr"][:-1])
        check(bool((lens == C).all()) and sorted(z["slot_seq"].tolist()) == list(range(len(lens))),
              f"{name}: {len(lens)} sequences of {C} tokens, each used once (no padding)")
        is_c = chat[z["seg_ds"]]
        ok = bool((z["seg_off"][is_c] == 0).all())
        bad = 0
        for d, doc, n in zip(z["seg_ds"][is_c].tolist(), z["seg_doc"][is_c].tolist(), z["seg_len"][is_c].tolist()):
            full = int(stream.tokens[d].lengths[doc]) + stream.bos
            if n != full:
                w = np.r_[np.zeros(stream.bos, np.float32), side[d].doc_weights(doc)]
                bad += not (full > C and w[n - 1] > 0 and w[n] == 0)
        check(ok and bad == 0, f"{name}: {int(is_c.sum())} chat segments start at their BOS, whole or cut after a turn")
        for slot in rng.choice(len(z["slot_bidx"]), size=min(a.samples, len(z["slot_bidx"])), replace=False):
            b = int(z["slot_bidx"][slot])
            s = int(z["slot_seq"][slot])
            lo, hi = int(z["seq_ptr"][s]), int(z["seq_ptr"][s + 1])
            segs = list(zip(z["seg_ds"][lo:hi].tolist(), z["seg_doc"][lo:hi].tolist(), z["seg_off"][lo:hi].tolist(),
                            z["seg_len"][lo:hi].tolist()))
            text = np.concatenate([stream.read(d, c, o, n, bos) for d, c, o, n in segs]).astype(np.int64)
            got = ds[b]
            good = np.array_equal(got["tokens"].numpy(), text[:-1]) and np.array_equal(got["labels"].numpy(), text[1:])
            w = np.concatenate([np.r_[np.zeros(stream.bos, np.float32), side[d].doc_weights(c)][:n] if chat[d]
                                else np.ones(n, np.float32) for d, c, o, n in segs])
            good &= bool(np.allclose(got["loss_mask"].numpy(), w[1:]))
            tid = np.repeat([x[0] for x in segs], [x[3] for x in segs])[1:]
            good &= got["token_dataset_id"].tolist() == tid.tolist()
            parts = np.array([x[3] for x in segs], np.int64)
            if a.boundaries == "group":
                sg = z["seg_group"][lo:hi]
                parts = np.add.reduceat(parts, np.nonzero(np.r_[True, sg[1:] != sg[:-1]])[0])
            parts[-1] -= 1
            parts = parts[parts > 0]
            cu = got["cu_seqlens"].numpy()
            good &= cu[: len(parts) + 1].tolist() == np.r_[0, np.cumsum(parts)].tolist()
            if not good:
                check(False, f"{name}: sample {b} served != plan")
            loss_plan += float((got["loss_mask"].numpy() * chat[tid]).sum())
            loss_plain += float(blended[b]["loss_mask"].numpy().sum())
            n_served += 1
    planned = set(np.concatenate([np.load(os.path.join(p, "slot_bidx.npy")) for p in plans]).tolist())
    first = (start - g["phase_start"]) * g["global_batch_size"]
    others = []
    for ck in range(start, min(end, start + 4)):
        others += [int(i) for i in sampler.step_after(ck) if int(i) not in planned]
    same = all(all(np.array_equal(np.asarray(ds[i][k]), np.asarray(blended[i][k])) for k in blended[i])
               for i in others[: a.samples])
    check(same and bool(others), f"{min(len(others), a.samples)} text samples served unchanged (from sample {first})")
    check(n_served > 0 and not [f for f in fails if "served" in f],
          f"{n_served} planned samples served == the plan (tokens, labels, cu_seqlens, weights, token ids)")
    print(f"loss tokens on {n_served} sampled chat slots: plain packing {loss_plain:.0f}, plan {loss_plan:.0f} "
          f"({(loss_plan / max(loss_plain, 1) - 1):+.1%})", flush=True)
    check(loss_plan >= loss_plain, "the plan serves at least as many chat loss tokens as plain packing")
    print(f"check_chat_packing_plan: {len(fails)} failures over {len(plans)} plans", flush=True)
    print("CHECK_CHAT_PACKING_PLAN " + ("FAIL" if fails else "PASS"), flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
