"""Checks against a tiny random HF Llama on CPU: the packed RiM forward equals separate forward passes per
readout, LoRA / special-token training touches only the intended parameters, Coconut and decoding are padding
invariant, and train.py runs end to end (with resume) for every method."""

import json

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from oellm_autoexp.latent.coconut import coconut_loss, run_head_and_thoughts
from oellm_autoexp.latent.data import PieceTokenizer, Problem
from oellm_autoexp.latent.decode import Request, generate, stop_token_ids
from oellm_autoexp.latent.layout import Special, coconut_sample, collate, rim_sample
from oellm_autoexp.latent.model import LatentLM

from .conftest import QUESTIONS


@pytest.fixture(scope="module")
def setup(tiny_dir):
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(tiny_dir)
    base = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32, attn_implementation="sdpa")
    model = LatentLM(base, num_new=5, lora_r=4, lora_alpha=8, lora_dropout=0.0)
    for lo in model.loras:  # non-trivial adapters
        torch.nn.init.normal_(lo.lora_b, std=0.05)
    model.eval()
    sp = Special.from_vocab(model.vocab)
    pcs = PieceTokenizer(tok)([Problem(q, a, s) for q, s, a in QUESTIONS])
    return tok, model, sp, pcs


def _causal_logits(model, ids, pos=None):
    ids = torch.tensor([ids])
    pos = torch.arange(ids.shape[1])[None] if pos is None else torch.tensor([pos])
    h, _ = model.hidden(model.embed(ids), position_ids=pos)
    return model.logits(h)[0]


@pytest.mark.parametrize("stage", [1, 2])
def test_packed_rim_equals_separate_passes(setup, stage):
    tok, model, sp, pcs = setup
    samples = [rim_sample(pc, sp, stage, progress=0.0, num_blocks=3) for pc in pcs]
    b = collate(samples, tok.eos_token_id)
    am = torch.zeros(b["mask"].shape).masked_fill(~b["mask"], torch.finfo(torch.float32).min)
    h, _ = model.hidden(model.embed(b["ids"]), position_ids=b["pos"], attention_mask=am)
    packed = model.logits(h)
    for bi, s in enumerate(samples):
        nmain = sum(1 for r in s["rid"] if r == -1)
        main = s["ids"][:nmain]
        ref_main = _causal_logits(model, main)
        torch.testing.assert_close(packed[bi, :nmain], ref_main, atol=1e-4, rtol=1e-4)
        for rid in sorted({r for r in s["rid"] if r >= 0}):
            idx = [i for i, r in enumerate(s["rid"]) if r == rid]
            att = s["limit"][idx[0]]
            ref = _causal_logits(model, main[: att + 1] + [s["ids"][i] for i in idx])
            torch.testing.assert_close(packed[bi, idx], ref[att + 1 :], atol=1e-4, rtol=1e-4)


def test_packed_loss_grads_only_on_trainable(setup, tiny_dir):
    tok, _, sp, pcs = setup
    base = AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32, attn_implementation="sdpa")
    model = LatentLM(base, num_new=5, lora_r=4, lora_alpha=8)
    b = collate([rim_sample(pc, sp, 2, num_blocks=2) for pc in pcs], tok.eos_token_id)
    denom = float(b["weights"].sum())
    loss, st = model.packed_loss(b, denom)
    loss.backward()
    assert torch.isfinite(loss)
    assert st["w_sum"] == pytest.approx(denom)
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert any("embed_tokens" in n for n in frozen) and any("q_proj.base" in n for n in frozen)
    assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)
    g = model.new_emb.grad
    assert g[[0, 1, 2]].abs().sum() > 0  # <b>, <m>, </b> used
    assert g[[3, 4]].abs().sum() == 0  # Coconut tokens unused
    assert all(lo.lora_a.grad is not None for lo in model.loras)


def test_coconut_left_padding_invariant_and_finite(setup):
    tok, model, sp, pcs = setup
    heads = [pcs[0].q + [sp.bot], pcs[3].q + [sp.bot]]
    hb, _, _, _ = run_head_and_thoughts(model, heads, 3, tok.eos_token_id, "cpu")
    for i, hd in enumerate(heads):
        hs, _, _, _ = run_head_and_thoughts(model, [hd], 3, tok.eos_token_id, "cpu")
        torch.testing.assert_close(hb[i], hs[0], atol=1e-4, rtol=1e-4)
    samples = [coconut_sample(pc, sp, 1, c=2) for pc in pcs]
    loss, _ = coconut_loss(model, samples, tok.eos_token_id, 10.0, "cpu")
    model.zero_grad()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.trainable_parameters() if p.grad is not None)
    assert model.new_emb.grad[[3, 4]].abs().sum() > 0  # <bot>, <eot>
    model.zero_grad()


def test_generate_batch_equals_single(setup):
    tok, model, sp, pcs = setup
    stop = stop_token_ids(tok)
    reqs = [Request(pc.q + pc.prefix) for pc in pcs]
    batch, _ = generate(model, reqs, tok.eos_token_id, stop, 6, "cpu")
    for r, b in zip(reqs, batch):
        single, _ = generate(model, [r], tok.eos_token_id, stop, 6, "cpu")
        assert single[0] == b
    # Coconut requests: head + thoughts + tail
    creqs = [Request(pc.q + [sp.bot], n_latent=2, tail=[sp.eot] + pc.prefix) for pc in pcs]
    batch, _ = generate(model, creqs, tok.eos_token_id, stop, 4, "cpu")
    single, _ = generate(model, creqs[2:3], tok.eos_token_id, stop, 4, "cpu")
    assert batch[2] == single[0]


@pytest.mark.parametrize("method", ["nocot", "cot", "rim", "coconut"])
def test_train_end_to_end_with_resume(tiny_dir, data_dir, tmp_path, method):
    from oellm_autoexp.latent import train

    out = tmp_path / method
    common = ["--method", method, "--model", str(tiny_dir), "--data", str(data_dir), "--out", str(out),
              "--batch", "8", "--epochs", "1", "--epochs2", "1", "--lora-r", "4", "--lora-alpha", "8",
              "--num-blocks", "2", "--eval-every", "2", "--log-every", "1", "--coconut-max-stage", "1"]
    # first run: zero time budget -> saves the start state and exits without DONE
    train.main(common + ["--time-budget", "1e-9"])
    assert (out / "ckpt" / "last.pt").exists() and not (out / "DONE").exists()
    train.main(common)
    assert (out / "DONE").exists() and (out / "final.pt").exists()
    res = json.loads((out / "eval.json").read_text())
    assert 0.0 <= res["test_acc"] <= 1.0 and res["hard_n"] == 4
    if method == "rim":
        assert len(res["test_acc_per_block"]) == 2
    recs = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert any("loss" in r for r in recs) and any("val_acc" in r for r in recs)
    assert all(r["loss"] == r["loss"] for r in recs if "loss" in r)  # no NaN
