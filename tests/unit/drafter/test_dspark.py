"""DSpark drafter (scripts/posttrain/drafter/dspark_model.py + dspark_train.py): batching masks, block independence,
gradients of every part, the vLLM checkpoint layout, a learnable synthetic task, the typed config (CPU)."""

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/posttrain/drafter"))
import dspark_model as dm  # noqa: E402
import dspark_train as dt  # noqa: E402

V, H = 64, 32


def arch(**kw):
    base = dict(hidden_size=H, target_hidden_size=H, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8,
                intermediate_size=64, block_size=4, markov_rank=8, swa_window=0, target_layer_ids=[0, 2],
                mask_token_id=V - 1, vocab_size=V, draft_vocab_size=0)
    base.update(kw)
    return dm.DraftArch(**base)


def seq(n, prompt, a, gen=None):
    g = gen or torch.Generator().manual_seed(n)
    return {"tokens": torch.randint(0, V - 1, (n,), generator=g), "feats": torch.randn(n, H * a.n_aux, generator=g),
            "final": torch.randn(n, H, generator=g), "prompt_len": prompt}


def test_batch_masks():
    a = arch(swa_window=5)
    g = torch.Generator().manual_seed(0)
    bt = dm.make_batch([seq(30, 10, a), seq(20, 5, a)], a, anchors=3, gen=g, block_min=2)
    B, A, N = bt["labels"].shape
    S = bt["feats"].shape[1]
    m = bt["mask"]
    assert m.shape == (B, A * N, S + A * N)
    for b in range(B):
        for q in range(A * N):
            anc_i, i = divmod(q, N)
            p = int(bt["q_pos"][b, q])
            a0 = p - i
            ctx = m[b, q, :S].nonzero().flatten().tolist()
            if bt["lab_ok"][b, anc_i, i] or (i == 0 and ctx):
                assert all(t < a0 and p - t < 5 for t in ctx)
            blk = m[b, q, S:].nonzero().flatten().tolist()
            assert all(k // N == anc_i for k in blk)  # never another anchor's block
    # anchors in the generated part, labels = the next tokens, Markov context = the current token
    for b in range(B):
        for j in range(A):
            if bt["lab_ok"][b, j, 0]:
                a0 = int(bt["q_pos"][b, j * N])
                assert a0 >= (10 if b == 0 else 5) - 1
                assert int(bt["labels"][b, j, 0]) == int(bt["toks"][b, a0 + 1])
                assert int(bt["prev"][b, j, 0]) == int(bt["anchor_tok"][b, j]) == int(bt["toks"][b, a0])


@pytest.mark.parametrize("window", [0, 6])
def test_blocks_independent(window):
    """The hidden states of an anchor's block do not depend on the other anchors of the batch."""
    torch.manual_seed(0)
    a = arch(swa_window=window)
    model = dm.DSparkDrafter(a).eval()
    embed = torch.randn(V, H)
    s = seq(40, 8, a)
    g = torch.Generator().manual_seed(3)
    bt = dm.make_batch([s], a, anchors=5, gen=g)
    N = a.block_size

    def hidden(b):
        B, A, _ = b["labels"].shape
        q = embed[b["anchor_tok"]][:, :, None].expand(B, A, N, H).clone()
        q[:, :, 1:] = embed[a.mask_token_id]
        return model.backbone(b["feats"], q.view(B, A * N, H), b["ctx_pos"], b["q_pos"], b["mask"]).view(B, A, N, H)

    with torch.no_grad():
        joint = hidden(bt)
        for j in range(5):
            one = {k: v for k, v in bt.items()}
            sel = torch.arange(j * N, (j + 1) * N)
            S = bt["feats"].shape[1]
            one["anchor_tok"], one["labels"] = bt["anchor_tok"][:, j:j + 1], bt["labels"][:, j:j + 1]
            one["q_pos"] = bt["q_pos"][:, sel]
            one["mask"] = torch.cat([bt["mask"][:, sel][:, :, :S], bt["mask"][:, sel][:, :, S + sel]], dim=2)
            torch.testing.assert_close(hidden(one)[:, 0], joint[:, j], atol=1e-5, rtol=1e-5)


def test_loss_grads_and_export(tmp_path):
    torch.manual_seed(0)
    a = arch(draft_vocab_size=40)
    model = dm.DSparkDrafter(a)
    ids = torch.tensor(sorted(set(range(0, 40, 1))))
    tgt_head = torch.randn(V, H)
    model.init_from_target(tgt_head, ids)
    torch.testing.assert_close(model.lm_head.weight, tgt_head[:40])
    embed = torch.randn(V, H)
    target = {"norm": torch.ones(H), "head": tgt_head, "eps": 1e-5}
    g = torch.Generator().manual_seed(1)
    bt = dm.make_batch([seq(30, 6, a), seq(25, 4, a)], a, anchors=4, gen=g, block_min=2)
    nn_w2 = model.markov_w2.weight
    with torch.no_grad():
        nn_w2.normal_(0, 0.02)  # zero-init would block the gradient into markov_w1
    sur, st = dm.drafter_loss(model, bt, embed, target, dm.LossCfg(hard_weight=0.5, conf_weight=0.2, chunk_rows=7),
                              dtype=torch.float32)
    sur.backward()
    for n, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, n
    assert st["rows"] > 0 and 1.0 <= st["al_est"] <= 1 + a.block_size
    assert len(st["top1"]) == a.block_size
    out = tmp_path / "dspark_t"
    model.save_vllm(str(out), {"step": 1})
    from safetensors.torch import load_file

    sd = load_file(str(out / "model.safetensors"))
    cfg = json.load(open(out / "config.json"))
    assert cfg["architectures"] == ["Qwen3DSparkModel"] and cfg["draft_vocab_size"] == 40
    assert cfg["dflash_config"]["target_layer_ids"] == [0, 2] and cfg["sample_from_anchor"] is True
    assert sd["lm_head.weight"].shape == (40, H) and sd["markov_head.markov_w1.weight"].shape == (V, 8)
    assert sd["markov_head.markov_w2.weight"].shape == (40, 8) and sd["fc.weight"].shape == (H, 2 * H)
    assert sd["confidence_head.proj.weight"].shape == (1, H + 8) and sd["confidence_head.proj.weight"].dtype == \
        torch.float32
    assert torch.equal(torch.arange(40) + sd["d2t"], ids)  # vLLM: target id = draft id + d2t[draft id]
    assert "layers.1.self_attn.q_norm.weight" in sd and "layers.0.mlp.down_proj.weight" in sd


def test_learns_a_copy_task():
    """feats[t] = (emb x_{t+2}, emb x_{t+3}): the context of anchor a holds both labels in feats[a-1]."""
    torch.manual_seed(0)
    a = arch(num_layers=1, block_size=2)
    model = dm.DSparkDrafter(a)
    embed = torch.randn(V, H)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    def make(n):
        toks = torch.randint(0, V - 1, (n,))
        nxt = torch.stack([embed[toks.roll(-k)] for k in (2, 3)], 1).reshape(n, -1)  # feats[t] = emb(x_{t+2}, x_{t+3})
        return {"tokens": toks, "feats": nxt, "final": None, "prompt_len": 2}

    losses = []
    top = []
    for it in range(700):
        g = torch.Generator().manual_seed(it)
        bt = dm.make_batch([make(24) for _ in range(4)], a, anchors=6, gen=g)
        sur, st = dm.drafter_loss(model, bt, embed, None, dm.LossCfg(conf_weight=0.0), dtype=torch.float32)
        sur.backward()
        opt.step()
        opt.zero_grad()
        losses.append(st["hard"])
        top.append(st["top1"])
    assert sum(losses[-20:]) / 20 < 0.5 * sum(losses[:10]) / 10
    last = torch.tensor(top[-20:]).mean(0)
    assert last[0] > 0.7 and last[1] > 0.5, last  # both block positions read their label from the context


def test_config_and_vocab(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("arch: {num_layers: 3, target_layer_ids: [1, 5]}\ntrain: {lr: 1.0e-3}\n")
    c = dt.load_config(str(p), ["train.steps=7", "data.sequences=['a.jsonl']"])
    assert c.arch.num_layers == 3 and c.arch.target_layer_ids == [1, 5] and c.train.steps == 7
    assert c.data.sequences == ["a.jsonl"] and c.train.lr == 1e-3
    p.write_text("train: {lrr: 1}\n")
    with pytest.raises(SystemExit):
        dt.load_config(str(p), [])
    seqs = [{"id": i, "prompt_ids": [1], "gen_ids": [5, 5, 6, 7, 5]} for i in range(3)]
    ids, cov = dt.build_draft_vocab(seqs, 4, 100, [0, 1])
    assert ids == [0, 1, 5, 6] and abs(cov - 12 / 15) < 1e-9
    tr, he = dt.split_heldout([{"id": i} for i in range(1000)], 0.1, 0)
    assert 50 < len(he) < 150 and len(tr) + len(he) == 1000
    assert dm.default_target_layers(105, 5) == [1, 27, 52, 78, 104]


def test_crop_keeps_context():
    s = {"tokens": torch.arange(100), "feats": torch.zeros(100, 4), "final": torch.zeros(100, 2), "prompt_len": 10}
    for _ in range(20):
        c = dt.crop(dict(s), 40, 8)
        assert len(c["tokens"]) == 40
        lo = int(c["tokens"][0])
        first = c["prompt_len"] - 1
        assert first + lo >= 9  # never an anchor in the prompt
        if lo > 0:
            assert first >= 8   # the whole window of the first anchor lies inside the crop
