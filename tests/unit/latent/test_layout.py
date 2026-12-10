import pytest
import torch

from oellm_autoexp.latent.data import Pieces, answers_match, extract_boxed, parse_number
from oellm_autoexp.latent.layout import (
    Special,
    block_mask,
    coconut_sample,
    collate,
    memory_block,
    rim_prompt,
    rim_sample,
    sft_sample,
    stage1_lambda,
    stage2_alpha,
)

SP = Special.from_vocab(1000)


def pieces(n_steps=3):
    return Pieces(q=[1, 10, 11, 12], steps=[[20 + 3 * i, 21 + 3 * i, 22 + 3 * i] for i in range(n_steps)],
                  prefix=[50, 51], answer=[60, 61, 2])


def test_stage1_lambda_anneals_earlier_steps_first():
    T = 4
    assert all(stage1_lambda(j, T, 0.0) == 1.0 for j in range(1, T + 1))
    assert all(stage1_lambda(j, T, 1.0) == 0.0 for j in range(1, T + 1))
    for p in (0.1, 0.3, 0.6, 0.9):
        ws = [stage1_lambda(j, T, p) for j in range(1, T + 1)]
        assert ws == sorted(ws)  # earlier steps never weigh more than later ones
    assert stage1_lambda(1, T, 0.125) == pytest.approx(0.5)
    assert stage1_lambda(2, T, 0.125) == 1.0
    assert stage1_lambda(4, T, 0.5, anneal_end=0.5) == 0.0


def test_stage2_alpha_linear_and_normalized():
    a = stage2_alpha(8)
    assert sum(a) == pytest.approx(1.0)
    assert all(b > x for x, b in zip(a, a[1:]))
    assert a[1] == pytest.approx(2 * a[0])


def test_rim_stage1_structure():
    pc = pieces(3)
    s = rim_sample(pc, SP, 1, progress=0.0, m=2)
    nmain = len(pc.q) + 3 * 4
    assert s["ids"][:nmain] == pc.q + memory_block(SP, 2) * 3
    assert all(r == -1 for r in s["rid"][:nmain])
    # readout 0 attaches to the last question token and predicts step 1
    assert s["labels"][len(pc.q) - 1] == pc.steps[0][0]
    ends = [len(pc.q) - 1 + 4 * t for t in range(1, 4)]
    assert [s["ids"][e] for e in ends] == [SP.eb] * 3
    assert s["labels"][ends[0]] == pc.steps[1][0]
    assert s["labels"][ends[1]] == pc.steps[2][0]
    assert s["labels"][ends[2]] == pc.prefix[0]  # after the last block: the final answer
    # readout tokens: ids = target[:-1], labels = target[1:], positions continue after the attach point
    for rid, (att, tgt) in enumerate(zip([len(pc.q) - 1] + ends, pc.steps + [pc.prefix + pc.answer])):
        idx = [i for i, r in enumerate(s["rid"]) if r == rid]
        assert [s["ids"][i] for i in idx] == tgt[:-1]
        assert [s["labels"][i] for i in idx] == tgt[1:]
        assert [s["pos"][i] for i in idx] == list(range(att + 1, att + len(tgt)))
        assert all(s["limit"][i] == att for i in idx)


def test_rim_stage1_drops_annealed_readouts_but_keeps_answer():
    pc = pieces(3)
    s = rim_sample(pc, SP, 1, progress=1.0)
    assert set(s["rid"]) == {-1, 3}
    assert sum(1 for lab in s["labels"] if lab != -100) == len(pc.prefix) + len(pc.answer)
    s = rim_sample(pc, SP, 1, progress=0.5)  # step 1 gone (w 0), step 2 half, step 3 full
    w = {r: s["weights"][s["rid"].index(r)] for r in set(s["rid"]) if r >= 0}
    assert w == {1: pytest.approx(0.5), 2: 1.0, 3: 1.0}


def test_rim_stage2_answer_after_every_block():
    pc = pieces(2)
    s = rim_sample(pc, SP, 2, num_blocks=8, m=2)
    a = stage2_alpha(8)
    for k in range(8):
        att = len(pc.q) - 1 + 4 * (k + 1)
        assert s["ids"][att] == SP.eb and s["labels"][att] == pc.prefix[0]
        assert s["weights"][att] == pytest.approx(a[k])
        idx = [i for i, r in enumerate(s["rid"]) if r == k]
        assert [s["ids"][i] for i in idx] == (pc.prefix + pc.answer)[:-1]
    assert rim_prompt(pc, SP, 8) == s["ids"][: len(pc.q) + 32] + pc.prefix


def test_block_mask_no_readout_leakage():
    pcs = [pieces(3), pieces(1)]
    b = collate([rim_sample(pc, SP, 1, progress=0.0) for pc in pcs], pad_id=0)
    mask = b["mask"][:, 0]
    for bi, pc in enumerate(pcs):
        s = rim_sample(pc, SP, 1, progress=0.0)
        n = len(s["ids"])
        for i in range(n):
            for j in range(n):
                ri, rj = s["rid"][i], s["rid"][j]
                if rj == -1:
                    want = j <= s["limit"][i]
                else:
                    want = ri == rj and j <= i
                assert bool(mask[bi, i, j]) == want, (bi, i, j)
        # main stream is plain causal and never sees readouts
        main = [i for i in range(n) if s["rid"][i] == -1]
        ro = [i for i in range(n) if s["rid"][i] >= 0]
        assert not mask[bi][main][:, ro].any()
        # padding attends only to itself and is never attended to
        L = mask.shape[-1]
        for i in range(n, L):
            assert mask[bi, i].nonzero().flatten().tolist() == [i]
            assert not mask[bi, :n, i].any()


def test_sft_labels():
    pc = pieces(2)
    s = sft_sample(pc, cot=True)
    full = pc.q + pc.steps[0] + pc.steps[1] + pc.prefix + pc.answer
    assert s["ids"] == full
    lab = [x for x in s["labels"] if x != -100]
    assert lab == full[len(pc.q):]
    s = sft_sample(pc, cot=False)
    assert s["ids"] == pc.q + pc.prefix + pc.answer
    assert collate([s], 0)["causal"]


def test_coconut_sample():
    pc = pieces(4)
    s = coconut_sample(pc, SP, 1, c=2, max_stage=3)
    assert s["head"] == pc.q + [SP.bot] and s["n_latent"] == 2
    assert s["tail"] == [SP.eot] + pc.steps[1] + pc.steps[2] + pc.steps[3] + pc.prefix + pc.answer
    s = coconut_sample(pc, SP, 4, c=2, max_stage=3)
    assert s["n_latent"] == 6 and s["tail"] == [SP.eot] + pc.prefix + pc.answer


def test_answer_parsing():
    assert extract_boxed("bla The final answer is \\boxed{1,234}") == "1,234"
    assert extract_boxed("\\boxed{12") == "12"
    assert answers_match("1,234", "1234")
    assert answers_match("12.0", "12")
    assert not answers_match("13", "12")
    assert answers_match("-9867630", "-9867630")
    assert parse_number("$5.50") == 5.5
    assert not answers_match(None, "1")
