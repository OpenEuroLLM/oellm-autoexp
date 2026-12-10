import json

import pytest
import torch

from oellm_autoexp.latent.atf import LatentHeads, reason_sample
from oellm_autoexp.latent.data import Pieces


def test_reason_sample_layout():
    pc = Pieces(q=[1, 5, 6], steps=[[7], [8]], prefix=[9], answer=[10, 2])
    z = torch.randn(2, 2, 4)
    s = reason_sample(pc, z, lat=100, elat=101, reg=102)
    assert s["ids"] == [1, 5, 6, 100, 102, 102, 102, 102, 101, 9, 10, 2]
    assert s["reg_pos"] == [4, 5, 6, 7]
    assert s["stop_pos"] == [3, 5, 7] and s["stop_lab"] == [0.0, 0.0, 1.0]
    assert [x for x in s["labels"] if x != -100] == [9, 10, 2]
    assert s["labels"][8] == 9  # </lat> predicts the answer prefix
    torch.testing.assert_close(s["z"], z.reshape(4, 4))


@pytest.mark.parametrize("kind", ["flow", "mse"])
def test_latent_heads_learn_a_constant(kind):
    torch.manual_seed(0)
    heads = LatentHeads(8, 4, kind, hidden=64)
    opt = torch.optim.Adam(heads.parameters(), lr=3e-3)
    h = torch.randn(64, 8)
    z = torch.tensor([1.0, -2.0, 0.5, 3.0]).expand(64, -1)
    for _ in range(600):
        loss = heads.latent_loss(h, z)
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.testing.assert_close(heads.sample(h[:4], steps=24), z[:4], atol=0.3, rtol=0.1)


def test_atf_train_end_to_end(tiny_dir, data_dir, tmp_path):
    from oellm_autoexp.latent import atf_train

    out = tmp_path / "atf"
    args = ["--model", str(tiny_dir), "--data", str(data_dir), "--out", str(out), "--lora-r", "4", "--lora-alpha", "8",
            "--dz", "8", "--ae-batch", "8", "--batch", "8", "--micro", "4", "--log-every", "1", "--lat-n", "0"]
    atf_train.main(args + ["--time-budget", "1e-9"])  # stops in phase ae, checkpoint written
    assert (out / "ckpt" / "last.pt").exists() and not (out / "ae.pt").exists()
    atf_train.main(args)
    assert (out / "DONE").exists()
    res = json.loads((out / "eval.json").read_text())
    assert res["hard_n"] == 4 and 1 <= res["test_latent_steps"] <= 13
    assert res["test_samples"][0]["decoded_latent_steps"]
    recs = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert {r["phase"] for r in recs} >= {"ae", "encode", "reason"}
