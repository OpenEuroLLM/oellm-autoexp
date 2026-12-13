"""scripts/posttrain/merge/merge_weights.py: merge weights that emulate an lr decay (cooldown_schedule.md §3)."""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("merge_weights", ROOT / "scripts" / "posttrain" / "merge" / "merge_weights.py")
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)


def test_doc_table_n5_1sqrt():
    w = mw.merge_weights(5, "1-sqrt")
    assert [round(x, 3) for x in w] == [0.354, 0.259, 0.178, 0.145, 0.065]
    assert math.isclose(sum(w), 1.0)


@pytest.mark.parametrize("shape", ["1-sqrt", "linear-decay", "cosine"])
@pytest.mark.parametrize("floor", [0.0, 0.2])
@pytest.mark.parametrize("rule", ["midpoint", "mean"])
def test_emulated_scale_is_the_target(shape, floor, rule):
    n = 7
    w = mw.merge_weights(n, shape, floor, rule=rule)
    assert min(w) >= 0 and math.isclose(sum(w), 1.0)
    assert np.allclose(mw.update_scale(w), mw.interval_scales(n, shape, floor, rule=rule))
    if floor:
        assert w[-1] >= floor - 1e-12  # the newest checkpoint carries at least the floor


def test_identity_merge_equals_scaled_updates():
    """WSM identity: sum c_i theta_i = theta_1 - sum over later updates of S_i * u_t (constant lr)."""
    rng = np.random.default_rng(0)
    T, dim = 40, 13
    u = rng.normal(size=(T, dim))
    theta = np.concatenate([rng.normal(size=(1, dim)), np.zeros((T, dim))])
    for t in range(T):
        theta[t + 1] = theta[t] - 0.01 * u[t]
    pos = [10, 15, 22, 30, 40]  # uneven checkpoints (iterations)
    for shape, kw in (("1-sqrt", {}), ("1-sqrt", {"floor": 0.2}), ("uniform", {}), ("linear", {}),
                      ("ema", {"beta": 0.7}), ("cosine", {"rule": "mean"})):
        w = mw.merge_weights(len(pos), shape, positions=pos, **kw)
        merged = sum(c * theta[p] for c, p in zip(w, pos)) / sum(w)
        steps = list(range(1, T + 1))
        f = mw.emulated_lr_factor(steps, w, pos)
        emulated = theta[0] - 0.01 * sum(fi * u[s - 1] for fi, s in zip(f, steps))
        assert np.allclose(merged, emulated), shape


def test_mean_rule_preserves_area():
    pos = [0, 1, 3, 4, 9, 10]
    w = mw.merge_weights(len(pos), "1-sqrt", rule="mean", positions=pos)
    s = mw.update_scale(w)
    area = sum(si * (b - a) for si, a, b in zip(s, pos, pos[1:])) / (pos[-1] - pos[0])
    assert math.isclose(area, 1.0 / 3.0, rel_tol=1e-12)  # integral of 1 - sqrt(x) over [0, 1]


def test_plain_shapes_and_ema():
    assert mw.merge_weights(4, "uniform") == [1.0] * 4
    assert mw.merge_weights(4, "linear") == [1.0, 2.0, 3.0, 4.0]
    beta, xs = 0.8, [3.0, -1.0, 2.0, 5.0]
    e = xs[0]
    for x in xs[1:]:
        e = beta * e + (1 - beta) * x
    w = mw.merge_weights(4, "ema", beta=beta)
    assert math.isclose(sum(w), 1.0) and math.isclose(sum(c * x for c, x in zip(w, xs)), e)
    with pytest.raises(ValueError):
        mw.merge_weights(4, "uniform", floor=0.2)


def test_cli_weights_line(capsys):
    assert mw.main(["--n", "5", "--shape", "1-sqrt", "--digits", "3"]) == 0
    assert capsys.readouterr().out.strip() == "--weights 0.354,0.259,0.178,0.145,0.0646"


def test_megatron_online_weights_agree():
    """megatron/training/weight_averaging.merge_weights (online averaging) == this script (evenly spaced)."""
    pytest.importorskip("torch")
    path = ROOT / "submodules" / "Megatron-LM" / "megatron" / "training" / "weight_averaging.py"
    wspec = importlib.util.spec_from_file_location("weight_averaging", path)  # torch-only imports at module level
    wa = importlib.util.module_from_spec(wspec)
    wspec.loader.exec_module(wa)
    for n in (1, 2, 5, 9):
        for shape, kw in (("1-sqrt", {}), ("1-sqrt", {"floor": 0.2}), ("linear-decay", {}), ("cosine", {}),
                          ("uniform", {}), ("linear", {}), ("ema", {"beta": 0.6})):
            assert wa.merge_weights(n, shape, **kw) == mw.merge_weights(n, shape, **kw), (n, shape, kw)
    assert wa.snapshot_iterations(6, 2, 12) == [6, 8, 10, 12]
