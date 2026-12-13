"""scripts/posttrain/anneal/anneal_law_fit.py: Megatron-identical WSD minus_sqrt schedule, the
annealing-law areas, fit recovery on synthetic histories and the prediction table."""

import csv
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "posttrain" / "anneal" / "anneal_law_fit.py"
spec = importlib.util.spec_from_file_location("anneal_law_fit", SCRIPT)
alf = importlib.util.module_from_spec(spec)
sys.modules["anneal_law_fit"] = alf  # dataclasses resolve annotations via sys.modules
spec.loader.exec_module(alf)

LR = 8.5e-4
TRUTH = dict(L0=0.95, A=6.3, alpha=0.3, C=7e-5)
LAM = 0.999


# Imported at collection time: tests/conftest.py installs a `megatron` stub module (autouse fixture)
# whenever megatron.training.arguments is not importable, which would shadow the real package.
try:
    import torch  # noqa: F401

    sys.path.insert(0, os.path.join(ROOT, "submodules", "Megatron-LM"))
    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler as _OPS
except Exception as e:  # pragma: no cover - torch / submodule missing
    _OPS, _OPS_ERR = None, repr(e)


def _megatron_scheduler():
    if _OPS is None:
        pytest.skip(f"Megatron OptimizerParamScheduler not importable on CPU: {_OPS_ERR}")
    return _OPS


class _Opt:
    def __init__(self):
        self.param_groups = [{}]


def _sched(cls, *, warmup, decay, wsd, style="WSD", wsd_style="minus_sqrt", min_lr=0.0):
    return cls(
        _Opt(),
        init_lr=0.0,
        max_lr=LR,
        min_lr=min_lr,
        lr_warmup_steps=warmup,
        lr_decay_steps=decay,
        lr_decay_style=style,
        start_wd=0.1,
        end_wd=0.1,
        wd_incr_steps=decay,
        wd_incr_style="constant",
        wsd_decay_steps=wsd,
        lr_wsd_decay_style=wsd_style,
    )


@pytest.mark.parametrize("gbs", [1, 4])
def test_schedule_matches_megatron(gbs):
    """lr applied in each step (scheduler stepped after the optimizer step, by 1 or by gbs samples)."""
    cls = _megatron_scheduler()
    b, d = 37, 23
    s = _sched(cls, warmup=0, decay=(b + d) * gbs, wsd=d * gbs, min_lr=1e-5)
    applied = []
    for _ in range(b + d + 5):
        applied.append(s.optimizer.param_groups[0]["lr"])
        s.step(gbs)
    ours = alf.branch_schedule(b, d, lr_max=LR, min_lr=1e-5, tail_steps=5).lr
    np.testing.assert_allclose(applied, ours, rtol=0, atol=1e-15)
    assert applied[b] == LR and applied[b + d - 1] > 1e-5 and applied[b + d] == 1e-5


@pytest.mark.parametrize(
    "style,wsd_style,warmup", [("WSD", "minus_sqrt", 7), ("WSD", "linear", 0), ("cosine", None, 5), ("linear", None, 0)]
)
def test_megatron_lr_port(style, wsd_style, warmup):
    cls = _megatron_scheduler()
    decay, wsd = 100, 40
    s = _sched(cls, warmup=warmup, decay=decay, wsd=wsd, style=style, wsd_style=wsd_style, min_lr=2e-5)
    for n in range(decay + 10):
        ref = s.optimizer.param_groups[0]["lr"]
        ours = alf.megatron_lr(
            n, max_lr=LR, min_lr=2e-5, lr_warmup_steps=warmup, lr_decay_steps=decay,
            lr_decay_style=style, wsd_decay_steps=wsd, lr_wsd_decay_style=wsd_style or "minus_sqrt",
        )
        assert ours == pytest.approx(ref, abs=1e-15), n
        s.step(1)


def test_anneal_sequence_closed_form():
    d = 894
    seq = alf.anneal_lr_sequence(d, LR)
    ref = [alf.megatron_lr(111899 + k, max_lr=LR, min_lr=0.0, lr_warmup_steps=0, lr_decay_steps=111899 + d,
                           wsd_decay_steps=d) for k in range(d)]
    np.testing.assert_allclose(seq, ref, rtol=1e-12, atol=1e-18)


def test_areas_paper_form_and_token_weighting():
    # w = 1: S2 is the paper's recursion verbatim
    lr = np.r_[np.full(5, LR), alf.anneal_lr_sequence(20, LR)]
    s1, s2 = alf.areas(alf.Schedule(lr, alf.TOKENS_REF), lam=0.9)
    eta = lr / LR
    m, acc, ref = 0.0, 0.0, []
    for i in range(len(eta)):
        m = 0.9 * m + (eta[i - 1] - eta[i] if i else 0.0)
        acc += m
        ref.append(acc)
    np.testing.assert_allclose(s2, ref, rtol=1e-12)
    np.testing.assert_allclose(s1, np.cumsum(eta))
    # the same decay in tokens at gbs 256 (4x the steps) gives nearly the same areas
    b, d = 1000, 600
    a1 = alf.areas(alf.branch_schedule(b, d))
    a4 = alf.areas(alf.branch_schedule(b, 4 * d, anneal_tokens=alf.TOKENS_REF / 4))
    assert a4[0][-1] == pytest.approx(a1[0][-1], rel=1e-3)
    assert a4[1][-1] == pytest.approx(a1[1][-1], rel=2e-3)


def _synthetic_series(rng, noise=2e-4):
    t = TRUTH

    def obs(sched, steps):
        s1, s2 = alf.areas(sched, lam=LAM)
        y = alf.law(s1[steps - 1], s2[steps - 1], t["L0"], t["A"], t["alpha"], t["C"])
        return y + rng.normal(0, noise, len(steps))

    main_steps = np.arange(5000, 79001, 1000)
    main = alf.Schedule(alf.history_lr(79000, LR), alf.TOKENS_REF)
    out = [alf.Series("main", main, main_steps, obs(main, main_steps))]
    b = 79000
    for name, d, every, tok in [("p10b", 149, 10, 1.0), ("p60b", 894, 50, 1.0), ("m256", 600, 50, 0.25)]:
        sch = alf.branch_schedule(b, d, anneal_tokens=alf.TOKENS_REF * tok)
        st = b + np.r_[np.arange(every, d, every), d]
        out.append(alf.Series(name, sch, st, obs(sch, st)))
    return out


def test_fit_recovers_and_predicts():
    rng = np.random.default_rng(0)
    series = _synthetic_series(rng)
    fit = alf.fit_anneal_law(series)
    assert fit.c_identified
    assert fit.rms < 3e-4
    assert fit.alpha == pytest.approx(TRUTH["alpha"], abs=0.03)
    assert fit.C == pytest.approx(TRUTH["C"], rel=0.05)
    truth = alf.FitResult(**TRUTH, lam=LAM, c_identified=True)
    toks = [10e9, 60e9, 250e9, 500e9, 1e12]
    got = alf.predict_table(fit, 111899, toks)
    ref = alf.predict_table(truth, 111899, toks)
    for g, r in zip(got["rows"], ref["rows"]):
        assert g["decay_steps"] == r["decay_steps"]
        assert g["loss_anneal"] == pytest.approx(r["loss_anneal"], abs=1.5e-3)
        assert g["gain_vs_const_mnat"] == pytest.approx(r["gain_vs_const_mnat"], abs=1.5)
    assert got["choice_tokens"] == ref["choice_tokens"]
    assert got["rows"][3]["decay_steps"] == round(500e9 / 2**26)


def test_fit_lambda_and_huber_run():
    rng = np.random.default_rng(1)
    series = _synthetic_series(rng, noise=1e-4)
    series[0].y[10] += 0.02  # an outlier
    fit = alf.fit_anneal_law(series, fit_lambda=True, loss="huber", f_scale=3e-4)
    assert 0.99 <= fit.lam <= 0.99999
    assert fit.C == pytest.approx(TRUTH["C"], rel=0.25)


def test_no_decay_data_leaves_c_unidentified():
    rng = np.random.default_rng(2)
    fit = alf.fit_anneal_law(_synthetic_series(rng)[:1], alpha=0.3)
    assert not fit.c_identified and math.isnan(fit.C)
    assert fit.L0 == pytest.approx(TRUTH["L0"], abs=2e-3)
    # a prior from a stated gain reproduces that gain
    c = alf.prior_c_from_gain(fit, 111899, 60e9, 0.030)
    fit.C, fit.c_prior = c, True
    row = [r for r in alf.predict_table(fit, 111899, [60e9])["rows"]][0]
    assert row["gain_vs_const_mnat"] == pytest.approx(30.0, abs=1e-6)


def test_cli_with_probe_files(tmp_path, capsys):
    rng = np.random.default_rng(3)
    series = _synthetic_series(rng)
    hist = tmp_path / "hist.csv"
    with open(hist, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "all"])
        w.writerows(zip(series[0].steps, series[0].y))
    args = ["--history", str(hist), "--targets", "all", "--anneal-tokens", "60e9,500e9,1e12"]
    for s, (name, d, gbs) in zip(series[1:], [("p10b", 149, 1024), ("p60b", 894, 1024), ("m256", 600, 256)]):
        p = tmp_path / f"{name}.csv"
        with open(p, "w", newline="") as f:
            w = csv.writer(f)
            if name == "p60b":  # lr column instead of DECAY_STEPS (Megatron's logged convention)
                w.writerow(["iter", "lr", "all"])
                yy = dict(zip(s.steps, s.y))
                for it in range(79001, 79000 + d + 1):
                    lr_next = s.sched.lr[it] if it < len(s.sched.lr) else 0.0  # logged at it = applied in it + 1
                    w.writerow([it, lr_next, yy.get(it, "")])
                args += ["--probe", f"{name}={p}:79000"]
            else:
                w.writerow(["iter", "all"])
                w.writerows(zip(s.steps, s.y))
                args += ["--probe", f"{name}={p}:79000:{d}:{gbs}"]
    out = alf.main(args)
    fit = out["targets"]["all"]["fit"]
    assert fit["c_identified"] and fit["C"] == pytest.approx(TRUTH["C"], rel=0.05)
    assert "DECISION on all" in capsys.readouterr().out


# ---- merges as schedules (merge_schedule; cooldown_schedule.md §3 / §4.2) ----
def _merge_weights_module():
    p = ROOT / "scripts" / "posttrain" / "merge" / "merge_weights.py"
    sp = importlib.util.spec_from_file_location("merge_weights", p)
    mw = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mw)
    return mw


def test_merge_schedule_is_the_update_scale():
    mw = _merge_weights_module()
    run = alf.Schedule(alf.history_lr(100, LR), alf.TOKENS_REF)
    pos = [40, 55, 70, 85, 100]
    w = mw.merge_weights(len(pos), "1-sqrt", positions=pos)
    ms = alf.merge_schedule(run, pos, w)
    assert len(ms) == 100
    factor = mw.emulated_lr_factor(range(1, 101), w, pos)
    assert np.allclose(ms.lr, LR * np.asarray(factor))
    assert np.all(ms.lr[:40] == LR) and ms.lr[40] == pytest.approx(LR * mw.update_scale(w)[0])
    # parameter-space identity on a toy linear trajectory: theta_t = theta_0 - sum lr_s u_s
    rng = np.random.default_rng(5)
    u = rng.normal(size=(100, 3))
    theta = np.cumsum(np.vstack([np.zeros((1, 3)), -LR * u]), axis=0)  # theta[t] after t steps
    merged = sum(c * theta[p] for c, p in zip(w, pos)) / sum(w)
    assert np.allclose(merged, -(ms.lr[:, None] * u).sum(0))
    with pytest.raises(ValueError):
        alf.merge_schedule(run, [50, 40], [1, 1])


def test_merge_prediction_approaches_a_real_decay():
    """1-sqrt-emulating merges of a constant run predict (under the law) the loss of a real 1-sqrt decay over the
    same window to within 1 % of the decay's gain (n = 4 already: -0.04 of 29.7 mnat); uniform weights
    (~ a linear decay) gain less."""
    truth = alf.FitResult(**TRUTH, lam=LAM, c_identified=True)
    b, d = 100000, 900
    const = alf.Schedule(alf.history_lr(b + d, LR), alf.TOKENS_REF)
    real = alf.branch_schedule(b, d)
    l_const, l_real = alf.predict_final(truth, const), alf.predict_final(truth, real)
    for n in (4, 10, 31):
        pos = [b + round(d * k / (n - 1)) for k in range(n)]
        w = alf.parse_merge_weights("1-sqrt", n, positions=pos)
        l_merge = alf.predict_final(truth, alf.merge_schedule(const, pos, w))
        assert abs(l_merge - l_real) < 0.01 * (l_const - l_real)
    pos = [b + round(d * k / 9) for k in range(10)]
    l_uni = alf.predict_final(truth, alf.merge_schedule(const, pos, alf.parse_merge_weights("uniform", 10)))
    assert l_real + 0.05 * (l_const - l_real) < l_uni < l_const


def test_cli_merge(tmp_path, capsys):
    rng = np.random.default_rng(6)
    series = _synthetic_series(rng)
    hist = tmp_path / "hist.csv"
    with open(hist, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "all"])
        w.writerows(zip(series[0].steps, series[0].y))
    p = tmp_path / "p60b.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iter", "all"])
        w.writerows(zip(series[2].steps, series[2].y))
    out = alf.main(["--history", str(hist), "--targets", "all", "--anneal-tokens", "60e9", "--branch-iter", "79000",
                    "--probe", f"p60b={p}:79000:894", "--merge", "m=60000,65000,70000,75000,79000@1-sqrt",
                    "--merge", "u=70000,75000,79000@uniform", "--merge-observed", "m:all=1.0"])
    ms = {m["name"]: m for m in out["targets"]["all"]["merges"]}
    assert ms["m"]["gain_mnat"] > ms["u"]["gain_mnat"] > 0
    assert ms["m"]["residual_mnat"] == pytest.approx(1e3 * (1.0 - ms["m"]["loss_merge"]))
    assert "L_merge" in capsys.readouterr().out
