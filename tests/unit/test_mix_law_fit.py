"""scripts/posttrain/anneal/mix_law_fit.py: exponential mixing law + ridge baseline, the constrained
optimiser (bounds, guards, trust region) and the Dirichlet round-2 proposals."""

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "posttrain" / "anneal" / "mix_law_fit.py"
spec = importlib.util.spec_from_file_location("mix_law_fit", SCRIPT)
mlf = importlib.util.module_from_spec(spec)
sys.modules["mix_law_fit"] = mlf  # dataclasses resolve annotations via sys.modules
spec.loader.exec_module(mlf)

K = 7
CENTRE = np.array([0.35, 0.12, 0.15, 0.12, 0.04, 0.14, 0.08])


def _truth():
    return {
        "val_all": (1.10, 0.05, np.array([-0.8, -0.2, -0.3, 0.1, 0.4, 0.2, 0.3])),
        "val_code": (0.70, 0.04, np.array([0.4, 0.3, -2.0, 0.2, 0.5, 0.6, 0.3])),
    }


def _law(p, W):
    a, b, t = p
    return a + b * np.exp(W @ t)


def test_exp_law_predicts_held_out_mixtures():
    rng = np.random.default_rng(0)
    W = rng.dirichlet(40 * CENTRE, 14)
    Wt = rng.dirichlet(40 * CENTRE, 30)
    for name, p in _truth().items():
        y = _law(p, W) + rng.normal(0, 1e-5, len(W))
        m = mlf.fit_exp_law(W, y, t_ridge=1e-3)
        err = m.predict(Wt) - _law(p, Wt)
        sd = np.std(_law(p, Wt))
        assert np.sqrt(np.mean(err**2)) < 0.15 * sd, name
        # the ridge baseline is worse or comparable, never wildly better on exponential data
        assert mlf.loo_rmse("exp", W, y, t_ridge=1e-3) < 0.5 * np.std(y)


def test_ridge_exact_on_linear_data():
    rng = np.random.default_rng(1)
    W = rng.dirichlet(np.ones(K), 12)
    beta0, beta = 1.3, rng.normal(0, 0.1, K)
    m = mlf.fit_ridge(W, beta0 + W @ beta, ridge=0.0)
    Wt = rng.dirichlet(np.ones(K), 20)
    np.testing.assert_allclose(m.predict(Wt), beta0 + Wt @ beta, atol=1e-12)
    assert mlf.loo_rmse("ridge", W, beta0 + W @ beta, ridge=0.0) < 1e-10


def _linear_models():
    # val_all prefers G1 strongly; val_code gets worse with G1 (not offsettable by other groups)
    beta_all = np.array([-0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    beta_code = np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    return {"val_all": mlf.RidgeLaw(1.1, beta_all), "val_code": mlf.RidgeLaw(0.7, beta_code)}


def test_optimiser_respects_guard_and_reports_binding():
    models = _linear_models()
    lo, hi = np.zeros(K), np.full(K, 0.6)
    free = mlf.optimise_mix(models, CENTRE, objective={"val_all": 1.0}, lo=lo, hi=hi)
    d_code = free.pred["val_code"] - free.control_ref["val_code"]
    assert free.w[0] == pytest.approx(0.6, abs=1e-6) and d_code > 0.003  # unconstrained violates
    g = 0.003
    con = mlf.optimise_mix(models, CENTRE, objective={"val_all": 1.0}, lo=lo, hi=hi, guards={"val_code": g})
    assert con.feasible
    assert con.pred["val_code"] - con.control_ref["val_code"] <= g + 1e-7
    assert "guard:val_code" in con.binding and abs(con.guard_slack["val_code"]) < 1e-6
    assert con.w.sum() == pytest.approx(1.0) and np.all(con.w >= -1e-9) and np.all(con.w <= 0.6 + 1e-9)
    assert con.pred["val_all"] < con.control_ref["val_all"]  # still improves the objective
    assert con.pred["val_all"] > free.pred["val_all"]
    assert con.w[0] == pytest.approx(CENTRE[0] + g / 0.02, abs=1e-6)  # 0.02 * (w1 - 0.35) = g


def test_optimiser_bounds_trust_and_maximize():
    models = _linear_models()
    models["acc"] = mlf.RidgeLaw(0.5, np.array([0.0, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0]))
    lo, hi = np.zeros(K), np.ones(K)
    hi[4] = 0.05
    r = mlf.optimise_mix(models, CENTRE, objective={"acc": 1.0}, maximize={"acc"}, lo=lo, hi=hi)
    assert r.w[4] == pytest.approx(0.05, abs=1e-6) and "max:4" in r.binding
    r = mlf.optimise_mix(models, CENTRE, objective={"val_all": 1.0}, trust_l1=0.2)
    assert np.abs(r.w - CENTRE).sum() <= 0.2 + 1e-6 and "trust_l1" in r.binding
    assert r.w[0] == pytest.approx(CENTRE[0] + 0.1, abs=1e-5)


def test_optimiser_on_fitted_exp_law_respects_guard():
    rng = np.random.default_rng(2)
    W = rng.dirichlet(40 * CENTRE, 14)
    models = {n: mlf.fit_exp_law(W, _law(p, W), t_ridge=1e-3) for n, p in _truth().items()}
    r = mlf.optimise_mix(models, CENTRE, objective={"val_all": 1.0}, guards={"val_code": 0.001}, trust_l1=0.3)
    assert r.feasible and r.guard_slack["val_code"] >= -1e-7
    assert r.pred["val_all"] < r.control_ref["val_all"]


def test_dirichlet_proposals_and_projection():
    lo = np.array([0.2, 0, 0, 0, 0, 0, 0.08])
    hi = np.array([0.5, 1, 1, 1, 0.05, 1, 0.08])  # G7 pinned: forces the projection fallback
    P = mlf.propose_dirichlet(CENTRE, 10, 50, lo, hi, seed=3, max_reject=50)
    assert P.shape == (10, K)
    np.testing.assert_allclose(P.sum(1), 1.0, atol=1e-9)
    assert np.all(P >= lo - 1e-9) and np.all(P <= hi + 1e-9)
    v = np.array([0.9, 0.3, -0.2, 0.0, 0.1, 0.05, 0.0])
    w = mlf.project_bounded_simplex(v, lo, hi)
    assert w.sum() == pytest.approx(1.0) and np.all(w >= lo - 1e-12) and np.all(w <= hi + 1e-12)


def test_cli_fit_optimise_propose(tmp_path, capsys):
    rng = np.random.default_rng(4)
    W = np.vstack([CENTRE, rng.dirichlet(40 * CENTRE, 13)])
    groups = [f"G{j + 1}" for j in range(K)]
    p = tmp_path / "arms.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm"] + [f"w_{g}" for g in groups] + list(_truth()))
        for i, row in enumerate(W):
            w.writerow([f"M{i}"] + list(row) + [_law(pp, row[None])[0] for pp in _truth().values()])
    out = mlf.main([
        "--csv", str(p), "--control", "M0", "--objective", "val_all=1", "--guard", "val_code=0.001",
        "--bounds", "G5=0:0.05", "--trust", "0.3", "--propose-dirichlet", "4", "--propose-centre", "optimum",
        "--proposals-csv", str(tmp_path / "d2.csv"),
    ])
    assert out["optimum"]["feasible"] and out["optimum"]["w"]["G5"] <= 0.05 + 1e-9
    assert set(out["fits"]) == {"val_all", "val_code"}
    assert len(out["proposals"]) == 4
    assert (tmp_path / "d2.csv").read_text().startswith("arm,w_G1")
    assert "binding" in capsys.readouterr().out
