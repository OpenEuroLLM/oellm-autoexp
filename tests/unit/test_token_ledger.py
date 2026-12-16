"""scripts/posttrain/anneal/token_ledger.py: inventory scan + ledger on the build_anneal_mix test tree."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "posttrain" / "anneal"))
spec_ = importlib.util.spec_from_file_location("token_ledger", ROOT / "scripts/posttrain/anneal/token_ledger.py")
tl = importlib.util.module_from_spec(spec_)
sys.modules["token_ledger"] = tl
spec_.loader.exec_module(tl)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_build_anneal_mix import _write_idx, tree  # noqa: E402,F401


def _cfg(tmp, spec, scenarios, **kw):
    d = {"spec": str(spec), "inventory": str(tmp / "inv.json"), "gpu_h_per_btok": 71.0,
         "retention": {"plan": {"default": 1.0}}, "loss_frac_default": {"chat": 0.5, "text": 1.0},
         "components": {"rc": ["rc"], "chat": ["B1", "B2"]}, "scenarios": scenarios, **kw}
    p = tmp / "ledger.yaml"
    p.write_text(yaml.safe_dump(d))
    return str(p)


def test_scan_and_ledger(tree, tmp_path):
    tmp, spec = tree
    d = yaml.safe_load(spec.read_text())
    _write_idx(str(tmp / "data" / "chat" / "B1" / "x" / "s_0000_text_document"), 60)
    (tmp / "data/chat/B1/x/s_0000_text_document.lossmask.json").write_text(json.dumps({"loss_tokens": 30}))
    d["groups"]["CH"] = {"sources": {}, "max_epochs": 2.0, "extra": [
        {"name": "B1", "glob": "chat/B1/*/*_text_document.idx", "group_fraction": 0.5},
        {"name": "B2", "glob": "chat/B2/*/*_text_document.idx", "group_fraction": 0.5, "todo": "data"}]}
    d["fixed"] = ["G7", "CH"]
    d["default_shares"] = {"CH": 0.1}
    d["groups"]["G5"]["extra"][0]["max_epochs"] = 2
    spec.write_text(yaml.safe_dump(d))
    cfg_path = _cfg(tmp, spec, [
        {"name": "one", "tokens": 1000.0, "phases": [{"name": "all", "frac": 1.0, "shares": {"CH": 0.1, "G5": 0.05},
                                                      "extras": ["CH", "G5"]}]},
        {"name": "ramp", "tokens": 1000.0, "phases": [{"name": "e", "frac": 0.5, "shares": {"CH": 0.1}},
                                                       {"name": "l", "frac": 0.5, "shares": {"CH": 0.3}}]}])
    cfg = tl.LedgerConfig.load(cfg_path)
    cfg.max_cpu_s = -1.0                               # one shard per call: the resume path
    rcs = [tl.scan(cfg) for _ in range(3)]
    assert rcs[0] == 3
    cfg.max_cpu_s = 100.0
    assert tl.scan(cfg) == 0
    inv = tl.Inventory(cfg.inventory)
    assert inv.extra["B1"]["tokens"] == 60 and inv.extra["B1"]["loss"] == 30 and inv.extra["rc"]["tokens"] == 80
    assert inv.src_tokens["codeA"] == 500
    L = tl.ledger(cfg, inv)
    one, ramp = L["scenarios"]
    p = one["phases"][0]
    assert sum(g["sampled"] for g in p["groups"].values()) == pytest.approx(1000.0)
    ch = p["groups"]["CH"]
    assert ch["sampled"] == pytest.approx(100.0)
    # planned split 50 / 50 (B2 has no data: loss fraction default 0.5); B1 measured loss fraction 30 / 60
    assert ch["extras"]["B1"]["sampled"] == pytest.approx(50.0) and ch["extras"]["B1"]["supervised"] == pytest.approx(25.0)
    assert ch["extras"]["B1"]["sampled_today"] == pytest.approx(100.0)       # B1 alone today
    assert one["epochs_today"]["B1"] == pytest.approx(100.0 / 60)
    # needs: B1 50 sampled / cap 2 = 25 unique (60 exist); rc 50 / 2 = 25 (80 exist); B2 25 needed, 0 exist
    assert one["needs"]["B2"]["gap"] == pytest.approx(25.0) and one["needs"]["B1"]["gap"] == 0
    assert one["needs"]["rc"]["needed_unique"] == pytest.approx(25.0)
    # text supervised = sampled; GPU-h
    assert p["supervised"] == pytest.approx(900.0 + 25.0 + 25.0)
    assert one["gpu_h"] == pytest.approx(1000 / 1e9 * 71)
    # the ramp sums its phases: CH 0.1 x 500 + 0.3 x 500 = 200
    assert ramp["chat_sampled"] == pytest.approx(200.0)
    md = tl.markdown(cfg, L, inv)
    assert "| chat |" in md and "**" in md
