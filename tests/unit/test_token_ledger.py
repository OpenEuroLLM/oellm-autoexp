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


def test_masked_views_move_sources_and_generation_budget(tree, tmp_path):
    """A phase's masked_views moves a base source out of its group into CH (no double counting): the group loses its
    base weight, the freed share goes to the other non-fixed groups pro rata, the view takes `fraction` of CH."""
    tmp, spec = tree
    d = yaml.safe_load(spec.read_text())
    _write_idx(str(tmp / "data" / "chat" / "B1" / "x" / "s_0000_text_document"), 60)
    d["groups"]["CH"] = {"sources": {}, "max_epochs": 2.0, "extra": [
        {"name": "B1", "glob": "chat/B1/*/*_text_document.idx", "group_fraction": 0.5},
        {"name": "B2", "glob": "chat/B2/*/*_text_document.idx", "group_fraction": 0.5, "todo": "data"},
        {"name": "CH_v8_sft_masked", "glob": "v8m/s3", "group_fraction": 0.3, "todo": "data"}]}
    d["fixed"] = ["G7", "CH"]
    spec.write_text(yaml.safe_dump(d))
    audit = tmp / "audit.json"
    audit.write_text(json.dumps({"sources": {
        "webB": {"chat_tok": 0.9, "clean": True, "masked_tokens": 150.0, "loss_tokens": 60.0},
        "webA": {"chat_tok": 0.1, "clean": True, "masked_tokens": 5.0, "loss_tokens": 1.0}}}))
    cfg_path = _cfg(tmp, spec, [
        {"name": "mv", "tokens": 1000.0, "phases": [{
            "name": "all", "frac": 1.0, "shares": {"CH": 0.2}, "extras": ["CH"],
            "extra_fractions": {"CH_v8_sft_masked": 0.0},
            "masked_views": {"fraction": 0.5, "select": "chatml_clean"}}]}],
        audit=str(audit), masked_view_cap=2.0,
        components={"chat": ["B1", "B2"], "views": ["CHv:*"]},
        generation={"tok_s_per_server": 1000.0, "gpus_per_server": 8, "servers": 2, "prefill_factor": 1.0,
                    "cost": {"chat": 2.0}})
    cfg = tl.LedgerConfig.load(cfg_path)
    assert tl.scan(cfg) == 0
    inv = tl.Inventory(cfg.inventory)
    L = tl.ledger(cfg, inv)
    p = L["scenarios"][0]["phases"][0]
    assert p["moved"] == ["webB"]                                    # webA is < 50 % ChatML
    sh = p["shares"]
    # base G1 .5 G2 .1 G3 .2 G6 .2 -> x0.8 (CH .2) -> webB's 20/50 of G1 (.16) moved -> redistributed pro rata
    assert sh["G1"] == pytest.approx(0.30) and sh["G2"] == pytest.approx(0.10) and sh["G3"] == pytest.approx(0.20)
    assert sh["CH"] == pytest.approx(0.20) and sum(sh.values()) == pytest.approx(1.0)
    assert set(p["groups"]["G1"]["base"]) == {"webA"}                 # no double counting
    ch = p["groups"]["CH"]["extras"]
    assert "CH_v8_sft_masked" not in ch
    assert ch["CHv:webB"]["sampled"] == pytest.approx(100.0) and ch["B1"]["sampled"] == pytest.approx(50.0)
    assert ch["CHv:webB"]["supervised"] == pytest.approx(100.0 * 60 / 150)
    S = L["scenarios"][0]
    assert S["needs"]["CHv:webB"]["needed_unique"] == pytest.approx(50.0)
    gb = tl.generation_budget(cfg, L, inv)
    r = gb["scenarios"]["mv"]["rows"]["chat"]
    # B1: 25 needed / 60 exist (no gap), B2: 25 needed / 0 exist -> gap 25 (per member, no netting)
    assert r["gap"] == pytest.approx(25.0) and r["generated"] == pytest.approx(50.0)
    assert gb["gpu_h_per_b_generated"] == pytest.approx(8 * 1e9 / 1000 / 3600)
    L["generation"] = gb
    md = tl.markdown(cfg, L, inv)
    assert "Masked G4 views" in md and "Generation budget" in md and "| views |" in md
