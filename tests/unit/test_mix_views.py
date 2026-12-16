"""Masked chat views in build_anneal_mix.py (G4 ChatML sets moved into CH, cooldown_2t_plan.md §2.2): the licence
scope switch, no double counting, epoch caps, the manifest, and agreement with token_ledger.py's model."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "posttrain" / "anneal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_build_anneal_mix import _write_idx, bam, tree  # noqa: E402,F401

_s = importlib.util.spec_from_file_location("token_ledger", ROOT / "scripts/posttrain/anneal/token_ledger.py")
tl = importlib.util.module_from_spec(_s)
sys.modules["token_ledger"] = tl
_s.loader.exec_module(tl)

T = 1000.0
FRACS = {"B1": 0.6, "B2": 0.4}
# webB: licence-clean ChatML; codeA: ChatML but needs_legal; webA: not ChatML
AUDIT = {
    "webB": {"chat_tok": 0.95, "clean": True, "view_tokens": 200, "masked_tokens": 150.0, "loss_tokens": 60.0,
             "registry": {"decision": "ok_attribution"}},
    "codeA": {"chat_tok": 1.0, "clean": False, "view_tokens": 500, "masked_tokens": 400.0, "loss_tokens": 100.0,
              "registry": {"decision": "needs_legal"}},
    "webA": {"chat_tok": 0.1, "clean": True, "view_tokens": 400, "masked_tokens": 5.0, "loss_tokens": 1.0,
             "registry": {"decision": "ok"}},
}


@pytest.fixture()
def vtree(tree):
    tmp, spec = tree
    data = tmp / "data"
    for b, n in (("B1", 60), ("B2", 90)):
        _write_idx(str(data / "chat" / b / "x" / "s_0000_text_document"), n)
    # masked views of the ChatML sources (the stage shards' tokens: the audit's view tokens)
    for src, toks in (("webB", [200]), ("codeA", [400, 100])):
        for i, t in enumerate(toks):
            _write_idx(str(data / "v8ml-fresh-masked/s3" / f"coll/{src}/megatron-lm/shard_{i:04d}_text_document"), t)
    (tmp / "audit.json").write_text(json.dumps({"sources": AUDIT}))
    d = yaml.safe_load(spec.read_text())
    d["groups"]["CH"] = {"sources": {}, "max_epochs": 2.0, "extra": [
        {"name": "B1", "glob": "chat/B1/*/*_text_document.idx", "group_fraction": 0.5},
        {"name": "B2", "glob": "chat/B2/*/*_text_document.idx", "group_fraction": 0.5},
        {"name": "CH_v8_sft_masked", "glob": "v8m/s3", "group_fraction": 0.3, "todo": "data"}]}
    d["fixed"] = ["G7", "CH"]
    d["masked_views"] = {"audit": str(tmp / "audit.json"), "path_map": "v8ml-stages/s3=v8ml-fresh-masked/s3",
                         "scope": "clean", "max_epochs": 2.0, "replaces": ["CH_v8_sft_masked"]}
    d["arms"]["V"] = {"shares": {"CH": 0.2, "G5": 0.05}, "extras": ["CH", "G5"], "extra_fractions": FRACS,
                      "masked_views": {"fraction": {"clean": 0.5, "all": 0.7}, "split": "tokens"}}
    spec.write_text(yaml.safe_dump(d))
    return tmp, spec


def _build(vtree, *args, arm="V"):
    tmp, spec = vtree
    out = tmp / "out"
    with pytest.warns(UserWarning, match="TODO-data"):
        rc = bam.main(["--spec", str(spec), "--out-dir", str(out), "--arm", arm, "--anneal-tokens", str(T), *args])
    return rc, out


def _manifest(out, arm="V"):
    return json.loads((out / f"t_{arm}_mn5.manifest.json").read_text())


def test_views_move_sources_clean_scope(vtree):
    rc, out = _build(vtree)
    assert rc == 0
    m = _manifest(out)
    mv = m["masked_views"]
    assert mv["scope"] == "clean" and mv["moved"] == ["webB"] and mv["fraction"] == 0.5
    assert mv["usable_ratio"]["webB"] == pytest.approx(0.75) and len(mv["audit_sha256"]) == 64
    src = {(s["group"], s["source"]): s for s in m["sources"]}
    # no double counting: webB is only in CH (as its masked view), its stage shards are not in the mix
    assert ("G1", "webB") not in src and ("CH", "CHv:webB") in src
    mix = (out / "t_V_mn5.txt").read_text()
    assert "v8ml-stages/s3/coll/webB" not in mix and "v8ml-fresh-masked/s3/coll/webB" in mix
    assert "CH_v8_sft_masked" not in {s for _, s in src}
    v = src[("CH", "CHv:webB")]
    assert v["share"] == pytest.approx(0.2 * 0.5) and v["tokens"] == 150 and v["max_epochs"] == 2.0
    assert v["epochs"] == pytest.approx(0.1 * T / 150)
    assert src[("CH", "B1")]["share"] == pytest.approx(0.2 * 0.5 * 0.6)
    assert sum(m["group_shares"].values()) == pytest.approx(1.0)
    assert sum(float(line.split()[0]) for line in mix.splitlines()) == pytest.approx(100.0)


def test_scope_all_and_switch(vtree):
    rc, out = _build(vtree, "--view-scope", "all")
    assert rc == 0
    m = _manifest(out)
    assert m["masked_views"]["scope"] == "all" and m["masked_views"]["moved"] == ["codeA", "webB"]
    assert m["masked_views"]["fraction"] == 0.7                                 # the scope's own fraction
    assert m["group_shares"]["G3"] == pytest.approx(0.0)                        # codeA was G3's only source
    src = {s["source"]: s for s in m["sources"]}
    # split by usable tokens: 400 (codeA) vs 150 (webB)
    assert src["CHv:codeA"]["share"] / src["CHv:webB"]["share"] == pytest.approx(400 / 150)
    assert src["CHv:codeA"]["share"] + src["CHv:webB"]["share"] == pytest.approx(0.2 * 0.7)


def test_missing_view_files_and_epoch_cap(vtree):
    tmp, spec = vtree
    import shutil

    shutil.rmtree(tmp / "data" / "v8ml-fresh-masked" / "s3" / "coll" / "webB")
    with pytest.raises(SystemExit, match="view shard"):
        _build(vtree)
    rc, out = _build(vtree, "--no-tokens")                     # offline: weights only, split by the audit tokens
    assert rc == 0 and _manifest(out)["masked_views"]["moved"] == ["webB"]
    # a cap violation of a view publishes nothing
    _write_idx(str(tmp / "data/v8ml-fresh-masked/s3/coll/webB/megatron-lm/shard_0000_text_document"), 200)
    with pytest.warns(UserWarning, match="TODO-data"):
        rc = bam.main(["--spec", str(spec), "--out-dir", str(tmp / "out2"), "--arm", "V", "--anneal-tokens", "1e4"])
    assert rc == 2 and not (tmp / "out2" / "t_V_mn5.txt").exists()
    fail = json.loads((tmp / "out2" / "t_V_mn5.failed.json").read_text())
    assert any("CHv:webB" in f for f in fail["failures"])


@pytest.mark.parametrize("scope,select", [("clean", "chatml_clean"), ("all", "chatml_all")])
def test_ledger_and_builder_agree(vtree, scope, select):
    """Sampled tokens per group / source / block: the builder's mix = the ledger's phase (same shares, extras,
    views), for both licence scopes."""
    tmp, spec = vtree
    rc, out = _build(vtree, "--view-scope", scope)
    assert rc == 0
    m = _manifest(out)
    frac = {"clean": 0.5, "all": 0.7}[scope]
    cfg = {"spec": str(spec), "inventory": str(tmp / "inv.json"), "gpu_h_per_btok": 71.0,
           "retention": {"plan": {"default": 1.0}}, "loss_frac_default": {"chat": 0.5, "text": 1.0},
           "components": {"chat": ["B1", "B2"]}, "audit": str(tmp / "audit.json"), "masked_view_cap": 2.0,
           "scenarios": [{"name": "v", "tokens": T, "phases": [{
               "name": "all", "frac": 1.0, "shares": {"CH": 0.2, "G5": 0.05}, "extras": ["CH", "G5"],
               "extra_fractions": FRACS, "masked_views": {"fraction": frac, "select": select, "split": "tokens"}}]}]}
    (tmp / "ledger.yaml").write_text(yaml.safe_dump(cfg))
    lc = tl.LedgerConfig.load(str(tmp / "ledger.yaml"))
    assert tl.scan(lc) == 0
    inv = tl.Inventory(lc.inventory)
    P = tl.ledger(lc, inv)["scenarios"][0]["phases"][0]
    assert sorted(P["moved"]) == m["masked_views"]["moved"]
    for g, v in m["group_shares"].items():
        assert P["shares"].get(g, 0.0) == pytest.approx(v, abs=1e-12), g
    ledger_tok = {}
    for g, G in P["groups"].items():
        for n, e in G["extras"].items():
            ledger_tok[(g, n)] = (e["sampled"], e["sampled_today"])
        for s, b in G["base"].items():
            ledger_tok[(g, s)] = (b["sampled"], b["sampled"])
    built = {(s["group"], s["source"]): s["share"] * T for s in m["sources"]}
    assert set(built) == {k for k, v in ledger_tok.items() if v[0] > 0}
    for k, tok in built.items():
        assert tok == pytest.approx(ledger_tok[k][0]), k
        assert tok == pytest.approx(ledger_tok[k][1]), k          # every block exists: planned = today
    # the view's unique tokens agree too (usable = audit masked tokens)
    for s in m["sources"]:
        if s["source"].startswith("CHv:"):
            assert s["tokens"] == pytest.approx(inv.extra[s["source"]]["tokens"])


def test_select_view_sources_rules():
    assert bam.select_view_sources(AUDIT, "clean") == ["webB"]
    assert bam.select_view_sources(AUDIT, "all") == ["codeA", "webB"]
    assert bam.select_view_sources(AUDIT, "all", exclude=["codeA"]) == ["webB"]
    assert bam.select_view_sources(AUDIT, "all", candidates={"webB"}) == ["webB"]
    excl = {**AUDIT, "glaive": {"chat_tok": 1.0, "clean": False, "registry": {"decision": "exclude"}}}
    assert "glaive" not in bam.select_view_sources(excl, "all")


# ---------------------------------------------------------------- build_masked_views.py (the view build job)
IDS = {"im_start": 19, "assistant": 1500, "nl": 1600, "im_end": 20}


def _write_chat_shard(prefix: str, docs: int = 3) -> int:
    """A shard of ChatML conversations (user + assistant turn each) with real tokens; returns its token count."""
    import os

    import numpy as np

    sys.path.insert(0, str(ROOT / "scripts" / "flag_decontam"))
    from common import write_index  # noqa: E402

    conv = [19, 1501, 1600, 2001, 2002, 20, 1600, 19, 1500, 1600, 2003, 2004, 2005, 20, 2]
    toks = np.array(conv * docs, np.int32)
    lengths = np.full(docs, len(conv), np.int32)
    pointers = (np.arange(docs, dtype=np.int64) * len(conv) * 4)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    write_index(prefix + ".idx", 4, lengths, pointers, np.arange(docs + 1, dtype=np.int64))
    toks.tofile(prefix + ".bin")
    return int(toks.size)


def test_build_masked_views_job(vtree, monkeypatch, capsys):
    import build_masked_views as bmv
    import mask_chatml_shards as mcs

    tmp, spec = vtree
    data = tmp / "data"
    rel = "coll/webB/megatron-lm/shard_0000_text_document"
    n = _write_chat_shard(str(data / "v8ml-fresh-7/s3" / rel))
    out = data / "v8ml-fresh-7-masked/s3"
    # dry run: the plan, nothing written
    assert bmv.main(["--spec", str(spec), "--fresh-tag", "-7", "--dry-run", "--count-tokens"]) == 0
    rep = json.loads(capsys.readouterr().out.split("\n[masked-views]")[0])
    assert rep["sets"] == ["webB"] and rep["status"]["webB"] == {
        "shards": 1, "fresh_present": 1, "masked": 0, "stage_tokens": 200, "fresh_tokens": n, "fresh_docs": 3}
    assert rep["view_path_map"] == "v8ml-stages/s3=v8ml-fresh-7-masked/s3" and not out.exists()
    # scope all: codeA has no fresh view -> refused
    monkeypatch.setattr(mcs, "chatml_ids", lambda tok: IDS)
    with pytest.raises(SystemExit, match="fresh view"):
        bmv.main(["--spec", str(spec), "--fresh-tag", "-7", "--scope", "all", "--workers", "1"])
    # build (clean): the view + its sidecar, the manifest
    assert bmv.main(["--spec", str(spec), "--fresh-tag", "-7", "--workers", "1"]) == 0
    meta = json.loads((out / (rel + ".lossmask.json")).read_text())
    assert meta["docs_with_turns"] == 3 and meta["zeroed_bad_target_docs"] == 0
    man = json.loads((out / "masked_views_manifest.clean.json").read_text())
    assert man["complete"] and man["sets_meta"]["webB"]["views"] == 1 and man["scope"] == "clean"
    # the mix builder reads the view through the view path map
    # (the fresh view has 45 tokens, x 0.75 usable: a 2x cap at 100 anneal tokens x 10 % CH views)
    rc, mixdir = _build(vtree, "--view-path-map", man["view_path_map"], "--anneal-tokens", "100")
    assert rc == 0 and str(out / rel) in (mixdir / "t_V_mn5.txt").read_text()
    assert _manifest(mixdir)["masked_views"]["path_map"] == [["v8ml-stages/s3", "v8ml-fresh-7-masked/s3"]]
