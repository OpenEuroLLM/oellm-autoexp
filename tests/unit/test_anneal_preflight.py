"""scripts/posttrain/anneal/anneal_preflight.py: the read-only checks on a mock tree (--dry-run-root)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "posttrain" / "anneal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import anneal_preflight as pf  # noqa: E402
from test_build_anneal_mix import _write_idx  # noqa: E402


def test_prefix_sidecar_and_export_checks(tmp_path):
    root = str(tmp_path)
    pre = "/gpfs/data/anneal_sources/chat_sft_v1/B1_general/x/s_0000_text_document"
    q = pf.P(pre, root)
    _write_idx(q, 40)
    assert pf.check_prefix(pre, root, chat=False) == []
    assert "without .lossmask" in pf.check_prefix(pre, root, chat=True)[0]
    np.zeros(40, np.uint8).tofile(q + ".lossmask")
    Path(q + ".lossmask.json").write_text(json.dumps({"num_tokens": 40}))
    assert pf.check_prefix(pre, root, chat=True) == []
    Path(q + ".lossmask.json").write_text(json.dumps({"num_tokens": 41}))
    assert "sidecar num_tokens" in pf.check_prefix(pre, root, chat=True)[0]
    # an export: ready marker, template, both stop ids in generation_config
    e = "/gpfs/exports/m"
    d = Path(pf.P(e, root))
    d.mkdir(parents=True)
    (d / ".downstream_ready").write_text("")
    (d / "chat_template.jinja").write_text("x")
    (d / "added_tokens.json").write_text(json.dumps({"<eos>": 2, "<|im_end|>": 20}))
    (d / "generation_config.json").write_text(json.dumps({"eos_token_id": [2]}))
    cfg = pf.PreflightConfig(targets=[], exports=[e])
    rep = pf.Report("x")
    pf.check_exports(cfg, rep, root)
    assert rep.rows[0][0] == "FAIL" and "<|im_end|> (20)" in rep.rows[0][2]
    (d / "generation_config.json").write_text(json.dumps({"eos_token_id": [2, 20]}))
    rep = pf.Report("x")
    pf.check_exports(cfg, rep, root)
    assert rep.rows[0][0] == "PASS"


def test_main_decay_tracker_states(tmp_path):
    root = str(tmp_path)
    ck = "/gpfs/main/ckpt"
    d = Path(pf.P(ck, root))
    (d / "iter_0125000").mkdir(parents=True)
    (d / "iter_0125000" / ".metadata").write_text("")
    t = pf.Target(name="m", config="x", kind="main_decay")
    c = {"backend": {"megatron": {"load": ck}}, "aux": {"branch_it": 125000}}
    for it, want in ((124000, "WARN"), (125000, "PASS"), (126000, "FAIL")):
        (d / "latest_checkpointed_iteration.txt").write_text(str(it))
        rep = pf.Report("m")
        pf.check_ckpt(t, c, rep, root)
        assert rep.rows[0][0] == want, (it, rep.rows)


def test_renders_the_real_configs(tmp_path):
    """Every target of the shipped config renders here; on an empty root everything is reported, nothing crashes."""
    cfg_path = ROOT / "config/posttrain/anneal_preflight/v1.yaml"
    d = yaml.safe_load(cfg_path.read_text())
    d["targets"] = [t for t in d["targets"] if t["name"] in ("main_decay_from_125000", "micro_K")]
    p = tmp_path / "pf.yaml"
    p.write_text(yaml.safe_dump(d))
    out = tmp_path / "r.json"
    rc = pf.main(["--config", str(p), "--dry-run-root", str(tmp_path / "root"), "--json", str(out)])
    assert rc == 1
    reps = {r["target"]: r["rows"] for r in json.loads(out.read_text())}
    for name in ("main_decay_from_125000", "micro_K"):
        assert reps[name][0][0] == "PASS", reps[name][0]          # render
    assert any(i == "mix manifest" or (i == "mix" and s == "FAIL") for s, i, _ in reps["micro_K"])
    rendered = next(dd for s, i, dd in reps["main_decay_from_125000"] if i == "rendered")
    assert "phase_transition_iterations=23691,125000" in rendered and "train_iters=149011" in rendered
    assert os.path.exists(out)
