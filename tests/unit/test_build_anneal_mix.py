"""scripts/posttrain/anneal/build_anneal_mix.py: group-based anneal mixes from the stage mix (README §3.3 / §4.2)."""

from __future__ import annotations

import csv
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "posttrain" / "anneal" / "build_anneal_mix.py"
spec_ = importlib.util.spec_from_file_location("build_anneal_mix", SCRIPT)
bam = importlib.util.module_from_spec(spec_)
sys.modules["build_anneal_mix"] = bam
spec_.loader.exec_module(bam)

# source -> (category, group, [shard token counts])
SOURCES = {
    "webA": ("web", "G1", [100, 300]),
    "webB": ("web", "G1", [200]),
    "mathA": ("math", "G2", [50]),
    "codeA": ("code", "G3", [400, 100]),
    "ml": ("multilingual", "G6", [300]),
}
BASE_W = {"webA": 30.0, "webB": 20.0, "mathA": 10.0, "codeA": 20.0, "ml": 20.0}


def _write_idx(prefix: str, n_tokens: int, docs: int = 4) -> None:
    from_ = ROOT / "scripts" / "flag_decontam"
    sys.path.insert(0, str(from_))
    from common import write_index  # noqa: E402

    lengths = np.full(docs, n_tokens // docs, np.int32)
    lengths[-1] += n_tokens - lengths.sum()
    pointers = np.concatenate([[0], np.cumsum(lengths[:-1]) * 4]).astype(np.int64)
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    write_index(prefix + ".idx", 4, lengths, pointers, np.arange(docs + 1, dtype=np.int64))
    open(prefix + ".bin", "wb").close()


@pytest.fixture()
def tree(tmp_path):
    data = tmp_path / "data"
    report = ["category\tname\tratio_pct\ttokens_B\tshards\tepochs_at_total\tdir"]
    mix = []
    for src, (cat, _, toks) in SOURCES.items():
        d = data / "coll" / src / "megatron-lm"
        report.append(f"{cat}\t{src}\t1\t1\t{len(toks)}\t1\t{d}")
        tot = sum(toks)
        for i, t in enumerate(toks):
            rel = f"coll/{src}/megatron-lm/shard_{i:04d}_text_document"
            for root in ("v8ml-stages/s3", "v8ml-fresh/s3"):
                # fresh views: half the tokens of the stage views, other proportions inside the source
                _write_idx(str(data / root / rel), t if root.endswith("stages/s3") else t // (2 + i))
            mix.append(f"{BASE_W[src] * t / tot:.10f} {data / 'v8ml-stages/s3' / rel}")
    (tmp_path / "report.tsv").write_text("\n".join(report) + "\n")
    (tmp_path / "base.txt").write_text("\n".join(mix) + "\n")
    _write_idx(str(data / "new" / "rc" / "megatron-lm" / "shard_0000_text_document"), 80)
    spec = {
        "mix_name": "t",
        "data_root": str(data),
        "base_datamix": str(tmp_path / "base.txt"),
        "source_report": str(tmp_path / "report.tsv"),
        "fixed": ["G7"],
        "groups": {
            "G1": {"sources": {"webA": 2.0, "webB": 1.0}},
            "G2": {"sources": {"mathA": 1.0},
                   "extra": [{"name": "todo_solutions", "glob": "missing/*/megatron-lm", "group_fraction": 0.5,
                              "todo": "data"}]},
            "G3": {"sources": {"codeA": 1.0}},
            "G5": {"sources": {}, "extra": [{"name": "rc", "glob": "new/rc/megatron-lm", "group_fraction": 1.0}]},
            "G6": {"sources": {"ml": 1.0}},
            "G7": {"sources": {}},
        },
        "arms": {"M0": {}, "G1": {"boost": {"G1": 0.1}}, "G5": {"boost": {"G5": 0.05}},
                 "Q": {"quality": ["G1"]}, "S": {"shares": {"G1": 0.2, "G3": 0.4}}},
    }
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    return tmp_path, p


def _read(path):
    return [(float(w), p) for w, p in (line.split() for line in open(path) if line.strip())]


def _run(tree, *args):
    tmp, spec = tree
    out = tmp / "out"
    with pytest.warns(UserWarning, match="TODO-data"):
        assert bam.main(["--spec", str(spec), "--out-dir", str(out), *args]) == 0
    return out


def test_m0_is_the_base_mix_exactly(tree):
    out = _run(tree, "--arm", "M0", "--no-tokens")
    base = _read(tree[0] / "base.txt")
    m0 = _read(out / "t_M0_mn5.txt")
    assert [p for _, p in m0] == [p for _, p in base]
    np.testing.assert_allclose([w for w, _ in m0], [w for w, _ in base], rtol=1e-9)


def test_boost_and_fixed_groups(tree):
    out = _run(tree, "--all-arms", "--no-tokens")
    rows = {r["arm"]: {k: float(v) for k, v in r.items() if k != "arm"} for r in csv.DictReader(open(out / "t_arms.csv"))}
    m0, g1 = rows["M0"], rows["G1"]
    assert m0["w_G1"] == pytest.approx(0.5) and m0["w_G7"] == 0.0
    assert g1["w_G1"] == pytest.approx(0.6)
    # the other groups scale down by the same factor (0.5 - 0.1) / 0.5
    for g in ("G2", "G3", "G6"):
        assert g1[f"w_{g}"] == pytest.approx(m0[f"w_{g}"] * 0.8)
    assert sum(g1.values()) == pytest.approx(1.0)
    # G5 exists only as an extra: its arm includes it (token-weighted), M0 does not
    g5 = _read(out / "t_G5_mn5.txt")
    assert any("new/rc" in p for _, p in g5) and not any("new/rc" in p for _, p in _read(out / "t_M0_mn5.txt"))
    assert sum(w for w, p in g5 if "new/rc" in p) == pytest.approx(5.0)
    # absolute shares: unnamed groups keep their relative base shares in the remainder
    s = rows["S"]
    assert s["w_G1"] == pytest.approx(0.2) and s["w_G3"] == pytest.approx(0.4)
    assert s["w_G2"] / s["w_G6"] == pytest.approx(m0["w_G2"] / m0["w_G6"])
    for arm in rows:
        assert sum(w for w, _ in _read(out / f"t_{arm}_mn5.txt")) == pytest.approx(100.0)


def test_quality_multipliers_inside_a_group(tree):
    out = _run(tree, "--arm", "Q", "--no-tokens")
    q = _read(out / "t_Q_mn5.txt")
    web_a = sum(w for w, p in q if "/webA/" in p)
    web_b = sum(w for w, p in q if "/webB/" in p)
    assert web_a + web_b == pytest.approx(50.0)          # the group share is kept
    assert web_a / web_b == pytest.approx(2.0 * 30 / 20)  # base ratio x the multipliers


def test_path_map_respreads_by_fresh_tokens(tree):
    out = _run(tree, "--arm", "M0", "--path-map", "v8ml-stages/s3=v8ml-fresh/s3", "--check-exists")
    m0 = _read(out / "t_M0_mn5.txt")
    assert all("v8ml-fresh/s3" in p for _, p in m0)
    code = [(w, p) for w, p in m0 if "/codeA/" in p]
    assert sum(w for w, _ in code) == pytest.approx(20.0)   # the source keeps its weight
    # spread by the fresh shards' tokens (400 // 2 = 200 and 100 // 3 = 33), not the stage weights (4 : 1)
    assert code[0][0] / code[1][0] == pytest.approx(200 / 33)
    rep = (out / "t_M0_mn5.report.tsv").read_text()
    assert "codeA" in rep and "0.000" in rep


def test_unclassified_source_fails(tree):
    tmp, spec = tree
    d = yaml.safe_load(spec.read_text())
    del d["groups"]["G6"]["sources"]["ml"]
    spec.write_text(yaml.safe_dump(d))
    with pytest.raises(SystemExit, match="in no group"):
        bam.main(["--spec", str(spec), "--out-dir", str(tmp / "o"), "--arm", "M0", "--no-tokens"])


def test_group_without_sources_fails(tree):
    tmp, spec = tree
    with pytest.raises(SystemExit, match="no source"):
        bam.main(["--spec", str(spec), "--out-dir", str(tmp / "o"), "--no-tokens", "--arm-shares", "X:G7=0.1"])


def test_shares_csv(tree):
    tmp, _ = tree
    (tmp / "d2.csv").write_text("arm,w_G1,w_G2,w_G3,w_G5,w_G6,w_G7\nD2_01,0.3,0.1,0.3,0.1,0.2,0\n")
    out = _run(tree, "--shares-csv", str(tmp / "d2.csv"), "--no-tokens")
    rows = {r["arm"]: r for r in csv.DictReader(open(out / "t_arms.csv"))}
    assert float(rows["D2_01"]["w_G3"]) == pytest.approx(0.3)
    assert sum(w for w, _ in _read(out / "t_D2_01_mn5.txt")) == pytest.approx(100.0)


def test_default_shares_put_the_chat_group_into_every_arm(tree):
    """Single-phase anneal: default_shares {CH: 0.1} -> every arm carries CH at 10 % (fixed under boosts), an arm with
    its own CH share overrides it; extras of other groups stay out of M0."""
    tmp, spec = tree
    d = yaml.safe_load(spec.read_text())
    _write_idx(str(tmp / "data" / "chat" / "B1" / "x" / "s_0000_text_document"), 60)
    d["groups"]["CH"] = {"sources": {}, "extra": [
        {"name": "B1", "glob": "chat/B1/*/*_text_document.idx", "group_fraction": 0.5},
        {"name": "B2", "glob": "chat/B2/*/*_text_document.idx", "group_fraction": 0.5, "todo": "data"}]}
    d["fixed"] = ["G7", "CH"]
    d["default_shares"] = {"CH": 0.1}
    d["arms"].update({"NC": {"shares": {"CH": 0.0}}, "CH20": {"shares": {"CH": 0.2}}})
    spec.write_text(yaml.safe_dump(d))
    out = _run(tree, "--all-arms", "--no-tokens")
    rows = {r["arm"]: {k: float(v) for k, v in r.items() if k != "arm"} for r in csv.DictReader(open(out / "t_arms.csv"))}
    m0, nc, g1, ch20 = rows["M0"], rows["NC"], rows["G1"], rows["CH20"]
    assert m0["w_CH"] == pytest.approx(0.1) and nc["w_CH"] == 0.0 and ch20["w_CH"] == pytest.approx(0.2)
    assert g1["w_CH"] == pytest.approx(0.1) and g1["w_G1"] == pytest.approx(m0["w_G1"] + 0.1)
    for g in ("G2", "G3", "G6"):
        assert m0[f"w_{g}"] == pytest.approx(nc[f"w_{g}"] * 0.9)
    m0_lines = _read(out / "t_M0_mn5.txt")
    assert sum(w for w, p in m0_lines if "/chat/" in p) == pytest.approx(10.0)    # B1 alone (B2 missing)
    assert not any("new/rc" in p for _, p in m0_lines)                             # G5's extra not in M0
    nc_lines = _read(out / "t_NC_mn5.txt")
    base = _read(tmp / "base.txt")
    np.testing.assert_allclose([w for w, _ in nc_lines], [w for w, _ in base], rtol=1e-9)


def test_epoch_caps_and_ramp(tree):
    """Extras over their max_epochs: mix not written (exit 2) / written in warn mode; a ramp sums both phases."""
    tmp, spec = tree
    d = yaml.safe_load(spec.read_text())
    d["groups"]["G5"]["extra"][0]["max_epochs"] = 2           # rc: 80 tokens
    d["ramps"] = {"r": {"start_frac": 0.7, "early": "M0", "late": "G5", "min_late_share": {"G5": 0.05}},
                  "bad": {"start_frac": 0.7, "early": "M0", "late": "G5", "min_late_share": {"G5": 0.10}}}
    spec.write_text(yaml.safe_dump(d))
    out = tmp / "out"

    def run(*args):
        with pytest.warns(UserWarning):
            return bam.main(["--spec", str(spec), "--out-dir", str(out), *args])

    assert run("--arm", "G5", "--anneal-tokens", "1000") == 0                    # 0.05 x 1000 / 80 = 0.625
    rep = (out / "t_G5_mn5.report.tsv").read_text().splitlines()
    assert rep[0].endswith("max_epochs") and any(r.startswith("G5\trc\t") and r.endswith("\t2") for r in rep)
    (out / "t_G5_mn5.txt").unlink()
    assert run("--arm", "G5", "--anneal-tokens", "10000") == 2                   # 6.25 > 2
    assert not (out / "t_G5_mn5.txt").exists()
    assert run("--arm", "G5", "--anneal-tokens", "10000", "--epoch-caps", "warn") == 0
    assert (out / "t_G5_mn5.txt").exists()
    # ramp: G5 only in the late 30 %: 0.05 x 0.3 x T / 80
    assert run("--ramp", "r", "--anneal-tokens", "10000") == 0                   # 1.875
    assert run("--ramp", "r", "--anneal-tokens", "20000") == 2                   # 3.75
    with pytest.raises(SystemExit, match="late arm G5 has G5"):
        run("--ramp", "bad", "--anneal-tokens", "1000")
