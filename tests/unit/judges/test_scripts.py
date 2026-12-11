"""CLI scripts of the judge harness against the mock judge: judge_pairs (+ gold metaeval), judge_metaeval on a
bench export, build_calibration_pairs, rubric_gen generate / score."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

EVALS = Path(__file__).resolve().parents[3] / "scripts" / "posttrain" / "evals"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, EVALS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _w(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_judge_pairs_with_gold(tmp_path, mock_judge):
    m = mock_judge()
    pairs = _w(tmp_path / "p.jsonl", [
        {"id": "1", "prompt": "q x", "a": "GOOD", "b": "plain", "gold": "a", "source": "s", "category": "c1"},
        {"id": "2", "prompt": "q", "a": "plain", "b": "GOOD", "gold": "b", "source": "s", "category": "c2"},
        {"id": "3", "prompt": "q", "a": "GOOD", "b": "plain", "gold": "b", "source": "s", "category": "c2"}])
    out = tmp_path / "r.jsonl"
    assert _load("judge_pairs").main(["--pairs", str(pairs), "--out", str(out), "--judge-url", m.url,
                                      "--template", "pairwise_short", "--metaeval", str(tmp_path / "rep.md"),
                                      "--cache", str(tmp_path / "c.jsonl")]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["final"] for r in rows] == ["a", "b", "a"] and all(r["consistent"] for r in rows)
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["accuracy_decisive"] == pytest.approx(2 / 3) and rep["by_category"]["c2"]["n"] == 2
    assert _load("judge_metaeval").main(["--pairs", str(pairs), "--results", str(out)]) == 0


def test_metaeval_on_export_writes_pairs(tmp_path):
    export = {"format": "judge-calibration-export/v1",
              "items": [{"id": "x", "prompt": "q", "a": "aa", "b": "b", "lang": "en", "category": "chat"}],
              "labels": [{"labeller": "u1", "id": "x", "v": "a"}, {"labeller": "u2", "id": "x", "v": "a"}]}
    (tmp_path / "e.json").write_text(json.dumps(export))
    res = _w(tmp_path / "j.jsonl", [{"id": "x", "verdict_ab": "A>B", "verdict_ba": "A>B", "score_a": 0.75,
                                     "consistent": True, "final": "a"}])
    assert _load("judge_metaeval").main(["--export", str(tmp_path / "e.json"), "--results", str(res),
                                         "--write-pairs", str(tmp_path / "pairs.jsonl"),
                                         "--out", str(tmp_path / "rep.md")]) == 0
    assert json.loads((tmp_path / "pairs.jsonl").read_text())["gold"] == "a"
    js = json.loads((tmp_path / "rep.json").read_text())
    assert js["judges"][str(res)]["accuracy_decisive"] == 1.0 and js["human"]["fleiss_kappa"] == 1.0


def test_build_calibration_pairs(tmp_path):
    a = _w(tmp_path / "a.jsonl", [{"id": str(i), "prompt": f"q{i}", "response": f"answer A {i}", "lang": "English"}
                                  for i in range(10)] + [{"id": "same", "prompt": "q", "response": "x"}])
    b = _w(tmp_path / "b.jsonl", [{"id": str(i), "prompt": f"q{i}", "response": f"answer B {i}"} for i in range(8)]
           + [{"id": "same", "prompt": "q", "response": "x"}])
    out = tmp_path / "cal.jsonl"
    assert _load("build_calibration_pairs").main(["--out", str(out), "--responses", f"MA={a}",
                                                  "--responses", f"MB={b}", "--seed", "1"]) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    meta = [json.loads(x) for x in out.with_suffix(".meta.jsonl").read_text().splitlines()]
    assert len(rows) == 8 and set(rows[0]) == {"id", "prompt", "a", "b", "lang", "category"}
    assert rows[0]["lang"] == "en"
    assert {m["a_model"] for m in meta} == {"MA", "MB"}  # randomised sides
    for r, mt in zip(rows, meta):
        assert ("answer A" in r["a"]) == (mt["a_model"] == "MA")


def test_rubric_gen_generate_and_score(tmp_path, mock_judge):
    m = mock_judge()
    mod = _load("rubric_gen")
    pool = _w(tmp_path / "pool.jsonl", [{"id": "p1", "prompt": "Capital of France?", "reference": "Paris"}])
    rub = tmp_path / "rub.jsonl"
    assert mod.main(["generate", "--prompts", str(pool), "--out", str(rub), "--judge-url", m.url]) == 0
    n = len(m.requests)
    assert mod.main(["generate", "--prompts", str(pool), "--out", str(rub), "--judge-url", m.url]) == 0
    assert len(m.requests) == n  # resumable: p1 done
    row = json.loads(rub.read_text().splitlines()[0])
    assert len(row["rubric"]) == 5 and row["rubric_version"] == "rubricgen-oellm1"
    resp = _w(tmp_path / "resp.jsonl", [{"id": "p1", "response": "Paris, France", "k": 0},
                                        {"id": "p1", "response": "Lyon", "k": 1}])
    out = tmp_path / "scores.jsonl"
    assert mod.main(["score", "--rubrics", str(rub), "--responses", str(resp), "--out", str(out),
                     "--judge-url", m.url, "--template", "rubric_batch"]) == 0
    s = [json.loads(x) for x in out.read_text().splitlines()]
    assert s[0]["score"] > s[1]["score"] and s[0]["k"] == 0
