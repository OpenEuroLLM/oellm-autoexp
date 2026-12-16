"""synthgen_export.py: stats + export per task, masked shards per block, shard check, spot rows, per-part metric
(CPU; the build needs the local tokenizer-256k-agent copy, else skipped)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/posttrain/traces/synthgen_export.py"
TOK = Path("~/.cache/oellm/tokenizers/tokenizer-256k-agent").expanduser()


def _rec(i, keep, gen):
    rows = [{"id": f"x{i}", "messages": [{"role": "user", "content": f"Question {i}?"},
                                         {"role": "assistant", "content": f"Answer {i}."}], "meta": {}}]
    return {"id": f"x{i}", "gen": gen, "keep": keep, "rows": rows if keep else []}


@pytest.mark.skipif(not TOK.exists(), reason="no local tokenizer-256k-agent")
def test_export_end_to_end(tmp_path):
    synth = tmp_path / "synth"
    for task, n in (("nothink", 30), ("mtif", 10)):
        (synth / task).mkdir(parents=True)
        with open(synth / task / f"{task}.jsonl", "w") as f:
            for i in range(n):
                f.write(json.dumps(_rec(i, i % 5 != 0 or task == "mtif", task)) + "\n")
    (synth / "_runs/segments").mkdir(parents=True)
    (synth / "_runs/segments/partA.jsonl").write_text(
        json.dumps({"start": 0, "end": 7200, "provenance": {"nodes": ["a", "b"]}}) + "\n")
    plan = {"out_root": str(synth), "items": {}, "tasks": [
        {"name": "nothink", "block": "B1_general", "part": "A", "runner": "synth", "gen": "nothink", "target": 30},
        {"name": "mtif", "block": "B3_if", "part": "A", "runner": "synth", "gen": "mtif", "target": 10},
        {"name": "identity", "block": None, "part": "A", "runner": "synth", "gen": "identity", "target": 3}]}
    (tmp_path / "plan.yaml").write_text(yaml.safe_dump(plan))
    r = subprocess.run([sys.executable, str(SCRIPT), "--plan", str(tmp_path / "plan.yaml"), "--parts", "A",
                        "--no-image", "--chat-root", str(tmp_path / "chat"), "--tokenizer", str(TOK),
                        "--workers", "1"], cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((synth / "_runs/export_synth_ds41_t1_A.json").read_text())
    assert rep["tasks"]["nothink"]["kept_rows"] == 24 and rep["blocks"]["B1_general"]["train"]["docs"] == 24
    assert rep["tasks"]["mtif"]["tokens"] == rep["blocks"]["B3_if"]["train"]["tokens"] > 0
    m = rep["parts_metric"]["A"]
    assert m["node_hours"] == 4.0 and m["kept_tokens"] == rep["tasks"]["nothink"]["tokens"] + rep["tasks"]["mtif"]["tokens"]
    assert len((synth / "_runs/spot_synth_ds41_t1/B1_general.jsonl").read_text().splitlines()) == 20
    assert (synth / "_runs/check_synth_ds41_t1.json").exists()
    assert not (tmp_path / "chat/identity").exists()
