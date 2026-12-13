"""scripts/posttrain/evals/mode_compliance.py scoring."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("mode_compliance", ROOT / "scripts/posttrain/evals/mode_compliance.py")
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def test_classify_and_score():
    think_ok = {"text": "<think>\nreason\n</think>\n\nanswer", "finish_reason": "stop"}
    empty = {"text": "<think>\n\n</think>\n\nanswer", "finish_reason": "stop"}
    unclosed = {"text": "<think>\nreason forever", "finish_reason": "length"}
    rows = [
        {"id": 1, "lang": "de", "mode": "think", "samples": [think_ok, empty]},
        {"id": 2, "lang": "fr", "mode": "think", "samples": [unclosed]},
        {"id": 1, "lang": "de", "mode": "no_think", "samples": [empty, {"text": "plain answer"}]},
        {"id": 2, "lang": "fr", "mode": "no_think", "samples": [think_ok]},
        {"id": 1, "mode": "none", "samples": [think_ok, empty]},
    ]
    res = mc.score(rows)
    assert res["think"]["compliance"] == round(1 / 3, 4) and res["think"]["unclosed"] == round(1 / 3, 4)
    assert res["think"]["cap_hits"] == round(1 / 3, 4)
    assert res["no_think"]["compliance"] == round(2 / 3, 4)
    assert res["no_think/de"]["compliance"] == 1.0 and res["no_think/fr"]["compliance"] == 0.0
    assert res["none"]["think_rate"] == 0.5 and "compliance" not in res["none"]
    assert res["gate"]["pass"] is False and res["gate"]["worst"]["no_think"]["set"] == "no_think/fr"
