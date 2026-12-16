"""Record schema v1: v0 records (synth/ and tool generators) stay readable; every drop string today's generators
emit maps to a typed reason (synthgen_unification.md §3.4, §8)."""

import ast
import json

import pytest

from synthgen_helpers import ROOT

from oellm_autoexp.synthgen.record import (DropReason, Record, append_record, count_items, iter_records,
                                           read_records)

SYNTH_V0 = {"id": "x1", "gen": "nothink", "keep": False, "drop": ["lang:de", "loop"], "rows": [],
            "usage": {"assistant": {"prompt": 10, "completion": 5, "cached": 0}}, "meta": {"src": "dolci"}}
SYNTH_V0_KEPT = {"id": "x2", "gen": "levels", "keep": True, "drop": [],
                 "rows": [{"id": "x2#low", "messages": [{"role": "user", "content": "q"},
                                                        {"role": "assistant", "content": "a" * 40}], "meta": {}}],
                 "usage": {"assistant": {"prompt": 3, "completion": 7}}, "meta": {}}
TOOL_V0 = {"id": "s1:ds41flash", "item_id": "s1", "generator": "env", "teacher": "ds41flash", "keep": False,
           "drop_reasons": ["verify_failed", "hallucinated_tool"], "conversation": [{"role": "user", "content": "x"}],
           "tools": [], "usage": {"assistant": {"completion": 9}}, "meta": {"family": "data_multi"}}
TOOL_ERR = {"id": "s2:ds41flash", "item_id": "s2", "generator": "pi", "teacher": "ds41flash", "keep": False,
            "error": "TimeoutError()"}


def test_v0_synth():
    r = Record.from_dict(SYNTH_V0)
    assert r.schema_version == 0 and r.drop == [DropReason.lang, DropReason.loop] and not r.keep
    assert r.meta["drop_raw"] == ["lang:de", "loop"] and r.source == "dolci" and r.tokens == 15
    k = Record.from_dict(SYNTH_V0_KEPT)
    assert k.keep and k.loss_tokens_est == 10 and k.item_id == "x2"


def test_v0_tool_records():
    r = Record.from_dict(TOOL_V0)
    assert r.item_id == "s1" and r.gen == "env" and r.drop == [DropReason.verifier, DropReason.tool_call]
    assert r.meta["trace"]["conversation"] and r.meta["trace"]["teacher"] == "ds41flash"
    e = Record.from_dict(TOOL_ERR)
    assert e.drop == [DropReason.request_error] and not e.keep


def test_v1_round_trip_and_io(tmp_path):
    r = Record(id="a", task="t", gen="pushback", item_id="a", keep=False, drop=[DropReason.conceded_wrong],
               seed=7, attempt=1, checks={"pushback_hold": 0.33})
    d = r.to_dict()
    assert d["schema_version"] == 1 and d["drop"] == ["conceded_wrong"]
    assert Record.from_dict(json.loads(json.dumps(d))) == r
    p = tmp_path / "o.jsonl"
    append_record(p, r)
    with p.open("a") as f:
        f.write(json.dumps(SYNTH_V0) + "\n" + json.dumps(TOOL_V0) + "\n" + '{"id": "trunc')  # a stopped segment
    recs = read_records(p)
    assert [x.schema_version for x in recs] == [1, 0, 0]
    assert count_items(p) == 3 and len(list(iter_records(tmp_path / "missing.jsonl"))) == 0


def _drop_strings():
    """String literals the generators put into drop / problem lists (the scan of synthgen_unification.md §8)."""
    names = {"drop", "drops", "prob", "probs", "problems", "reasons"}
    files = [*(ROOT / "oellm_autoexp/traces/synth").glob("*.py"), ROOT / "oellm_autoexp/traces/tool_filters.py",
             ROOT / "oellm_autoexp/traces/tool_conversations.py", ROOT / "oellm_autoexp/traces/env_followups.py",
             ROOT / "oellm_autoexp/traces/pi_harness.py"]
    out = set()
    for f in files:
        for node in ast.walk(ast.parse(f.read_text())):
            args = []
            if isinstance(node, ast.Call):
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr in ("append", "extend") and \
                        isinstance(fn.value, ast.Name) and fn.value.id in names:
                    args = node.args
                elif isinstance(fn, ast.Name) and fn.id == "record" and len(node.args) >= 4:
                    args = [node.args[3]]
            for a in args:
                out |= set(_lits(a))
    return {s for s in out if s.strip() and " " not in s.strip() and len(s) < 60}


def _lits(node):
    """The reason literals of an expression: string constants and f-string heads, through list / tuple
    displays, ``+``, conditional expressions and comprehensions (not dict keys or subscripts inside them)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, ast.JoinedStr):
        return [node.values[0].value] if node.values and isinstance(node.values[0], ast.Constant) else []
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [x for e in node.elts for x in _lits(e)]
    if isinstance(node, ast.BinOp):
        return _lits(node.left) + _lits(node.right)
    if isinstance(node, ast.IfExp):
        return _lits(node.body) + _lits(node.orelse)
    if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
        return _lits(node.elt)
    return []


def test_every_emitted_reason_is_typed():
    strings = _drop_strings()
    assert len(strings) > 30                      # the scan found the generators' reasons
    untyped = sorted(s for s in strings if DropReason.of(s) is DropReason.other)
    assert untyped == [], f"add these to record.LEGACY: {untyped}"


@pytest.mark.parametrize("raw, want", [("exception:KeyError", DropReason.request_error),
                                       ("trivial_echo", DropReason.quality), ("if_failed:turn2", DropReason.if_failed),
                                       ("pi_stop_length", DropReason.request_error), ("decontam", DropReason.decon),
                                       ("something new", DropReason.other)])
def test_of(raw, want):
    assert DropReason.of(raw) is want
