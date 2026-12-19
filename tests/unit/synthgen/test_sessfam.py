"""Session families (synthgen/sessfam, session_families.md) against the scripted fake teacher. CPU + the local
sandbox (rlimit backend, as tests/unit/traces/test_tool_traces.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from synthgen_helpers import ROOT, write_client_config

from oellm_autoexp.synthgen import plan as sp

SB = {"backend": "rlimit", "require": []}


def _users(msgs):
    return [m for m in msgs if m["role"] == "user"]


def _call(name, **args):
    return {"name": name, "arguments": args}


def _plan(tmp_path, cc, family, gen, target=2, **gkw):
    return sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "FacetSource", "family": family, "n": 50, "shards": 4}},
        "tasks": [{"name": "t", "category": "tool", "part": "A", "source": "s", "target": target,
                   "generator": {"class_name": gen, "teacher": "fake", "aux_teacher": "fake_nothink",
                                 "sandbox": SB, **gkw}}]})


# --------------------------------------------------------------------------- facets


def test_facet_source_deterministic_and_sharded():
    from oellm_autoexp.synthgen.sessfam.facets import FacetSource, FacetSourceConfig

    for fam in ("data_task", "synth_repo", "web_task", "api_domain", "recovery"):
        src = FacetSource(FacetSourceConfig(family=fam, n=400, shards=4))
        src.validate()
        a = src.items(seed=1, name="x")
        assert len(a) == 400 and a == src.items(seed=1, name="x")
        assert [i["id"] for i in a] != [i["id"] for i in src.items(seed=2, name="x")]   # selection follows the seed
        assert src.build(7) == src.build(7)                                             # facets follow the pool seed
        shards = [src.shard_items(k, seed=1, name="x") for k in range(4)]
        assert sum(len(s) for s in shards) == 400 == sum(src.counts())
        assert sum(src.shard_targets(100)) == 100
        # diversity by construction: facet combinations practically never repeat
        keys = {json.dumps(i["facets"], sort_keys=True) for i in a}
        assert len(keys) >= 395, (fam, len(keys))


# --------------------------------------------------------------------------- family 1: data tasks

GEN_PY = '''import sys, random
rng = random.Random(int(sys.argv[1]))
rows = [("North", "12.50"), ("south ", "7.25"), ("North", "1,000.25"), ("East", "3.10"), ("TEST", "99.99"),
        ("East", "4.40"), ("north", "2.15")]
rng.shuffle(rows)
with open("shop_sales.csv", "w") as f:
    f.write("region,amount\\n" + "".join(f'{r},"{a}"\\n' for r, a in rows))
with open("README.md", "w") as f:
    f.write("# Shop sales\\nRegions have inconsistent case / spaces. Ignore the TEST region.\\n")
'''
SOL_PY = '''import csv, json, collections
tot = collections.Counter()
for r in csv.DictReader(open("shop_sales.csv")):
    reg = r["region"].strip().title()
    if reg == "Test":
        continue
    tot[reg] += float(r["amount"].replace(",", ""))
print(json.dumps({"q1": round(sum(tot.values()), 2), "q2": tot.most_common(1)[0][0]}))
'''
DATA_ANSWERS = ["1029.65", "North"]


def data_policy(body: dict) -> dict:
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    if "You design a realistic, self-contained data-analysis task" in last:
        qs = [{"id": "q1", "type": "number", "decimals": 2,
               "message": "I have our shop sales here. What is the total amount over all real regions? Two decimals, "
                          "in <answer></answer> tags."},
              {"id": "q2", "type": "text", "message": "Thanks! Which region sold the most? <answer></answer> please."}]
        return {"reasoning": "design", "content": f'<file name="generate.py">\n{GEN_PY}</file>\n'
                f'<file name="solution.py">\n```python\n{SOL_PY}```\n</file>\n<questions>{json.dumps(qs)}</questions>'}
    if body.get("tools"):
        k = len(_users(msgs)) - 1
        if msgs[-1]["role"] == "user":
            return {"reasoning": "look", "content": "", "tool_calls": [_call("bash", command="cat README.md")]}
        return {"reasoning": "done", "content": f"<answer>{DATA_ANSWERS[k]}</answer>"}
    return {"content": "ok"}


def test_data_task_design_validate_solve(tmp_path, fake_server):
    _srv, url = fake_server(data_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, "data_task", "DataTaskGenerator")
    recs = sp.run_task(plan, plan.tasks[0], n=2, concurrency=2)
    assert len(recs) == 2
    for r in recs:
        assert r["keep"], (r.get("drop_reasons"), r.get("error"), r.get("meta", {}).get("validation"))
        assert r["generator"] == "sess_data" and r["usage"]["designer"]["completion_tokens"] > 0
        assert [s["reward"] for s in r["verify"]["segments"]] == [1.0, 1.0]
        conv = r["conversation"]
        assert sum(m["role"] == "user" for m in conv) == 2
        ws_files = r["meta"]["validation"]["files"]
        assert "generate.py" not in ws_files and "solution.py" not in ws_files and "shop_sales.csv" in ws_files
        assert r["meta"]["facets"]["shape"]
    again = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)                # resumable: next items only
    assert len(again) == 1 and again[0]["item_id"] not in {r["item_id"] for r in recs}


@pytest.mark.parametrize("bad,reason", [
    (lambda s: s.replace('rng = random.Random(int(sys.argv[1]))', 'import time; rng = random.Random(time.time_ns())'),
     "design_invalid:nondeterministic"),
    (lambda s: s.replace('with open("README.md", "w") as f:', 'with open("NOTES.txt", "w") as f:'), "no_readme"),
])
def test_data_task_validation_drops(tmp_path, bad, reason):
    import asyncio

    from oellm_autoexp.synthgen.sessfam import datatask as dt
    from oellm_autoexp.synthgen.sessfam.common import Heldout

    qs = [{"id": "q1", "type": "number", "message": "total?", "decimals": 2},
          {"id": "q2", "type": "text", "message": "best region?"}]
    design = {"generate": bad(GEN_PY), "solution": SOL_PY, "questions": qs}
    v, why, _info = asyncio.run(dt.validate(design, 5, sandbox_cfg=SB, heldout=Heldout()))
    assert v is None and why == reason


def test_data_task_trivial_and_heldout(tmp_path):
    import asyncio

    from oellm_autoexp.synthgen.sessfam import datatask as dt
    from oellm_autoexp.synthgen.sessfam.common import Heldout

    qs = [{"id": "q1", "type": "number", "message": "What is the largest single amount?", "decimals": 2},
          {"id": "q2", "type": "text", "message": "best region?"}]
    sol = SOL_PY.replace('"q1": round(sum(tot.values()), 2)', '"q1": 1000.25')
    v, why, _ = asyncio.run(dt.validate({"generate": GEN_PY, "solution": sol, "questions": qs}, 5,
                                        sandbox_cfg=SB, heldout=Heldout()))
    assert v is None and why == "trivial_answer"       # 1000.25 is a cell value: a look-up, not a computation
    ok, why, info = asyncio.run(dt.validate({"generate": GEN_PY, "solution": SOL_PY, "questions": qs}, 5,
                                            sandbox_cfg=SB, heldout=Heldout()))
    assert ok is not None, why
    body = ok["files"]["shop_sales.csv"]
    h = Heldout(files={Heldout.file_sig(body)})
    v, why, _ = asyncio.run(dt.validate({"generate": GEN_PY, "solution": SOL_PY, "questions": qs}, 5,
                                        sandbox_cfg=SB, heldout=h))
    assert v is None and why == "hidden_heldout"


def test_parse_files_and_tags():
    from oellm_autoexp.synthgen.sessfam.common import parse_files, parse_json_tag, safe_relpath

    t = ('x <file name="a.py">\n```python\nprint(1)\n```\n</file> <q>[1]</q> <file path="pkg/b.py">y = 2\n</file>'
         '<q>[2, 3]</q>')
    assert parse_files(t) == {"a.py": "print(1)\n", "pkg/b.py": "y = 2\n"}
    assert parse_json_tag(t, "q") == [2, 3]
    assert safe_relpath("pkg/b.py") and not safe_relpath("../x") and not safe_relpath("/etc/x") \
        and not safe_relpath(".oellm_hidden/x")


# --------------------------------------------------------------------------- family 2: synthetic repositories

CORE = """def clamp(x, lo, hi):
    if lo > hi:
        raise ValueError("lo > hi")
    return max(lo, min(hi, x))


def median(xs):
    s = sorted(xs)
    if not s:
        raise ValueError("empty")
    n = len(s)
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def total(xs):
    return sum(x for x in xs if x is not None)
"""
CORE_BUG = CORE.replace("return (s[n // 2 - 1] + s[n // 2]) / 2", "return s[n // 2]")
CORE_FEAT = CORE + """

def mode(xs):
    if not xs:
        raise ValueError("empty")
    return max(sorted(set(xs)), key=xs.count)
"""
VIS = """from tallykit.core import clamp, median, total


def test_clamp():
    \"\"\"clamp(5, 0, 3) is 3.\"\"\"
    assert clamp(5, 0, 3) == 3


def test_total():
    \"\"\"total skips None.\"\"\"
    assert total([1, None, 2]) == 3
"""
HID = "from tallykit.core import clamp, median, total\n" + "".join(
    f'\n\ndef test_h{i}():\n    """case {i}."""\n    assert {expr}\n' for i, expr in enumerate([
        "median([1, 2, 3, 4]) == 2.5", "median([3, 1, 2]) == 2", "median([5]) == 5", "clamp(-1, 0, 3) == 0",
        "clamp(2, 0, 3) == 2", "total([]) == 0", "total([None]) == 0", "median([1, 1, 2, 2]) == 1.5",
        "total([1.5, 2.5]) == 4.0"]))
FEAT_T = """from tallykit.core import mode


def test_mode():
    \"\"\"mode([1, 2, 2]) is 2.\"\"\"
    assert mode([1, 2, 2]) == 2


def test_mode_tie():
    \"\"\"ties go to the smallest value.\"\"\"
    assert mode([3, 1, 3, 1]) == 1
"""
REG_T = """from tallykit.core import median


def test_even_median():
    assert median([1, 2, 3, 4]) == 2.5
"""


def repo_policy(body: dict) -> dict:
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    if "You write a small, realistic Python project" in last:
        blocks = {"tallykit/__init__.py": '"""Tally helpers."""\nfrom .core import clamp, median, total\n',
                  "tallykit/core.py": CORE, "README.md": "# tallykit\n", "tests/test_tallykit.py": VIS,
                  "hidden/test_hidden.py": HID, "feature/tallykit/core.py": CORE_FEAT,
                  "feature/test_feature.py": FEAT_T, "bug/tallykit/core.py": CORE_BUG}
        body_ = "".join(f'<file name="{k}">\n{v}</file>\n' for k, v in blocks.items())
        return {"reasoning": "design", "content": body_ + "<feature_request>Please add mode(xs) to tallykit.core: "
                "the most common value, ties to the smallest, ValueError on empty input.</feature_request>\n"
                "<bug_report>median([1, 2, 3, 4]) gives 3 but I expected 2.5.</bug_report>"}
    if body.get("tools"):
        user = _users(msgs)[-1]["content"]
        if msgs[-1]["role"] == "user":
            if "regression" in user:
                return {"content": "", "tool_calls": [_call("write_file", path="tests/test_regression.py",
                                                            content=REG_T)]}
            if "mode(xs)" in user:
                return {"content": "", "tool_calls": [_call("write_file", path="tallykit/core.py", content=CORE_FEAT)]}
            return {"content": "", "tool_calls": [_call("write_file", path="tallykit/core.py", content=CORE)]}
        return {"reasoning": "done", "content": f"Done with request {len(_users(msgs))}; the tests pass."}
    return {"content": "ok"}


def test_synth_repo_design_validate_solve(tmp_path, fake_server):
    _srv, url = fake_server(repo_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, "synth_repo", "SynthRepoGenerator")
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=3)
    assert len(recs) == 3
    for r in recs:
        assert r["keep"], (r.get("drop_reasons"), r.get("error"), r.get("meta", {}).get("validation"),
                           r.get("verify"))
        segs = r["verify"]["segments"]
        assert all(s["reward"] == 1.0 for s in segs) and len(segs) in (2, 3)
        v = r["meta"]["validation"]
        assert v["base"]["hidden"] == 9 and v["base"]["feature_on_base_failed"] >= 1
        assert v["bug"]["file"] == "tallykit/core.py"
        # hidden tests never reach the conversation
        assert "test_h3" not in json.dumps(r["conversation"])


def test_synth_repo_mutation_fallback_and_bad_reference(tmp_path):
    import asyncio

    from oellm_autoexp.synthgen.sessfam import synthrepo as sr
    from oellm_autoexp.synthgen.sessfam.common import Heldout

    item = {"id": "x/1", "facets": {"third": "none"}}
    d = {"pkg": "tallykit", "src": {"tallykit/__init__.py": "", "tallykit/core.py": CORE}, "readme": "# t\n",
         "visible": VIS, "hidden": HID, "feature": {"tallykit/core.py": CORE_FEAT}, "feature_tests": FEAT_T,
         "feature_request": "add mode"}
    v, why, info = asyncio.run(sr.validate(d, item, sandbox_cfg=SB, heldout=Heldout()))
    assert v is not None, (why, info)
    assert v["bug"]["kind"] == "mutation" and v["bug"]["hidden_failed"]
    s = sr.build_session(item, v)
    assert len(s["segments"]) == 2 and s["workspace"]["files"]["tallykit/core.py"] != CORE
    bad = {**d, "feature": {"tallykit/core.py": CORE_FEAT.replace("key=xs.count", "key=lambda x: -xs.count(x)")}}
    v, why, _ = asyncio.run(sr.validate(bad, item, sandbox_cfg=SB, heldout=Heldout()))
    assert v is None and why == "solution_failed:feature_reference"


# --------------------------------------------------------------------------- family 4 / 5: designed APIs

API_PY = """TOOLS = [
    {"name": "find_member", "description": "Find a member by library card number.", "read_only": True,
     "parameters": {"type": "object", "properties": {"card": {"type": "string"}}, "required": ["card"]}},
    {"name": "list_loans", "description": "List the loans of a member.", "read_only": True,
     "parameters": {"type": "object", "properties": {"member_id": {"type": "string"}}, "required": ["member_id"]}},
    {"name": "renew_loan", "description": "Renew a loan by 14 days (at most 2 renewals).", "read_only": False,
     "parameters": {"type": "object", "properties": {"loan_id": {"type": "string"}}, "required": ["loan_id"]}},
]


def initial_state():
    return {"members": {"M1": {"card": "C-100", "name": "Ada"}},
            "loans": {"L1": {"member": "M1", "title": "Dune", "due": "2026-05-01", "renewals": 0},
                      "L2": {"member": "M1", "title": "Emma", "due": "2026-05-03", "renewals": 2}}}


def call(state, name, args):
    if name == "find_member":
        for mid, m in state["members"].items():
            if m["card"] == args["card"]:
                return {"member_id": mid, "name": m["name"]}
        return {"error": "no such card"}
    if name == "list_loans":
        return {"loans": [{"loan_id": k, **v} for k, v in sorted(state["loans"].items())
                          if v["member"] == args["member_id"]]}
    if name == "renew_loan":
        loan = state["loans"].get(args["loan_id"])
        if loan is None:
            return {"error": "no such loan"}
        if loan["renewals"] >= 2:
            return {"error": "renewal limit reached"}
        loan["renewals"] += 1
        loan["due"] = "2026-05-15"
        return {"loan_id": args["loan_id"], "due": loan["due"]}
    return {"error": "unknown tool"}
"""
CHECK_PY = """def check(state0, state):
    out = []
    if state["loans"]["L1"]["renewals"] != 1:
        out.append("Dune not renewed once")
    if state["loans"]["L2"] != state0["loans"]["L2"]:
        out.append("Emma changed")
    return out
"""
API_REF = [{"tool": "find_member", "args": {"card": "C-100"}},
           {"tool": "list_loans", "args": {"member_id": "$1.member_id"}},
           {"tool": "renew_loan", "args": {"loan_id": "$2.loans.0.loan_id"}}]


def api_policy(body: dict) -> dict:
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    sys0 = str(msgs[0].get("content") or "") if msgs else ""
    if "You design a small but realistic backend API" in last:
        sc = {"persona": "a student", "goal": "You want to renew your loan of Dune.", "user_facts": {"card": "C-100"}}
        return {"reasoning": "design", "content":
                f'<file name="api.py">\n{API_PY}</file>\n<file name="check.py">\n{CHECK_PY}</file>\n'
                "<system_prompt>You are the assistant of the city library. Renewals: at most 2 per loan."
                "</system_prompt>\n"
                f"<scenario>{json.dumps(sc)}</scenario>\n<reference>{json.dumps(API_REF)}</reference>\n"
                "<reference_reply>Renewed Dune; it is now due 2026-05-15.</reference_reply>\n"
                '<must_mention>["2026-05-15", "not in any result"]</must_mention>\n'
                "<plan_request>Please renew my loan of Dune. My card is C-100.</plan_request>"}
    if "role-playing a human USER" in sys0:
        if any("2026-05-15" in str(m.get("content")) for m in msgs[1:]):
            return {"content": "[DONE]"}
        return {"content": "Hi, I'd like to renew my Dune loan. Card C-100."}
    if "<plan></plan>" in last:
        return {"reasoning": "plan", "content": f"<plan>{json.dumps(API_REF)}</plan>"}
    if "plan was executed and stopped" in last:
        return {"reasoning": "repair", "content": '<plan>[{"tool": "renew_loan", "args": {"loan_id": "L1"}}]</plan>'}
    if "plan was executed" in last:
        return {"reasoning": "report", "content": "Done: Dune is renewed and now due 2026-05-15."}
    if body.get("tools"):
        n_tool = sum(m["role"] == "tool" for m in msgs[[i for i, m in enumerate(msgs) if m["role"] == "user"][-1]:])
        res = [str(m.get("content")) for m in msgs if m["role"] == "tool"]
        renewed = any('"due": "2026-05-15"' in r for r in res)
        if renewed:
            return {"reasoning": "ok", "content": "Your loan of Dune is renewed; it is now due 2026-05-15."}
        if n_tool > 8:
            return {"content": "Sorry, the system is not responding."}
        found = any('"member_id": "M1"' in r for r in res)
        listed = any('"loans"' in r and "L1" in r for r in res)
        if not found:
            return {"content": "", "tool_calls": [_call("find_member", card="C-100")]}
        if not listed:
            return {"content": "", "tool_calls": [_call("list_loans", member_id="M1")]}
        return {"content": "", "tool_calls": [_call("renew_loan", loan_id="L1")]}
    return {"content": "ok"}


def test_api_domain_design_validate_converse(tmp_path, fake_server):
    _srv, url = fake_server(api_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, "api_domain", "ApiDomainGenerator", fc={"date_line": False})
    recs = sp.run_task(plan, plan.tasks[0], n=3, concurrency=3)
    kept = [r for r in recs if r["keep"]]
    for r in recs:
        if r["meta"]["facets"]["scenario"] == "refusal":     # the fake design has no violation: refusal kind drops
            assert not r["keep"]
            continue
        assert r["keep"], (r.get("drop_reasons"), r.get("error"), r.get("meta", {}).get("validation"), r.get("verify"))
        assert r["verify"]["ok"] and r["stats"]["api_calls"] >= 3
        assert r["meta"]["validation"]["must_mention"] == ["2026-05-15"]     # strings absent from the results drop
        assert [t["function"]["name"] for t in r["tools"]] == ["find_member", "list_loans", "renew_loan"]
    assert kept
    # several conversations per validated design
    plan2 = _plan(tmp_path / "b", cc, "api_domain", "ApiDomainGenerator", fc={"date_line": False},
                  sessions_per_design=2)
    recs2 = [r for r in sp.run_task(plan2, plan2.tasks[0], n=3, concurrency=3)
             if r["meta"]["facets"]["scenario"] != "refusal"]
    assert recs2 and len(recs2) % 2 == 0
    assert all(r["keep"] for r in recs2) and len({r["id"] for r in recs2}) == len(recs2)
    assert sum(1 for r in recs2 if r["usage"].get("designer")) == len(recs2) // 2


def test_api_validation_rejects_trivial_and_capeval_overlap():
    import asyncio

    from oellm_autoexp.synthgen.sessfam import apidomain as ad
    from oellm_autoexp.synthgen.sessfam.common import Heldout

    item = {"id": "a/1", "facets": {"scenario": "multi_step"}}
    d = ad.Design(API_PY, "def check(s0, s):\n    return []\n", "sys", {"goal": "g"}, API_REF, "r", [])
    ok, why, _ = asyncio.run(ad.validate(d, item, sandbox_cfg=SB, heldout=Heldout()))
    assert not ok and why == "trivial_check"
    d = ad.Design(API_PY, CHECK_PY, "sys", {"goal": "g"}, API_REF, "Renewed, due 2026-05-15.", [])
    ok, why, info = asyncio.run(ad.validate(d, item, sandbox_cfg=SB, heldout=Heldout()))
    assert ok, (why, info)
    bad = ad.Design(API_PY.replace('"find_member"', '"lookup_user"').replace('"list_loans"', '"lookup_project"'),
                    CHECK_PY, "sys", {"goal": "g"}, [], "", [])
    ok, why, info = asyncio.run(ad.validate(bad, item, sandbox_cfg=SB, heldout=Heldout()))
    assert not ok and why == "design_invalid:schema" and "capeval planning API overlap" in info["schema"]
    crash = ad.Design(API_PY.replace('loan["renewals"] += 1', 'loan["renewals"] += None'), CHECK_PY, "sys",
                      {"goal": "g"}, API_REF, "due 2026-05-15", [])
    ok, why, _ = asyncio.run(ad.validate(crash, item, sandbox_cfg=SB, heldout=Heldout()))
    assert not ok and why == "solution_failed:internal"


def test_fault_injector_recovery_and_mock(tmp_path, fake_server):
    import asyncio

    from oellm_autoexp.rl.tools import Tool, ToolContext, ToolSet
    from oellm_autoexp.synthgen.sessfam.recovery import FaultInjector

    calls = []
    ts = ToolSet([Tool("get", "g", {"type": "object", "properties": {}}, lambda c, a: calls.append("get") or '{"a": 1}'),
                  Tool("put", "p", {"type": "object", "properties": {}}, lambda c, a: calls.append("put") or '{"ok": 1}')])
    inj = FaultInjector("k", ["timeout", "stale_read"], 0.0, {"get": True, "put": False})
    ts = inj.wrap(ts)
    ctx = ToolContext()
    outs = [asyncio.run(ts.call(n, {}, ctx)) for n in ("get", "put", "put")]
    assert outs[0].content == '{"a": 1}' and calls == ["get", "put"]        # the first write call is forced to fail
    assert inj.log[1]["fault"] in ("timeout", "stale_read") and inj.recovered()
    # mock base: a hand-written domain with faults, through the generator
    _srv, url = fake_server(api_policy)


def test_recovery_planning_and_faults(tmp_path, fake_server):
    _srv, url = fake_server(api_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, "recovery", "RecoveryGenerator", fc={"date_line": False}, fault_rate=0.3)
    src = sp.source(plan, "s")
    want = {}
    for it in src.items(seed=0, name="s"):
        f = it["facets"]
        key = "mock" if f["base"] == "mock" and f["plan"] == "none" else f["plan"]
        want.setdefault(key, it)
    items = [want[k] for k in ("plan_execute", "plan_repair", "none") if k in want]
    from oellm_autoexp.synthgen.generators.sessfam import RecoveryGenerator
    from oellm_autoexp.synthgen.teacher import GenContext, client_config, make_teacher

    import asyncio

    ccfg = client_config(cc)
    t = make_teacher(ccfg, "fake", url, seed_salt=1)
    aux = make_teacher(ccfg, "fake_nothink", url, seed_salt=1)
    gen = RecoveryGenerator(plan.tasks[0].generator)
    recs = asyncio.run(gen.generate(items, GenContext(teacher=t, aux=aux, seed=1, task="t", concurrency=3)))
    by = {r["meta"].get("plan_kind") or r["meta"].get("kind"): r for r in recs}
    for k in ("plan_execute", "plan_repair"):
        if k in by:
            r = by[k]
            assert r["keep"], (k, r.get("drop_reasons"), r.get("error"), r.get("verify"))
            assert "<plan>" in r["conversation"][2]["content"]
    if "faults_designed" in by:
        r = by["faults_designed"]
        assert r["keep"], (r.get("drop_reasons"), r.get("error"), r.get("verify"))
        assert r["stats"]["faults"]
    assert len(by) >= 2


# --------------------------------------------------------------------------- family 3: web tasks

def _mini_store(path):
    from oellm_autoexp.rl.web.store import Page, PageStore

    st = PageStore(path)
    pages = [
        ("Lake Orrin", "Lake Orrin is a lake in Northland. The lake is fed by the Brisa River. It is popular with "
                       "anglers and covers about 40 square kilometres. Many birds live near Lake Orrin and the "
                       "Brisa River every summer. " * 3),
        ("Brisa River", "The Brisa River is a river in Northland. It rises in the Kalt Mountains and is 212 kilometres "
                        "long. The river flows into Lake Orrin near the town of Vell. " * 3),
        ("Kalt Mountains", "The Kalt Mountains are a mountain range in Northland. The highest peak is Mount Ser at "
                           "2,104 metres. The Brisa River rises in the Kalt Mountains. " * 3),
    ]
    st.put_many([Page(url=f"https://simple.wikipedia.org/wiki/{t.replace(' ', '_')}", title=t, text=x, source="wiki")
                 for t, x in pages])
    st.optimize()
    st.close()
    return str(path)


def web_policy(body: dict) -> dict:
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    if "You write a research task" in last:
        p1 = re.search(r"\[(P\d)\] Lake Orrin", last).group(1)
        p2 = re.search(r"\[(P\d)\] Brisa River", last).group(1)
        task = {"question": "How long is the river that feeds Lake Orrin, in kilometres?", "answer": "212",
                "answer_type": "number", "decimals": 0,
                "evidence": [{"page": p1, "quote": "The lake is fed by the Brisa River."},
                             {"page": p2, "quote": "It rises in the Kalt Mountains and is 212 kilometres long."}],
                "follow_up": {"question": "Which mountains does it rise in?", "answer": "Kalt Mountains",
                              "evidence": [{"page": p2, "quote": "It rises in the Kalt Mountains"}]}}
        return {"content": f"<task>{json.dumps(task)}</task>"}
    if body.get("tools"):
        names = {t["function"]["name"] for t in body["tools"]}
        k = sum(m["role"] == "user" for m in msgs)
        if msgs[-1]["role"] == "user":
            return {"content": "", "tool_calls": [_call("web_search", query="Brisa River")]}
        if k == 1 and "mcp__notes__write_file" in names and not any(
                m["role"] == "tool" and "wrote" in str(m.get("content")).lower() for m in msgs):
            return {"content": "", "tool_calls": [_call("mcp__notes__write_file", path="notes/report.md",
                                                        content="Answer: 212 km (Lake Orrin, Brisa River)")]}
        return {"content": "<answer>212</answer>" if k == 1 else "<answer>Kalt Mountains</answer>"}
    return {"content": "ok"}


def test_web_task_cluster_validate_solve(tmp_path, fake_server):
    from oellm_autoexp.synthgen.sessfam import webtask as wt

    store = _mini_store(tmp_path / "web.sqlite")
    pages = wt.cluster(store, 0, 6, 100)
    assert {p["title"] for p in pages} >= {"Lake Orrin", "Brisa River"}
    _srv, url = fake_server(web_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, "web_task", "WebTaskGenerator", web_store=store, min_page_chars=100,
                 design_think=False)
    recs = sp.run_task(plan, plan.tasks[0], n=4, concurrency=2)
    kept = [r for r in recs if r["keep"]]
    assert kept, [(r.get("drop_reasons"), r.get("error"), r.get("verify")) for r in recs]
    for r in kept:
        assert [s["reward"] for s in r["verify"]["segments"]] == [1.0, 1.0]
    # quotes that are not in the page are rejected
    bad = {"question": "q?", "answer": "212", "answer_type": "number",
           "evidence": [{"page": "P1", "quote": "this sentence is not on the page at all"},
                        {"page": "P2", "quote": "It rises in the Kalt Mountains"}]}
    from oellm_autoexp.synthgen.sessfam.common import Heldout

    assert wt.validate(bad, pages, Heldout())[1] == "no_agreement:quote:P1"
    assert wt.quote_in("the lake is fed by the Brisa River ...  It is popular with anglers", pages[0]["text"])
    hd = Heldout(urls={pages[0]["url"], pages[1]["url"], pages[2]["url"]})
    good = web_policy({"messages": [{"role": "user", "content": wt.design_prompt(
        {"facets": {"kind": "chain", "persona": "p", "tone": "t"}}, pages, 2000)}]})
    task = json.loads(re.search(r"<task>(.*)</task>", good["content"]).group(1))
    assert wt.validate(task, pages, hd)[1] == "hidden_heldout"


def test_cool2t_v1_session_family_tasks():
    plan = sp.load_plan(ROOT / "config/posttrain/synthgen/cool2t_v1.yaml")
    sess = [t for t in plan.tasks if "sessfam" in t.tags]
    assert {t.name for t in sess} == {"sess_data", "sess_repo", "sess_web", "sess_api", "sess_recovery",
                                      "sess_explore_code", "sess_explore_docs",
                                      # wave 2 (mt_noise_intent.md): IF turns in sessions, intent in API sessions
                                      "sess_data_if", "sess_repo_if", "sess_intent",
                                      # wave 2 (rc_longctx_tools_wave2.md §4): real tables, Wikipedia research,
                                      # EU-language users, BFCL-style multi-turn state, long-horizon planning
                                      "sess_data_real", "sess_web_wiki", "sess_web_ml", "sess_data_ml", "sess_api_ml",
                                      "sess_api_mt", "sess_plan"}
    assert all(t.part == "shards" and sp.generator_of(t).runner == "tool" for t in sess)
    errors, _w = sp.validate_plan(plan)
    assert not errors, errors
    src = sp.presharded(plan, sp.shard_task(plan, sess[0], 3))
    assert src is not None and src.config.shards == plan.shards
    clean = sp.load_plan(ROOT / "config/posttrain/synthgen/cool2t_v1.yaml", ["exclude_tags=[sessfam]"])
    assert len(clean.tasks) == len(plan.tasks) - len(sess)


_ = (re, Path, ROOT)
