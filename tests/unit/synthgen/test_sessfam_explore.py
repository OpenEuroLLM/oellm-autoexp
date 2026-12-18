"""Context-gathering session families (synthgen/sessfam/explore.py, session_families.md §3.6) against the scripted
fake teacher: design -> sandbox validation (file count, needle facts, evidence) -> solve with fs tools -> process
checks (exploration, facts seen in tool output before the answer), sample selection by tool calls, library docs."""

from __future__ import annotations

import json

import pytest

from synthgen_helpers import ROOT, write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.sessfam import explore as ex
from oellm_autoexp.synthgen.sessfam.common import Heldout

SB = {"backend": "rlimit", "require": []}

GEN_PY = '''import sys, random, os
rng = random.Random(int(sys.argv[1]))
comps = ["billing", "orders", "inventory", "notifications", "search", "auth", "reports", "shipping"]
for c in comps:
    os.makedirs(f"services/{c}/tests", exist_ok=True)
    os.makedirs(f"config/{c}", exist_ok=True)
    for i in range(6):
        with open(f"services/{c}/mod_{i}.py", "w") as f:
            f.write(f"def handle_{c}_{i}(x):\\n    return x * {rng.randint(2, 9)}\\n")
    with open(f"services/{c}/tests/test_{c}.py", "w") as f:
        f.write(f"def test_{c}():\\n    assert True\\n")
    with open(f"config/{c}/settings.yaml", "w") as f:
        retries = 7 if c == "billing" else rng.choice([2, 3, 4])
        f.write(f"service: {c}\\nwebhook_retry_limit: {retries}\\ntimeout: {rng.randint(5, 30)}s\\n")
os.makedirs("docs/adr", exist_ok=True)
with open("docs/adr/0007-billing-webhooks.md", "w") as f:
    f.write("# ADR 7\\nDecided on 2026-03-14 by Maria Keller: billing webhooks retry with backoff BKOFF-EXP-9.\\n")
with open("README.md", "w") as f:
    f.write("# Shop platform\\nServices live in services/.\\n")
'''
QUESTIONS = [
    {"id": "q1", "message": "Where do we configure how often the billing webhooks are retried, and what is it set to?",
     "facts": ["config/billing/settings.yaml", "webhook_retry_limit: 7"], "evidence": ["config/billing/settings.yaml"]},
    {"id": "q2", "message": "And who decided on the backoff for those webhooks, and which policy id did they pick?",
     "facts": ["Maria Keller", "BKOFF-EXP-9"], "evidence": ["docs/adr/0007-billing-webhooks.md"]},
]
ANSWERS = ["It is in config/billing/settings.yaml: `webhook_retry_limit: 7`.",
           "Maria Keller decided it (ADR 7), policy BKOFF-EXP-9."]


def _call(name, **args):
    return {"name": name, "arguments": args}


def explore_policy(lazy: bool = False, wasteful: bool = False, questions=QUESTIONS, gen_py=GEN_PY):
    """lazy: answers without any tool call; wasteful: extra list_dir calls before searching."""

    def policy(body: dict) -> dict:
        msgs = body.get("messages") or []
        last = str(msgs[-1].get("content") or "")
        if "You design a realistic" in last:
            return {"content": f'<file name="generate.py">\n{gen_py}</file>\n<questions>{json.dumps(questions)}'
                               f'</questions>'}
        if body.get("tools"):
            k = sum(m["role"] == "user" for m in msgs) - 1
            i = max(j for j, m in enumerate(msgs) if m["role"] == "user")
            n_tool = sum(m["role"] == "tool" for m in msgs[i:])
            plan = [] if lazy else (
                ([_call("list_dir", path=p, depth=1) for p in (("/workspace", "/workspace/services",
                                                                "/workspace/config") if wasteful else ("/workspace",))]
                 + [_call("grep", pattern="retry_limit", path="config"),
                    _call("read_file", path="/workspace/config/billing/settings.yaml")]) if k == 0 else
                [_call("grep", pattern="backoff", path="docs")])
            if n_tool < len(plan):
                return {"reasoning": "search", "content": "", "tool_calls": [plan[n_tool]]}
            return {"reasoning": "answer", "content": ANSWERS[k]}
        return {"content": "ok"}

    return policy


def _plan(tmp_path, cc, family="explore_code", gen="ExploreCodeGenerator", target=2, **gkw):
    return sp.plan_from_dict({
        "seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
        "sources": {"s": {"class_name": "FacetSource", "family": family, "n": 50, "shards": 4}},
        "tasks": [{"name": "t", "category": "tool", "part": "A", "source": "s", "target": target,
                   "generator": {"class_name": gen, "teacher": "fake", "aux_teacher": "fake_nothink",
                                 "sandbox": SB, **gkw}}]})


def _small_items(monkeypatch):
    # the facets ask for >= 80 files; the fake repo has ~100
    orig = ex.validate

    async def v(design, seed, **kw):
        kw["min_files"] = min(kw["min_files"], 60)
        return await orig(design, seed, **kw)

    monkeypatch.setattr(ex, "validate", v)


def test_explore_code_design_validate_solve(tmp_path, fake_server, monkeypatch):
    _small_items(monkeypatch)
    _srv, url = fake_server(explore_policy())
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc)
    recs = sp.run_task(plan, plan.tasks[0], n=2, concurrency=2)
    assert len(recs) == 2
    for r in recs:
        assert r["keep"], (r.get("drop_reasons"), r.get("error"), r.get("meta", {}).get("validation"))
        assert r["generator"] == "sess_explore_code" and r["usage"]["designer"]["completion_tokens"] > 0
        assert [s["reward"] for s in r["verify"]["segments"]] == [1.0, 1.0]
        val = r["meta"]["validation"]
        assert val["n_files"] >= 60 and val["needles"][0] == ["config/billing/settings.yaml", "webhook_retry_limit: 7"]
        s = r["meta"]["search"]
        assert s["calls"] == 4 and s["per_question"][0]["discovery"] == 2 and s["per_question"][0]["evidence_read"]
        assert all(q["needles_seen"] for q in s["per_question"])
        assert r["meta"]["samples"][0]["keep"] and r["meta"]["selected"] == 0


@pytest.mark.parametrize("kind,reason", [("lazy", "answered_without_reading")])
def test_explore_answer_without_reading_dropped(tmp_path, fake_server, monkeypatch, kind, reason):
    _small_items(monkeypatch)
    _srv, url = fake_server(explore_policy(lazy=True))
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, target=1)
    r = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)[0]
    assert not r["keep"] and reason in r["drop_reasons"] and "no_exploration" in r["drop_reasons"]
    assert [s["reward"] for s in r["verify"]["segments"]] == [1.0, 1.0]       # correct, but not grounded


def test_explore_sample_selection_prefers_fewer_calls(tmp_path, fake_server, monkeypatch):
    _small_items(monkeypatch)
    done = {"sessions": 0}
    lean, wasteful = explore_policy(), explore_policy(wasteful=True)

    def policy(body):
        # sample 0 wastes calls, sample 1 (solved after sample 0 ended) is lean: the selection must pick sample 1
        out = (wasteful if done["sessions"] == 0 else lean)(body)
        if out.get("content") == ANSWERS[1]:
            done["sessions"] += 1
        return out

    _srv, url = fake_server(policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, target=1, samples=2)
    r = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)[0]
    assert r["keep"]
    sm = r["meta"]["samples"]
    assert len(sm) == 2 and all(s["keep"] for s in sm)
    assert r["meta"]["search"]["calls"] == min(s["calls"] for s in sm)
    assert sm[0]["calls"] == sm[1]["calls"] + 2 and r["meta"]["selected"] == 1
    # both samples' tokens count in the cost
    assert r["usage"]["assistant"]["completion_tokens"] >= sum(s["completion"] for s in sm)


def test_explore_validation_drops(tmp_path):
    import asyncio

    def run(design, **kw):
        return asyncio.run(ex.validate(design, 5, sandbox_cfg=SB, heldout=Heldout(), min_files=kw.pop("min_files", 60),
                                       **kw))

    d, why = ex.parse_design(f'<file name="generate.py">\n{GEN_PY}</file>\n<questions>{json.dumps(QUESTIONS)}'
                             f'</questions>')
    assert d is not None, why
    v, why, info = run(d)
    assert v is not None, (why, info)
    assert info["n_files"] == 8 * 8 + 2 and v["segments"][1]["needles"] == ["Maria Keller", "BKOFF-EXP-9"]
    assert run(d, min_files=200)[1] == "design_invalid:few_files"

    def with_q(**q):
        return {**d, "questions": [{**QUESTIONS[0], **q}, QUESTIONS[1]]}

    assert run(with_q(facts=["webhook_retry_limit: 8"]))[1] == "no_agreement:fact_not_in_evidence"
    assert run(with_q(facts=["settings.yaml", "webhook_retry_limit: 7"]))[0] is not None    # a file name as a fact
    assert run(with_q(facts=["webhook_retry_limit: 7", "ADR 7"]))[1] == "no_agreement:fact_not_in_evidence"
    assert run(with_q(facts=["webhook_retry_limit", "timeout"]))[1] == "trivial_common_facts"
    assert run(with_q(facts=["7"]))[1] == "design_invalid:weak_fact"
    assert run(with_q(facts=["the billing webhooks are retried up to seven times before giving up"]))[1] == \
        "design_invalid:long_fact"
    assert run(with_q(message="What is webhook_retry_limit: 7 about?"))[1] == "trivial_answer_in_question"
    assert run(with_q(facts=["webhook_retry_limit: 7"], message="What is in config/billing/settings.yaml?"))[1] == \
        "trivial_path_in_question"
    assert run(with_q(evidence=["config/billing/nope.yaml"]))[1] == "no_agreement:evidence_missing"
    bad = {**d, "generate": d["generate"].replace("rng = random.Random(int(sys.argv[1]))",
                                                  "import time; rng = random.Random(time.time_ns())")}
    assert run(bad)[1] == "design_invalid:nondeterministic"
    # dot dirs are part of real repos (.github/CODEOWNERS): kept in the workspace, usable as evidence
    dot = {"generate": d["generate"] + 'os.makedirs(".github", exist_ok=True)\nopen(".github/CODEOWNERS", "w").write('
                                       '"/services/billing/ @team-payments-7\\n")\n',
           "questions": [{"id": "q1", "message": "Who has to review changes to the billing service?",
                          "facts": ["@team-payments-7"], "evidence": [".github/CODEOWNERS"]}, QUESTIONS[1]]}
    v, why, info = run(dot)
    assert v is not None and ".github/CODEOWNERS" in v["files"], (why, info)
    hd = Heldout(prompts={QUESTIONS[0]["message"].casefold()})
    assert asyncio.run(ex.validate(d, 5, sandbox_cfg=SB, heldout=hd, min_files=60))[1] == "hidden_heldout"
    assert ex.parse_design("no files")[1] == "design_invalid:files"
    assert ex.norm_path("/workspace/a/b.md") == "a/b.md" == ex.norm_path("./a/b.md") == ex.norm_path("`a/b.md`")


def test_library_docs_and_docs_family(tmp_path, fake_server, monkeypatch):
    corpus = tmp_path / "corpus.jsonl"
    docs = [{"id": f"doc{k}", "text": f"Composting Guide {k}\n\n" + ("Compost needs air and water. " * 40) +
             f"\n\nThe recommended carbon to nitrogen ratio for pile {k} is RATIO-{k}-30-TO-1.\n"} for k in range(30)]
    corpus.write_text("".join(json.dumps(d) + "\n" for d in docs))
    lib = ex.library_docs("item/1", 5, str(corpus))
    assert len(lib) == 5 and lib == ex.library_docs("item/1", 5, str(corpus))
    assert len({d["path"] for d in lib}) == 5 and all(d["path"].endswith(".txt") for d in lib)
    excl = tmp_path / "excl.txt"
    excl.write_text("\n".join(d["id"] for d in lib) + "\n")
    lib2 = ex.library_docs("item/1", 5, str(corpus), exclude=str(excl))
    assert not {d["id"] for d in lib2} & {d["id"] for d in lib}

    # docs family end to end: the designer must ask one question from a library document
    _small_items(monkeypatch)
    chosen = {}

    def policy(body):
        msgs = body.get("messages") or []
        last = str(msgs[-1].get("content") or "")
        if "You design a realistic document-search task" in last:
            import re

            paths = re.findall(r"--- (\S+\.txt) ---", last)
            k = re.search(r"RATIO-(\d+)-30-TO-1", last.split(paths[0], 1)[1]).group(1)
            chosen["fact"] = f"RATIO-{k}-30-TO-1"
            qs = [QUESTIONS[0], {"id": "q2", "message": "The composting handout in our reading folder: which carbon "
                                 "to nitrogen ratio does it recommend?", "facts": [chosen["fact"]],
                                 "evidence": [paths[0]]}]
            return {"content": f'<file name="generate.py">\n{GEN_PY}</file>\n<questions>{json.dumps(qs)}</questions>'}
        if body.get("tools"):
            k = sum(m["role"] == "user" for m in msgs) - 1
            i = max(j for j, m in enumerate(msgs) if m["role"] == "user")
            n_tool = sum(m["role"] == "tool" for m in msgs[i:])
            plan = [_call("glob", pattern="**/*.yaml"), _call("grep", pattern="retry_limit", path="config")] \
                if k == 0 else [_call("grep", pattern="RATIO-", path=".")]
            if n_tool < len(plan):
                return {"reasoning": "search", "content": "", "tool_calls": [plan[n_tool]]}
            return {"reasoning": "answer", "content": ANSWERS[0] if k == 0 else f"It recommends {chosen['fact']}."}
        return {"content": "ok"}

    _srv, url = fake_server(policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    plan = _plan(tmp_path, cc, family="explore_docs", gen="ExploreDocsGenerator", target=1, doc_corpus=str(corpus),
                 require_library_question=True)
    r = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)[0]
    assert r["keep"], (r.get("drop_reasons"), r.get("meta", {}).get("validation"))
    assert r["generator"] == "sess_explore_docs" and len(r["meta"]["validation"]["library"]) >= 20 - 0
    # grep over the whole workspace returns the needle line of the library doc -> seen before the answer
    assert r["meta"]["search"]["per_question"][1]["needles_seen"]


def test_explore_facets_and_cool2t_tasks():
    from oellm_autoexp.synthgen.sessfam.facets import FacetSource, FacetSourceConfig

    for fam in ("explore_code", "explore_docs"):
        src = FacetSource(FacetSourceConfig(family=fam, n=400, shards=4))
        src.validate()
        a = src.items(seed=1, name="x")
        keys = {json.dumps(i["facets"], sort_keys=True) for i in a}
        assert len(keys) >= 395, (fam, len(keys))
        assert all(i["facets"]["min_files"] >= 70 for i in a)
    plan = sp.load_plan(ROOT / "config/posttrain/synthgen/cool2t_v1.yaml")
    exp = {t.name: t for t in plan.tasks if "explore" in t.tags}
    assert set(exp) == {"sess_explore_code", "sess_explore_docs"}
    assert all(t.part == "shards" and "sessfam" in t.tags and sp.generator_of(t).config.heldout for t in exp.values())
    assert sp.generator_of(exp["sess_explore_docs"]).config.doc_corpus


def test_facts_verifier_normalization():
    import asyncio

    from oellm_autoexp.rl.rewards import compute_reward

    spec = {"type": "explore_facts", "facts": ["3150 GBP", "RetroTech Ltd", "Rabies!vaccination!record",
                                              "config/billing/settings.yaml"]}
    ok = ("**RetroTech Ltd** at **3,150 GBP**; bring the rabies vaccination record. See "
          "`/workspace/config/billing/settings.yaml`.")
    assert asyncio.run(compute_reward(spec, visible=ok, finish_reason="stop", think_closed=True))[0] == 1.0
    r, info = asyncio.run(compute_reward(spec, visible="RetroTech at 3150 GBP", finish_reason="stop",
                                         think_closed=True))
    assert r == 0.0 and info["missing"] == 3
    assert not ex.has_fact(ex.fact_norm("price 31500 GBP"), "3150 GBP")       # token boundaries
    d, _ = ex.parse_design('<file name="generate.py">\nprint()\n</file>\n<questions>' + json.dumps(
        [{"id": "q1", "message": "m", "facts": ["Priya Nair: confirm the honey tasting station layout with catering"],
          "evidence": ["a.md"]}, QUESTIONS[1]]) + "</questions>")
    assert d is not None
