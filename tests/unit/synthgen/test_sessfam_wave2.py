"""Wave-2 session-family additions (rc_longctx_tools_wave2.md §4): the user-language facet, the BFCL-style /
long-horizon api scenario sets, byte-identical prompts without them, the language check, and the real-table
data family (sessfam/realdata.py; local sandbox + fake teacher)."""

from __future__ import annotations

import asyncio
import json

from synthgen_helpers import write_client_config

from oellm_autoexp.synthgen import plan as sp
from oellm_autoexp.synthgen.sessfam import apidomain, datatask, webtask
from oellm_autoexp.synthgen.sessfam.common import Heldout, lang_design_note, lang_problems_conv
from oellm_autoexp.synthgen.sessfam.facets import FacetSource, FacetSourceConfig, facet_item, load_taxonomy

SB = {"backend": "rlimit", "require": []}


def test_lang_and_scenario_facets_leave_other_draws_unchanged():
    tax = load_taxonomy()
    for fam in ("data_task", "api_domain", "web_task", "recovery", "explore_docs"):
        for k in range(50):
            base = facet_item(tax, fam, 2026, k)
            assert "lang" not in base["facets"]
            ml = facet_item(tax, fam, 2026, k, langs={"de": 1, "fr": 1, "pl": 2})
            assert ml["facets"].pop("lang") in {"de", "fr", "pl"}
            assert ml == base                                    # the language is an extra draw, nothing else moves
    langs = [facet_item(tax, "data_task", 7, k, langs={"de": 1, "en": 3})["facets"]["lang"] for k in range(2000)]
    assert 0.2 < langs.count("de") / len(langs) < 0.3
    sc = {facet_item(tax, "api_domain", 7, k, scenario_set="scenarios_mt")["facets"]["scenario"] for k in range(300)}
    assert sc == set(tax["api_domain"]["scenarios_mt"])
    sizes = {facet_item(tax, "api_domain", 7, k, scenario_set="scenarios_plan")["facets"]["size"] for k in range(300)}
    assert sizes == set(tax["api_domain"]["scenarios_plan_sizes"])
    for bad in ({"family": "data_task", "scenario_set": "scenarios_mt"}, {"family": "api_domain",
                                                                          "scenario_set": "nope"},
                {"family": "data_task", "langs": {"de": -1}}):
        try:
            FacetSource(FacetSourceConfig(**bad)).validate()
        except ValueError:
            continue
        raise AssertionError(bad)


def test_prompts_identical_without_lang_and_noted_with_it():
    tax = load_taxonomy()
    d = facet_item(tax, "data_task", 1, 3)
    f = d["facets"]
    assert datatask.design_prompt(d) == datatask.DESIGN.format(
        persona=f["persona"], domain=f["domain"], topic=f["topic"], shape=f["shape"], fmt=f["fmt"], rows=f["rows"],
        mess="; ".join(f["mess"]), questions="; ".join(f["questions"]), n=f["n_questions"])
    assert datatask.design_prompt({**d, "facets": {**f, "lang": "en"}}) == datatask.design_prompt(d)
    assert datatask.design_prompt({**d, "facets": {**f, "lang": "de"}}).endswith(
        lang_design_note({"lang": "de"}))
    assert "German" in lang_design_note({"lang": "de"}) and lang_design_note({}) == ""
    a = facet_item(tax, "api_domain", 1, 3)
    g = a["facets"]
    assert apidomain.design_prompt(a) == apidomain.DESIGN.format(
        service=g["service"], locale=g["locale"], policies="; ".join(g["policies"]), size=g["size"],
        kind_desc=apidomain.KIND_DESC[g["scenario"]], persona=g["persona"])
    assert "Polish" in apidomain.design_prompt({**a, "facets": {**g, "lang": "pl"}})
    for k in ("long_state", "missing_tool", "long_output", "long_horizon"):
        assert k in apidomain.design_prompt({**a, "facets": {**g, "scenario": k}}) or \
            apidomain.KIND_DESC[k] in apidomain.design_prompt({**a, "facets": {**g, "scenario": k}})
    w = {"facets": {"kind": "chain", "persona": "p", "tone": "t"}}
    pages = [{"title": "A", "text": "x"}]
    assert webtask.design_prompt(w, pages, 100) == webtask.DESIGN.format(
        kind_desc=webtask.KIND_DESC["chain"], persona="p", tone="t", pages="[P1] A\nx")


def test_lang_problems_conv():
    de = [{"role": "user", "content": "Bitte berechne den Gesamtumsatz aller Regionen und runde auf zwei Stellen."},
          {"role": "assistant", "content": "", "tool_calls": [{"name": "bash"}]},
          {"role": "tool", "content": "region,amount"},
          {"role": "assistant", "content": "Der Gesamtumsatz aller echten Regionen beträgt 1029,65 Euro."}]
    assert lang_problems_conv(de, "de") == [] and lang_problems_conv(de, None) == []
    en_final = de[:-1] + [{"role": "assistant", "content": "The total amount over all real regions is 1029.65 euros."}]
    assert lang_problems_conv(en_final, "de") == ["lang:en"]


# --------------------------------------------------------------------------- real tables

HEADER = ["Country", "Population 2020 (thousands)", "Area (km2)"]
ROWS = [["Austria", "8,917", "83,879"], ["Belgium", "11,555", "30,528"], ["Czechia", "10,700", "78,871"],
        ["Denmark", "5,831", "42,933"], ["Estonia", "1,329", "45,339"], ["Finland", "5,531", "338,455"],
        ["Total", "43,863", "620,005"]]
SOL = '''import csv, json
rows = [r for r in csv.DictReader(open("country_figures.csv")) if r["Country"] != "Total"]
num = lambda s: float(s.replace(",", ""))
dens = {r["Country"]: num(r["Population 2020 (thousands)"]) * 1000 / num(r["Area (km2)"]) for r in rows}
print(json.dumps({"q1": round(sum(num(r["Population 2020 (thousands)"]) for r in rows) / len(rows), 1),
                  "q2": max(dens, key=dens.get)}))
'''


def table_item():
    return {"id": "data_tables/finepdfs_en:x#3", "lang": "en", "title": "Country figures", "context": "Table 2 shows "
            "the population and area of six countries.", "header": HEADER, "rows": ROWS, "url": "https://x/y.pdf",
            "source": "finepdfs_en", "licence": "ODC-By 1.0"}


def real_policy(body: dict) -> dict:
    msgs = body.get("messages") or []
    last = str(msgs[-1].get("content") or "")
    if "You design a data-analysis task over a REAL table" in last:
        qs = [{"id": "q1", "type": "number", "decimals": 1, "message": "What is the average population (thousands) "
               "of the six countries, without the total row? One decimal, in <answer></answer> tags."},
              {"id": "q2", "type": "text", "message": "Which country is the most densely populated? <answer></answer>"}]
        return {"content": '<file name="README.md">Country figures from a report. Ignore the Total row.</file>\n'
                           f'<file name="solution.py">\n{SOL}</file>\n<questions>{json.dumps(qs)}</questions>'}
    if body.get("tools"):
        k = sum(m["role"] == "user" for m in msgs) - 1
        if msgs[-1]["role"] == "user":
            return {"reasoning": "look", "content": "", "tool_calls": [{"name": "bash", "arguments":
                                                                         {"command": "cat country_figures.csv"}}]}
        return {"reasoning": "done", "content": f"<answer>{['7310.5', 'Belgium'][k]}</answer>"}
    return {"content": "ok"}


def test_real_table_validate_and_solve(tmp_path, fake_server):
    from oellm_autoexp.synthgen.sessfam import realdata as rd

    d, why = rd.parse_design(real_policy({"messages": [{"role": "user", "content": rd.design_prompt(
        table_item(), rd.facets_of(table_item()))}]})["content"])
    assert d is not None, why
    v, why, info = asyncio.run(rd.validate(d, table_item(), sandbox_cfg=SB, heldout=Heldout()))
    assert v is not None, (why, info)
    assert info["answers"] == ["7310.5", "Belgium"] and "country_figures.csv" in v["files"]
    bad = {**d, "solution": SOL.replace('round(sum(num(r["Population 2020 (thousands)"]) for r in rows) / len(rows), 1)',
                                        '8917')}
    assert asyncio.run(rd.validate(bad, table_item(), sandbox_cfg=SB, heldout=Heldout()))[1] == "trivial_answer"
    # end to end through the plan (ShardedJsonlSource-free: a JsonlSource of table items)
    _srv, url = fake_server(real_policy)
    cc = write_client_config(tmp_path / "client.yaml", url)
    items = tmp_path / "tables.jsonl"
    items.write_text(json.dumps(table_item()) + "\n")
    plan = sp.plan_from_dict({"seed": 3, "out_root": str(tmp_path / "gen"), "client_config": str(cc),
                              "sources": {"s": {"class_name": "JsonlSource", "paths": [str(items)]}},
                              "tasks": [{"name": "t", "category": "tool", "part": "A", "source": "s", "target": 1,
                                         "generator": {"class_name": "RealDataGenerator", "teacher": "fake",
                                                       "aux_teacher": "fake_nothink", "sandbox": SB}}]})
    assert sp.validate_plan(plan, None)[0] == []
    recs = sp.run_task(plan, plan.tasks[0], n=1, concurrency=1)
    assert len(recs) == 1 and recs[0]["keep"], (recs[0].get("drop_reasons"), recs[0]["meta"].get("validation"))
    assert recs[0]["generator"] == "sess_data_real" and recs[0]["meta"]["source_url"] == "https://x/y.pdf"
