"""Provenance graph + flow diagram of a synthgen plan (oellm_autoexp.synthgen.flowviz)."""

from __future__ import annotations

import json

import yaml

from oellm_autoexp.synthgen import flowviz as fv
from oellm_autoexp.synthgen import plan as sp


def _plan(tmp_path):
    plan = {
        "seed": 7, "out_root": str(tmp_path / "gen"), "shards": 4,
        "sources": {
            "nothink_spec": {"class_name": "ShardedJsonlSource", "dir": "/items/nothink_spec"},
            "chat_spec": {"class_name": "ShardedJsonlSource", "dir": "/items/chat_spec"},
            "sess": {"class_name": "FacetSource", "family": "data_task", "taxonomy": "/items/t.yaml", "n": 1000},
        },
        "tasks": [
            {"name": "nothink_spec", "category": "nothink", "part": "shards", "source": "nothink_spec",
             "target": 400, "tags": ["spec"], "steps": [{"class_name": "NoiseStep", "noise": {"share": 0.3}}],
             "generator": {"class_name": "SpecGenerator", "mode": "nothink"}},
            {"name": "chat", "category": "general", "part": "shards", "source": "chat_spec", "target": 1000,
             "tags": ["spec"], "steps": [{"class_name": "ReviseStep", "max_rounds": 2}],
             "generator": {"class_name": "ChatGenerator"}},
            {"name": "sess_data", "category": "tool", "part": "shards", "source": "sess", "target": 200,
             "tags": ["sessfam"], "user_noise": {"enabled": True, "share": 0.3},
             "generator": {"class_name": "DataTaskGenerator", "sandbox": {"workspace_root": "/tmp/ws"},
                           "heldout": "/items/heldout"}},
        ],
    }
    p = tmp_path / "plan.yaml"
    p.write_text(yaml.safe_dump(plan))
    return sp.load_plan(p), p


PROFILES = {"nothink_spec": {"kept_per_attempt": 1000, "gen_per_kept": 1.0, "trace_type": "single_turn",
                             "think": 0.0, "status": "measured"},
            "chat": {"kept_per_attempt": 5000, "gen_per_kept": 1.0, "trace_type": "multi_turn_chat",
                     "think": 0.5, "status": "measured"},
            "sess_data": {"kept_per_attempt": 9000, "gen_per_kept": 1.2, "trace_type": "agentic_session",
                          "think": 1.0, "status": "measured"}}


def test_build_flow_maps_sources_tasks_blocks_and_post_mods(tmp_path):
    plan, path = _plan(tmp_path)
    flow = fv.build_flow(plan, profiles=PROFILES, ledger={"ch_sampled_B": 400,
                                                           "needed_unique_B": {"B1_general": 0.001,
                                                                               "B5_tools": 0.01}},
                         plan_path=str(path), generated="2026-12-20T00:00")
    assert flow["meta"]["total_tasks"] == 3 and flow["meta"]["seed"] == 7
    blocks = {b["block"]: b for b in flow["blocks"]}
    assert {"B1_general", "B5_tools"} <= set(blocks)
    # kept tokens = target x kept_per_attempt
    assert blocks["B5_tools"]["kept_tokens"] == 200 * 9000
    assert blocks["B1_general"]["kept_tokens"] == 400 * 1000 + 1000 * 5000
    assert blocks["B5_tools"]["coverage"] == (200 * 9000 / 1e9) / 0.01
    post = flow["post_mods"]
    assert post["noise_export"] == ["nothink_spec"]
    assert post["noise_generation"] == ["sess_data"]
    assert post["noise_verify"] == [] and post["noise_misread"] == []
    by_name = {t["task"]: t for t in flow["tasks"]}
    assert by_name["nothink_spec"]["noise_stage"] == "export"
    assert by_name["chat"]["noise_stage"] == "none"
    assert by_name["sess_data"]["noise_stage"] == "generation"
    assert any("task chat: no typo-noise stage" in w for w in flow["warnings"])
    assert any("nothink_spec: export noise without NoiseVerifyStep" in w for w in flow["warnings"])
    assert flow["meta"]["noise"]["tasks_generation"] == 1 and flow["meta"]["noise"]["tasks_export"] == 1
    assert post["revise"] == ["chat"]
    assert flow["anneal_desc"]["G1"].startswith("Web, high quality")
    assert post["env"]["sandbox"] == ["sess_data"]
    assert post["env"]["heldout"] == ["sess_data"]
    assert {t["task"] for t in flow["tasks"]} == {"nothink_spec", "chat", "sess_data"}
    assert flow["tasks"][2]["trace_type"] == "agentic_session"


def test_render_outputs_are_self_contained_and_deterministic(tmp_path):
    plan, path = _plan(tmp_path)
    flow = fv.build_flow(plan, profiles=PROFILES, plan_path=str(path), generated="2026-12-20T00:00")
    again = fv.build_flow(plan, profiles=PROFILES, plan_path=str(path), generated="2026-12-20T00:00")
    assert json.dumps(flow, sort_keys=True) == json.dumps(again, sort_keys=True)

    svg = fv.render_svg(flow)
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "<rect" in svg and "<path" in svg
    assert "B1_general" in svg and "B5_tools" in svg and "CH" in svg
    assert "nothink_spec" in svg and "chat_spec" in svg     # source -> block edges are named

    html_out = fv.render_html(flow)
    assert "<!doctype html>" in html_out and "<svg" in html_out
    assert "Post-modifications" in html_out and "noise(export)" in html_out
    assert "sess_data" in html_out and "DataTaskGenerator" in html_out
    assert "task-explorer" in html_out and "Flow diagram" in html_out
    assert "Post-check" in html_out and "Plan checks" in html_out
    # abbreviation system explained in the dashboard
    assert "Abbreviations &amp; legend" in html_out or "Abbreviations & legend" in html_out
    assert "General chat, no-think" in html_out and "CH_B5_tool_use" in html_out
    assert "noise(gen)" in html_out and "ShardedJsonlSource" in html_out
    # self-contained: inline script, no external script/style assets
    assert "<script>" in html_out and "<script src" not in html_out and "<link" not in html_out

    md = fv.render_md(flow)
    assert "![Data generation flow](datagen_flow.svg)" in md
    assert "| block |" in md and "Post-modifications" in md
    assert "## Abbreviations" in md and "CH_B5_tool_use" in md and "General chat, no-think" in md


def test_target_is_capped_by_pool_size(tmp_path):
    plan, path = _plan(tmp_path)
    flow = fv.build_flow(plan, profiles=PROFILES, plan_path=str(path), pool_items={"nothink_spec": 100})
    row = next(t for t in flow["tasks"] if t["task"] == "nothink_spec")
    assert row["target"] == 100 and row["target_requested"] == 400
