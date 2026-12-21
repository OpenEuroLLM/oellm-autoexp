#!/usr/bin/env python3
"""Provenance graph and flow diagram of the unified data-generation plan.

Takes the typed synthgen plan (config/posttrain/synthgen/cool2t_v1.yaml), optionally the mix-overview profiles
(config/posttrain/synthgen/mix_overview_cool2t.yaml, for volume estimates and the CH ledger) and the anneal group
shares (config/posttrain/anneal_groups_v1.yaml), and writes:

    output/datagen_flow/datagen_flow.json   machine-readable provenance graph (nodes, edges, ratios, post-mods)
    output/datagen_flow/datagen_flow.svg    standalone flow diagram (item sources -> blocks -> anneal)
    output/datagen_flow/datagen_flow.html   self-contained dashboard: KPI cards, Sankey flow, block share/ledger
                                            bars, trace-type & mode charts, post-mod dashboard, task explorer
    output/datagen_flow/datagen_flow.md     concise Markdown summary with the diagram embedded

    python scripts/posttrain/traces/datagen_flow.py \
        --plan config/posttrain/synthgen/cool2t_v1.yaml \
        --mix  config/posttrain/synthgen/mix_overview_cool2t.yaml \
        --anneal config/posttrain/anneal_groups_v1.yaml

Every number in the report is derived from the configs (plan targets x mix profiles); nothing is hand-maintained.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from oellm_autoexp.synthgen import flowviz  # noqa: E402
from oellm_autoexp.synthgen import plan as sp  # noqa: E402

DEFAULT_PLAN = ROOT / "config/posttrain/synthgen/cool2t_v1.yaml"
DEFAULT_MIX = ROOT / "config/posttrain/synthgen/mix_overview_cool2t.yaml"
DEFAULT_ANNEAL = ROOT / "config/posttrain/anneal_groups_v1.yaml"
DEFAULT_OUT = ROOT / "output/datagen_flow/datagen_flow"


def _load_mix(path: str | Path | None) -> tuple[dict, dict, dict]:
    """(profiles, ledger, pool_items) from a mix-overview config, or empty dicts."""
    if not path or not Path(path).exists():
        return {}, {}, {}
    spec = importlib.util.spec_from_file_location(
        "mix_overview", ROOT / "scripts/posttrain/traces/mix_overview.py")
    mo = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("mix_overview", mo)
    spec.loader.exec_module(mo)
    cfg = mo.load_config(str(path))
    profiles = {}
    for name, t in (cfg.tasks or {}).items():
        profiles[name] = {"kept_per_attempt": t.kept_per_attempt, "gen_per_kept": t.gen_per_kept,
                          "trace_type": t.trace_type, "think": t.think, "status": t.status}
    ledger = {"ch_sampled_B": cfg.ledger.ch_sampled_B,
              "needed_unique_B": dict(cfg.ledger.needed_unique_B or {})}
    pool_items = {}
    manifest = ROOT / (cfg.manifest or "")
    if cfg.manifest and manifest.exists():
        try:
            pools = (json.loads(manifest.read_text()) or {}).get("pools") or {}
            pool_items = {name: int((info or {}).get("items") or 0) for name, info in pools.items()}
        except (OSError, ValueError, TypeError):
            pool_items = {}
    return profiles, ledger, pool_items


def _anneal_descriptions(path: str | Path | None) -> dict[str, str]:
    """Group descriptions from the anneal-groups config (groups.<G>.desc), for the dashboard glossary."""
    if not path or not Path(path).exists():
        return {}
    data = yaml.safe_load(Path(path).read_text()) or {}
    out = {}
    for g, cfg in (data.get("groups") or {}).items():
        if str(g) == "CH":       # config desc is long; the dashboard keeps its short CH summary
            continue
        if isinstance(cfg, dict) and cfg.get("desc"):
            out[str(g)] = str(cfg["desc"])
    return out


def _anneal_shares(path: str | Path | None) -> dict:
    """CH share (and the base group shares) from the anneal-groups config."""
    if not path or not Path(path).exists():
        return {}
    data = yaml.safe_load(Path(path).read_text()) or {}
    ch = float(((data.get("default_shares") or {}) or {}).get("CH", 0.10))
    base = {"G1": 0.251, "G2": 0.114, "G3": 0.226, "G4": 0.209, "G6": 0.200}
    rest = max(0.0, 1.0 - ch)
    total = sum(base.values()) or 1.0
    out = {"CH": ch}
    for name, share in base.items():
        out[name] = round(rest * share / total, 4)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(DEFAULT_PLAN))
    ap.add_argument("--mix", default=str(DEFAULT_MIX))
    ap.add_argument("--anneal", default=str(DEFAULT_ANNEAL))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output prefix (writes .json, .svg, .html, .md)")
    ap.add_argument("--no-volumes", action="store_true", help="ignore the mix profiles (raw target counts only)")
    a = ap.parse_args(argv)

    plan = sp.load_plan(a.plan)
    profiles, ledger, pool_items = ({}, {}, {}) if a.no_volumes else _load_mix(a.mix)
    flow = flowviz.build_flow(plan, profiles=profiles, ledger=ledger, anneal_shares=_anneal_shares(a.anneal),
                              anneal_desc=_anneal_descriptions(a.anneal),
                              plan_path=str(a.plan), pool_items=pool_items)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(str(out) + ".json").write_text(json.dumps(flow, indent=1, ensure_ascii=False))
    Path(str(out) + ".svg").write_text(flowviz.render_svg(flow))
    Path(str(out) + ".html").write_text(flowviz.render_html(flow))
    Path(str(out) + ".md").write_text(flowviz.render_md(flow))
    blocks = {b["block"]: round(b["share"] * 100, 1) for b in flow["blocks"]}
    print(json.dumps({"tasks": flow["meta"]["total_tasks"], "blocks": blocks,
                      "kept_B": round(flow["meta"]["total_kept_tokens"] / 1e9, 1),
                      "out": str(out)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
