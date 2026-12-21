"""Provenance graph and diagram of a synthgen plan (the unified data-generation setup).

``build_flow(plan)`` walks a :class:`~oellm_autoexp.synthgen.config.PlanConfig` (item sources -> tasks/generators ->
record steps / typo noise / revise / judges / environments -> chat blocks -> anneal CH group) and returns a
machine-readable graph: nodes, edges, per-block ratios and the list of post-modifications per task.

``render_svg(flow)`` draws a Sankey-like three-stage diagram (sources -> blocks -> anneal) with inline SVG;
``render_html(flow)`` wraps it in a self-contained report with the ratios, the post-modification inventory and the
per-task provenance table. No third-party dependencies, so the report can be written next to the plan config.

The volumes are estimates when the mix overview profiles are supplied (``kept_per_attempt`` x attempted items) and
raw target counts otherwise. The graph is deterministic: the same plan and profiles give the same JSON.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import math
import os
from typing import Any, Iterable, Mapping

from . import blocks as _blocks

# generator class -> human-readable generator family (for the diagram and tables)
_GENERATOR_FAMILY = {
    "SpecGenerator": "spec prompts", "ChatGenerator": "chat", "BridgeGenerator": "bridge (multilingual)",
    "NothinkGenerator": "no-think", "RegenGenerator": "regeneration", "IdentityGenerator": "identity",
    "LevelsGenerator": "reasoning levels", "LongctxGenerator": "long-context QA", "LongDocGenerator": "long docs",
    "RcGenerator": "reading comprehension", "ProblemsGenerator": "problem synthesis",
    "ToolEnvGenerator": "tool env (templated)", "ToolPiGenerator": "tool pi (templated)", "ToolFcGenerator": "tool calls",
    "DataTaskGenerator": "session: data task", "SynthRepoGenerator": "session: repo", "WebTaskGenerator": "session: web",
    "ApiDomainGenerator": "session: API domain", "RecoveryGenerator": "session: recovery",
    "ExploreCodeGenerator": "session: explore code", "ExploreDocsGenerator": "session: explore docs",
    "RealDataGenerator": "session: real data", "IntentGenerator": "intent clarification",
    "IntentSessionGenerator": "intent (session)", "PushbackGenerator": "sycophancy: pushback",
    "PremiseGenerator": "sycophancy: premise", "SafetyGenerator": "safety", "MtifGenerator": "multi-turn IF",
}

_SOURCE_LABELS = {
    "ShardedJsonlSource": "item pools (ShardedJsonlSource)",
    "FacetSource": "generated facets / sessions (FacetSource)",
    "IntentSource": "generated intent items (IntentSource)",
}

_SOURCE_DESCRIPTIONS = {
    "ShardedJsonlSource": "Pre-sharded JSONL item pools: one file per task part (e.g. S00.jsonl) under "
                          "_items_cool2t/<pool>/; target is capped by the pool size.",
    "FacetSource": "Items synthesized on the fly from the session-facet taxonomy (persona x topic x language x ...); "
                   "no pool file.",
    "IntentSource": "Items synthesized on the fly from the intent taxonomy (kind, gap, risk, language, ...).",
}

_ANNEAL_DESCRIPTIONS = {
    "CH": "Synthetic chat / agentic group of the single-phase anneal; its subgroups CH_<block> glob "
          "chat_sft_v1/<block>/ in anneal_groups_v1.yaml.",
    "G1": "Web, high quality (English)",
    "G2": "Math (+ G2e English worked solutions)",
    "G3": "Code",
    "G4": "Reasoning / SFT-shaped (agent and reasoning SFT sets, mixture-vitae instruct, Nemotron specialized)",
    "G5": "Reading comprehension + calibrated abstention (all new data; 0% in the base mix, extras only)",
    "G6": "Multilingual (flag-ml)",
    "G7": "Long documents (>= 32k tokens) + synthetic long-context tasks (0% in the base mix, extras only)",
}

_TAG_DESCRIPTIONS = {
    "spec": "Prompt written by the teacher from a spec item (persona x task x topic x style x language).",
    "doc": "Document-grounded spec task (a passage is attached; meta.doc_seed keeps attribution).",
    "sessfam": "Teacher-designed session family (sandboxed multi-turn tool session).",
    "explore": "Context-gathering explore session in a large workspace or document library.",
    "if_turns": "Multi-turn instructions inside tool sessions (sessfam/ifturns.py).",
    "intent": "Questioning the user's intent (clarify / warn / calibrated not-asking).",
    "w2rclt": "Wave-2 RC, long-context, real tables and extra sessions.",
    "seed_only": "Prompts from licence-blocked sets used only as seeds (regenerated).",
    "no_noise": "Explicitly clean task (no typo noise on user turns).",
}

_NOISE_GLOSSARY = [
    ("noise(gen) / generation", "Generation-time typo noise (task user_noise): the teacher answers a noised user turn; "
                                "meta.user_noise keeps clean/sent."),
    ("noise(export) / export", "Export-time typo noise (NoiseStep): rows are generated clean and user turns are "
                               "noised afterwards; protected spans stay byte-identical."),
    ("noise-verify", "Deterministic NoiseVerifyStep: checks stage/severity/ops, clean/sent vs the messages and "
                     "protected spans."),
    ("noise-misread", "Optional MisreadCheckStep: cross-family judge flags semantic misreads of noised turns."),
    ("revise", "ReviseStep: cross-family critique + teacher revision of failed no-think answers."),
    ("verify", "VerifyStep: task-specific verifier checks (e.g. pushback hold)."),
    ("severity: light / medium / heavy", "Noise intensity mix (default 0.6 / 0.3 / 0.1); the share is the fraction "
                                         "of conversations that get noise."),
]

_SHORTHAND_GLOSSARY = [
    ("mtif", "Multi-turn instruction following (SpecGenerator mode=mtif / MtifGenerator)."),
    ("rc", "Reading comprehension (span QA, answerable / unanswerable calibration)."),
    ("if", "Instruction following."),
    ("sft", "Supervised fine-tuning; G4 includes SFT-shaped reasoning/agent sets and masked ChatML views."),
    ("fc", "Function calling."),
    ("env / pi", "Templated tool-environment sessions / Pi coding-agent sessions."),
    ("think / no_think", "Teacher generation with reasoning on / off; levels use thinking_level medium / high."),
    ("CH_*", "Subgroups of CH in anneal_groups_v1.yaml, one per chat block directory."),
]


def _class_name(obj: Any) -> str:
    return str(getattr(obj, "class_name", None) or type(obj).__name__)


def _gen_attr(gen: Any, name: str) -> Any:
    value = getattr(gen, name, None)
    if value is None and hasattr(gen, "config"):
        value = getattr(gen.config, name, None)
    return value


def _truthy(value: Any) -> bool:
    if isinstance(value, Mapping):
        return bool(value.get("enabled", bool(value)))
    return bool(value)


def _sha256_file(path: str | os.PathLike) -> str:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()[:16]
    except OSError:
        return ""


def _fmt_b(tokens: float | int | None) -> str:
    if not tokens:
        return "-"
    if tokens >= 1e9:
        return f"{tokens / 1e9:.1f}B"
    if tokens >= 1e6:
        return f"{tokens / 1e6:.1f}M"
    if tokens >= 1e3:
        return f"{tokens / 1e3:.1f}K"
    return str(int(tokens))


def _profile_volume(profile: Mapping[str, Any] | None, tried: int) -> tuple[float, float]:
    """(kept tokens, generated tokens) estimate for ``tried`` attempted items."""
    if not profile:
        return 0.0, 0.0
    kept_per = float(profile.get("kept_per_attempt") or 0)
    gen_per = float(profile.get("gen_per_kept") or 0)
    kept = tried * kept_per
    return kept, kept * gen_per if gen_per else 0.0


def build_flow(plan: Any, *, profiles: Mapping[str, Mapping[str, Any]] | None = None,
               ledger: Mapping[str, Any] | None = None, anneal_shares: Mapping[str, float] | None = None,
               anneal_desc: Mapping[str, str] | None = None,
               plan_path: str = "", generated: str | None = None,
               pool_items: Mapping[str, int] | None = None) -> dict:
    """Build the provenance graph of ``plan``.

    ``profiles``: optional ``{task name: {kept_per_attempt, gen_per_kept, trace_type, think, ...}}`` (the
    ``mix_overview`` task profiles) used for volume estimates and trace-type / mode ratios.
    ``ledger``: optional ``needed_unique_B`` / ``ch_sampled_B`` mapping (the CH ledger) for coverage ratios.
    ``anneal_shares``: optional anneal group shares (e.g. ``{"CH": 0.10, "G1": 0.25, ...}``) for the rightmost bars.
    ``anneal_desc``: optional group descriptions (from ``anneal_groups_v1.yaml``) for the dashboard glossary.
    """
    profiles = profiles or {}
    tasks_out: list[dict] = []
    source_kinds: dict[str, dict] = {}
    block_vol: dict[str, dict] = {}
    trace_types: dict[str, float] = {}
    modes: dict[str, float] = {}
    post = {"noise_export": [], "noise_generation": [], "noise_verify": [], "noise_misread": [], "revise": [],
            "judges": [], "verify": [],
            "env": {"sandbox": [], "web": [], "heldout": [], "docs": [], "fc": [], "repair": []}}
    warnings: list[str] = []
    noise_cfgs: list[Any] = []
    export_steps = [_class_name(s) for s in (getattr(plan, "export", None).steps or [])]
    total_kept = total_gen = 0.0
    total_tried = 0

    for t in plan.tasks:
        cat = None
        try:
            cat = _blocks.CATEGORIES.get(t.category)
            if cat is None:
                cat = getattr(plan, "categories", {}).get(t.category)
        except Exception:  # noqa: BLE001 - a plan may carry category objects with the same fields
            cat = getattr(plan, "categories", {}).get(t.category)
        block = t.block or (getattr(cat, "block", None) if cat is not None else None) or "UNASSIGNED"
        gen_class = _class_name(t.generator)
        step_names = [_class_name(s) for s in t.steps]
        src = plan.sources.get(t.source) if getattr(plan, "sources", None) else None
        src_class = _class_name(src) if src is not None else "inline"
        src_dir = getattr(src, "dir", None) or getattr(src, "family", None) or ""
        profile = profiles.get(t.name) or {}
        tried = int(t.target)
        if pool_items and t.source in pool_items and pool_items[t.source]:
            tried = min(tried, int(pool_items[t.source]))
        kept_tok, gen_tok = _profile_volume(profile, tried)
        trace_type = profile.get("trace_type") or _trace_type_of(gen_class)
        think = profile.get("think")
        tags = list(getattr(t, "tags", []) or [])
        un = getattr(t, "user_noise", None)
        user_noise = bool(getattr(un, "enabled", False)) if un is not None else False
        export_noise = "NoiseStep" in step_names
        noise_stage = "both" if (user_noise and export_noise) else (
            "generation" if user_noise else ("export" if export_noise else "none"))
        noise_verify = "NoiseVerifyStep" in step_names
        noise_misread = "MisreadCheckStep" in step_names
        if user_noise:
            noise_cfgs.append(un)
        else:
            sm = next((st for st in t.steps if _class_name(st) == "NoiseStep"), None)
            noise_cfgs.append(getattr(sm, "noise", None) if sm is not None else None)
        if noise_stage == "none" and "no_noise" not in tags:
            warnings.append(f"task {t.name}: no typo-noise stage (add user_noise or NoiseStep, or tag no_noise)")
        if noise_stage != "none" and not noise_verify:
            warnings.append(f"task {t.name}: {noise_stage} noise without NoiseVerifyStep (deterministic post-check)")

        row = {
            "task": t.name, "block": block, "category": t.category, "source": t.source or "(inline)",
            "source_class": src_class, "source_path": str(src_dir), "generator": gen_class,
            "generator_family": _GENERATOR_FAMILY.get(gen_class, gen_class),
            "steps": step_names, "target": tried, "target_requested": int(t.target), "weight": float(t.weight),
            "tags": tags,
            "user_noise": user_noise, "noise_stage": noise_stage, "noise_verify": noise_verify,
            "noise_misread": noise_misread, "trace_type": trace_type, "think": think,
            "kept_tokens": kept_tok, "generated_tokens": gen_tok,
            "status": profile.get("status", "n/a"),
        }
        tasks_out.append(row)

        sk = source_kinds.setdefault(src_class, {"class": src_class, "label": _SOURCE_LABELS.get(src_class, src_class),
                                                 "tasks": 0, "kept_tokens": 0.0})
        sk["tasks"] += 1
        sk["kept_tokens"] += kept_tok

        bv = block_vol.setdefault(block, {"block": block, "tasks": 0, "kept_tokens": 0.0, "generated_tokens": 0.0,
                                          "attempted": 0})
        bv["tasks"] += 1
        bv["kept_tokens"] += kept_tok
        bv["generated_tokens"] += gen_tok
        bv["attempted"] += tried
        total_kept += kept_tok
        total_gen += gen_tok
        total_tried += tried

        tr = trace_type
        if tr:
            trace_types[tr] = trace_types.get(tr, 0.0) + (kept_tok or int(t.target))
        if think is not None:
            modes["think" if think else "no_think"] = modes.get("think" if think else "no_think", 0.0) + (
                kept_tok or int(t.target))

        # post-modifications and environment setups, from the record steps and the generator config
        if export_noise:
            post["noise_export"].append(t.name)
        if user_noise:
            post["noise_generation"].append(t.name)
        if noise_verify:
            post["noise_verify"].append(t.name)
        if noise_misread:
            post["noise_misread"].append(t.name)
        if "ReviseStep" in step_names:
            post["revise"].append(t.name)
        if "VerifyStep" in step_names:
            post["verify"].append(t.name)
        judge = _gen_attr(t.generator, "judge")
        if judge:
            post["judges"].append({"task": t.name, "judge": str(judge)})
        if _truthy(_gen_attr(t.generator, "sandbox")):
            post["env"]["sandbox"].append(t.name)
        if _gen_attr(t.generator, "web_store") or _gen_attr(t.generator, "web_store_wiki"):
            post["env"]["web"].append(t.name)
        if _gen_attr(t.generator, "heldout"):
            post["env"]["heldout"].append(t.name)
        doc_seed = _gen_attr(t.generator, "doc_seed")
        doc_flag = bool(_gen_attr(t.generator, "doc_corpus")) or (
            doc_seed is not None and bool(getattr(doc_seed, "persona_from_doc", False))) or "doc" in tags
        if doc_flag:
            post["env"]["docs"].append(t.name)
        fc_cfg = _gen_attr(t.generator, "fc")
        if_turns = _gen_attr(t.generator, "if_turns")
        if fc_cfg or if_turns or "fc" in gen_class.lower():
            post["env"]["fc"].append(t.name)
        if _gen_attr(t.generator, "repair_rounds") or _gen_attr(t.generator, "max_mutants"):
            post["env"]["repair"].append(t.name)

    blocks_out = []
    needed = (ledger or {}).get("needed_unique_B") or {}
    for block, bv in sorted(block_vol.items()):
        row = dict(bv)
        row["share"] = (bv["kept_tokens"] / total_kept) if total_kept else 0.0
        row["needed_unique_B"] = needed.get(block)
        row["coverage"] = (bv["kept_tokens"] / 1e9 / needed[block]) if needed.get(block) else None
        blocks_out.append(row)

    anneal = dict(anneal_shares or {})
    if not anneal:
        anneal = {"CH": 0.10}
        others = 1.0 - 0.10
        for name, share in (("G1", 0.25), ("G2", 0.11), ("G3", 0.23), ("G4", 0.21), ("G6", 0.20)):
            anneal[name] = round(share * others / 1.0, 3)

    shares = sorted({round(float(getattr(nc, "share", 0)), 4) for nc in noise_cfgs if nc is not None})
    sevs = sorted({str(dict(getattr(nc, "severity", {}) or {})) for nc in noise_cfgs if nc is not None})
    noise_summary = {
        "share": shares[0] if len(shares) == 1 else (shares or None),
        "severity": sevs[0] if len(sevs) == 1 else (sevs or None),
        "tasks_generation": len(post["noise_generation"]), "tasks_export": len(post["noise_export"]),
        "tasks_verify": len(post["noise_verify"]), "tasks_misread": len(post["noise_misread"]),
        "tasks_none": sorted(x["task"] for x in tasks_out if x["noise_stage"] == "none"),
        "tasks_no_noise_tag": sorted(x["task"] for x in tasks_out if "no_noise" in x["tags"]),
    }

    flow = {
        "meta": {
            "plan": plan_path, "plan_sha256": _sha256_file(plan_path) if plan_path else "",
            "generated": generated or dt.datetime.now().isoformat(timespec="minutes"),
            "seed": getattr(plan, "seed", None), "shards": getattr(plan, "shards", 0),
            "shard_part": getattr(plan, "shard_part", ""), "out_root": getattr(plan, "out_root", ""),
            "exclude_tags": list(getattr(plan, "exclude_tags", []) or []),
            "client_config": getattr(plan, "client_config", ""),
            "export_name": getattr(getattr(plan, "export", None), "name", ""),
            "export_steps": export_steps,
            "total_tasks": len(tasks_out), "total_attempted": total_tried,
            "total_kept_tokens": total_kept, "total_generated_tokens": total_gen,
            "noise": noise_summary,
        },
        "sources": sorted(source_kinds.values(), key=lambda x: (-x["tasks"], x["class"])),
        "blocks": blocks_out,
        "tasks": tasks_out,
        "post_mods": post,
        "ratios": {"trace_type": trace_types, "mode": modes},
        "anneal": anneal,
        "anneal_desc": {**_ANNEAL_DESCRIPTIONS, **(dict(anneal_desc or {}))},
        "ledger": dict(ledger or {}),
        "warnings": warnings,
    }
    return flow


def _trace_type_of(gen_class: str) -> str:
    return {
        "ChatGenerator": "single_turn", "SpecGenerator": "single_turn", "NothinkGenerator": "single_turn",
        "BridgeGenerator": "single_turn", "RegenGenerator": "single_turn", "IdentityGenerator": "single_turn",
        "SafetyGenerator": "safety", "LevelsGenerator": "reasoning_levels", "LongctxGenerator": "long_context_qa",
        "LongDocGenerator": "long_context_qa", "RcGenerator": "multi_turn_chat", "MtifGenerator": "multi_turn_chat",
        "IntentGenerator": "multi_turn_chat", "ProblemsGenerator": "rl_problems", "PushbackGenerator": "behaviour",
        "PremiseGenerator": "behaviour", "ToolFcGenerator": "tool_call_single", "ToolEnvGenerator": "agentic_session",
        "ToolPiGenerator": "agentic_session",
    }.get(gen_class, "agentic_session")


# --------------------------------------------------------------------------- SVG diagram


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _ribbon(x0: float, y0a: float, y0b: float, x1: float, y1a: float, y1b: float, colour: str,
            opacity: float, title: str = "") -> str:
    """A cubic-bezier Sankey ribbon from (x0, [y0a, y0b]) to (x1, [y1a, y1b])."""
    xm = (x0 + x1) / 2
    tip = f"<title>{_esc(title)}</title>" if title else ""
    return (f"<path d='M{x0:.1f},{y0a:.1f} C{xm:.1f},{y0a:.1f} {xm:.1f},{y1a:.1f} {x1:.1f},{y1a:.1f} "
            f"L{x1:.1f},{y1b:.1f} C{xm:.1f},{y1b:.1f} {xm:.1f},{y0b:.1f} {x0:.1f},{y0b:.1f} Z' "
            f"fill='{colour}' fill-opacity='{opacity:.2f}'>{tip}</path>")


_COLOURS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7", "#9c755f",
            "#bab0ac", "#8c6bb1", "#66c2a5", "#fc8d62", "#8da0cb"]


def _short(text: Any, n: int = 26) -> str:
    s = str(text)
    return s if len(s) <= n else s[: max(1, n - 1)] + "…"


def _flow_weights(flow: Mapping[str, Any]):
    """Task weights for the diagram: kept tokens, or target counts when no profiles are available."""
    tasks = list(flow.get("tasks") or [])
    total = sum(float(t.get("kept_tokens") or 0) for t in tasks)
    use_target = total <= 0

    def w(t: Mapping[str, Any]) -> float:
        return float(t.get("kept_tokens") or 0) if not use_target else float(t.get("target") or 0)

    return tasks, w, use_target


def _source_groups(flow: Mapping[str, Any], top_n: int = 10) -> list[dict]:
    """Top ``top_n`` item-source pools by flow weight plus one 'other pools' group."""
    tasks, w, _ = _flow_weights(flow)
    totals: dict[str, dict] = {}
    for t in tasks:
        name = str(t.get("source") or "(inline)")
        rec = totals.setdefault(name, {"name": name, "class": str(t.get("source_class") or ""), "tasks": 0,
                                       "kept": 0.0})
        rec["tasks"] += 1
        rec["kept"] += w(t)
    ranked = sorted([r for r in totals.values() if r["kept"] > 0], key=lambda r: (-r["kept"], r["name"]))
    top = ranked[:top_n]
    rest = ranked[top_n:]
    if rest:
        top.append({"name": f"other pools ({len(rest)})", "class": "mixed", "tasks": sum(r["tasks"] for r in rest),
                    "kept": sum(r["kept"] for r in rest), "is_other": True})
    return top


def _graph_edges(flow: Mapping[str, Any], groups: list[dict]) -> tuple[dict, dict]:
    """Actual (source group -> block) flow matrix, so the Sankey ribbons respect real task volumes."""
    top_names = {r["name"] for r in groups if not r.get("is_other")}
    other = next((r["name"] for r in groups if r.get("is_other")), None)
    tasks, w, _ = _flow_weights(flow)
    edges: dict[tuple[str, str], float] = {}
    block_tot: dict[str, float] = {}
    for t in tasks:
        ww = w(t)
        if ww <= 0:
            continue
        src = str(t.get("source") or "(inline)")
        skey = src if src in top_names else other
        if skey is None:
            continue
        b = str(t.get("block") or "UNASSIGNED")
        edges[(skey, b)] = edges.get((skey, b), 0.0) + ww
        block_tot[b] = block_tot.get(b, 0.0) + ww
    return edges, block_tot


def render_svg(flow: Mapping[str, Any], width: int = 1180, height: int | None = None) -> str:
    """Three-stage Sankey: item source pools -> chat blocks -> anneal groups (CH and the base groups).

    Ribbon widths follow the actual source -> block edge volumes (kept tokens, or targets without profiles);
    flow conservation holds along every column. The top 10 source pools are named, the rest are grouped.
    """
    tasks, w, use_target = _flow_weights(flow)
    groups = _source_groups(flow, top_n=10)
    edges, block_tot = _graph_edges(flow, groups)
    if not edges or not block_tot:
        return "<p>no tasks in plan</p>"
    source_tot = {g["name"]: sum(edges.get((g["name"], b), 0.0) for b in block_tot) for g in groups}
    groups = [g for g in groups if source_tot.get(g["name"], 0.0) > 0]
    # order blocks by their kept volume (largest at the top)
    block_order = sorted(block_tot, key=lambda b: (-block_tot[b], b))
    anneal = dict(flow.get("anneal") or {})
    a_names = (["CH"] if "CH" in anneal else []) + sorted(k for k in anneal if k != "CH")
    if not a_names:
        a_names, a_raw = ["CH"], [1.0]
    else:
        a_raw = [float(anneal.get(k) or 0) for k in a_names]
    a_sum = sum(a_raw) or 1.0
    a_vals = [v / a_sum for v in a_raw]

    total = sum(block_tot.values()) or 1.0
    usable = 560.0
    top = 56.0
    gap = 9.0
    left, mid, right = 24.0, 392.0, 752.0
    wl, wm, wr = 214.0, 200.0, 190.0

    s_boxes: dict[str, dict] = {}
    y = top
    for i, g in enumerate(groups):
        h = source_tot[g["name"]] / total * usable
        s_boxes[g["name"]] = {"x": left, "y": y, "w": wl, "h": h, "colour": _COLOURS[i % len(_COLOURS)],
                              "value": source_tot[g["name"]], "tasks": g["tasks"], "label": g["name"]}
        y += h + gap
    max_y = y
    b_boxes: dict[str, dict] = {}
    y = top
    for i, b in enumerate(block_order):
        h = block_tot[b] / total * usable
        b_boxes[b] = {"x": mid, "y": y, "w": wm, "h": h, "colour": _COLOURS[(i + len(groups)) % len(_COLOURS)],
                      "value": block_tot[b], "label": b}
        y += h + gap
    max_y = max(max_y, y)
    a_boxes: dict[str, dict] = {}
    y = top
    for i, (name, share) in enumerate(zip(a_names, a_vals)):
        h = share * usable
        a_boxes[name] = {"x": right, "y": y, "w": wr, "h": h, "colour": _COLOURS[(i + 2) % len(_COLOURS)],
                         "value": share, "label": name}
        y += h + gap
    max_y = max(max_y, y)
    height = int(height or max_y + 20)

    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' width='100%' "
             f"style='max-width:{width}px' role='img' aria-label='data generation flow'>",
             "<style>svg .lbl{font:11px system-ui,sans-serif;fill:var(--fg)}"
             "svg .val{font:10px system-ui,sans-serif;fill:var(--mut)}"
             "svg .hdr{font:600 12px system-ui,sans-serif;fill:var(--mut)}</style>"]
    for x, title in ((left, "item sources (top pools)"), (mid, "chat blocks (kept tokens)"),
                     (right, "anneal groups (share)")):
        parts.append(f"<text class='hdr' x='{x:.0f}' y='24'>{_esc(title)}</text>")

    # source -> block ribbons (true edge volumes)
    src_cursor = {name: box["y"] for name, box in s_boxes.items()}
    dst_cursor = {b: b_boxes[b]["y"] for b in block_order}
    for name, box in s_boxes.items():
        ys = src_cursor[name]
        for b in block_order:
            ew = edges.get((name, b), 0.0)
            if ew <= 0:
                continue
            h = ew / total * usable
            parts.append(_ribbon(left + wl, ys, ys + h, mid, dst_cursor[b], dst_cursor[b] + h,
                                 box["colour"], 0.30, f"{name} -> {b}: {_fmt_b(ew)}"))
            ys += h
            dst_cursor[b] += h

    # block -> anneal ribbons: CH gets its share of every block, the remaining groups share the rest
    ch_idx = a_names.index("CH")
    ch_share = a_vals[ch_idx]
    other_idx = [i for i in range(len(a_names)) if i != ch_idx]
    other_total = sum(a_vals[i] for i in other_idx) or 1.0
    a_cursor = {name: box["y"] for name, box in a_boxes.items()}
    for b in block_order:
        bb = b_boxes[b]
        h = bb["h"]
        h_ch = h * ch_share
        if h_ch > 0.05:
            parts.append(_ribbon(mid + wm, bb["y"], bb["y"] + h_ch, right, a_cursor["CH"],
                                 a_cursor["CH"] + h_ch, bb["colour"], 0.20,
                                 f"{b} -> CH: {_fmt_b(bb['value'] * ch_share)}"))
            a_cursor["CH"] += h_ch
        y_rest = bb["y"] + h_ch
        for i in other_idx:
            h_o = h * a_vals[i] / other_total
            if h_o <= 0.05:
                continue
            name = a_names[i]
            parts.append(_ribbon(mid + wm, y_rest, y_rest + h_o, right, a_cursor[name], a_cursor[name] + h_o,
                                 bb["colour"], 0.11, f"{b} -> {name}: {_fmt_b(bb['value'] * a_vals[i])}"))
            a_cursor[name] += h_o
            y_rest += h_o

    # boxes on top
    for name, b in s_boxes.items():
        parts.append(_rect_box(b, f"{name} ({b['tasks']} tasks, {_fmt_b(b['value'])})"))
        parts.append(_box_label(b, _short(name, 26), f"{_fmt_b(b['value'])} · {b['tasks']} tasks"))
    for bname, b in b_boxes.items():
        parts.append(_rect_box(b, f"{bname} ({_fmt_b(b['value'])})"))
        parts.append(_box_label(b, _short(bname, 22), f"{_fmt_b(b['value'])}"))
    for name, b in a_boxes.items():
        parts.append(_rect_box(b, f"{name}: {b['value'] * 100:.1f}% of anneal"))
        parts.append(_box_label(b, f"{name} {b['value'] * 100:.0f}%", ""))
    parts.append("</svg>")
    return "".join(parts)


def _rect_box(box: Mapping[str, Any], title: str) -> str:
    return (f"<rect x='{box['x']:.1f}' y='{box['y']:.1f}' width='{box['w']:.0f}' "
            f"height='{max(1.0, box['h']):.1f}' rx='4' fill='{box['colour']}' fill-opacity='0.92'>"
            f"<title>{_esc(title)}</title></rect>")


def _box_label(box: Mapping[str, Any], label: str, value: str) -> str:
    if box["h"] < 10:
        return ""
    y_lbl = box["y"] + min(13.0, max(8.0, box["h"] / 2 + 2))
    out = [f"<text class='lbl' x='{box['x'] + 7:.1f}' y='{y_lbl:.1f}'>{_esc(label)}</text>"]
    if value and box["h"] >= 26:
        out.append(f"<text class='val' x='{box['x'] + 7:.1f}' y='{box['y'] + box['h'] - 5:.1f}'>"
                   f"{_esc(value)}</text>")
    return "".join(out)


# --------------------------------------------------------------------------- HTML dashboard


_CSS = """
:root {
  --bg:#f5f6f8; --fg:#16181d; --mut:#5f6470; --card:#ffffff; --card2:#f7f8fa; --line:#e3e5ea;
  --track:#eef0f3; --accent:#2457c5; --green:#18794e; --green-bg:#e8f6ee; --amber:#9a6700; --amber-bg:#fff4d6;
  --red:#b42318; --red-bg:#fdecea; --blue-bg:#eaf1ff;
}
@media (prefers-color-scheme: dark) {
  :root { --bg:#12141a; --fg:#eceef2; --mut:#a3a8b4; --card:#1c1f27; --card2:#222631; --line:#30343f;
          --track:#2a2e38; --accent:#7aa7ff; --green:#68d391; --green-bg:#153326; --amber:#f5c451; --amber-bg:#3a2f12;
          --red:#ff8a80; --red-bg:#3a1a18; --blue-bg:#1a2742; }
}
* { box-sizing:border-box }
html { scroll-behavior:smooth }
body { margin:0; background:var(--bg); color:var(--fg); font:14px/1.5 Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width:1320px; margin:0 auto; padding:24px 20px 40px; }
h1 { font-size:26px; line-height:1.2; margin:0 0 6px; letter-spacing:-.02em; }
h2 { font-size:18px; margin:0; letter-spacing:-.01em; }
h3 { font-size:13px; color:var(--mut); font-weight:600; text-transform:uppercase; letter-spacing:.05em; margin:0 0 8px; }
p { margin:6px 0; }
small { color:var(--mut); font-size:11.5px; }
code { font-size:12px; background:var(--card2); padding:1px 5px; border-radius:4px; }
.hero { padding:20px 24px; background:var(--card); border:1px solid var(--line); border-radius:14px; }
.meta { display:flex; flex-wrap:wrap; gap:6px 14px; color:var(--mut); font-size:12px; margin-top:8px; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin:16px 0; }
.kpi { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:14px 16px; }
.kpi .v { font-size:26px; font-weight:700; letter-spacing:-.03em; line-height:1.15; }
.kpi .l { font-size:12px; color:var(--mut); margin-top:2px; }
.section { margin-top:20px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; }
.grid2 { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
@media (max-width:900px) { .grid2 { grid-template-columns:1fr; } main { padding:14px 12px 30px; } }
.stack { display:flex; height:16px; border-radius:8px; overflow:hidden; background:var(--track); }
.stack .seg { height:100%; min-width:2px; }
.legend { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:12px; color:var(--mut); margin-top:8px; }
.legend i { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
.block-row { display:grid; grid-template-columns:170px 1fr 92px; gap:8px 14px; align-items:center; padding:9px 0; border-bottom:1px solid var(--line); }
.block-row:last-child { border-bottom:none; }
.nm { font-weight:650; font-size:13px; }
.sub { color:var(--mut); font-size:11px; margin-top:1px; }
.viz { display:flex; flex-direction:column; gap:5px; min-width:0; }
.viz .line { display:flex; align-items:center; gap:8px; font-size:11px; color:var(--mut); }
.viz .track { flex:1; height:10px; background:var(--track); border-radius:5px; position:relative; overflow:hidden; }
.viz .fill { height:100%; border-radius:5px; }
.viz .tick { position:absolute; left:50%; top:-2px; bottom:-2px; width:1px; background:var(--mut); opacity:.55; }
.badge { display:inline-block; padding:1px 7px; border-radius:99px; font-size:11px; font-weight:600; border:1px solid transparent; }
.s-good { background:var(--green-bg); color:var(--green); }
.s-warn { background:var(--amber-bg); color:var(--amber); }
.s-bad { background:var(--red-bg); color:var(--red); }
.s-mut { background:var(--card2); color:var(--mut); border-color:var(--line); }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.trace-row { display:grid; grid-template-columns:145px 1fr 58px; gap:8px; align-items:center; font-size:12px; margin:5px 0; }
.trace-row .track { height:8px; background:var(--track); border-radius:4px; overflow:hidden; }
.trace-row .fill { height:100%; border-radius:4px; }
.donut-wrap { display:flex; align-items:center; gap:18px; flex-wrap:wrap; }
.donut-wrap svg { width:150px; height:150px; flex:0 0 auto; }
.stat-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(110px,1fr)); gap:8px; margin:8px 0; }
.stat { background:var(--card2); border:1px solid var(--line); border-radius:9px; padding:8px 10px; }
.stat b { display:block; font-size:20px; line-height:1.15; }
.stat span { font-size:11px; color:var(--mut); }
.chip { display:inline-block; margin:2px 3px 2px 0; padding:1px 6px; border-radius:5px; font-size:10.5px; background:var(--card2); border:1px solid var(--line); }
details.card > summary { cursor:pointer; list-style:none; display:flex; align-items:center; gap:8px; }
details.card > summary::-webkit-details-marker { display:none; }
details.card > summary::before { content:"▸"; color:var(--mut); font-size:12px; }
details.card[open] > summary::before { content:"▾"; }
details.sub { margin:8px 0 0; }
details.sub > summary { cursor:pointer; color:var(--mut); font-size:12px; }
.pipeline { display:flex; flex-wrap:wrap; align-items:center; gap:6px; font-size:12px; }
.step { background:var(--blue-bg); color:var(--accent); border:1px solid color-mix(in srgb, var(--accent) 25%, transparent);
        padding:4px 9px; border-radius:7px; font-weight:600; font-size:11.5px; }
.arrow { color:var(--mut); }
.alert { padding:10px 14px; border-radius:10px; border:1px solid var(--line); font-size:12.5px; margin-top:10px; }
.alert.ok { background:var(--green-bg); color:var(--green); border-color:transparent; }
.alert.warn { background:var(--amber-bg); color:var(--amber); border-color:transparent; }
.alert ul { margin:6px 0 0 18px; padding:0; }
.controls { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0 10px; }
input[type=search], select { font:inherit; padding:5px 8px; border:1px solid var(--line); border-radius:7px; background:var(--card); color:var(--fg); }
input[type=search] { min-width:240px; flex:1 1 240px; }
table { border-collapse:collapse; width:100%; font-size:12px; }
th, td { padding:5px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
th { color:var(--mut); font-weight:600; font-size:11px; text-transform:uppercase; letter-spacing:.04em; position:sticky; top:0; background:var(--card); }
tr:hover td { background:var(--card2); }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; vertical-align:baseline; }
footer { color:var(--mut); font-size:11px; margin-top:24px; }
.gloss-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr)); gap:14px; margin-top:10px; }
.gloss-group { border:1px solid var(--line); border-radius:10px; padding:10px 12px; background:var(--card2); }
dl.kv { margin:0; display:grid; grid-template-columns:max-content 1fr; gap:4px 10px; font-size:12px; }
dl.kv dt { font-weight:600; }
dl.kv dt code { background:transparent; padding:0; font-size:11.5px; }
dl.kv dd { margin:0; color:var(--mut); }
@media print { .controls { display:none; } details.card { break-inside:avoid; } }
"""


def _glossary_sections(flow: Mapping[str, Any]) -> dict:
    """Structured glossary of every abbreviation used in the dashboard (blocks, groups, tags, sources, steps)."""
    ad = dict(_ANNEAL_DESCRIPTIONS)
    ad.update(flow.get("anneal_desc") or {})
    anneal_rows = [(k, ad.get(k, "")) for k in (["CH"] + sorted(k for k in ad if k != "CH"))]
    def _block_key(name: str) -> tuple[int, str]:
        digits = name[1:].split("_", 1)[0]
        return (int(digits) if digits.isdigit() else 999, name)

    block_rows = []
    for name in sorted(_blocks.BLOCKS, key=_block_key):
        b = _blocks.BLOCKS[name]
        meta = []
        if b.group:
            meta.append(f"group {b.group}")
        if b.evals:
            meta.append("evals: " + ", ".join(b.evals))
        if b.proposed:
            meta.append("proposed")
        detail = (b.description or "") + (f" ({'; '.join(meta)})" if meta else "")
        block_rows.append((name, detail))
    tags = sorted({tag for t in flow.get("tasks") or [] for tag in (t.get("tags") or [])})
    tag_rows = [(tag, _TAG_DESCRIPTIONS.get(tag, "custom task filter tag")) for tag in tags]
    sources = sorted({t.get("source_class") for t in flow.get("tasks") or [] if t.get("source_class")})
    source_rows = [(src, _SOURCE_DESCRIPTIONS.get(src, "")) for src in sources]
    return {"anneal": anneal_rows, "blocks": block_rows, "tags": tag_rows, "sources": source_rows,
            "noise": _NOISE_GLOSSARY, "shorthands": _SHORTHAND_GLOSSARY}


def _glossary_html(flow: Mapping[str, Any]) -> str:
    g = _glossary_sections(flow)

    def dl(rows: list[tuple[str, str]]) -> str:
        return "<dl class='kv'>" + "".join(
            f"<dt><code>{_esc(k)}</code></dt><dd>{_esc(v)}</dd>" for k, v in rows) + "</dl>"

    groups = [("Anneal groups", g["anneal"]), ("Chat blocks", g["blocks"]), ("Task tags", g["tags"]),
              ("Item sources", g["sources"]), ("Noise & post-checks", g["noise"]),
              ("Other shorthands", g["shorthands"])]
    return ("<details class='section card' id='glossary' open><summary><h2>Abbreviations & legend</h2>"
            "<small>how to read every code in the diagram and tables</small></summary>"
            "<div class='gloss-grid'>" +
            "".join(f"<div class='gloss-group'><h3>{_esc(title)}</h3>{dl(rows)}</div>" for title, rows in groups) +
            "</div></details>")


def _donut_svg(items: list[tuple[str, float, str]], size: int = 150) -> str:
    total = sum(v for _, v, _ in items) or 1.0
    r = size / 2 - 16
    cx = cy = size / 2
    circ = 2 * math.pi * r
    parts = [f"<svg viewBox='0 0 {size} {size}' role='img' aria-label='donut chart'>",
             f"<circle cx='{cx}' cy='{cy}' r='{r}' fill='none' stroke='var(--track)' stroke-width='18'/>"]
    off = 0.0
    for label, val, colour in items:
        length = val / total * circ
        parts.append(f"<circle cx='{cx}' cy='{cy}' r='{r}' fill='none' stroke='{colour}' stroke-width='18' "
                     f"stroke-dasharray='{length:.2f} {circ - length:.2f}' stroke-dashoffset='{-off:.2f}' "
                     f"transform='rotate(-90 {cx} {cy})'><title>{_esc(label)}: {val / total * 100:.1f}%</title></circle>")
        off += length
    parts.append(f"<text x='{cx}' y='{cy - 2}' text-anchor='middle' style='font:700 17px system-ui;fill:var(--fg)'>"
                 f"{items[0][1] / total * 100:.0f}%</text>")
    parts.append(f"<text x='{cx}' y='{cy + 14}' text-anchor='middle' style='font:10px system-ui;fill:var(--mut)'>"
                 f"{_esc(items[0][0])}</text>")
    parts.append("</svg>")
    return "".join(parts)


def _pill_list(items: Iterable[str]) -> str:
    items = list(items)
    return "".join(f"<span class='chip'>{_esc(x)}</span>" for x in items) if items else "<small>none</small>"


def render_html(flow: Mapping[str, Any]) -> str:
    meta = flow["meta"]
    post = flow["post_mods"]
    blocks = sorted(flow["blocks"], key=lambda x: -(x.get("kept_tokens") or 0))
    svg = render_svg(flow)
    total_kept = meta.get("total_kept_tokens") or 0
    total_gen = meta.get("total_generated_tokens") or 0
    anneal = dict(flow.get("anneal") or {})
    ratios = flow.get("ratios", {}) or {}
    noise = meta.get("noise", {}) or {}
    env = post.get("env", {}) or {}
    warnings = flow.get("warnings", []) or []

    # --- KPI cards
    kpis = [
        (_fmt_b(total_kept), "kept tokens", "targets × measured profiles"),
        (_fmt_b(total_gen), "generated tokens", "teacher calls incl. rejects"),
        (f"{int(meta.get('total_attempted') or 0):,}", "attempted items", "pool-capped plan targets"),
        (str(meta.get("total_tasks", 0)), "tasks", f"{len(flow['blocks'])} chat blocks"),
        (str(meta.get("shards", 0)), "shards", "parallel generation parts"),
        (f"{float(anneal.get('CH', 0)) * 100:.0f}%", "CH share", "chat group in anneal"),
    ]
    kpi_html = "".join(f"<div class='kpi'><div class='v'>{_esc(v)}</div><div class='l'>{_esc(label)}</div>"
                       f"<div class='l' style='opacity:.7'>{_esc(sub)}</div></div>" for v, label, sub in kpis)

    # --- anneal mix stacked bar
    a_items = [("CH", float(anneal.get("CH", 0)))]
    a_items += [(k, float(anneal[k])) for k in sorted(anneal) if k != "CH"]
    a_sum = sum(v for _, v in a_items) or 1.0
    anneal_bar = "".join(
        f"<div class='seg' style='width:{v / a_sum * 100:.2f}%;background:{_COLOURS[i % len(_COLOURS)]}' "
        f"title='{_esc(k)}: {v / a_sum * 100:.1f}%'></div>" for i, (k, v) in enumerate(a_items))
    anneal_legend = "".join(
        f"<span><i style='background:{_COLOURS[i % len(_COLOURS)]}'></i>{_esc(k)} "
        f"<b>{v / a_sum * 100:.1f}%</b></span>" for i, (k, v) in enumerate(a_items))

    # --- block share + ledger coverage bars
    max_share = max([float(b.get("share") or 0) for b in blocks] + [1e-9])
    block_html = []
    for i, b in enumerate(blocks):
        colour = _COLOURS[i % len(_COLOURS)]
        share = float(b.get("share") or 0)
        kept = float(b.get("kept_tokens") or 0)
        cov = b.get("coverage")
        share_w = share / max_share * 100
        if cov is not None:
            c = float(cov)
            cov_w = min(c, 2.0) / 2.0 * 100
            cls = "s-good" if c >= 1.0 else ("s-warn" if c >= 0.7 else "s-bad")
            badge = f"<span class='badge {cls}'>{c:.2f}× needed</span>"
            cov_fill = f"<div class='fill' style='width:{cov_w:.1f}%;background:{colour}'></div>" \
                       "<div class='tick' title='ledger need = 1.0×'></div>"
            cov_text = f"ledger {b.get('needed_unique_B'):.1f}B" if b.get("needed_unique_B") else "ledger target"
        else:
            badge = "<span class='badge s-mut'>no ledger target</span>"
            cov_fill, cov_text = "", ""
        block_html.append(
            "<div class='block-row'>"
            f"<div><div class='nm'><span class='dot' style='background:{colour}'></span>{_esc(b['block'])}</div>"
            f"<div class='sub'>{b['tasks']} tasks · {_fmt_b(kept)}</div></div>"
            "<div class='viz'>"
            f"<div class='line'><span>share {share * 100:.1f}%</span>"
            f"<div class='track'><div class='fill' style='width:{share_w:.1f}%;background:{colour}'></div></div></div>"
            f"<div class='line'><span>{_esc(cov_text)}</span><div class='track'>{cov_fill}</div></div>"
            "</div>"
            f"<div style='text-align:right'>{badge}</div></div>")

    # --- trace type bars
    tr_items = sorted((ratios.get("trace_type") or {}).items(), key=lambda kv: -kv[1])
    tr_total = sum(v for _, v in tr_items) or 1.0
    tr_html = []
    for i, (name, val) in enumerate(tr_items):
        colour = _COLOURS[i % len(_COLOURS)]
        tr_html.append(
            "<div class='trace-row'>"
            f"<span>{_esc(name)}</span>"
            f"<div class='track'><div class='fill' style='width:{val / tr_total * 100:.1f}%;background:{colour}'></div></div>"
            f"<span class='num'>{val / tr_total * 100:.1f}%</span></div>")
    mode_items = sorted((ratios.get("mode") or {}).items(), key=lambda kv: -kv[1])
    mode_total = sum(v for _, v in mode_items) or 1.0
    mode_colours = {"think": _COLOURS[2], "no_think": _COLOURS[1]}
    mode_parts = [(k, float(v), mode_colours.get(k, _COLOURS[i % len(_COLOURS)]))
                  for i, (k, v) in enumerate(mode_items)] or [("n/a", 1.0, _COLOURS[0])]
    donor = _donut_svg(mode_parts)
    mode_legend = "".join(f"<span><i style='background:{c}'></i>{_esc(k)} <b>{v / mode_total * 100:.1f}%</b> "
                          f"({_fmt_b(v)})</span>" for k, v, c in mode_parts)

    # --- post-modification dashboard
    noise_cfg = f"share <code>{_esc(noise.get('share'))}</code> · severity <code>{_esc(noise.get('severity'))}</code>"
    noise_stats = ([("generation", noise.get("tasks_generation", 0)), ("export", noise.get("tasks_export", 0)),
                    ("clean", len(noise.get("tasks_none", []))), ("noise-verify", noise.get("tasks_verify", 0))])
    noise_html = "".join(f"<div class='stat'><b>{v}</b><span>{k}</span></div>" for k, v in noise_stats)
    noise_details = (
        f"<details class='sub'><summary>tasks with generation-time noise ({noise.get('tasks_generation', 0)})</summary>"
        f"{_pill_list(post['noise_generation'])}</details>"
        f"<details class='sub'><summary>tasks with export-time noise ({noise.get('tasks_export', 0)})</summary>"
        f"{_pill_list(post['noise_export'])}</details>"
        f"<details class='sub'><summary>clean tasks (tag no_noise: {len(noise.get('tasks_none', []))})</summary>"
        f"{_pill_list(noise.get('tasks_none', []))}</details>")
    check_stats = [("NoiseVerifyStep", len(post.get("noise_verify", []))),
                   ("MisreadCheckStep", len(post.get("noise_misread", []))),
                   ("ReviseStep", len(post.get("revise", []))),
                   ("VerifyStep", len(post.get("verify", [])))]
    checks_html = "".join(f"<div class='stat'><b>{v}</b><span>{k}</span></div>" for k, v in check_stats)
    judges_html = _pill_list(f"{j['task']} ({j['judge']})" for j in post.get("judges", []))
    env_items = [("sandbox", env.get("sandbox", [])), ("held-out eval", env.get("heldout", [])),
                 ("docs", env.get("docs", [])), ("fc / IF turns", env.get("fc", [])),
                 ("web store", env.get("web", [])), ("repair", env.get("repair", []))]
    env_stats = "".join(f"<div class='stat'><b>{len(v)}</b><span>{k}</span></div>" for k, v in env_items)
    env_details = "".join(
        f"<details class='sub'><summary>{_esc(k)} ({len(v)})</summary>{_pill_list(v)}</details>"
        for k, v in env_items)
    pipeline_html = "<span class='arrow'>→</span>".join(
        f"<span class='step'>{_esc(s)}</span>" for s in meta.get("export_steps", []))

    # --- task explorer rows
    task_rows = []
    for t in sorted(flow["tasks"], key=lambda x: x["task"]):
        mods = []
        if "NoiseStep" in t["steps"]:
            mods.append("noise(export)")
        if t["user_noise"]:
            mods.append("noise(gen)")
        if t.get("noise_verify"):
            mods.append("noise-verify")
        if t.get("noise_misread"):
            mods.append("noise-misread")
        if "ReviseStep" in t["steps"]:
            mods.append("revise")
        if "VerifyStep" in t["steps"]:
            mods.append("verify")
        noise_stage = t.get("noise_stage", "none")
        stage_cls = {"generation": "s-warn", "export": "s-good", "both": "s-warn", "none": "s-mut"}.get(noise_stage, "s-mut")
        block_idx = next((i for i, b in enumerate(blocks) if b["block"] == t["block"]), 0)
        bcol = _COLOURS[block_idx % len(_COLOURS)]
        search = " ".join(str(x) for x in (t["task"], t["block"], t["category"], t["source"], t["source_class"],
                                           t["generator"], t.get("generator_family", ""), " ".join(t.get("tags", [])))).lower()
        task_rows.append(
            f"<tr data-block='{_esc(t['block'])}' data-noise='{_esc(noise_stage)}' data-search='{_esc(search)}'>"
            f"<td><b>{_esc(t['task'])}</b></td>"
            f"<td><span class='dot' style='background:{bcol}'></span>{_esc(t['block'])}</td>"
            f"<td>{_esc(t['category'])}</td>"
            f"<td>{_esc(t['source'])}<br><small>{_esc(t['source_class'])}</small></td>"
            f"<td>{_esc(t['generator'])}<br><small>{_esc(t.get('generator_family') or '')}</small></td>"
            f"<td><span class='badge {stage_cls}'>{_esc(noise_stage)}</span> "
            f"<small>{', '.join(mods) or '–'}</small></td>"
            f"<td class='num'>{t['target']:,}</td><td>{_esc(t['status'])}</td></tr>")
    block_options = "".join(f"<option value='{_esc(b['block'])}'>{_esc(b['block'])}</option>" for b in blocks)

    checks_html_block = (
        "<div class='alert ok'>✓ No plan-check warnings.</div>" if not warnings else
        "<div class='alert warn'><b>Plan checks</b><ul>" + "".join(f"<li>{_esc(w)}</li>" for w in warnings) +
        "</ul></div>")

    html_out = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        "<meta name='color-scheme' content='light dark'>",
        "<title>Data generation dashboard</title>",
        f"<style>{_CSS}</style></head><body><main>",
        "<section class='hero'><h1>Data generation at a glance</h1>",
        "<p style='color:var(--mut);margin:0'>Plan → generators → post-modifications → chat blocks → anneal.</p>",
        f"<div class='meta'><span>plan <code>{_esc(meta['plan'])}</code></span>"
        f"<span>sha256 <code>{_esc(meta['plan_sha256'])}</code></span>"
        f"<span>seed {_esc(meta.get('seed'))}</span><span>{meta['total_tasks']} tasks</span>"
        f"<span>{meta['shards']} shards</span><span>generated {_esc(meta['generated'])}</span></div></section>",
        f"<div class='kpis'>{kpi_html}</div>",
        "<div class='section card'><h3>Anneal mix</h3>",
        f"<div class='stack'>{anneal_bar}</div><div class='legend'>{anneal_legend}</div></div>",
        "<div class='section'><div class='card'><h2>Flow diagram</h2>",
        "<p style='color:var(--mut);font-size:12px;margin:4px 0 8px'>Ribbon widths = estimated kept tokens "
        "(or target items when no volume profile exists). Left: top item pools; middle: chat blocks; right: anneal groups.</p>",
        svg, "</div></div>",
        _glossary_html(flow),
        "<div class='section card'><h2>Blocks: share vs ledger need</h2>",
        "<p style='color:var(--mut);font-size:12px;margin:4px 0 8px'>Upper bar = share of kept tokens; lower bar = "
        "coverage of the ledger's unique-token need (marker = 1.0×).</p>",
        "".join(block_html), "</div>",
        "<div class='section grid2'>",
        "<div class='card'><h2>Trace type</h2><div style='margin-top:8px'>" + "".join(tr_html) + "</div></div>",
        "<div class='card'><h2>Think / no-think</h2><div class='donut-wrap'>" + donor +
        f"<div class='legend' style='flex-direction:column;gap:6px'>{mode_legend}</div></div></div>",
        "</div>",
        "<div class='section'><div class='card'><h2>Post-modifications</h2>",
        "<div class='grid2'>",
        f"<div><h3>Typo noise on user turns</h3><p style='font-size:12px;color:var(--mut)'>{noise_cfg}</p>"
        f"<div class='stat-grid'>{noise_html}</div>{noise_details}</div>",
        f"<div><h3>Post-check, judges and revision</h3><div class='stat-grid'>{checks_html}</div>"
        f"<details class='sub'><summary>judges ({len(post.get('judges', []))})</summary>{judges_html}</details>"
        f"<details class='sub'><summary>revise ({len(post.get('revise', []))})</summary>{_pill_list(post['revise'])}</details>"
        f"<details class='sub'><summary>verify ({len(post.get('verify', []))})</summary>{_pill_list(post['verify'])}</details></div>",
        "</div><h3 style='margin-top:14px'>Environment setups</h3>",
        f"<div class='stat-grid'>{env_stats}</div>{env_details}",
        "<h3 style='margin-top:14px'>Export pipeline</h3>",
        f"<div class='pipeline'>{pipeline_html}</div>",
        "</div></div>",
        "<div class='section'>" + checks_html_block + "</div>",
        "<details class='section card' id='task-explorer'><summary><h2>Task explorer</h2>"
        "<small id='task-count'></small></summary>",
        "<div class='controls'><input id='task-search' type='search' placeholder='Filter tasks, sources, generators…'>"
        f"<select id='task-block'><option value=''>all blocks</option>{block_options}</select>"
        "<select id='task-noise'><option value=''>any noise stage</option><option>generation</option>"
        "<option>export</option><option>both</option><option>none</option></select></div>",
        "<div style='overflow:auto'><table id='task-table'><thead><tr><th>task</th><th>block</th><th>category</th>"
        "<th>source</th><th>generator</th><th>post-modifications</th><th class='num'>target</th>"
        "<th>status</th></tr></thead><tbody>" + "".join(task_rows) + "</tbody></table></div>",
        "</details>",
        f"<footer>Generated by <code>scripts/posttrain/traces/datagen_flow.py</code> · plan "
        f"<code>{_esc(meta['plan'])}</code></footer>",
        "<script>(function(){var q=document.getElementById('task-search'),"
        "b=document.getElementById('task-block'),n=document.getElementById('task-noise'),"
        "cnt=document.getElementById('task-count');if(!q)return;function apply(){"
        "var t=q.value.toLowerCase(),bb=b.value,nn=n.value,k=0,rows=document.querySelectorAll('#task-table tbody tr');"
        "rows.forEach(function(r){var ok=(!t||r.dataset.search.indexOf(t)>=0)&&(!bb||r.dataset.block===bb)&&(!nn||r.dataset.noise===nn);"
        "r.style.display=ok?'':'none';if(ok)k++;});cnt.textContent=k+' of '+rows.length+' tasks shown';"
        "}q.addEventListener('input',apply);b.addEventListener('change',apply);n.addEventListener('change',apply);apply();})();</script>",
        "</main></body></html>",
    ]
    return "".join(html_out)


def render_md(flow: Mapping[str, Any]) -> str:
    meta = flow["meta"]
    post = flow["post_mods"]
    total_kept = meta.get("total_kept_tokens") or 0
    total_gen = meta.get("total_generated_tokens") or 0
    noise = meta.get("noise", {}) or {}
    env = post.get("env", {}) or {}
    out = ["# Data generation flow", "",
           "![Data generation flow](datagen_flow.svg)", "",
           f"Plan `{meta['plan']}` (sha256 `{meta['plan_sha256']}`), seed {meta.get('seed')}, "
           f"{meta['total_tasks']} tasks, {meta['shards']} shards, "
           f"{int(meta['total_attempted']):,} attempted items.", "",
           f"**Kept ~{_fmt_b(total_kept)} · generated ~{_fmt_b(total_gen)}** "
           f"({len(flow['blocks'])} chat blocks, {len(post.get('noise_verify', []))} tasks with deterministic noise "
           f"post-check). Full interactive explorer: [`datagen_flow.html`](datagen_flow.html).", "",
           "## Blocks", "", "| block | tasks | kept | share | generated | vs ledger |", "|---|---:|---:|---:|---:|---:|"]
    for b in sorted(flow["blocks"], key=lambda x: -(x.get("kept_tokens") or 0)):
        cov = f"{b['coverage']:.2f}x" if b.get("coverage") else "–"
        out.append(f"| {b['block']} | {b['tasks']} | {_fmt_b(b.get('kept_tokens'))} | "
                   f"{(b.get('share', 0) * 100):.1f}% | {_fmt_b(b.get('generated_tokens'))} | {cov} |")
    tr = sorted((flow.get("ratios", {}) or {}).get("trace_type", {}).items(), key=lambda kv: -kv[1])
    tr_total = sum(v for _, v in tr) or 1.0
    out += ["", "## Trace types", "", "| trace type | share |", "|---|---:|"]
    for k, v in tr:
        out.append(f"| {k} | {v / tr_total * 100:.1f}% |")
    out += ["", "## Post-modifications", "",
            f"- typo noise: generation-time {noise.get('tasks_generation', 0)} tasks · export-time "
            f"{noise.get('tasks_export', 0)} · clean {len(noise.get('tasks_none', []))} · "
            f"deterministic verify {noise.get('tasks_verify', 0)} · misread judge {noise.get('tasks_misread', 0)}",
            f"- revise: {len(post.get('revise', []))} tasks · verify steps: {len(post.get('verify', []))} · "
            f"judges: {len(post.get('judges', []))}",
            f"- environments: sandbox {len(env.get('sandbox', []))} · held-out {len(env.get('heldout', []))} · "
            f"docs {len(env.get('docs', []))} · fc/IF {len(env.get('fc', []))} · "
            f"web {len(env.get('web', []))} · repair {len(env.get('repair', []))}",
            f"- export pipeline: {' → '.join(meta['export_steps'])}"]
    g = _glossary_sections(flow)
    out += ["", "## Abbreviations", ""]
    for title, key in (("Anneal groups", "anneal"), ("Chat blocks", "blocks"), ("Task tags", "tags"),
                       ("Item sources", "sources"), ("Noise & post-checks", "noise"),
                       ("Other shorthands", "shorthands")):
        out += [f"**{title}**"] + [f"- `{k}`: {v}" for k, v in g[key]] + [""]
    if flow.get("warnings"):
        out += ["", "## Plan checks", ""] + [f"- {w}" for w in flow["warnings"]]
    out.append("")
    return "\n".join(out)
