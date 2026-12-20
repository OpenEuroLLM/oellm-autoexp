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
               plan_path: str = "", generated: str | None = None,
               pool_items: Mapping[str, int] | None = None) -> dict:
    """Build the provenance graph of ``plan``.

    ``profiles``: optional ``{task name: {kept_per_attempt, gen_per_kept, trace_type, think, ...}}`` (the
    ``mix_overview`` task profiles) used for volume estimates and trace-type / mode ratios.
    ``ledger``: optional ``needed_unique_B`` / ``ch_sampled_B`` mapping (the CH ledger) for coverage ratios.
    ``anneal_shares``: optional anneal group shares (e.g. ``{"CH": 0.10, "G1": 0.25, ...}``) for the rightmost bars.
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


def _ribbon(x0: float, y0a: float, y0b: float, x1: float, y1a: float, y1b: float, colour: str, opacity: float) -> str:
    """A cubic-bezier Sankey ribbon from (x0, [y0a, y0b]) to (x1, [y1a, y1b])."""
    xm = (x0 + x1) / 2
    h0, h1 = max(0.5, y0b - y0a), max(0.5, y1b - y1a)
    return (f"<path d='M{x0:.1f},{y0a:.1f} C{xm:.1f},{y0a:.1f} {xm:.1f},{y1a:.1f} {x1:.1f},{y1a:.1f} "
            f"L{x1:.1f},{y1b:.1f} C{xm:.1f},{y1b:.1f} {xm:.1f},{y0b:.1f} {x0:.1f},{y0b:.1f} Z' "
            f"fill='{colour}' fill-opacity='{opacity:.2f}'><title>{_esc(f'{h0:.0f}->{h1:.0f}')}</title></path>")


_COLOURS = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#edc948", "#b07aa1", "#ff9da7", "#9c755f", "#bab0ac"]


def render_svg(flow: Mapping[str, Any], width: int = 1180, height: int | None = None) -> str:
    """Three-stage Sankey: item sources -> chat blocks -> anneal groups (CH and the base groups).

    Column heights are normalized to the same total, so every ribbon satisfies the Sankey flow conservation
    (row sums = source height, column sums = block height).
    """
    blocks = flow.get("blocks") or []
    sources = flow.get("sources") or []
    anneal = flow.get("anneal") or {}
    if not blocks or not sources:
        return "<p>no tasks in plan</p>"

    def weights(rows: list, key: str) -> list[float]:
        vals = [float(r.get(key) or 0) for r in rows]
        if sum(vals) <= 0:
            vals = [float(r.get("tasks") or r.get("kept_tokens") or 0) for r in rows]
        tot = sum(vals) or 1.0
        return [v / tot for v in vals]

    bvals = weights(blocks, "kept_tokens")
    svals = weights(sources, "kept_tokens")
    a_names = list(anneal.keys())
    avals = [float(anneal[n]) for n in a_names]
    atot = sum(avals) or 1.0
    avals = [v / atot for v in avals]

    left, mid, right = 24.0, 410.0, 800.0
    box_w = 180.0
    top = 44.0
    usable = 460.0
    gap = 12.0
    n = max(len(sources), len(blocks), len(a_names))
    height = int(height or (top + usable + 40 + n * 8))
    hscale = usable

    def boxes(vals, x):
        y = top
        out = []
        for i, v in enumerate(vals):
            h = max(3.0, v * hscale)
            out.append({"x": x, "y": y, "h": h, "i": i})
            y += h + gap
        return out

    s_boxes, b_boxes, a_boxes = boxes(svals, left), boxes(bvals, mid), boxes(avals, right)

    def ribbons(src_boxes, src_vals, dst_boxes, dst_vals, x0, x1, colours, op):
        # m[i][j] = src_vals[i] * dst_vals[j] (sums to 1 on each side)
        out = []
        # start offsets at each box's top (they are laid out top-down)
        dst_cursor = [b["y"] for b in dst_boxes]
        for i, sb in enumerate(src_boxes):
            y_s = sb["y"]
            for j, db in enumerate(dst_boxes):
                m = src_vals[i] * dst_vals[j] * hscale
                if m < 0.4:
                    continue
                out.append(_ribbon(x0 + box_w, y_s, y_s + m, x1, dst_cursor[j], dst_cursor[j] + m,
                                   colours[i % len(colours)], op))
                y_s += m
                dst_cursor[j] += m
        return out

    parts = [f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {width} {height}' width='100%' "
             f"style='max-width:{width}px' role='img' aria-label='data generation flow'>",
             "<style>.lbl{font:11px sans-serif;fill:#333}.hdr{font:bold 13px sans-serif;fill:#333}"
             ".val{font:10px sans-serif;fill:#666}</style>"]
    for x, title in ((left, "item sources"), (mid, "tasks / generators (chat blocks)"),
                     (right, "anneal groups (share)")):
        parts.append(f"<text class='hdr' x='{x:.0f}' y='24'>{_esc(title)}</text>")

    parts += ribbons(s_boxes, svals, b_boxes, bvals, left, mid, _COLOURS, 0.25)
    # blocks -> anneal: send each block to CH proportionally to CH's share; the rest to the other groups
    ch_idx = a_names.index("CH") if "CH" in a_names else 0
    # each block's height is distributed: CH gets ch_share of every block's flow, the other groups split the rest
    ch_share = avals[ch_idx] if a_names else 1.0
    other_idx = [k for k in range(len(a_names)) if k != ch_idx]
    other_total = sum(avals[k] for k in other_idx) or 1.0
    ch_cursor = a_boxes[ch_idx]["y"] if a_boxes else top
    other_cursor = [a_boxes[k]["y"] for k in other_idx]
    for j, bb in enumerate(b_boxes):
        colour = _COLOURS[(j + len(s_boxes)) % len(_COLOURS)]
        h_ch = bb["h"] * ch_share
        if h_ch >= 0.4:
            parts.append(_ribbon(mid + box_w, bb["y"], bb["y"] + h_ch, right, ch_cursor, ch_cursor + h_ch,
                                 colour, 0.22))
            ch_cursor += h_ch
        y_rest = bb["y"] + h_ch
        for k_i, k in enumerate(other_idx):
            h_o = bb["h"] * avals[k] / other_total if other_total else 0.0
            if h_o >= 0.4:
                parts.append(_ribbon(mid + box_w, y_rest, y_rest + h_o, right, other_cursor[k_i],
                                     other_cursor[k_i] + h_o, colour, 0.10))
                other_cursor[k_i] += h_o
                y_rest += h_o

    # boxes drawn last (on top of ribbons)
    for i, b in enumerate(s_boxes):
        src = sources[b["i"]]
        parts.append(f"<rect x='{b['x']:.1f}' y='{b['y']:.1f}' width='{box_w:.0f}' height='{max(3.0, b['h']):.1f}' "
                     f"rx='3' fill='{_COLOURS[i % len(_COLOURS)]}' fill-opacity='0.9'/>")
        parts.append(f"<text class='lbl' x='{b['x'] + 4:.0f}' y='{b['y'] + 12:.0f}'>{_esc(src['label'])}</text>")
        parts.append(f"<text class='val' x='{b['x'] + 4:.0f}' y='{b['y'] + b['h'] + 9:.0f}'>"
                     f"{src['tasks']} tasks</text>")
    for i, b in enumerate(b_boxes):
        blk = blocks[b["i"]]
        parts.append(f"<rect x='{b['x']:.1f}' y='{b['y']:.1f}' width='{box_w:.0f}' height='{max(3.0, b['h']):.1f}' "
                     f"rx='3' fill='{_COLOURS[(i + len(s_boxes)) % len(_COLOURS)]}' fill-opacity='0.9'/>")
        parts.append(f"<text class='lbl' x='{b['x'] + 4:.0f}' y='{b['y'] + 12:.0f}'>"
                     f"{_esc(blk['block'])} ({blk['tasks']})</text>")
        parts.append(f"<text class='val' x='{b['x'] + 4:.0f}' y='{b['y'] + b['h'] + 9:.0f}'>"
                     f"{_fmt_b(blk.get('kept_tokens'))} kept · {blk.get('share', 0) * 100:.1f}%</text>")
    for i, b in enumerate(a_boxes):
        name = a_names[b["i"]]
        parts.append(f"<rect x='{b['x']:.1f}' y='{b['y']:.1f}' width='{box_w:.0f}' height='{max(3.0, b['h']):.1f}' "
                     f"rx='3' fill='{_COLOURS[(i + 2) % len(_COLOURS)]}' fill-opacity='0.9'/>")
        parts.append(f"<text class='lbl' x='{b['x'] + 4:.0f}' y='{b['y'] + 12:.0f}'>"
                     f"{_esc(name)} {anneal[name] * 100:.0f}%</text>")
    parts.append("</svg>")
    return "".join(parts)


# --------------------------------------------------------------------------- HTML / Markdown


_CSS = """
:root { --bg:#fff; --fg:#222; --mut:#666; --card:#f7f7f9; --line:#e3e3e8; }
@media (prefers-color-scheme: dark) { :root { --bg:#16161a; --fg:#e6e6e6; --mut:#a6a6b0; --card:#1f1f25;
  --line:#2e2e36; } svg .lbl, svg .hdr { fill:#e6e6e6; } svg .val { fill:#a6a6b0; } }
* { box-sizing:border-box } body { margin:0; font:14px/1.45 system-ui,sans-serif; background:var(--bg); color:var(--fg) }
main { max-width:1240px; margin:0 auto; padding:20px }
h1 { font-size:22px } h2 { font-size:17px; margin:26px 0 8px } h3 { font-size:14px; margin:16px 0 6px; color:var(--mut) }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:12px; overflow:auto }
table { border-collapse:collapse; width:100%; font-size:12.5px } th,td { padding:4px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top }
th { font-weight:600; color:var(--mut) } td.num, th.num { text-align:right; font-variant-numeric:tabular-nums }
code { font-size:12px; background:var(--card); padding:1px 4px; border-radius:3px }
footer { margin-top:24px; color:var(--mut); font-size:12px } .pill { display:inline-block; padding:1px 6px; border-radius:10px; border:1px solid var(--line); margin:0 3px 3px 0; font-size:11px }
"""


def _table(rows: Iterable[Iterable[Any]], headers: Iterable[str], numeric: set[int] = frozenset()) -> str:
    head = "".join(f"<th class='{'num' if i in numeric else ''}'>{_esc(h)}</th>" for i, h in enumerate(headers))
    body = "".join("<tr>" + "".join(f"<td class='{'num' if i in numeric else ''}'>{c}</td>" for i, c in enumerate(r))
                   + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_html(flow: Mapping[str, Any]) -> str:
    meta = flow["meta"]
    post = flow["post_mods"]
    blocks = flow["blocks"]
    svg = render_svg(flow)
    total_kept = meta.get("total_kept_tokens") or 0
    block_rows = []
    for b in sorted(blocks, key=lambda x: -(x.get("kept_tokens") or 0)):
        block_rows.append([
            _esc(b["block"]), b["tasks"], _esc(_fmt_b(b.get("kept_tokens"))),
            f"{b.get('share', 0) * 100:.1f}%" if total_kept else "-",
            _esc(_fmt_b(b.get("generated_tokens"))),
            _esc(f"{b['coverage']:.2f}x" if b.get("coverage") else "-"),
        ])
    tr_rows = [[_esc(k), _esc(_fmt_b(v))] for k, v in sorted((flow.get("ratios", {}) or {}).get("trace_type", {}).items(),
                                                             key=lambda kv: -kv[1])]
    mode_rows = [[_esc(k), _esc(_fmt_b(v))] for k, v in sorted((flow.get("ratios", {}) or {}).get("mode", {}).items(),
                                                              key=lambda kv: -kv[1])]

    def pill_list(items: Iterable[str]) -> str:
        items = list(items)
        return "".join(f"<span class='pill'>{_esc(x)}</span>" for x in items) if items else "<i>none</i>"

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
        task_rows.append([
            _esc(t["task"]), _esc(t["block"]), _esc(t["category"]), _esc(t["source_class"]),
            _esc(t["generator"]), _esc(" + ".join(mods) or "-"), f"{t['target']:,}", _esc(t["status"]),
        ])

    env = post.get("env", {})
    judge_rows = [[_esc(j["task"]), f"<code>{_esc(j['judge'])}</code>"] for j in post.get("judges", [])] or [["(none)", "-"]]
    out = ["<!doctype html><html lang='en'><head><meta charset='utf-8'>",
           "<meta name='viewport' content='width=device-width,initial-scale=1'>",
           "<title>Data generation provenance</title>", f"<style>{_CSS}</style></head><body><main>",
           "<h1>Data generation: sources, tasks, post-modifications and ratios</h1>",
           f"<p class='val'>plan <code>{_esc(meta['plan'])}</code> · sha256 <code>{_esc(meta['plan_sha256'])}</code> · "
           f"seed {_esc(meta.get('seed'))} · {meta['total_tasks']} tasks · {meta['shards']} shards · "
           f"{int(meta['total_attempted']):,} attempted items · generated {_esc(meta['generated'])}</p>",
           "<h2>Flow diagram</h2><div class='card'>", svg,
           "<p class='val'>Ribbon widths are proportional to estimated kept tokens (target item counts when no volume "
           "profile is configured). Sources feed every block; blocks feed the chat group CH of the anneal.</p></div>",
           "<h2>Ratios by block</h2><div class='card'>",
           _table(block_rows, ["block", "tasks", "kept tokens", "share", "generated tokens", "vs ledger needed"],
                  numeric={1, 2, 3, 4, 5}), "</div>",
           "<h2>Trace type and mode</h2><div style='display:grid;grid-template-columns:1fr 1fr;gap:12px'>",
           "<div class='card'><h3>trace type (token-weighted)</h3>",
           _table(tr_rows, ["trace type", "weight"], numeric={1}), "</div>",
           "<div class='card'><h3>think / no-think</h3>",
           _table(mode_rows, ["mode", "weight"], numeric={1}), "</div></div>",
           "<h2>Post-modifications</h2><div class='card'>",
           "<h3>Typo noise on user turns (unified config)</h3>",
           f"<p>share <code>{_esc(meta.get('noise', {}).get('share'))}</code> · severity "
           f"<code>{_esc(meta.get('noise', {}).get('severity'))}</code> · generation-time "
           f"{meta.get('noise', {}).get('tasks_generation', 0)} tasks · export-time "
           f"{meta.get('noise', {}).get('tasks_export', 0)} tasks · none "
           f"{len(meta.get('noise', {}).get('tasks_none', []))} tasks (tagged no_noise: "
           f"{_esc(', '.join(meta.get('noise', {}).get('tasks_no_noise_tag', [])) or 'none')})</p>",
           "<p><b>export-time (NoiseStep):</b> " + pill_list(post["noise_export"]) + "</p>",
           "<p><b>generation-time (user_noise):</b> " + pill_list(post["noise_generation"]) + "</p>",
           "<p><b>deterministic post-check (NoiseVerifyStep):</b> " + pill_list(post.get("noise_verify", [])) + "</p>",
           "<p><b>semantic judge (MisreadCheckStep, opt-in):</b> " + pill_list(post.get("noise_misread", [])) + "</p>",
           "<h3>Critique / revise (ReviseStep) and verifiers</h3>",
           "<p><b>revise:</b> " + pill_list(post["revise"]) + "</p>",
           "<p><b>verify:</b> " + pill_list(post["verify"]) + "</p>",
           "<p><b>judges:</b></p>", _table(judge_rows, ["task", "judge"]),
           "<h3>Environment setups</h3>",
           "<p><b>sandbox (workspace_root):</b> " + pill_list(env.get("sandbox", [])) + "</p>",
           "<p><b>offline web store:</b> " + pill_list(env.get("web", [])) + "</p>",
           "<p><b>held-out eval library:</b> " + pill_list(env.get("heldout", [])) + "</p>",
           "<p><b>document-grounded:</b> " + pill_list(env.get("docs", [])) + "</p>",
           "<p><b>function calling / IF turns:</b> " + pill_list(env.get("fc", [])) + "</p>",
           "<p><b>repair / mutation loops:</b> " + pill_list(env.get("repair", [])) + "</p>",
           "<h3>Export pipeline (in order)</h3>",
           "<p>" + " &rarr; ".join(f"<code>{_esc(s)}</code>" for s in meta["export_steps"]) + "</p>",
           "</div>",
           "<h2>Plan checks</h2><div class='card'>",
           ("<ul>" + "".join(f"<li>{_esc(w)}</li>" for w in flow.get("warnings", [])) + "</ul>")
           if flow.get("warnings") else "<p><i>no warnings</i></p>",
           "</div>",
           "<h2>Tasks (provenance)</h2><div class='card'>",
           _table(task_rows, ["task", "block", "category", "source", "generator", "post-modifications", "target",
                              "yield status"], numeric={6}), "</div>",
           "<footer>generated by <code>scripts/posttrain/traces/datagen_flow.py</code> · plan "
           f"<code>{_esc(meta['plan'])}</code></footer></main></body></html>"]
    return "".join(out)


def render_md(flow: Mapping[str, Any]) -> str:
    meta = flow["meta"]
    post = flow["post_mods"]
    out = ["# Data generation provenance", "",
           f"Plan `{meta['plan']}` (sha256 `{meta['plan_sha256']}`), seed {meta.get('seed')}, "
           f"{meta['total_tasks']} tasks, {meta['shards']} shards, {meta['total_attempted']:,} attempted items, "
           f"generated {meta['generated']}.", "",
           "## Blocks", "", "| block | tasks | kept | share | generated | vs ledger |", "|---|---:|---:|---:|---:|---:|"]
    for b in sorted(flow["blocks"], key=lambda x: -(x.get("kept_tokens") or 0)):
        out.append(f"| {b['block']} | {b['tasks']} | {_fmt_b(b.get('kept_tokens'))} | "
                   f"{(b.get('share', 0) * 100):.1f}% | {_fmt_b(b.get('generated_tokens'))} | "
                   f"{b['coverage']:.2f}x |" if b.get("coverage") else
                   f"| {b['block']} | {b['tasks']} | {_fmt_b(b.get('kept_tokens'))} | "
                   f"{(b.get('share', 0) * 100):.1f}% | {_fmt_b(b.get('generated_tokens'))} | - |")
    out += ["", "## Post-modifications", "",
            f"- typo noise, export-time: {', '.join(post['noise_export']) or 'none'}",
            f"- typo noise, generation-time: {', '.join(post['noise_generation']) or 'none'}",
            f"- noise post-check (deterministic): {', '.join(post.get('noise_verify', [])) or 'none'}",
            f"- noise misread judge (opt-in): {', '.join(post.get('noise_misread', [])) or 'none'}",
            f"- revise: {', '.join(post['revise']) or 'none'}",
            f"- verify: {', '.join(post['verify']) or 'none'}",
            f"- sandbox: {', '.join(post['env'].get('sandbox', [])) or 'none'}",
            f"- web store: {', '.join(post['env'].get('web', [])) or 'none'}",
            f"- heldout: {', '.join(post['env'].get('heldout', [])) or 'none'}",
            f"- docs: {', '.join(post['env'].get('docs', [])) or 'none'}",
            f"- export pipeline: {' -> '.join(meta['export_steps'])}", "",
            "## Tasks", "", "| task | block | source | generator | steps | target |", "|---|---|---|---|---|---:|"]
    for t in sorted(flow["tasks"], key=lambda x: x["task"]):
        mods = [m for m, on in (("noise(export)", "NoiseStep" in t["steps"]), ("noise(gen)", t["user_noise"]),
                                ("noise-verify", t.get("noise_verify")), ("noise-misread", t.get("noise_misread")),
                                ("revise", "ReviseStep" in t["steps"]), ("verify", "VerifyStep" in t["steps"])) if on]
        out.append(f"| {t['task']} | {t['block']} | {t['source_class']} | {t['generator']} | "
                   f"{', '.join(mods) or '-'} | {t['target']:,} |")
    if flow.get("warnings"):
        out += ["", "## Plan checks", ""] + [f"- {w}" for w in flow["warnings"]]
    out.append("")
    return "\n".join(out)
