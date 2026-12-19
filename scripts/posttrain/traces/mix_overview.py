#!/usr/bin/env python3
"""Distribution overview of the generated chat / agentic traces of the 2T anneal
(docs/nucleus_hybrid_posttraining/mix_overview.md).

    python scripts/posttrain/traces/mix_overview.py --config config/posttrain/synthgen/mix_overview_cool2t.yaml
    python scripts/posttrain/traces/mix_overview.py --config ... -o source=records -o records_root=<out_root>

``source: plan`` -- the PLANNED mix: per task of the plan, attempted items = min(target, pool items) (pool counts
from the item-pool ``_manifest.json``, ``FacetSource.n`` for the session families) x the measured kept tokens per
attempted item (``tasks.<name>`` profiles, from the probes) = expected kept tokens; facets from local samples of the
item pools (and FacetSource items built here); language from the pool config (``en_frac`` / ``langs``); structure
(turns, tool calls, prompt / assistant tokens) from the probe records.
``source: records`` -- the same tables from generated records under ``records_root`` (``<task>/**/*.jsonl``, kept
records only; tokens counted with ``tokenizer``).

Dimensions: tokens per block / category / task (share of the generated volume, vs the CH ledger: needed unique
tokens and sampled tokens per block, plus the G4 masked views), trace type, mode (think / no-think, thinking levels,
bridge reasoning-language conditions), language, topic facets (spec domain / task / role / style / length, chat
goals, safety categories, math sources, session-family facets), structure, teacher; the blind spots of
blind_spots.md vs the tasks that address them; automatic notes on imbalances.

Outputs: ``out_json`` (machine-readable), ``out_md`` (tables + notes), ``out_html`` (self-contained report: inline
CSS / SVG, light and dark theme, phone width).
"""

from __future__ import annotations

import argparse
import collections
import glob
import gzip
import html
import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from compoconf import ConfigInterface, parse_config  # noqa: E402

EU24 = ["bg", "cs", "da", "de", "el", "es", "et", "fi", "fr", "ga", "hr", "hu", "it", "lt", "lv", "mt", "nl", "no",
        "pl", "pt", "ro", "sk", "sl", "sv"]
TRACE_LABELS = {"single_turn": "single-turn chat", "multi_turn_chat": "multi-turn chat",
                "tool_call_single": "tool calling (single)", "long_context_qa": "long-context QA",
                "safety": "safety", "behaviour": "behaviour", "reasoning_levels": "reasoning levels (math)",
                "rl_problems": "RL problem seeds"}


# --------------------------------------------------------------------------- config


@dataclass(kw_only=True)
class TaskProfile(ConfigInterface):
    """A task's yield and shape. ``kept_per_attempt``: kept (rendered conversation) tokens per attempted item;
    ``gen_per_kept``: generated teacher tokens (all roles) per kept token; ``trace_type``: see TRACE_LABELS or
    ``agentic_session:<family>``; ``think``: share of kept rows with reasoning; ``levels``: thinking levels among
    them (empty = the default = medium); ``conditions``: reasoning-language conditions (bridge); ``lang``: language
    shares when neither the pool config nor the sample says it; ``user_turns`` / ``tool_calls`` /
    ``prompt_tokens`` / ``assistant_tokens``: structure when no probe records exist; ``probe``: probe record globs
    (structure measured from them); ``status``: measured | assumed | open; ``ref``: where the numbers come from."""

    kept_per_attempt: float = 0.0
    gen_per_kept: float = 0.0
    trace_type: str = "single_turn"
    think: float = 0.0
    levels: dict[str, float] = field(default_factory=dict)
    conditions: dict[str, float] = field(default_factory=dict)
    lang: dict[str, float] = field(default_factory=dict)
    user_turns: float = 0.0
    tool_calls: float = 0.0
    prompt_tokens: float = 0.0
    assistant_tokens: float = 0.0
    probe: list[str] = field(default_factory=list)
    status: str = "measured"
    ref: str = ""


@dataclass(kw_only=True)
class LedgerConfig(ConfigInterface):
    ch_sampled_B: float = 400.0
    views_sampled_B: float = 0.0
    nonview_early_B: float = 0.0
    nonview_late_B: float = 0.0
    weights_early: dict[str, float] = field(default_factory=dict)
    weights_late: dict[str, float] = field(default_factory=dict)
    needed_unique_B: dict[str, float] = field(default_factory=dict)


@dataclass(kw_only=True)
class ViewConfig(ConfigInterface):
    name: str = ""
    unique_B: float = 0.0
    kind: str = "reasoning"
    think: float = 1.0
    tool: float = 0.0
    teacher: str = ""


@dataclass(kw_only=True)
class BlindSpotConfig(ConfigInterface):
    spot: str = ""
    block: str = ""
    tasks: list[str] = field(default_factory=list)
    target_B: float = 0.0
    note: str = ""


@dataclass(kw_only=True)
class MixOverviewConfig(ConfigInterface):
    plan: str = "config/posttrain/synthgen/cool2t_v1.yaml"
    plan_overrides: list[str] = field(default_factory=list)
    wave: str = ""
    items_config: str = "config/posttrain/synthgen/items/cool2t_items_v1.yaml"
    spec_taxonomy: str = "config/posttrain/synthgen/items/spec_taxonomy_v1.yaml"
    manifest: str = ""
    items_dir: str = ""
    sample: int = 3000
    facet_sample: int = 2000
    tokenizer: str = ""
    source: str = "plan"
    records_root: str = ""
    out_json: str = "output/mix_overview/mix_overview.json"
    out_md: str = ""
    out_html: str = ""
    title: str = "Anneal Mix Overview"
    teachers: dict[str, float] = field(default_factory=dict)
    gpuh_per_b_generated: float = 423.0
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    masked_views: list[ViewConfig] = field(default_factory=list)
    tasks: dict[str, TaskProfile] = field(default_factory=dict)
    blind_spots: list[BlindSpotConfig] = field(default_factory=list)
    top: int = 12
    commentary: list[str] = field(default_factory=list)      # hand-written reading notes (rendered first)


def load_config(path: str, overrides: list[str] = ()) -> MixOverviewConfig:
    import yaml

    from oellm_autoexp.synthgen.plan import apply_overrides

    data = yaml.safe_load(Path(path).read_text()) or {}
    data = apply_overrides(data, list(overrides))
    return parse_config(MixOverviewConfig, data)


# --------------------------------------------------------------------------- io helpers


def rows_of(path: str):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def head(path: str, n: int) -> list[dict]:
    out = []
    if not path or not os.path.exists(path):
        return out
    for d in rows_of(path):
        out.append(d)
        if len(out) >= n:
            break
    return out


def shares(counter: collections.Counter) -> dict[str, float]:
    tot = sum(counter.values())
    return {str(k): v / tot for k, v in counter.most_common()} if tot else {}


class Counter2:
    """Token-weighted tallies: dimension -> value -> B tokens."""

    def __init__(self) -> None:
        self.d: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def add(self, dim: str, dist: dict[str, float], weight: float) -> None:
        for k, v in dist.items():
            self.d[dim][k] += v * weight

    def table(self, dim: str) -> list[list]:
        c = self.d.get(dim) or collections.Counter()
        tot = sum(c.values())
        return [[k, round(v, 6), round(v / tot, 5) if tot else 0.0] for k, v in c.most_common()]


# --------------------------------------------------------------------------- tokens


class Tok:
    def __init__(self, path: str) -> None:
        self.tok = None
        p = os.path.expanduser(path or "")
        if p and os.path.exists(p):
            try:
                from tokenizers import Tokenizer

                self.tok = Tokenizer.from_file(p)
            except Exception:                       # pragma: no cover - optional dependency
                self.tok = None

    @property
    def exact(self) -> bool:
        return self.tok is not None

    def n(self, text: str) -> int:
        if not text:
            return 0
        if self.tok is None:
            return max(1, round(len(text) / 3.8))
        return len(self.tok.encode(text, add_special_tokens=False).ids)


def conversations(d: dict) -> list[list[dict]]:
    """The message lists of a record: synthgen rows (``rows[].messages``) or a tool record (``conversation``)."""
    if d.get("rows"):
        return [r.get("messages") or [] for r in d["rows"]]
    if d.get("conversation"):
        return [d["conversation"]]
    if d.get("messages"):
        return [d["messages"]]
    return []


THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)


def has_reasoning(m: dict) -> bool:
    """Reasoning in ``reasoning_content`` or inline (``<think>...</think>`` in the content: tool-trace layout)."""
    if str(m.get("reasoning_content") or "").strip():
        return True
    return any(x.strip() for x in THINK_RE.findall(str(m.get("content") or "")))


def conv_stats(msgs: list[dict], tok: Tok) -> dict:
    user = [m for m in msgs if m.get("role") == "user"]
    asst = [m for m in msgs if m.get("role") == "assistant"]
    calls = sum(len(m.get("tool_calls") or []) + str(m.get("content") or "").count("<tool_call>") for m in asst)
    calls = calls or sum(1 for m in msgs if m.get("role") == "tool")

    def mtok(m):
        return (tok.n(str(m.get("content") or "")) + tok.n(str(m.get("reasoning_content") or ""))
                + (tok.n(json.dumps(m.get("tool_calls"))) if m.get("tool_calls") else 0))

    return {"user_turns": len(user), "assistant_turns": len(asst), "tool_calls": calls,
            "prompt_tokens": tok.n(str(user[0].get("content") or "")) if user else 0,
            "assistant_tokens": sum(mtok(m) for m in asst), "total_tokens": sum(mtok(m) for m in msgs),
            "think": any(has_reasoning(m) for m in asst)}


def qstats(xs: list[float]) -> dict:
    xs = sorted(xs)
    if not xs:
        return {}
    q = lambda p: xs[min(len(xs) - 1, int(p * len(xs)))]   # noqa: E731
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 1), "p10": q(0.1), "p50": q(0.5), "p90": q(0.9)}


LEN_BUCKETS = [(0, 1000, "<1k"), (1000, 2000, "1-2k"), (2000, 4000, "2-4k"), (4000, 8000, "4-8k"),
               (8000, 16000, "8-16k"), (16000, 32000, "16-32k"), (32000, 10 ** 12, ">32k")]


def bucket(n: float) -> str:
    return next(lbl for lo, hi, lbl in LEN_BUCKETS if lo <= n < hi)


# --------------------------------------------------------------------------- facets


def persona_parts(persona: str, roles: list[str]) -> tuple[str | None, str | None]:
    p = str(persona or "")
    role = next((r for r in sorted(roles, key=len, reverse=True) if f" {r} who" in p or p.startswith(r)), None)
    trait = p.split(" who ", 1)[1] if " who " in p else None
    return role, trait


def topic_domain(s: str) -> str | None:
    m = re.search(r"\(([^()]+)\)\s*$", str(s or ""))
    return m.group(1) if m else None


SESS_FACETS = {"data_task": ["domain", "shape", "fmt"], "synth_repo": ["domain", "architecture", "bug", "feature"],
               "web_task": ["kind", "mode", "tone"], "api_domain": ["service", "scenario", "locale"],
               "recovery": ["service", "plan", "base"], "explore_code": ["project", "stack", "domain"],
               "explore_docs": ["org", "collection", "domain"]}


def item_facets(it: dict, roles: list[str]) -> dict[str, str]:
    """Facets of one pool item (namespaced: spec.*, chat.*, safety.*, math.*, seed.*, fc.*, session.*, sess.<f>.*)."""
    f: dict[str, str] = {}
    s = it.get("spec")
    if isinstance(s, dict):
        kind = s.get("kind")
        if kind == "edgy":
            f["safety.edgy_category"] = s.get("category")
            f["spec.domain"] = topic_domain(s.get("topic"))
        elif kind == "unsafe":
            f["safety.harm_category"] = s.get("category")
            f["safety.framing"] = s.get("framing")
            f["spec.domain"] = topic_domain(s.get("setting"))
        else:
            from oellm_autoexp.synthgen.generators.spec import written_style

            f.update({"spec.task": s.get("task"), "spec.domain": s.get("domain"), "spec.style": written_style(it),
                      "spec.length": s.get("length")})
        f["spec.role"], f["spec.trait"] = persona_parts(s.get("persona"), roles)
    elif it.get("goal") and it.get("persona"):                     # chat spec item
        f["chat.goal"] = it.get("task")
        f["spec.domain"] = topic_domain(it.get("topic"))
        f["spec.role"], f["spec.trait"] = persona_parts(it.get("persona"), roles)
    elif it.get("facets") and it.get("family"):                    # FacetSource session family item
        fam = it["family"]
        fac = it["facets"]
        for k in SESS_FACETS.get(fam, []):
            v = fac.get(k)
            if isinstance(v, (str, int)) and v != "":
                f[f"sess.{fam}.{k}"] = str(v)
        f["spec.role"], f["spec.trait"] = persona_parts(fac.get("persona"), roles)
        if fac.get("domain"):
            f["spec.domain"] = fac.get("domain")
    elif it.get("family") and it.get("segments") is not None:      # programmatic tool session
        f["session.template_family"] = it.get("family")
    elif it.get("kind") in ("mock", "design") and it.get("domain"):
        f["fc.domain"] = it.get("domain")
        f["fc.scenario_kind"] = it.get("scenario_kind")
    elif it.get("seed_source"):
        f["seed.source"] = it.get("seed_source")
        f["seed.origin"] = it.get("prompt_origin")
    elif (it.get("verifier") or {}).get("type") == "math" or str(it.get("source") or "") in (
            "numina15", "nemo_omr", "acereason_math", "deepscaler", "dapo_math", "math_train", "gsm8k_train"):
        f["math.source"] = it.get("source")
    elif it.get("verifier"):
        f["if.source"] = it.get("source")
    elif it.get("url") and it.get("token_count"):                  # longctx doc
        f["doc.length"] = bucket(float(it.get("token_count") or 0))
    return {k: str(v) for k, v in f.items() if v not in (None, "")}


def item_lang(it: dict) -> str | None:
    v = it.get("lang") or it.get("language") or (it.get("meta") or {}).get("lang")
    return str(v) if v else None


# --------------------------------------------------------------------------- plan side


def wave_tasks(path: str) -> dict[str, str]:
    """task -> group of a fleet wave config (sweep list configs with ``aux.tasks``)."""
    import yaml

    out: dict[str, str] = {}
    if not path or not Path(path).exists():
        return out
    data = yaml.safe_load(Path(path).read_text()) or {}

    def walk(node):
        if isinstance(node, dict):
            if "aux.tasks" in node and "aux.group" in node:
                for t in str(node["aux.tasks"]).split(","):
                    if t.strip():
                        out[t.strip()] = str(node["aux.group"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return out


def pool_of(plan, task) -> tuple[str | None, dict]:
    """(pool name, source config dict) of a task's source."""
    from compoconf import asdict

    src = plan.sources.get(task.source)
    if src is None:
        return None, {}
    d = asdict(src)
    if d.get("class_name") == "ShardedJsonlSource":
        return os.path.basename(str(d.get("dir") or "").rstrip("/")), d
    if d.get("class_name") == "FacetSource":
        return f"sessfam:{d.get('family')}", d
    return None, d


def facet_items(family: str, n: int, taxonomy: str) -> list[dict]:
    from oellm_autoexp.synthgen.sessfam.facets import facet_item, load_taxonomy

    tax = load_taxonomy(taxonomy)
    return [facet_item(tax, family, 2026, k) for k in range(n)]


def lang_dist(pool: str | None, items_cfg: dict, sample: list[dict], prof: TaskProfile) -> dict[str, float]:
    if prof.lang:
        return dict(prof.lang)
    pc = (items_cfg.get("pools") or {}).get(pool or "", {})
    if pc.get("kind") == "specs":
        kind = pc.get("spec_kind")
        langs = list(pc.get("langs") or (EU24 if kind == "bridge" else ["en"]))
        en = float(pc.get("en_frac", 0.0 if kind == "bridge" else 1.0))
        d = collections.Counter({"en": en})
        others = [x for x in langs if x != "en"]
        for x in others:
            d[x] += (1 - en) / len(others)
        if not others:
            d["en"] = 1.0
        return {k: v for k, v in d.items() if v > 0}
    c = collections.Counter(item_lang(it) or "en" for it in sample)
    return shares(c) if c else {"en": 1.0}


def plan_overview(cfg: MixOverviewConfig) -> dict:
    import yaml

    from oellm_autoexp.synthgen import plan as sp

    plan = sp.load_plan(cfg.plan, cfg.plan_overrides)
    man = json.loads(Path(cfg.manifest).read_text()) if cfg.manifest and Path(cfg.manifest).exists() else {}
    items_cfg = yaml.safe_load(Path(cfg.items_config).read_text()) if Path(cfg.items_config).exists() else {}
    tx = yaml.safe_load(Path(cfg.spec_taxonomy).read_text()) if Path(cfg.spec_taxonomy).exists() else {}
    roles = list(tx.get("roles") or [])
    wave = wave_tasks(cfg.wave)
    tok = Tok(cfg.tokenizer)
    tasks = []
    for t in plan.tasks:
        prof = cfg.tasks.get(t.name)
        if prof is None:
            print(f"[mix_overview] no profile for task {t.name}: counted with 0 kept tokens", flush=True)
            prof = TaskProfile(status="open", ref="no profile")
        pool, src = pool_of(plan, t)
        avail = None                                 # None = unknown (no manifest entry): the target counts
        if pool and pool.startswith("sessfam:"):
            avail = int(src.get("n") or 0)
            sample = facet_items(pool.split(":", 1)[1], cfg.facet_sample, str(src.get("taxonomy")))
        else:
            ent = ((man.get("pools") or {}).get(pool or "") or {}) if pool else {}
            if "items" in ent:
                avail = int(ent["items"] or 0)
            sample = head(os.path.join(cfg.items_dir, f"{pool}.jsonl.gz"), cfg.sample) if pool else []
        attempted = min(int(t.target), avail) if avail is not None else int(t.target)
        kept_B = attempted * prof.kept_per_attempt / 1e9
        cat = sp.category_of(plan, t.category)
        block = t.block or (cat.block if cat else "?")
        fac = collections.defaultdict(collections.Counter)
        for it in sample:
            for k, v in item_facets(it, roles).items():
                fac[k][v] += 1
        probe = probe_structure(prof.probe, tok)
        think = prof.think
        if probe.get("conversations", 0) >= 10 and not prof.levels:
            think = probe["think_share"]            # measured on the kept probe conversations
        tasks.append({
            "task": t.name, "category": t.category, "block": block, "tags": list(t.tags), "pool": pool,
            "pool_items": avail, "target": int(t.target), "attempted": attempted,
            "kept_B": round(kept_B, 6), "generated_B": round(kept_B * prof.gen_per_kept, 6),
            "gpu_h": round(kept_B * prof.gen_per_kept * cfg.gpuh_per_b_generated),
            "wave1": wave.get(t.name), "trace_type": prof.trace_type, "think": think,
            "levels": dict(prof.levels), "conditions": dict(prof.conditions),
            "lang": lang_dist(pool, items_cfg, sample, prof),
            "facets": {k: shares(v) for k, v in fac.items()}, "facet_sample": len(sample),
            "structure": probe or {k: v for k, v in {"user_turns": {"mean": prof.user_turns},
                                                     "tool_calls": {"mean": prof.tool_calls}}.items() if v["mean"]},
            "status": prof.status, "ref": prof.ref,
            "teacher": dict(cfg.teachers) or {"?": 1.0}})
    return {"source": "plan", "plan": cfg.plan, "wave": cfg.wave, "tasks": tasks,
            "tokens_exact": tok.exact}


def probe_structure(globs_: list[str], tok: Tok) -> dict:
    """Structure of the kept probe records (per conversation)."""
    per = collections.defaultdict(list)
    lens = []
    n = 0
    for pat in globs_:
        for f in sorted(glob.glob(pat)):
            for d in rows_of(f):
                if not d.get("keep"):
                    continue
                for msgs in conversations(d):
                    st = conv_stats(msgs, tok)
                    n += 1
                    for k in ("user_turns", "tool_calls", "prompt_tokens", "assistant_tokens", "total_tokens"):
                        per[k].append(st[k])
                    per["think"].append(1.0 if st["think"] else 0.0)
                    lens.append(st["total_tokens"])
    if not n:
        return {}
    out = {k: qstats(v) for k, v in per.items() if k != "think"}
    out["think_share"] = round(sum(per["think"]) / n, 3)
    out["length_buckets"] = dict(collections.Counter(bucket(x) for x in lens))
    out["conversations"] = n
    return out


# --------------------------------------------------------------------------- records side


def records_overview(cfg: MixOverviewConfig) -> dict:
    """The same per-task entries from generated records (kept only)."""
    import yaml

    from oellm_autoexp.synthgen import plan as sp

    plan = sp.load_plan(cfg.plan, cfg.plan_overrides)
    tx = yaml.safe_load(Path(cfg.spec_taxonomy).read_text()) if Path(cfg.spec_taxonomy).exists() else {}
    roles = list(tx.get("roles") or [])
    wave = wave_tasks(cfg.wave)
    tok = Tok(cfg.tokenizer)
    root = Path(cfg.records_root)
    tasks = []
    for t in plan.tasks:
        prof = cfg.tasks.get(t.name) or TaskProfile(status="open")
        files = sorted(set(glob.glob(str(root / t.name / "**" / "*.jsonl"), recursive=True)))
        files = [f for f in files if not re.search(r"\.(steps|dedup|semdedup)\.jsonl$", f)
                 and "/_" not in f[len(str(root)):]]
        attempted = kept = 0
        kept_tok = gen_tok = 0
        lang, think, levels, cond, teach = (collections.Counter() for _ in range(5))
        fac = collections.defaultdict(collections.Counter)
        per = collections.defaultdict(list)
        buckets = collections.Counter()
        for f in files:
            for d in rows_of(f):
                attempted += 1
                for u in (d.get("usage") or {}).values():
                    if isinstance(u, dict):
                        gen_tok += int(u.get("completion") or u.get("completion_tokens") or 0)
                if not d.get("keep"):
                    continue
                kept += 1
                meta = d.get("meta") or {}
                teach[str(meta.get("teacher") or d.get("teacher") or "?")] += 1
                spec_it = {"spec": meta.get("spec")} if meta.get("spec") else {}
                if meta.get("facets"):
                    spec_it = {"facets": meta["facets"], "family": meta.get("family") or t.name}
                for k, v in item_facets(spec_it, roles).items():
                    fac[k][v] += 1
                for i, msgs in enumerate(conversations(d)):
                    st = conv_stats(msgs, tok)
                    kept_tok += st["total_tokens"]
                    rows = d.get("rows") or []
                    rm = (rows[i].get("meta") or {}) if i < len(rows) else {}
                    lang[str((rows[i].get("language") if i < len(rows) else None) or meta.get("language")
                             or d.get("language") or "en")] += st["total_tokens"]
                    think["think" if st["think"] else "no_think"] += st["total_tokens"]
                    if st["think"]:
                        levels[str(rm.get("thinking_level") or meta.get("thinking_level") or "medium")] += 1
                    if meta.get("condition") or rm.get("condition"):
                        cond[str(meta.get("condition") or rm.get("condition"))] += 1
                    for k in ("user_turns", "tool_calls", "prompt_tokens", "assistant_tokens", "total_tokens"):
                        per[k].append(st[k])
                    buckets[bucket(st["total_tokens"])] += 1
        cat = sp.category_of(plan, t.category)
        kept_B = kept_tok / 1e9
        tsum = sum(think.values())
        tasks.append({
            "task": t.name, "category": t.category, "block": t.block or (cat.block if cat else "?"),
            "tags": list(t.tags), "pool": None, "pool_items": None, "target": int(t.target), "attempted": attempted,
            "kept": kept, "kept_B": round(kept_B, 9), "generated_B": round(gen_tok / 1e9, 9),
            "gpu_h": round(gen_tok / 1e9 * cfg.gpuh_per_b_generated), "wave1": wave.get(t.name),
            "trace_type": prof.trace_type, "think": round(think["think"] / tsum, 4) if tsum else prof.think,
            "levels": shares(levels), "conditions": shares(cond), "lang": shares(lang) or {"en": 1.0},
            "facets": {k: shares(v) for k, v in fac.items()}, "facet_sample": kept,
            "structure": ({k: qstats(v) for k, v in per.items()} | {"length_buckets": dict(buckets),
                                                                   "conversations": len(per["total_tokens"])})
            if per else {},
            "status": "records", "ref": str(root / t.name), "teacher": shares(teach) or {"?": 1.0}})
    return {"source": "records", "plan": cfg.plan, "records_root": str(root), "tasks": tasks,
            "tokens_exact": tok.exact}


# --------------------------------------------------------------------------- aggregate


def trace_label(tt: str) -> str:
    if tt.startswith("agentic_session:"):
        return "agentic session: " + tt.split(":", 1)[1]
    return TRACE_LABELS.get(tt, tt)


def aggregate(cfg: MixOverviewConfig, base: dict, scope: str = "plan") -> dict:
    """Token-weighted tables over the tasks of ``scope`` (plan = every task, wave1 = the wave's tasks)."""
    tasks = [t for t in base["tasks"] if scope == "plan" or t.get("wave1")]
    tot = sum(t["kept_B"] for t in tasks) or 1e-12
    c = Counter2()
    for t in tasks:
        w = t["kept_B"]
        if w <= 0:
            continue
        c.add("block", {t["block"]: 1.0}, w)
        c.add("category", {t["category"]: 1.0}, w)
        c.add("task", {t["task"]: 1.0}, w)
        c.add("trace_type", {trace_label(t["trace_type"]): 1.0}, w)
        c.add("trace_type_coarse", {trace_label(t["trace_type"]).split(":")[0]: 1.0}, w)
        c.add("mode", {"think": t["think"], "no_think": 1 - t["think"]}, w)
        if t["think"] > 0:
            lv = {("medium (default)" if k == "medium" else k): v for k, v in (t["levels"] or {"medium": 1.0}).items()}
            c.add("thinking_level", lv, w * t["think"])
        if t["conditions"]:
            c.add("reasoning_condition", t["conditions"], w)
        c.add("language", t["lang"], w)
        c.add("language_group", {"English": t["lang"].get("en", 0.0),
                                 "24 EU languages": sum(v for k, v in t["lang"].items() if k in EU24),
                                 "other / mixed": sum(v for k, v in t["lang"].items() if k != "en" and k not in EU24)},
              w)
        c.add("teacher", t["teacher"], w)
        c.add("status", {t["status"]: 1.0}, w)
        for fdim, dist in t["facets"].items():
            c.add(f"facet:{fdim}", dist, w)
        b = (t.get("structure") or {}).get("length_buckets")
        if b:
            nb = sum(b.values())
            c.add("length_bucket_tokens", {k: v / nb for k, v in b.items()}, w)
    views = sum(v.unique_B for v in cfg.masked_views)
    out = {"scope": scope, "tasks": len(tasks), "kept_B": round(tot, 6),
           "generated_B": round(sum(t["generated_B"] for t in tasks), 6),
           "gpu_h": int(sum(t["gpu_h"] for t in tasks)),
           "tables": {dim: c.table(dim) for dim in sorted(c.d)},
           "masked_views_unique_B": round(views, 2)}
    out["facet_cardinality"] = {dim[6:]: len(c.d[dim]) for dim in c.d if dim.startswith("facet:")}
    return out


def ledger_table(cfg: MixOverviewConfig, agg: dict) -> list[dict]:
    L = cfg.ledger
    kept = {k: v for k, v, _ in agg["tables"].get("block", [])}
    rows = []
    for b in sorted(set(L.needed_unique_B) | set(kept)):
        sampled = L.nonview_early_B * L.weights_early.get(b, 0) + L.nonview_late_B * L.weights_late.get(b, 0)
        k = kept.get(b, 0.0)
        need = L.needed_unique_B.get(b)
        rows.append({"block": b, "kept_B": round(k, 4), "needed_unique_B": need,
                     "coverage": round(k / need, 2) if need else None, "sampled_B": round(sampled, 1),
                     "share_of_ch": round(sampled / L.ch_sampled_B, 4) if L.ch_sampled_B else None,
                     "epochs": round(sampled / k, 2) if k else None})
    rows.append({"block": "G4 masked views (clean)", "kept_B": round(sum(v.unique_B for v in cfg.masked_views), 2),
                 "needed_unique_B": None, "coverage": None, "sampled_B": L.views_sampled_B,
                 "share_of_ch": round(L.views_sampled_B / L.ch_sampled_B, 4) if L.ch_sampled_B else None,
                 "epochs": round(L.views_sampled_B / max(1e-9, sum(v.unique_B for v in cfg.masked_views)), 2)})
    return rows


def blind_spot_table(cfg: MixOverviewConfig, base: dict) -> list[dict]:
    by = {t["task"]: t for t in base["tasks"]}
    rows = []
    for b in cfg.blind_spots:
        plan_B = sum(by[t]["kept_B"] for t in b.tasks if t in by)
        w1_B = sum(by[t]["kept_B"] for t in b.tasks if t in by and by[t].get("wave1"))
        missing = [t for t in b.tasks if t not in by]
        not_w1 = [t for t in b.tasks if t in by and not by[t].get("wave1") and by[t]["kept_B"] > 0]
        state = "gap" if plan_B == 0 else ("partly (later waves)" if not_w1 else "covered")
        rows.append({"spot": b.spot, "block": b.block, "tasks": b.tasks, "plan_kept_B": round(plan_B, 2),
                     "wave1_kept_B": round(w1_B, 2), "not_in_wave1": not_w1, "missing": missing, "state": state,
                     "note": b.note})
    return rows


def notes(cfg: MixOverviewConfig, rep: dict) -> list[str]:
    """Automatic commentary: imbalances and gaps."""
    out = []
    agg = rep["plan"]
    for r in rep["ledger"]:
        if r["coverage"] is None or r["block"].startswith("G4"):
            continue
        if r["coverage"] >= 1.3:
            out.append(f"{r['block']}: {r['kept_B']:.1f}B kept vs {r['needed_unique_B']}B needed (x{r['coverage']}); "
                       f"the ledger samples {r['sampled_B']}B -> {r['epochs']} epochs. Task targets can be cut, "
                       f"or the block weight raised.")
        elif r["coverage"] < 0.8:
            ep = f"{r['epochs']} epochs at the ledger weight" if r["epochs"] else "nothing to sample"
            out.append(f"{r['block']}: only {r['kept_B']:.1f}B of {r['needed_unique_B']}B needed (x{r['coverage']}): "
                       f"{ep}. Source-limited or not generated by this plan.")
    tt = {k: s for k, _, s in agg["tables"].get("trace_type_coarse", [])}
    ag = tt.get("agentic session", 0.0)
    out.append(f"Agentic sessions are {ag:.0%} of the generated tokens; single-turn chat "
               f"{tt.get('single-turn chat', 0):.0%}, multi-turn chat {tt.get('multi-turn chat', 0):.0%}.")
    fam = [(k, s) for k, _, s in agg["tables"].get("trace_type", []) if k.startswith("agentic session")]
    if fam:
        top_k, top_s = fam[0]
        out.append(f"Within all tokens, {top_k} alone is {top_s:.0%}: "
                   f"{top_s / max(ag, 1e-9):.0%} of the agentic-session tokens come from one family.")
    lg = {k: s for k, _, s in agg["tables"].get("language_group", [])}
    out.append(f"Language: English {lg.get('English', 0):.0%}, the 24 EU languages "
               f"{lg.get('24 EU languages', 0):.0%} (every EU language ~{lg.get('24 EU languages', 0) / 24:.1%}); "
               f"all agentic sessions, levels, long context and multi-turn IF are English only.")
    md = {k: s for k, _, s in agg["tables"].get("mode", [])}
    out.append(f"Mode: {md.get('think', 0):.0%} of the tokens carry reasoning, {md.get('no_think', 0):.0%} are "
               f"no-think. Thinking levels other than the default exist only in B2 levels "
               f"({sum(s for k, _, s in agg['tables'].get('thinking_level', []) if k == 'high'):.1%} of the "
               f"reasoning tokens are 'high'; 'low' is not generated).")
    dom = agg["tables"].get("facet:spec.domain", [])
    if dom:
        top5 = sum(s for _, _, s in dom[:5])
        out.append(f"Topic facets: {len(dom)} domain values, top 5 = {top5:.0%} of the faceted tokens (near uniform: "
                   f"the builder draws facets uniformly). The breadth limit is the taxonomy, not the draw: 40 "
                   f"everyday domains x 12 topics, so specialist subjects (clinical medicine, law beyond civics, "
                   f"university-level STEM, industry-specific work) do not occur by construction "
                   f"(semantic_breadth.md: document-grounded writing).")
    roles = agg["tables"].get("facet:spec.role", [])
    if roles:
        out.append(f"Personas: {len(roles)} roles x 18 traits x 4 ages (spec_taxonomy_v1); every spec, chat and "
                   f"session item draws from the same lists.")
    for b in rep["blind_spots"]:
        if b["state"] != "covered":
            out.append(f"Blind spot '{b['spot']}': {b['state']} (plan {b['plan_kept_B']}B, wave 1 "
                       f"{b['wave1_kept_B']}B){'; ' + b['note'] if b['note'] else ''}"
                       f"{'; later waves: ' + ', '.join(b['not_in_wave1']) if b['not_in_wave1'] else ''}.")
    st = {k: s for k, _, s in agg["tables"].get("status", [])}
    if st.get("assumed"):
        out.append(f"{st['assumed']:.0%} of the planned tokens rest on assumed yields (not probed on these items).")
    return out


# --------------------------------------------------------------------------- render: markdown


def _fmt(x, nd=2) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:,.{nd}f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def md_table(rows: list[list], head: list[str]) -> list[str]:
    L = ["| " + " | ".join(head) + " |", "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"]
    for r in rows:
        L.append("| " + " | ".join(_fmt(x) for x in r) + " |")
    return L


def render_md(rep: dict, cfg: MixOverviewConfig) -> str:
    p, w = rep["plan"], rep["wave1"]
    L = [f"# {cfg.title}: the generated chat / agentic part of the 2T anneal", "",
         f"Generated by `scripts/posttrain/traces/mix_overview.py --config {rep['config']}` (source: "
         f"**{rep['source']}**, {rep['generated']}). Do not edit by hand: re-run the script. "
         f"Machine-readable: `{cfg.out_json}`; HTML report: `{cfg.out_html}`.", "",
         "Volumes = attempted items (min(target, pool items)) x measured kept tokens per attempted item (the probes); "
         "kept tokens = the rendered conversation (system, user, assistant incl. reasoning, tool calls and results). "
         "Facets: local samples of the item pools (S00 head); language: the pool config. "
         + ("Tokens counted with the tokenizer." if rep["tokens_exact"] else "Tokens estimated (chars / 3.8)."), "",
         *(["## Reading this overview", ""] + [f"- {c}" for c in cfg.commentary] + [""] if cfg.commentary else []),
         "## 1. Totals", ""]
    L += md_table([["whole plan (cool2t_v1)", p["tasks"], p["kept_B"], p["generated_B"], p["gpu_h"]],
                   ["wave 1 (g1 + g2)", w["tasks"], w["kept_B"], w["generated_B"], w["gpu_h"]],
                   ["G4 masked views (clean, unique)", len(cfg.masked_views), p["masked_views_unique_B"], None, None]],
                  ["scope", "tasks", "kept B", "generated B", "GPU-h"])
    L += ["", "## 2. Blocks vs the CH ledger (400B sampled chat; cooldown_2t_plan.md §2.3)", ""]
    L += md_table([[r["block"], r["kept_B"], r["needed_unique_B"], r["coverage"], r["sampled_B"], r["share_of_ch"],
                    r["epochs"]] for r in rep["ledger"]],
                  ["block", "kept B (plan)", "needed unique B", "coverage", "sampled B", "share of CH", "epochs"])
    L += ["", "G4 masked views (clean, moved into CH at 2x; cooldown_2t_plan.md §2.1):", ""]
    L += md_table([[v["name"], v["unique_B"], v["kind"], v["think"], v["tool"], v["teacher"]]
                   for v in rep["masked_views"]], ["view", "unique B", "kind", "think share", "tool share", "teacher"])
    L += ["", "Wave 1 only (the 24 tasks of cool2t_genfleet_wave1_mn5.yaml):", ""]
    L += md_table([[r["block"], r["kept_B"], r["needed_unique_B"], r["coverage"]] for r in rep["ledger_wave1"]
                   if r["needed_unique_B"]], ["block", "kept B (wave 1)", "needed unique B", "coverage"])
    L += ["", "## 3. Tasks", ""]
    L += md_table([[t["task"], t["block"], t["trace_type"], t["attempted"], t["kept_B"], t["generated_B"], t["gpu_h"],
                    t["wave1"] or "-", t["status"]] for t in sorted(rep["base"]["tasks"], key=lambda x: -x["kept_B"])],
                  ["task", "block", "trace type", "attempted", "kept B", "generated B", "GPU-h", "wave 1", "yield"])

    def dim(title, key, scope="plan", top=None):
        rows = rep[scope]["tables"].get(key, [])
        if not rows:
            return []
        rows = rows[: top or len(rows)]
        return ["", f"### {title}", ""] + md_table([[k, v, s * 100] for k, v, s in rows], ["value", "kept B", "%"])

    L += ["", "## 4. Trace type, mode, language, teacher (token-weighted, whole plan)"]
    L += dim("Trace type", "trace_type")
    L += dim("Mode", "mode")
    L += dim("Thinking level (reasoning tokens)", "thinking_level")
    L += dim("Bridge reasoning-language condition (B6 tokens)", "reasoning_condition")
    L += dim("Language group", "language_group")
    L += dim("Language", "language", top=26)
    L += dim("Teacher", "teacher")
    L += ["", "## 5. Topic facets (token-weighted over the tasks that carry the facet; top values)"]
    for key, title in FACET_TITLES:
        L += dim(title, f"facet:{key}", top=cfg.top)
    L += ["", "## 6. Structure (probe records, kept conversations)", ""]
    srows = []
    for t in sorted(rep["base"]["tasks"], key=lambda x: -x["kept_B"]):
        s = t.get("structure") or {}
        if not s:
            continue
        g = lambda k, q="p50": (s.get(k) or {}).get(q)      # noqa: E731
        srows.append([t["task"], s.get("conversations"), g("user_turns", "mean"), g("tool_calls", "mean"),
                      g("prompt_tokens"), g("assistant_tokens"), g("total_tokens", "p10"), g("total_tokens"),
                      g("total_tokens", "p90"), s.get("think_share")])
    L += md_table(srows, ["task", "n", "user turns (mean)", "tool calls (mean)", "prompt tok p50",
                          "assistant tok p50", "total p10", "total p50", "total p90", "think share"])
    L += dim("Conversation length (share of tokens, probe-weighted)", "length_bucket_tokens")
    L += ["", "## 7. Blind spots (blind_spots.md §4) vs the planned tasks", ""]
    L += md_table([[b["spot"], b["block"], ", ".join(b["tasks"]) or "-", b["plan_kept_B"], b["wave1_kept_B"],
                    b["state"]] for b in rep["blind_spots"]],
                  ["blind spot", "block", "tasks", "plan kept B", "wave 1 kept B", "state"])
    L += ["", "## 8. Notes (generated: imbalances and gaps)", ""]
    L += [f"- {n}" for n in rep["notes"]]
    return "\n".join(L) + "\n"


FACET_TITLES = [("spec.domain", "Domain (spec prompts, chat scenarios, data / repo / explore sessions)"),
                ("spec.task", "Task type (spec prompts)"), ("spec.role", "Persona role"), ("spec.style", "Style"),
                ("spec.length", "Length"), ("chat.goal", "Chat goal"),
                ("safety.edgy_category", "Edgy (comply) category"), ("safety.harm_category", "Harm (refuse) category"),
                ("safety.framing", "Harmful-request framing"), ("math.source", "Math source (levels / pushback)"),
                ("sess.synth_repo.architecture", "Synthetic repo architecture"),
                ("sess.api_domain.service", "API service domain"), ("sess.recovery.service", "Recovery service domain"),
                ("sess.data_task.shape", "Data-task shape"), ("sess.web_task.kind", "Web-task kind"),
                ("session.template_family", "Programmatic session template family"),
                ("fc.domain", "Function-calling domain"), ("seed.source", "Seed-only regeneration source")]


# --------------------------------------------------------------------------- render: html

CSS = """
:root{--bg:#f7f7f5;--panel:#ffffff;--ink:#1d1f23;--muted:#5d6470;--line:#e3e3df;--accent:#2f6fde;
--c1:#2f6fde;--c2:#e07b39;--c3:#2a9d8f;--c4:#b5527d;--c5:#7a6fd6;--c6:#c9a227;--c7:#5b8c3a;--c8:#8a8f98;
--good:#2a9d8f;--warn:#c9862a;--bad:#c94a4a;--bar-bg:#ececE8}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15171b;--panel:#1d2026;--ink:#e8e9ec;
--muted:#a0a6b1;--line:#2e323a;--accent:#79a8ff;--c1:#6f9dff;--c2:#f0a066;--c3:#4fc3b4;--c4:#e07aa7;--c5:#a79cff;
--c6:#e5c25a;--c7:#8cc56a;--c8:#9aa0aa;--good:#4fc3b4;--warn:#e5b45a;--bad:#ef7b7b;--bar-bg:#2a2e35}}
:root[data-theme="dark"]{--bg:#15171b;--panel:#1d2026;--ink:#e8e9ec;--muted:#a0a6b1;--line:#2e323a;--accent:#79a8ff;
--c1:#6f9dff;--c2:#f0a066;--c3:#4fc3b4;--c4:#e07aa7;--c5:#a79cff;--c6:#e5c25a;--c7:#8cc56a;--c8:#9aa0aa;
--good:#4fc3b4;--warn:#e5b45a;--bad:#ef7b7b;--bar-bg:#2a2e35}
*{box-sizing:border-box}html,body{margin:0;padding:0}
body{background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:1.6rem;margin:0 0 4px}h2{font-size:1.15rem;margin:32px 0 10px;padding-top:8px;border-top:1px solid var(--line)}
h3{font-size:.95rem;margin:18px 0 6px;color:var(--muted);font-weight:600}
p.sub{color:var(--muted);margin:0 0 16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(140px,100%),1fr));gap:10px;margin:16px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.tile .v{font-size:1.45rem;font-weight:700;font-variant-numeric:tabular-nums}.tile .l{color:var(--muted);font-size:.8rem}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:16px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px;min-width:0}
.bars{display:flex;flex-direction:column;gap:4px}
.bar{display:grid;grid-template-columns:minmax(90px,38%) 1fr 54px;gap:8px;align-items:center;font-size:.82rem}
.bar .k{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.bar .t{background:var(--bar-bg);border-radius:4px;height:12px;position:relative;overflow:hidden}
.bar .f{position:absolute;left:0;top:0;bottom:0;border-radius:4px;background:var(--accent)}
.bar .n{text-align:right;font-variant-numeric:tabular-nums;color:var(--muted)}
.stack{display:flex;height:22px;border-radius:6px;overflow:hidden;margin:6px 0}
.stack span{display:block;height:100%}
.legend{display:flex;flex-wrap:wrap;gap:6px 14px;font-size:.8rem;color:var(--muted)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.tw{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:.82rem;font-variant-numeric:tabular-nums}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--muted);font-weight:600}
.pill{display:inline-block;padding:1px 8px;border-radius:99px;font-size:.75rem;border:1px solid var(--line)}
.ok{color:var(--good)}.warn{color:var(--warn)}.bad{color:var(--bad)}
ul.notes{padding-left:18px}ul.notes li{margin:6px 0}
.cov{display:grid;grid-template-columns:minmax(110px,30%) 1fr 64px;gap:8px;align-items:center;font-size:.82rem;margin:4px 0}
.cov svg{width:100%;height:16px;display:block}
footer{color:var(--muted);font-size:.78rem;margin-top:32px}
"""

PALETTE = ["var(--c1)", "var(--c2)", "var(--c3)", "var(--c4)", "var(--c5)", "var(--c6)", "var(--c7)", "var(--c8)"]


def _e(x) -> str:
    return html.escape(str(x))


def h_bars(rows: list[list], top: int = 12, fmt=lambda v: f"{v:.1f}B") -> str:
    rows = rows[:top]
    if not rows:
        return "<p class='sub'>no data</p>"
    mx = max(r[1] for r in rows) or 1
    out = ["<div class='bars'>"]
    for k, v, s in rows:
        out.append(f"<div class='bar' title='{_e(k)}: {v:.2f}B ({s:.1%})'><span class='k'>{_e(k)}</span>"
                   f"<span class='t'><span class='f' style='width:{100 * v / mx:.1f}%'></span></span>"
                   f"<span class='n'>{s:.0%}</span></div>")
    out.append("</div>")
    return "".join(out)


def h_stack(rows: list[list]) -> str:
    rows = [r for r in rows if r[2] > 0]
    if not rows:
        return ""
    big = rows[:7]
    rest = sum(r[2] for r in rows[7:])
    if rest > 0:
        big = big + [["other", 0.0, rest]]
    segs = "".join(f"<span style='width:{100 * s:.2f}%;background:{PALETTE[i % len(PALETTE)]}' "
                   f"title='{_e(k)} {s:.1%}'></span>" for i, (k, _, s) in enumerate(big))
    leg = "".join(f"<span><i style='background:{PALETTE[i % len(PALETTE)]}'></i>{_e(k)} {s:.0%}</span>"
                  for i, (k, _, s) in enumerate(big))
    return f"<div class='stack'>{segs}</div><div class='legend'>{leg}</div>"


def h_table(rows: list[list], head: list[str]) -> str:
    th = "".join(f"<th>{_e(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{_e(_fmt(x))}</td>" for x in r) + "</tr>" for r in rows)
    return f"<div class='tw'><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


def h_coverage(ledger: list[dict]) -> str:
    out = []
    mx = max([max(r["kept_B"], r["needed_unique_B"] or 0) for r in ledger if r["needed_unique_B"]] or [1])
    for r in ledger:
        if not r["needed_unique_B"]:
            continue
        cov = r["coverage"] or 0
        cls = "ok" if 0.8 <= cov <= 1.5 else ("warn" if cov > 1.5 else "bad")
        kw = 100 * r["kept_B"] / mx
        nw = 100 * r["needed_unique_B"] / mx
        out.append(f"<div class='cov' title='{_e(r['block'])}: kept {r['kept_B']}B, needed {r['needed_unique_B']}B'>"
                   f"<span>{_e(r['block'])}</span><svg viewBox='0 0 100 16' preserveAspectRatio='none'>"
                   f"<rect x='0' y='2' width='100' height='12' rx='2' fill='var(--bar-bg)'/>"
                   f"<rect x='0' y='2' width='{min(kw, 100):.2f}' height='12' rx='2' fill='var(--accent)'/>"
                   f"<rect x='{max(0.0, min(nw, 100) - 0.6):.2f}' y='0' width='1.2' height='16' fill='var(--ink)'/>"
                   f"</svg><span class='{cls}'>x{cov:.2f}</span></div>")
    return "".join(out) + ("<div class='legend'><span><i style='background:var(--accent)'></i>expected kept tokens"
                           "</span><span><i style='background:var(--ink)'></i>needed unique (ledger)</span></div>")


def render_html(rep: dict, cfg: MixOverviewConfig) -> str:
    p, w = rep["plan"], rep["wave1"]
    T = p["tables"]
    tiles = [(f"{p['kept_B']:.0f}B", "expected kept tokens (plan)"), (f"{w['kept_B']:.0f}B", "of them in wave 1"),
             (f"{p['generated_B']:.0f}B", "generated teacher tokens"), (f"{p['gpu_h'] / 1000:.0f}k", "GPU-h (plan)"),
             (f"{p['masked_views_unique_B']:.0f}B", "G4 masked views (unique)"),
             (f"{dict((k, s) for k, _, s in T.get('language_group', [])).get('English', 0):.0%}", "English share")]
    H = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
         f"<meta name='viewport' content='width=device-width,initial-scale=1'><title>{_e(cfg.title)}</title>"
         f"<style>{CSS}</style></head><body><main>",
         f"<h1>{_e(cfg.title)}</h1><p class='sub'>The generated chat / agentic part (~20 % = ~400B sampled tokens) "
         f"of the 2T anneal. Source: <b>{_e(rep['source'])}</b> &middot; plan <code>{_e(rep['base']['plan'])}</code> "
         f"&middot; generated {_e(rep['generated'])}</p>",
         ("<div class='card'><h3>reading this overview</h3><ul class='notes'>"
          + "".join(f"<li>{_e(c)}</li>" for c in cfg.commentary) + "</ul></div>" if cfg.commentary else ""),
         "<div class='tiles'>" + "".join(f"<div class='tile'><div class='v'>{_e(v)}</div><div class='l'>{_e(l)}</div>"
                                         f"</div>" for v, l in tiles) + "</div>",
         "<h2>Blocks vs the CH ledger</h2><p class='sub'>Expected unique kept tokens per anneal block against the "
         "unique tokens the ledger needs at its epoch cap (cooldown_2t_plan.md §2.3). Sampled = the block's tokens "
         "in the 400B CH budget.</p>",
         "<div class='grid2'><div class='card'>" + h_coverage(rep["ledger"]) + "</div><div class='card'>"
         + h_table([[r["block"], r["kept_B"], r["needed_unique_B"], r["sampled_B"], r["epochs"]]
                    for r in rep["ledger"]], ["block", "kept B", "needed B", "sampled B", "epochs"])
         + "</div></div>",
         "<h2>Trace type</h2><div class='card'>" + h_stack(T.get("trace_type_coarse", []))
         + "<h3>by family / kind</h3>" + h_bars(T.get("trace_type", []), 20) + "</div>",
         "<h2>Mode and language</h2><div class='grid2'>",
         "<div class='card'><h3>think vs no-think</h3>" + h_stack(T.get("mode", []))
         + "<h3>thinking level (reasoning tokens)</h3>" + h_stack(T.get("thinking_level", []))
         + "<h3>bridge reasoning-language condition</h3>" + h_stack(T.get("reasoning_condition", [])) + "</div>",
         "<div class='card'><h3>language group</h3>" + h_stack(T.get("language_group", []))
         + "<h3>languages (top 14)</h3>" + h_bars(T.get("language", []), 14) + "</div></div>",
         "<h2>Topics</h2><p class='sub'>Token-weighted over the tasks that carry each facet (local samples of the "
         "item pools).</p><div class='grid2'>"]
    for key, title in FACET_TITLES:
        rows = T.get(f"facet:{key}", [])
        if rows:
            H.append(f"<div class='card'><h3>{_e(title)} &middot; {len(rows)} values</h3>{h_bars(rows, cfg.top)}</div>")
    H.append("</div>")
    srows = []
    for t in sorted(rep["base"]["tasks"], key=lambda x: -x["kept_B"]):
        s = t.get("structure") or {}
        if not s:
            continue
        g = lambda k, q="p50": (s.get(k) or {}).get(q)     # noqa: E731
        srows.append([t["task"], s.get("conversations"), g("user_turns", "mean"), g("tool_calls", "mean"),
                      g("prompt_tokens"), g("assistant_tokens"), g("total_tokens"), g("total_tokens", "p90")])
    H += ["<h2>Structure</h2><p class='sub'>Kept probe conversations per task (the fleet's records replace them "
          "with <code>source: records</code>).</p><div class='grid2'><div class='card'><h3>conversation length "
          "(share of tokens)</h3>" + h_bars(sorted(T.get("length_bucket_tokens", []),
                                                    key=lambda r: [b[2] for b in LEN_BUCKETS].index(r[0])), 10)
          + "</div><div class='card'><h3>teacher</h3>" + h_stack(T.get("teacher", [])) + "</div></div>",
          "<div class='card' style='margin-top:12px'>" + h_table(srows, ["task", "n", "user turns", "tool calls",
                                                                        "prompt tok p50", "assistant tok p50",
                                                                        "total p50", "total p90"]) + "</div>",
          "<h2>Tasks</h2><div class='card'>" + h_table(
              [[t["task"], t["block"], trace_label(t["trace_type"]), t["attempted"], t["kept_B"], t["gpu_h"],
                t["wave1"] or "-", t["status"]] for t in sorted(rep["base"]["tasks"], key=lambda x: -x["kept_B"])],
              ["task", "block", "trace type", "attempted", "kept B", "GPU-h", "wave 1", "yield"]) + "</div>",
          "<h2>Blind spots</h2><div class='card'>" + h_table(
              [[b["spot"], b["block"], b["plan_kept_B"], b["wave1_kept_B"], b["state"]] for b in rep["blind_spots"]],
              ["blind spot (blind_spots.md §4)", "block", "plan kept B", "wave 1 kept B", "state"]) + "</div>",
          "<h2>Notes</h2><div class='card'><ul class='notes'>" + "".join(f"<li>{_e(n)}</li>" for n in rep["notes"])
          + "</ul></div>",
          f"<footer>scripts/posttrain/traces/mix_overview.py &middot; config {_e(rep['config'])} &middot; tokens "
          f"{'tokenizer-256k-agent' if rep['tokens_exact'] else 'estimated'}</footer></main></body></html>"]
    return "".join(H)


# --------------------------------------------------------------------------- main


def build(cfg: MixOverviewConfig, config_path: str = "") -> dict:
    import datetime as dt

    base = records_overview(cfg) if cfg.source == "records" else plan_overview(cfg)
    rep = {"config": config_path, "source": cfg.source, "generated": dt.datetime.now().isoformat(timespec="minutes"),
           "tokens_exact": base["tokens_exact"], "base": base, "plan": aggregate(cfg, base, "plan"),
           "wave1": aggregate(cfg, base, "wave1")}
    rep["ledger"] = ledger_table(cfg, rep["plan"])
    rep["ledger_wave1"] = ledger_table(cfg, rep["wave1"])
    rep["blind_spots"] = blind_spot_table(cfg, base)
    rep["masked_views"] = [{"name": v.name, "unique_B": v.unique_B, "kind": v.kind, "think": v.think, "tool": v.tool,
                            "teacher": v.teacher} for v in cfg.masked_views]
    rep["notes"] = notes(cfg, rep)
    return rep


def write(rep: dict, cfg: MixOverviewConfig) -> None:
    for path, text in ((cfg.out_json, json.dumps(rep, indent=1, ensure_ascii=False)),
                       (cfg.out_md, render_md(rep, cfg) if cfg.out_md else None),
                       (cfg.out_html, render_html(rep, cfg) if cfg.out_html else None)):
        if path and text is not None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_text(text)
            print(f"[mix_overview] -> {path}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("-o", "--override", action="append", default=[], help="dotlist override, e.g. source=records")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.override)
    rep = build(cfg, a.config)
    write(rep, cfg)
    p = rep["plan"]
    print(json.dumps({"kept_B": p["kept_B"], "wave1_kept_B": rep["wave1"]["kept_B"], "generated_B": p["generated_B"],
                      "gpu_h": p["gpu_h"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
