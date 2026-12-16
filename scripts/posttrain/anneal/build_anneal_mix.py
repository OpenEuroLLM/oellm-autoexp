"""Anneal mixes from source GROUPS (docs/nucleus_hybrid_posttraining/README.md §3.3 / §4.2) as Megatron
``data_args_path`` files.

    # every arm of the spec (M0, G1..G6, ...) + arms CSV (group shares) + per-arm reports
    python scripts/posttrain/anneal/build_anneal_mix.py --spec config/posttrain/anneal_groups_v1.yaml --all-arms \
        --out-dir $HYBRID_ENV/data/anneal [--path-map v8ml-stages/s3=v8ml-fresh/s3] [--anneal-tokens 10e9]
    # Dirichlet round-2 / fitted arms from a shares CSV (columns: arm, w_G1 .. w_G7 or G1 .. G7; mix_law_fit.py)
    python scripts/posttrain/anneal/build_anneal_mix.py --spec ... --shares-csv d2_arms.csv --out-dir ...
    # offline (no .idx reads): classify only, weights from the base mix
    python scripts/posttrain/anneal/build_anneal_mix.py --spec ... --all-arms --no-tokens --out-dir /tmp/x

Model. The base mix (spec ``base_datamix``, the main run's opt81 stage-2 file) has one weight per shard. Every shard is
mapped to its SOURCE by the longest source directory of build_datamix.py's report (``source_report``; the same
lookup as split_stages.py datamix), after removing a stage / fresh view root (``view_root_regex``: .../v8ml-stages/s3/X
-> <data_root>/X). Every source belongs to exactly one GROUP (spec ``groups.<G>.sources``); a shard whose source is in
no group is an error, so the spec classifies every source of the mix.
  base share of a group     = sum of its shards' base weights (normalized to 1)
  source share in a group   = its base weight / the group's (x the source's quality multiplier, if the arm applies the
                              group's quality multipliers), renormalized; extra (new) sources take their declared
                              ``group_fraction`` first, the base sources share the rest
  shard share in a source   = base weight / source weight; with --path-map / --respread-tokens, shards are re-weighted by
                              their tokens in the mapped (e.g. fresh-view) files, as split_stages.py datamix does
  arm group shares          = base shares, then ``shares`` (absolute; unnamed non-fixed groups keep their relative base
                              shares in the remainder) or ``boost`` (+b absolute to a group; the other non-fixed groups
                              scale down proportionally; ``fixed`` groups keep their share).
Extras (new sources, ``groups.<G>.extra``): token-weighted over the shards their ``glob`` finds (relative to data_root).
An extra marked ``todo: data`` whose files do not exist yet is skipped with a warning (``--strict``: an error). An arm
includes the extras of the groups listed in its ``extras`` (default: the groups its boost / shares change), so the
control M0 (no boost) is exactly the base mix. A group left without any source but with a share > 0 is an error.
An arm's ``extra_fractions: {extra name: fraction}`` overrides the spec's group_fraction of those extras (e.g. the
behaviour blocks weighted up in the late chat window).

Outputs per arm: <out-dir>/<mix_name>_<arm>_mn5.txt (weights in %, sum 100), <...>.report.tsv (group, source, share,
tokens, epochs at --anneal-tokens, the epoch cap), <...>.manifest.json, and <out-dir>/<mix_name>_arms.csv (arm, w_<G>
...) for mix_law_fit.py.

Publishing (all or nothing). Every arm is built and checked in memory first: the epoch caps, --check-exists (every
prefix has .idx + .bin) and, with --ramp, the late arm's minimum shares and the caps summed over both phases. The two
file-level checks are independent (both always run and are both reported). Only if nothing failed are the files
written, each through a temporary file + rename, the manifests last. A failed build writes NO mix / report / CSV /
manifest; it writes <...>.failed.json next to each mix it would have written, which invalidates an older manifest
(the gate refuses a manifest older than a failure record).

Manifest (<...>.manifest.json, format oellm-anneal-mix-manifest-v1): the mix and report paths + sha256, the build id
(shared by the arms of one call: the two phases of a ramp), anneal tokens (whole anneal), phase (early / late) and
its scale, the ramp (start_frac, both phase files + sha256), group shares, every source's share / tokens / epochs /
cap, the checks with their status (pass / fail / warn / skipped / off), the inputs (spec, base datamix, source report
+ sha256, path map, argv) and provenance (git rev + dirty flag, the snapshot's SYNC_STAMP, host). The launch gate:
    python scripts/posttrain/anneal/build_anneal_mix.py --verify <mix> [--anneal-tokens T] [--late-mix <late mix>
        --late-frac 0.3]
exit 0 iff the manifest exists, every check passed (files_exist included: production mixes are built with
--check-exists), the mix's sha256 matches, no newer failure record exists, T <= the tokens the caps were checked
at, and two phases come from one ramp build (a ramp phase file alone is refused for a one-phase launch).
The anneal configs run it as a start condition (anneal_base_mn5 aux.mix_gate).

Epoch caps (hub review, docs/nucleus_hybrid_posttraining/posttraining_hub_review.md §4.3): every EXTRA source has a cap
(``max_epochs`` on the extra, else its group's ``max_epochs``, else the spec's ``epoch_caps.default``); its epochs =
share x --anneal-tokens / its tokens. A build with an extra over its cap writes nothing (exit 2; ``--epoch-caps warn``
writes it with a warning and a non-passing check in the manifest, ``off`` skips the check; --no-tokens cannot check).
Base-mix sources are not capped.

Masked chat views (spec ``masked_views`` + an arm's ``masked_views: {fraction, split, scope, sources, exclude}``;
cooldown_2t_plan.md §2.2). An arm with views MOVES G4's ChatML SFT sets into the chat group as assistant-only-loss
views "CHv:<source>" (no double counting; the same model as token_ledger.py, test_mix_views.py checks both agree):
  which sets      = the g4_chat_audit.py report (spec ``masked_views.audit``): ChatML token share >= ``min_chat_tok`` and
                    the licence SCOPE -- ``clean`` = the audit's registry decision ok / ok_attribution, ``all`` = every
                    decision but exclude / text -- minus ``exclude``; or an explicit ``sources`` list. ``--view-scope``
                    overrides the scope of every arm (the licence switch); ``fraction`` may be {clean: f, all: f}
  the move        = the moved sources leave their group: it loses their base weight, the freed share goes to the
                    other non-fixed groups pro rata (fixed = the arm's fixed groups + the groups its shares set)
  the views       = per moved source its base shards mapped by ``masked_views.path_map`` (e.g. v8ml-stages/s3 ->
                    v8ml-fresh-<start>-masked/s3: mask_chatml_shards.py over the fresh views, build_masked_views.py);
                    they take ``fraction`` of the chat group (all of it if no other chat extra exists), split by
                    usable tokens (``split: tokens``: view tokens x the audit's usable / view-token ratio) or base
                    weight; the extras in ``replaces`` (CH_v8_sft_masked: the same documents) are dropped; epoch cap
                    ``masked_views.max_epochs`` on the usable tokens. The manifest records scope, audit sha256, sets.

Chat ramp (``--ramp NAME``, spec ``ramps.<NAME>``: {start_frac, early, late, min_late_share: {G: s}}): the two-phase
final anneal (anneal_final_mn5 aux.late_mix, aux.late_frac = 1 - start_frac). Builds the early and the late arm, checks
the late arm's minimum shares (e.g. CH >= 0.20 in the late window), and checks the caps on the epochs SUMMED over both
phases (early share x start_frac + late share x (1 - start_frac), x --anneal-tokens = the whole anneal's tokens).
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import time
import warnings
from collections import OrderedDict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "datamix_v8"))


def read_datamix(path):
    """[(weight, prefix)] of a datamix file (split_stages.read_datamix; imported lazily: it needs numpy, and the
    --verify gate runs in the pool monitor's numpy-free python)."""
    from split_stages import read_datamix as _rd

    return _rd(path)


def source_dirs(report):
    from split_stages import source_dirs as _sd

    return _sd(report)

MANIFEST_FORMAT = "oellm-anneal-mix-manifest-v1"
VIEW = "CHv:"            # name prefix of a masked view (as token_ledger.py)
VIEW_SCOPES = ("clean", "all")
CLEAN_DECISIONS = ("ok", "ok_attribution")


def shard_tokens(prefix: str) -> int:
    """Tokens of a shard (its .idx), as build_datamix.py counts them."""
    from build_datamix import tokens  # imports flag_decontam (torch); only needed when tokens are read

    return tokens(prefix)


# ------------------------------------------------------------------------------------------------ spec
class Spec:
    def __init__(self, path: str, overrides: dict | None = None):
        d = yaml.safe_load(open(path))
        d.update({k: v for k, v in (overrides or {}).items() if v})
        self.raw = d
        self.data_root = d["data_root"].rstrip("/")
        self.base_datamix = d["base_datamix"]
        self.source_report = d["source_report"]
        self.view_re = re.compile(d.get("view_root_regex", r"/(v8ml-stages[^/]*|v8ml-fresh[^/]*)/s\d+/"))
        self.mix_name = d.get("mix_name", "anneal")
        self.groups: OrderedDict[str, dict] = OrderedDict((g, v or {}) for g, v in d["groups"].items())
        self.fixed = list(d.get("fixed", []))
        # absolute shares every arm starts from (e.g. the masked chat group of the single-phase anneal), unless the
        # arm sets that group in its own `shares`
        self.default_shares = {g: float(v) for g, v in (d.get("default_shares") or {}).items()}
        self.arms: OrderedDict[str, dict] = OrderedDict((a, v or {}) for a, v in (d.get("arms") or {}).items())
        self.ramps: dict = d.get("ramps") or {}
        default_cap = (d.get("epoch_caps") or {}).get("default")
        self.extra_cap: dict[str, float | None] = {}
        for g, gd in self.groups.items():
            for e in gd.get("extra") or []:
                cap = e.get("max_epochs", gd.get("max_epochs", default_cap))
                self.extra_cap[e["name"]] = None if cap is None else float(cap)
        self.src_group: dict[str, str] = {}
        for g, gd in self.groups.items():
            for s in (gd.get("sources") or {}):
                if s in self.src_group:
                    raise SystemExit(f"source {s} is in groups {self.src_group[s]} and {g}")
                self.src_group[s] = g
        for g in list(self.fixed) + list(self.default_shares):
            assert g in self.groups, f"group {g} (fixed / default_shares) not defined"
        # masked chat views of G4's ChatML sets (defaults; an arm's `masked_views` switches them on)
        mv = dict(d.get("masked_views") or {})
        unknown = set(mv) - {"group", "audit", "path_map", "scope", "min_chat_tok", "exclude", "max_epochs",
                             "replaces"}
        if unknown:
            raise SystemExit(f"masked_views: unknown keys {sorted(unknown)}")
        self.views = {"group": mv.get("group", "CH"), "audit": mv.get("audit", ""),
                      "path_map": mv.get("path_map", "v8ml-stages/s3=v8ml-fresh-masked/s3"),
                      "scope": mv.get("scope", "clean"), "min_chat_tok": float(mv.get("min_chat_tok", 0.5)),
                      "exclude": list(mv.get("exclude") or []), "max_epochs": float(mv.get("max_epochs", 2.0)),
                      "replaces": list(mv.get("replaces", ["CH_v8_sft_masked"]))}
        assert self.views["scope"] in VIEW_SCOPES, f"masked_views.scope {self.views['scope']!r} not in {VIEW_SCOPES}"
        for a, ad in self.arms.items():
            if ad.get("masked_views"):
                bad = set(ad["masked_views"]) - {"fraction", "split", "scope", "sources", "exclude"}
                if bad:
                    raise SystemExit(f"arm {a}: masked_views has unknown keys {sorted(bad)}")
                assert self.views["group"] in self.groups, f"masked_views.group {self.views['group']} not defined"

    def quality(self, g: str, src: str) -> float:
        v = (self.groups[g].get("sources") or {}).get(src)
        return 1.0 if v is None else float(v)


def source_of(path: str, dirs: list[tuple[str, str]], spec: Spec) -> str | None:
    """Source name of a shard prefix: strip the view root, then the longest report directory."""
    p = spec.view_re.sub("/", path, count=1)
    return next((n for d, n in dirs if p.startswith(d)), None)


# ----------------------------------------------------------------------------------------- base model
def load_base(spec: Spec):
    """[(weight, prefix, source, group)] of the base mix; fails on an unclassified source."""
    dirs = source_dirs(spec.source_report)
    rows, missing = [], {}
    for w, p in read_datamix(spec.base_datamix):
        src = source_of(p, dirs, spec)
        if src is None or src not in spec.src_group:
            missing.setdefault(src or f"<no source dir> {p}", 0.0)
            missing[src or f"<no source dir> {p}"] += w
            continue
        rows.append((w, p, src, spec.src_group[src]))
    if missing:
        raise SystemExit("sources of the base mix in no group (add them to the spec):\n" +
                         "\n".join(f"  {s}: {w:.4f} %" for s, w in sorted(missing.items(), key=lambda x: -x[1])))
    return rows


def expand_extras(spec: Spec, strict: bool, with_tokens: bool):
    """{group: [(name, group_fraction, [(prefix, tokens)])]} of the extra sources whose files exist."""
    out: dict[str, list] = {}
    for g, gd in spec.groups.items():
        for e in gd.get("extra") or []:
            pat = e["glob"] if os.path.isabs(e["glob"]) else os.path.join(spec.data_root, e["glob"])
            # a glob of .idx files, of prefixes (<...>_text_document), or of directories (searched recursively)
            if pat.endswith(".idx"):
                idx = sorted(glob.glob(pat, recursive=True))
            else:
                idx = sorted(glob.glob(pat + ".idx", recursive=True)) or sorted(
                    glob.glob(pat.rstrip("/") + "/**/*.idx", recursive=True))
            prefixes = [i[:-4] for i in idx]
            if not prefixes:
                msg = f"extra source {e['name']} ({g}): nothing at {pat}" + (" [TODO-data]" if e.get("todo") else "")
                if strict:
                    raise SystemExit(msg)
                warnings.warn(msg)
                continue
            toks = [(p, shard_tokens(p) if with_tokens else 1) for p in prefixes]
            out.setdefault(g, []).append((e["name"], float(e["group_fraction"]), toks))
    return out


def base_group_shares(rows) -> OrderedDict:
    tot = sum(w for w, *_ in rows)
    sh: OrderedDict[str, float] = OrderedDict()
    for w, _, _, g in rows:
        sh[g] = sh.get(g, 0.0) + w / tot
    return sh


def arm_group_shares(spec: Spec, base: dict, arm: dict) -> OrderedDict:
    """Group shares of an arm (all groups of the spec, sum 1)."""
    s = OrderedDict((g, float(base.get(g, 0.0))) for g in spec.groups)
    fixed = set(arm.get("fixed", spec.fixed))
    if "shares" in arm and "boost" in arm:
        raise SystemExit("an arm has either shares or boost")
    if "shares" in arm:
        set_ = {g: float(v) for g, v in arm["shares"].items()}
        unknown = set(set_) - set(s)
        assert not unknown, f"unknown groups {unknown}"
        if len(set_) == len(s):
            tot = sum(set_.values())
            return OrderedDict((g, set_[g] / tot) for g in s)
        rest = [g for g in s if g not in set_]
        keep = sum(s[g] for g in rest if g in fixed)
        free = 1.0 - sum(set_.values()) - keep
        assert free >= -1e-12, f"shares + fixed groups exceed 1 ({1 - free:.4f})"
        scal = [g for g in rest if g not in fixed]
        base_rest = sum(s[g] for g in scal)
        for g in scal:
            s[g] = free * s[g] / base_rest if base_rest > 0 else free / len(scal)
        s.update(set_)
    elif "boost" in arm:
        for g, b in arm["boost"].items():
            assert g in s and g not in fixed, f"cannot boost {g}"
            others = [h for h in s if h != g and h not in fixed]
            room = sum(s[h] for h in others)
            assert room > float(b), f"boost {b} of {g} exceeds the scalable rest {room:.4f}"
            f = (room - float(b)) / room
            for h in others:
                s[h] *= f
            s[g] += float(b)
    tot = sum(s.values())
    assert abs(tot - 1) < 1e-9, tot
    return s


def reference_shares(spec: Spec, base: dict, arm: dict) -> OrderedDict:
    """The arm's starting point: the base mix with the spec's default_shares (those the arm does not set itself)
    put in, the other non-fixed groups scaled down."""
    own = set((arm.get("shares") or {}).keys())
    defaults = {g: v for g, v in spec.default_shares.items() if g not in own}
    if not defaults:
        return OrderedDict((g, float(base.get(g, 0.0))) for g in spec.groups)
    return arm_group_shares(spec, base, {"shares": defaults, "fixed": [g for g in spec.fixed if g not in defaults]})


# ------------------------------------------------------------------------------------------ masked views
def load_audit(path: str) -> dict:
    """Per-source results of a g4_chat_audit.py report (``chat_tok``, ``clean``, ``masked_tokens``, ``view_tokens``,
    ``registry.decision``)."""
    if not path or not os.path.exists(path):
        raise SystemExit(f"masked views need the g4_chat_audit.py report (masked_views.audit / --audit): {path!r}")
    return json.load(open(path))["sources"]


def select_view_sources(audit: dict, scope: str, exclude=(), candidates=None, min_chat_tok: float = 0.5,
                        sources=None) -> list[str]:
    """The sets that move into the chat group: explicit ``sources``, else every audited source with a ChatML token
    share >= min_chat_tok in the licence ``scope`` (clean: registry decision ok / ok_attribution, i.e. the audit's
    ``clean``; all: any decision but exclude / text), minus ``exclude``; only ``candidates`` (the base mix's
    sources) if given. Sorted."""
    assert scope in VIEW_SCOPES, f"scope {scope!r} not in {VIEW_SCOPES}"
    if sources:
        out = list(sources)
    else:
        out = []
        for s, r in audit.items():
            dec = ((r.get("registry") or {}).get("decision") or "")
            if float(r.get("chat_tok", 0.0)) < min_chat_tok or dec in ("exclude", "text"):
                continue
            if scope == "clean" and not (r.get("clean") or dec in CLEAN_DECISIONS):
                continue
            out.append(s)
    ex = set(exclude or ())
    out = [s for s in out if s not in ex and (candidates is None or s in candidates)]
    return sorted(set(out))


def move_view_sources(shares: OrderedDict, src_group: dict, base_w: dict, moved, fixed) -> OrderedDict:
    """Moved sources leave their group (it loses their base weight's part of its share); the freed share goes to
    the other non-fixed groups with a share > 0, pro rata. The model token_ledger.py uses."""
    shares = OrderedDict(shares)
    freed = 0.0
    for g in sorted({src_group[s] for s in moved}):
        w = sum(base_w[s] for s in src_group if src_group[s] == g)
        wm = sum(base_w[s] for s in moved if src_group[s] == g)
        cut = shares.get(g, 0.0) * (wm / w if w else 0.0)
        shares[g] -= cut
        freed += cut
    adj = [g for g, v in shares.items() if g not in set(fixed) and v > 0]
    tot = sum(shares[g] for g in adj)
    if freed > 0 and tot <= 0:
        raise SystemExit("masked views: no non-fixed group left to take the moved sources' share")
    for g in adj:
        shares[g] += freed * shares[g] / tot
    return shares


def arm_views(spec: Spec, arm: dict, scope_override: str = "") -> dict | None:
    """The arm's resolved masked-view settings (None = no views)."""
    a = arm.get("masked_views")
    if not a:
        return None
    scope = scope_override or a.get("scope") or spec.views["scope"]
    assert scope in VIEW_SCOPES, f"view scope {scope!r} not in {VIEW_SCOPES}"
    frac = a["fraction"]
    if isinstance(frac, dict):
        if scope not in frac:
            raise SystemExit(f"masked_views.fraction has no entry for scope {scope} ({frac})")
        frac = frac[scope]
    frac = float(frac)
    assert 0 < frac <= 1, f"masked_views.fraction {frac} not in (0, 1]"
    split = a.get("split", "tokens")
    assert split in ("tokens", "weight"), f"masked_views.split {split!r}"
    return {"scope": scope, "fraction": frac, "split": split, "sources": list(a.get("sources") or []),
            "exclude": sorted(set(spec.views["exclude"]) | set(a.get("exclude") or []))}


def view_extras(spec: Spec, rows, moved, audit: dict, view_map, with_tokens: bool) -> list:
    """[(view name, [(prefix, weight)], usable tokens or None, split tokens)] of the moved sources' views: the base
    shards mapped by ``view_map``; weight = view shard tokens x the audit's usable / view-token ratio (with tokens),
    else the base weight. Missing view files are an error with tokens (build them first)."""
    out, missing = [], []
    for s in moved:
        r = audit.get(s) or {}
        ratio = (float(r["masked_tokens"]) / float(r["view_tokens"])) if r.get("view_tokens") else 1.0
        toks = []
        for w, p, src, _ in rows:
            if src != s:
                continue
            vp = map_path(p, view_map)
            if with_tokens:
                if not os.path.exists(vp + ".idx"):
                    missing.append(vp)
                    continue
                toks.append((vp, shard_tokens(vp) * ratio))
            else:
                toks.append((vp, w))
        usable = sum(t for _, t in toks) if with_tokens else None
        split_tok = usable if with_tokens else float(r.get("masked_tokens") or 0.0)
        out.append((VIEW + s, toks, usable, split_tok))
    if missing:
        raise SystemExit(f"masked views: {len(missing)} view shard(s) missing (mask_chatml_shards.py / "
                         f"build_masked_views.py first, or --no-tokens), e.g. {missing[0]}")
    return out


def build_arm(spec: Spec, rows, extras, name: str, arm: dict, path_map, respread: bool, with_tokens: bool,
              views_ctx: dict | None = None):
    """[(weight %, prefix)] + report rows of one arm (+ the arm's masked-view record, None without views).

    views_ctx: {"audit": {...}, "scope": override or "", "path_map": [(from, to)]} (needed by arms with views)."""
    base = reference_shares(spec, base_group_shares(rows), arm)
    shares = arm_group_shares(spec, base, arm)
    mv = arm_views(spec, arm, (views_ctx or {}).get("scope", ""))
    moved: list[str] = []
    vrec = None
    vext: list = []
    if mv:
        if views_ctx is None or views_ctx.get("audit") is None:
            raise SystemExit(f"arm {name}: masked views need the audit report")
        audit = views_ctx["audit"]
        base_w: dict[str, float] = {}
        src_group: dict[str, str] = {}
        for w, _, s, g in rows:
            base_w[s] = base_w.get(s, 0.0) + w
            src_group[s] = g
        moved = select_view_sources(audit, mv["scope"], mv["exclude"], set(base_w), spec.views["min_chat_tok"],
                                    mv["sources"])
        unknown = [s for s in moved if s not in audit and not mv["sources"]]
        assert not unknown, unknown
        if moved:
            fixed = set(arm.get("fixed", spec.fixed)) | set(arm.get("shares") or {})
            shares = move_view_sources(shares, src_group, base_w, moved, fixed)
            vext = view_extras(spec, rows, moved, audit, views_ctx["path_map"], with_tokens)
            for n, *_ in vext:
                spec.extra_cap[n] = spec.views["max_epochs"]
        vrec = {"scope": mv["scope"], "fraction": mv["fraction"], "split": mv["split"], "group": spec.views["group"],
                "moved": moved, "exclude": mv["exclude"], "path_map": [list(x) for x in views_ctx["path_map"]],
                "replaces": spec.views["replaces"], "max_epochs": spec.views["max_epochs"],
                "usable_ratio": {s: ((float(audit[s]["masked_tokens"]) / float(audit[s]["view_tokens"]))
                                     if (audit.get(s) or {}).get("view_tokens") else 1.0) for s in moved}}
    # extras come in where the arm changes a group against its reference (default_shares groups: whenever > 0)
    # (only groups the arm NAMES in shares / boost: the proportional rescale of the others is not a change -- before
    # 2026-12-16 CH05 / CH20 pulled in G2e / G4-IF because every non-fixed group moved with the chat share)
    named = set(arm.get("shares") or {}) | set(arm.get("boost") or {})
    changed = [g for g in spec.groups if (g in named and abs(shares[g] - base.get(g, 0.0)) > 1e-12)
               or (g in spec.default_shares and shares[g] > 0)]
    use_extras = set(arm.get("extras", changed))
    use_quality = set(arm.get("quality", []))
    if use_quality == {"all"}:
        use_quality = set(spec.groups)

    by_src: OrderedDict[tuple[str, str], list] = OrderedDict()   # (group, source) -> [(w, prefix)]
    for w, p, src, g in rows:
        if src in moved:                 # moved into the chat group as a masked view: not in its own group
            continue
        by_src.setdefault((g, src), []).append((w, map_path(p, path_map)))
    lines, report = [], []
    for g in spec.groups:
        if shares[g] <= 0:
            continue
        srcs = [(s, v) for (gg, s), v in by_src.items() if gg == g]
        ext = extras.get(g, []) if g in use_extras else []
        over = arm.get("extra_fractions") or {}       # per-arm group_fraction overrides (e.g. late behaviour blocks)
        ext = [(n, float(over.get(n, f)), t) for n, f, t in ext]
        if g == spec.views["group"] and vext:
            # the views replace `replaces` (the same documents) and take `fraction` of the group; the other extras
            # (that exist) share the rest by their fractions
            ext = [(n, f, t) for n, f, t in ext if n not in spec.views["replaces"] and f > 0]
            fe = sum(f for _, f, _ in ext)
            vf = mv["fraction"] if fe > 0 else 1.0
            ext = [(n, (1.0 - vf) * f / fe, t) for n, f, t in ext]
            sw = {n: (st if mv["split"] == "tokens" else sum(w for w, _, s2, _ in rows if VIEW + s2 == n))
                  for n, _, _, st in vext}
            tw = sum(sw.values())
            if tw <= 0:
                raise SystemExit(f"arm {name}: the masked views have no tokens / weight")
            ext += [(n, vf * sw[n] / tw, [(p, t) for p, t in toks]) for n, toks, _, _ in vext]
        ext_frac = sum(f for _, f, _ in ext)
        if not srcs and not ext:
            raise SystemExit(f"arm {name}: group {g} has share {shares[g]:.4f} but no source (TODO-data?)")
        base_frac = 1.0 - ext_frac if srcs else 0.0
        if srcs and base_frac <= 0:
            raise SystemExit(f"arm {name}: extras of {g} take {ext_frac:.3f} of the group")
        if not srcs and ext:
            ext = [(n, f / ext_frac, t) for n, f, t in ext]   # only extras: their fractions renormalized
        q = {s: (spec.quality(g, s) if g in use_quality else 1.0) for s, _ in srcs}
        sw = {s: sum(w for w, _ in v) * q[s] for s, v in srcs}
        stot = sum(sw.values())
        parts = []
        for s, v in srcs:
            src_share = shares[g] * base_frac * sw[s] / stot
            parts.append((s, src_share, v, False))
        for n, f, toks in ext:
            parts.append((n, shares[g] * f, [(t, p) for p, t in toks], True))
        for s, src_share, v, is_extra in parts:
            if src_share <= 0:
                continue
            if is_extra:                       # v = [(tokens, prefix)]: token-weighted
                wts = [w for w, _ in v]
            elif respread:                     # the mapped files' tokens (e.g. fresh views)
                wts = [shard_tokens(p) for _, p in v]
            else:                              # the base mix's shard weights
                wts = [w for w, _ in v]
            wsum = float(sum(wts))
            if not with_tokens:
                ntok = None
            elif is_extra:
                ntok = int(sum(wts))
            else:
                ntok = int(sum(wts)) if respread else sum(shard_tokens(p) for _, p in v)
            for wt, (_, p) in zip(wts, v):
                if wt > 0:
                    lines.append((100.0 * src_share * wt / wsum, p))
            report.append((g, s, src_share, ntok, len(v), is_extra))
    # the base mix's line order (extras after it): a diff against the base file reads shard by shard
    order = {map_path(p, path_map): i for i, (_, p, _, _) in enumerate(rows)}
    lines.sort(key=lambda x: order.get(x[1], len(order)))
    return shares, lines, report, vrec


def map_path(p: str, path_map) -> str:
    for a, b in path_map:
        if a in p:
            return p.replace(a, b, 1)
    return p


# ----------------------------------------------------------------------------------------------- CLI
def read_shares_csv(path: str, groups) -> OrderedDict:
    arms: OrderedDict[str, dict] = OrderedDict()
    for r in csv.DictReader(open(path)):
        sh = {}
        for g in groups:
            for col in (f"w_{g}", g):
                if col in r and r[col] not in ("", None):
                    sh[g] = float(r[col])
        if not sh:
            raise SystemExit(f"{path}: row {r.get('arm')} has no group columns (w_<G> or <G>)")
        arms[r["arm"]] = {"shares": sh}
    return arms


def epoch_violations(spec: Spec, report, tokens: float, scale: float = 1.0) -> list[str]:
    """Extras whose epochs (share x scale x tokens / their tokens) exceed their cap."""
    out = []
    for g, s, sh, ntok, _, ext in report:
        cap = spec.extra_cap.get(s) if ext else None
        if cap is not None and ntok:
            ep = sh * scale * tokens / ntok
            if ep > cap + 1e-9:
                out.append(f"{g}/{s}: {ep:.2f} epochs > cap {cap:g} (share {100 * sh * scale:.3f} %, "
                           f"{ntok / 1e9:.3f}B tokens)")
    return out


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def provenance() -> dict:
    """git rev (+ dirty) of the checkout this script runs from and the snapshot's SYNC_STAMP (sync_to_marenostrum.sh)."""
    root = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
    out: dict = {"repo": root, "host": socket.gethostname(), "user": os.environ.get("USER", "")}
    try:
        out["git_rev"] = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                                        timeout=20).stdout.strip() or None
        st = subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                            capture_output=True, text=True, timeout=60).stdout
        out["git_dirty"] = bool(st.strip()) if out["git_rev"] else None
    except (OSError, subprocess.SubprocessError):
        out["git_rev"], out["git_dirty"] = None, None
    stamp = os.path.join(root, "SYNC_STAMP")
    out["sync_stamp"] = open(stamp).read() if os.path.exists(stamp) else None
    return out


def manifest_path(mix_file: str) -> str:
    return (mix_file[:-4] if mix_file.endswith(".txt") else mix_file) + ".manifest.json"


def failed_path(mix_file: str) -> str:
    return (mix_file[:-4] if mix_file.endswith(".txt") else mix_file) + ".failed.json"


def publish(files: list[tuple[str, str]]) -> None:
    """Write every (path, text) to a temporary file first, then rename them in order (all-or-nothing up to a crash
    between two renames; the manifests come last and carry the hashes, so a half-renamed set fails the gate)."""
    tmp = []
    try:
        for path, text in files:
            t = f"{path}.tmp{os.getpid()}"
            with open(t, "w") as f:
                f.write(text)
            tmp.append((t, path))
    except BaseException:
        for t, _ in tmp:
            if os.path.exists(t):
                os.unlink(t)
        raise
    for t, path in tmp:
        os.replace(t, path)


def write_atomic(path: str, text: str) -> None:
    publish([(path, text)])


# ----------------------------------------------------------------------------------------- the launch gate
def verify_manifest(mix: str, anneal_tokens: float | None = None, late_mix: str | None = None,
                    late_frac: float | None = None, require_exists: bool = True) -> list[str]:
    """Problems of a mix for a launch (empty = pass): its manifest exists, all its checks passed (the file check
    included unless require_exists is False), the mix file's sha256 matches, no failed rebuild is newer than it, the
    run's anneal tokens <= the tokens the caps were checked at; two phases (late_mix): both manifests come from ONE
    ramp build whose start_frac = 1 - late_frac, and the mix / late_mix are its early / late arm."""
    probs: list[str] = []

    def load(path: str):
        m = manifest_path(path)
        if not os.path.exists(path):
            probs.append(f"{path}: mix file missing")
            return None
        if not os.path.exists(m):
            probs.append(f"{path}: no manifest ({m}; built before manifests, or by hand)")
            return None
        d = json.load(open(m))
        if d.get("format") != MANIFEST_FORMAT:
            probs.append(f"{m}: format {d.get('format')!r} != {MANIFEST_FORMAT}")
            return None
        f = failed_path(path)
        if os.path.exists(f) and os.path.getmtime(f) >= os.path.getmtime(m):
            probs.append(f"{path}: a rebuild FAILED after this manifest ({f})")
        if sha256_file(path) != d["mix"]["sha256"]:
            probs.append(f"{path}: sha256 differs from its manifest (file changed after the build)")
        for c in d["checks"]:
            if c["status"] == "fail" or c["status"] == "warn":
                probs.append(f"{path}: check {c['name']} = {c['status']}: {'; '.join(c.get('detail') or [])[:300]}")
            if c["name"] == "files_exist" and c["status"] != "pass" and require_exists:
                probs.append(f"{path}: built without --check-exists")
            if c["name"] == "epoch_caps" and c["status"] not in ("pass",):
                probs.append(f"{path}: epoch caps {c['status']} (built with --no-tokens / --epoch-caps off?)")
        return d

    d = load(mix)
    if d is None:
        return probs
    if anneal_tokens is not None and float(anneal_tokens) > float(d["anneal_tokens"]) * (1 + 1e-9):
        probs.append(f"{mix}: the run trains {float(anneal_tokens):.4g} tokens, the caps were checked at "
                     f"{float(d['anneal_tokens']):.4g}")
    if late_mix:
        e = load(late_mix)
        if e is None:
            return probs
        r1, r2 = d.get("ramp"), e.get("ramp")
        if not r1 or not r2:
            probs.append(f"two phases need mixes of one --ramp build ({mix}: ramp {r1 and r1['name']}, "
                         f"{late_mix}: ramp {r2 and r2['name']})")
            return probs
        if d["build_id"] != e["build_id"]:
            probs.append(f"{mix} and {late_mix} come from different builds ({d['build_id']} / {e['build_id']})")
        if d.get("phase") != "early" or e.get("phase") != "late":
            probs.append(f"phases: {mix} is {d.get('phase')}, {late_mix} is {e.get('phase')} (want early / late)")
        if late_frac is not None and abs(float(r1["start_frac"]) - (1 - float(late_frac))) > 1e-9:
            probs.append(f"ramp start_frac {r1['start_frac']} != 1 - late_frac {late_frac}")
    elif d.get("ramp"):
        probs.append(f"{mix} is the {d.get('phase')} phase of ramp {d['ramp']['name']}: a one-phase launch would "
                     "train it over the whole anneal (its caps were checked for its phase only)")
    return probs


# ----------------------------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", default="")
    ap.add_argument("--arm", action="append", default=[], help="arm(s) of the spec to build (repeatable)")
    ap.add_argument("--all-arms", action="store_true")
    ap.add_argument("--arm-shares", action="append", default=[],
                    help="NAME:G1=0.3,G2=0.1,... an ad-hoc arm with absolute group shares")
    ap.add_argument("--shares-csv", default="", help="arms from a CSV (arm, w_<G> ... or <G> ...)")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--suffix", default="_mn5", help="file name: <mix_name>_<arm><suffix>.txt")
    ap.add_argument("--base-datamix", default="", help="override the spec's base_datamix")
    ap.add_argument("--source-report", default="", help="override the spec's source_report")
    ap.add_argument("--data-root", default="", help="override the spec's data_root")
    ap.add_argument("--path-map", action="append", default=[],
                    help="FROM=TO substring replacement of shard paths (e.g. v8ml-stages/s3=v8ml-fresh/s3); "
                    "implies --respread-tokens")
    ap.add_argument("--respread-tokens", action="store_true",
                    help="spread a source's weight over its shards by their tokens (needs the .idx files)")
    ap.add_argument("--no-tokens", action="store_true", help="read no .idx (weights from the base mix only)")
    ap.add_argument("--check-exists", action="store_true", help="fail if an output prefix has no .idx / .bin")
    ap.add_argument("--anneal-tokens", type=float, default=10e9,
                    help="the anneal's tokens (a --ramp: the whole anneal, both phases) for the epoch caps")
    ap.add_argument("--strict", action="store_true", help="a missing TODO-data extra is an error")
    ap.add_argument("--epoch-caps", default="error", choices=["error", "warn", "off"],
                    help="extras over their max_epochs: error (nothing written, exit 2) / warn / off")
    ap.add_argument("--ramp", default="", help="a spec ramp (two-phase chat ramp): build + check its early / late arms; "
                    "--anneal-tokens = the whole anneal's tokens")
    ap.add_argument("--verify", default="", metavar="MIX",
                    help="the launch gate: check MIX's manifest (with --anneal-tokens if given explicitly, "
                    "--late-mix / --late-frac for two phases); exit 0 = pass, 2 = fail")
    ap.add_argument("--late-mix", default="")
    ap.add_argument("--late-frac", type=float, default=None)
    ap.add_argument("--view-scope", default="", choices=["", *VIEW_SCOPES],
                    help="licence scope of the masked views of every arm with views: clean (registry ok / "
                    "ok_attribution generators only) | all (needs_legal included); default: the arm's / spec's")
    ap.add_argument("--view-path-map", default="",
                    help="FROM=TO: base shard -> its masked view (default: the spec's masked_views.path_map, e.g. "
                    "v8ml-stages/s3=v8ml-fresh-137300-masked/s3)")
    ap.add_argument("--audit", default="", help="override the spec's masked_views.audit (g4_chat_audit.py report)")
    a = ap.parse_args(argv)

    if a.verify:
        explicit_tokens = any(x == "--anneal-tokens" or x.startswith("--anneal-tokens=") for x in (argv or sys.argv[1:]))
        probs = verify_manifest(a.verify, a.anneal_tokens if explicit_tokens else None, a.late_mix or None,
                                a.late_frac)
        for p in probs:
            print("MIX_MANIFEST FAIL: " + p, file=sys.stderr, flush=True)
        if not probs:
            print(f"MIX_MANIFEST PASS {a.verify}" + (f" + {a.late_mix}" if a.late_mix else ""), flush=True)
        return 2 if probs else 0
    if not a.spec or not a.out_dir:
        raise SystemExit("--spec and --out-dir are required (or --verify MIX)")

    spec = Spec(a.spec, {"base_datamix": a.base_datamix, "source_report": a.source_report,
                         "data_root": a.data_root})
    path_map = [tuple(x.split("=", 1)) for x in a.path_map]
    respread = a.respread_tokens or bool(path_map)
    with_tokens = not a.no_tokens
    if respread and not with_tokens:
        raise SystemExit("--path-map / --respread-tokens need the .idx files (drop --no-tokens)")

    arms: OrderedDict[str, dict] = OrderedDict()
    if a.all_arms:   # the micro / Dirichlet arms; arms with masked views are built by name (--arm / --ramp)
        arms.update({n: v for n, v in spec.arms.items() if not v.get("masked_views")})
    for n in a.arm:
        if n not in spec.arms:
            raise SystemExit(f"arm {n} not in the spec ({list(spec.arms)})")
        arms[n] = spec.arms[n]
    for s in a.arm_shares:
        n, kv = s.split(":", 1)
        arms[n] = {"shares": {k: float(v) for k, v in (x.split("=") for x in kv.split(","))}}
    if a.shares_csv:
        arms.update(read_shares_csv(a.shares_csv, list(spec.groups)))
    ramp = None
    phase_scale: dict[str, float] = {}
    phase_name: dict[str, str] = {}
    if a.ramp:
        if a.ramp not in spec.ramps:
            raise SystemExit(f"ramp {a.ramp} not in the spec ({list(spec.ramps)})")
        ramp = spec.ramps[a.ramp]
        f0 = float(ramp["start_frac"])
        assert 0 < f0 < 1, f"ramp {a.ramp}: start_frac {f0} not in (0, 1)"
        assert ramp["early"] != ramp["late"], f"ramp {a.ramp}: early and late arm are the same"
        for key, scale in (("early", f0), ("late", 1.0 - f0)):
            n = ramp[key]
            if n not in spec.arms:
                raise SystemExit(f"ramp {a.ramp}: arm {n} not in the spec")
            arms[n] = spec.arms[n]
            phase_scale[n] = scale
            phase_name[n] = key
    if not arms:
        raise SystemExit("no arm selected (--arm / --all-arms / --arm-shares / --shares-csv)")

    rows = load_base(spec)
    extras = expand_extras(spec, a.strict, with_tokens)
    caps_on = with_tokens and a.epoch_caps != "off"
    views_ctx = None
    if any(arm.get("masked_views") for arm in arms.values()):
        audit_path = a.audit or spec.views["audit"]
        vmap = a.view_path_map or spec.views["path_map"]
        views_ctx = {"audit": load_audit(audit_path), "audit_path": audit_path, "audit_sha256": sha256_file(audit_path),
                     "scope": a.view_scope, "path_map": [tuple(vmap.split("=", 1))]}

    # ---- 1. build and check every arm in memory; nothing is written before every check has run ----
    built: OrderedDict[str, dict] = OrderedDict()
    failures: list[str] = []
    for name, arm in arms.items():
        shares, lines, report, vrec = build_arm(spec, rows, extras, name, arm, path_map, respread, with_tokens,
                                                views_ctx)
        if vrec is not None:
            vrec.update(audit=views_ctx["audit_path"], audit_sha256=views_ctx["audit_sha256"])
        scale = phase_scale.get(name, 1.0)
        checks = []
        if ramp is not None and name == ramp["late"]:
            for g, lo in (ramp.get("min_late_share") or {}).items():
                if shares[g] < float(lo) - 1e-12:
                    raise SystemExit(f"ramp {a.ramp}: late arm {name} has {g} = {shares[g]:.4f} < {lo}")
            checks.append({"name": "ramp_min_late_share", "status": "pass",
                           "detail": [f"{g} = {shares[g]:.4f} >= {lo}" for g, lo in
                                      (ramp.get("min_late_share") or {}).items()]})
        # the epoch caps and the file check are independent: both always run, both are reported
        if caps_on:
            ev = epoch_violations(spec, report, a.anneal_tokens, scale)
            st = "pass" if not ev else ("fail" if a.epoch_caps == "error" else "warn")
            checks.append({"name": "epoch_caps", "status": st, "detail": ev,
                           "tokens": a.anneal_tokens * scale})
            if ev:
                msg = f"arm {name}: epoch caps exceeded at {a.anneal_tokens * scale:.3g} tokens:\n  " + "\n  ".join(ev)
                if st == "fail":
                    failures.append(msg)
                else:
                    warnings.warn(msg)
        else:
            checks.append({"name": "epoch_caps", "status": "off" if a.epoch_caps == "off" else "skipped",
                           "detail": [] if with_tokens else ["--no-tokens: no token counts"]})
        if a.check_exists:
            missing = [p for _, p in lines if not (os.path.exists(p + ".idx") and os.path.exists(p + ".bin"))]
            checks.append({"name": "files_exist", "status": "fail" if missing else "pass",
                           "detail": missing[:20], "n_prefixes": len(lines), "n_missing": len(missing)})
            if missing:
                failures.append(f"arm {name}: {len(missing)} prefixes without .idx/.bin, e.g. {missing[0]}")
        else:
            checks.append({"name": "files_exist", "status": "skipped", "detail": ["no --check-exists"]})
        built[name] = {"shares": shares, "lines": lines, "report": report, "scale": scale, "checks": checks,
                       "views": vrec}

    # ---- 2. the joint ramp (epochs summed over both phases), before anything is published ----
    if ramp is not None:
        if caps_on:
            tot: dict[tuple[str, str], list] = {}
            for name in (ramp["early"], ramp["late"]):
                for g, s, sh, ntok, _, ext in built[name]["report"]:
                    if ext and ntok:
                        t = tot.setdefault((g, s), [0.0, ntok])
                        t[0] += sh * phase_scale[name]
            merged = [(g, s, sh, ntok, 0, True) for (g, s), (sh, ntok) in tot.items()]
            ev = epoch_violations(spec, merged, a.anneal_tokens)
            st = "pass" if not ev else ("fail" if a.epoch_caps == "error" else "warn")
            joint = {"name": "ramp_joint_epochs", "status": st, "detail": ev, "tokens": a.anneal_tokens,
                     "epochs": {f"{g}/{s}": sh * a.anneal_tokens / ntok for (g, s), (sh, ntok) in tot.items()}}
            if ev:
                msg = f"ramp {a.ramp}: epoch caps exceeded over the whole anneal:\n  " + "\n  ".join(ev)
                if st == "fail":
                    failures.append(msg)
                else:
                    warnings.warn(msg)
        else:
            joint = {"name": "ramp_joint_epochs", "status": "off" if a.epoch_caps == "off" else "skipped",
                     "detail": []}
        for name in (ramp["early"], ramp["late"]):
            built[name]["checks"].append(joint)

    os.makedirs(a.out_dir, exist_ok=True)
    outs = {name: os.path.join(a.out_dir, f"{spec.mix_name}_{name}{a.suffix}.txt") for name in built}
    if failures:
        for msg in failures:
            print(msg, file=sys.stderr, flush=True)
        print(f"-> NOTHING written ({len(built)} arm(s): {', '.join(built)}); a .failed.json next to each mix "
              "invalidates an older manifest", file=sys.stderr, flush=True)
        for name, out in outs.items():
            rec = {"format": MANIFEST_FORMAT + "-failed", "arm": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                   "anneal_tokens": a.anneal_tokens, "ramp": a.ramp or None, "failures": failures,
                   "argv": list(argv) if argv is not None else sys.argv[1:]}
            write_atomic(failed_path(out), json.dumps(rec, indent=1) + "\n")
        return 2

    # ---- 3. publish: every mix / report / the arms CSV, then the manifests (atomic renames) ----
    files: list[tuple[str, str]] = []
    texts: dict[str, dict] = {}
    for name, b in built.items():
        out = outs[name]
        mix_text = "".join(f"{w:.10f} {p}\n" for w, p in b["lines"])
        rep = ["group\tsource\tshare_pct\ttokens_B\tshards\textra\tepochs_at_anneal\tmax_epochs"]
        for g, s, sh, ntok, nsh, ext in b["report"]:
            ep = f"{sh * b['scale'] * a.anneal_tokens / ntok:.3f}" if ntok else ""
            cap = spec.extra_cap.get(s) if ext else None
            rep.append(f"{g}\t{s}\t{100 * sh:.4f}\t{'' if ntok is None else f'{ntok / 1e9:.3f}'}\t{nsh}\t{int(ext)}"
                       f"\t{ep}\t{'' if cap is None else f'{cap:g}'}")
        rep_text = "\n".join(rep) + "\n"
        files += [(out, mix_text), (out[:-4] + ".report.tsv", rep_text)]
        texts[name] = {"mix": sha256_text(mix_text), "report": sha256_text(rep_text)}
    groups = list(spec.groups)
    path = os.path.join(a.out_dir, f"{spec.mix_name}_arms.csv")
    old = OrderedDict()
    if os.path.exists(path):     # keep arms built earlier (D1 then D2 in two calls)
        for r in csv.DictReader(open(path)):
            old[r["arm"]] = r
    for name, b in built.items():
        old[name] = {"arm": name, **{f"w_{g}": f"{b['shares'][g]:.8f}" for g in groups}}
    files.append((path, "arm," + ",".join(f"w_{g}" for g in groups) + "\n" +
                  "".join(",".join([r["arm"]] + [str(r.get(f"w_{g}", "")) for g in groups]) + "\n"
                          for r in old.values())))
    build_id = time.strftime("%Y%m%dT%H%M%S") + "-" + sha256_text("".join(t["mix"] for t in texts.values()))[:12]
    prov = provenance()
    inputs = {"spec": {"path": os.path.abspath(a.spec), "sha256": sha256_file(a.spec)},
              "base_datamix": {"path": spec.base_datamix, "sha256": sha256_file(spec.base_datamix)},
              "source_report": {"path": spec.source_report, "sha256": sha256_file(spec.source_report)},
              "data_root": spec.data_root, "path_map": [list(x) for x in path_map], "respread_tokens": respread,
              "with_tokens": with_tokens, "epoch_caps": a.epoch_caps,
              "argv": list(argv) if argv is not None else sys.argv[1:]}
    for name, b in built.items():
        out = outs[name]
        ramp_info = None
        if ramp is not None and name in phase_scale:
            ramp_info = {"name": a.ramp, "start_frac": float(ramp["start_frac"]),
                         "min_late_share": ramp.get("min_late_share") or {},
                         "early": {"arm": ramp["early"], "path": outs[ramp["early"]],
                                   "sha256": texts[ramp["early"]]["mix"]},
                         "late": {"arm": ramp["late"], "path": outs[ramp["late"]],
                                  "sha256": texts[ramp["late"]]["mix"]}}
        sources = []
        for g, s, sh, ntok, nsh, ext in b["report"]:
            cap = spec.extra_cap.get(s) if ext else None
            sources.append({"group": g, "source": s, "share": sh, "tokens": ntok, "shards": nsh, "extra": bool(ext),
                            "epochs": (sh * b["scale"] * a.anneal_tokens / ntok) if ntok else None,
                            "max_epochs": cap})
        ok = all(c["status"] in ("pass",) for c in b["checks"])
        man = {"format": MANIFEST_FORMAT, "build_id": build_id, "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "arm": name, "mix_name": spec.mix_name, "ok": ok,
               "mix": {"path": out, "sha256": texts[name]["mix"], "prefixes": len(b["lines"])},
               "report": {"path": out[:-4] + ".report.tsv", "sha256": texts[name]["report"]},
               "anneal_tokens": a.anneal_tokens, "phase": phase_name.get(name), "phase_scale": b["scale"],
               "phase_tokens": a.anneal_tokens * b["scale"], "ramp": ramp_info,
               "group_shares": dict(b["shares"]), "sources": sources, "masked_views": b["views"],
               "checks": b["checks"],
               "inputs": inputs, "provenance": prov}
        files.append((manifest_path(out), json.dumps(man, indent=1) + "\n"))
    publish(files)
    for name, out in outs.items():
        if os.path.exists(failed_path(out)):
            os.unlink(failed_path(out))
        b = built[name]
        print(f"{name:8s} " + " ".join(f"{g}={100 * v:5.2f}" for g, v in b["shares"].items()) +
              f"  {len(b['lines'])} shards -> {out} (+ manifest, checks: " +
              ", ".join(f"{c['name']}={c['status']}" for c in b["checks"]) + ")", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
