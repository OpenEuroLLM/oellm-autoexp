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
tokens, epochs at --anneal-tokens, the epoch cap), and <out-dir>/<mix_name>_arms.csv (arm, w_<G> ...) for mix_law_fit.py.

Epoch caps (hub review, docs/nucleus_hybrid_posttraining/posttraining_hub_review.md §4.3): every EXTRA source has a cap
(``max_epochs`` on the extra, else its group's ``max_epochs``, else the spec's ``epoch_caps.default``); its epochs =
share x --anneal-tokens / its tokens. A mix whose extra exceeds its cap is not written (exit 2; ``--epoch-caps warn``
writes it with a warning, ``off`` skips the check; --no-tokens cannot check). Base-mix sources are not capped.

Chat ramp (``--ramp NAME``, spec ``ramps.<NAME>``: {start_frac, early, late, min_late_share: {G: s}}): the two-phase
final anneal (anneal_final_mn5 aux.late_mix, aux.late_frac = 1 - start_frac). Builds the early and the late arm, checks
the late arm's minimum shares (e.g. CH >= 0.20 in the late window), and checks the caps on the epochs SUMMED over both
phases (early share x start_frac + late share x (1 - start_frac), x --anneal-tokens = the whole anneal's tokens).
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
import warnings
from collections import OrderedDict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "datamix_v8"))
from split_stages import read_datamix, source_dirs  # noqa: E402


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


def build_arm(spec: Spec, rows, extras, name: str, arm: dict, path_map, respread: bool, with_tokens: bool):
    """[(weight %, prefix)] + report rows of one arm."""
    base = reference_shares(spec, base_group_shares(rows), arm)
    shares = arm_group_shares(spec, base, arm)
    # extras come in where the arm changes a group against its reference (default_shares groups: whenever > 0)
    changed = [g for g in spec.groups if abs(shares[g] - base.get(g, 0.0)) > 1e-12
               or (g in spec.default_shares and shares[g] > 0)]
    use_extras = set(arm.get("extras", changed))
    use_quality = set(arm.get("quality", []))
    if use_quality == {"all"}:
        use_quality = set(spec.groups)

    by_src: OrderedDict[tuple[str, str], list] = OrderedDict()   # (group, source) -> [(w, prefix)]
    for w, p, src, g in rows:
        by_src.setdefault((g, src), []).append((w, map_path(p, path_map)))
    lines, report = [], []
    for g in spec.groups:
        if shares[g] <= 0:
            continue
        srcs = [(s, v) for (gg, s), v in by_src.items() if gg == g]
        ext = extras.get(g, []) if g in use_extras else []
        over = arm.get("extra_fractions") or {}       # per-arm group_fraction overrides (e.g. late behaviour blocks)
        ext = [(n, float(over.get(n, f)), t) for n, f, t in ext]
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
    return shares, lines, report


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


def write_atomic(path: str, text: str) -> None:
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--arm", action="append", default=[], help="arm(s) of the spec to build (repeatable)")
    ap.add_argument("--all-arms", action="store_true")
    ap.add_argument("--arm-shares", action="append", default=[],
                    help="NAME:G1=0.3,G2=0.1,... an ad-hoc arm with absolute group shares")
    ap.add_argument("--shares-csv", default="", help="arms from a CSV (arm, w_<G> ... or <G> ...)")
    ap.add_argument("--out-dir", required=True)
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
    ap.add_argument("--anneal-tokens", type=float, default=10e9, help="for the epochs column of the report")
    ap.add_argument("--strict", action="store_true", help="a missing TODO-data extra is an error")
    ap.add_argument("--epoch-caps", default="error", choices=["error", "warn", "off"],
                    help="extras over their max_epochs at --anneal-tokens: error (mix not written, exit 2) / warn / off")
    ap.add_argument("--ramp", default="", help="a spec ramp (two-phase chat ramp): build + check its early / late arms; "
                    "--anneal-tokens = the whole anneal's tokens")
    a = ap.parse_args(argv)

    spec = Spec(a.spec, {"base_datamix": a.base_datamix, "source_report": a.source_report,
                         "data_root": a.data_root})
    path_map = [tuple(x.split("=", 1)) for x in a.path_map]
    respread = a.respread_tokens or bool(path_map)
    with_tokens = not a.no_tokens
    if respread and not with_tokens:
        raise SystemExit("--path-map / --respread-tokens need the .idx files (drop --no-tokens)")

    arms: OrderedDict[str, dict] = OrderedDict()
    if a.all_arms:
        arms.update(spec.arms)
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
    if a.ramp:
        if a.ramp not in spec.ramps:
            raise SystemExit(f"ramp {a.ramp} not in the spec ({list(spec.ramps)})")
        ramp = spec.ramps[a.ramp]
        f0 = float(ramp["start_frac"])
        assert 0 < f0 < 1, f"ramp {a.ramp}: start_frac {f0} not in (0, 1)"
        for key, scale in (("early", f0), ("late", 1.0 - f0)):
            n = ramp[key]
            if n not in spec.arms:
                raise SystemExit(f"ramp {a.ramp}: arm {n} not in the spec")
            arms[n] = spec.arms[n]
            phase_scale[n] = scale
    if not arms:
        raise SystemExit("no arm selected (--arm / --all-arms / --arm-shares / --shares-csv)")

    rows = load_base(spec)
    extras = expand_extras(spec, a.strict, with_tokens)
    os.makedirs(a.out_dir, exist_ok=True)
    csv_rows = []
    violations: dict[str, list[str]] = {}
    ramp_reports: dict[str, list] = {}
    for name, arm in arms.items():
        shares, lines, report = build_arm(spec, rows, extras, name, arm, path_map, respread, with_tokens)
        scale = phase_scale.get(name, 1.0)
        if ramp is not None and name in phase_scale:
            ramp_reports[name] = report
            if name == ramp["late"]:
                for g, lo in (ramp.get("min_late_share") or {}).items():
                    if shares[g] < float(lo) - 1e-12:
                        raise SystemExit(f"ramp {a.ramp}: late arm {name} has {g} = {shares[g]:.4f} < {lo}")
        bad = epoch_violations(spec, report, a.anneal_tokens, scale) if with_tokens and a.epoch_caps != "off" else []
        if a.check_exists:
            bad = [p for _, p in lines if not (os.path.exists(p + ".idx") and os.path.exists(p + ".bin"))]
            if bad:
                raise SystemExit(f"arm {name}: {len(bad)} prefixes without .idx/.bin, e.g. {bad[0]}")
        out = os.path.join(a.out_dir, f"{spec.mix_name}_{name}{a.suffix}.txt")
        rep = ["group\tsource\tshare_pct\ttokens_B\tshards\textra\tepochs_at_anneal\tmax_epochs"]
        for g, s, sh, ntok, nsh, ext in report:
            ep = f"{sh * scale * a.anneal_tokens / ntok:.3f}" if ntok else ""
            cap = spec.extra_cap.get(s) if ext else None
            rep.append(f"{g}\t{s}\t{100 * sh:.4f}\t{'' if ntok is None else f'{ntok / 1e9:.3f}'}\t{nsh}\t{int(ext)}"
                       f"\t{ep}\t{'' if cap is None else f'{cap:g}'}")
        write_atomic(out[:-4] + ".report.tsv", "\n".join(rep) + "\n")
        if bad:
            violations[name] = bad
            msg = f"arm {name}: epoch caps exceeded at {a.anneal_tokens * scale:.3g} tokens:\n  " + "\n  ".join(bad)
            if a.epoch_caps == "error":
                print(msg + "\n  -> mix NOT written", file=sys.stderr, flush=True)
                continue
            warnings.warn(msg)
        write_atomic(out, "".join(f"{w:.10f} {p}\n" for w, p in lines))
        csv_rows.append((name, shares))
        print(f"{name:8s} " + " ".join(f"{g}={100 * v:5.2f}" for g, v in shares.items()) +
              f"  {len(lines)} shards -> {out}", flush=True)
    groups = list(spec.groups)
    path = os.path.join(a.out_dir, f"{spec.mix_name}_arms.csv")
    old = OrderedDict()
    if os.path.exists(path):     # keep arms built earlier (D1 then D2 in two calls)
        for r in csv.DictReader(open(path)):
            old[r["arm"]] = r
    for name, shares in csv_rows:
        old[name] = {"arm": name, **{f"w_{g}": f"{shares[g]:.8f}" for g in groups}}
    write_atomic(path, "arm," + ",".join(f"w_{g}" for g in groups) + "\n" +
                 "".join(",".join([r["arm"]] + [str(r.get(f"w_{g}", "")) for g in groups]) + "\n"
                         for r in old.values()))
    if ramp is not None and with_tokens and a.epoch_caps != "off" and len(ramp_reports) == 2:
        # epochs summed over both phases, per extra
        tot: dict[tuple[str, str], list] = {}
        for name, report in ramp_reports.items():
            for g, s, sh, ntok, _, ext in report:
                if ext and ntok:
                    t = tot.setdefault((g, s), [0.0, ntok])
                    t[0] += sh * phase_scale[name]
        merged = [(g, s, sh, ntok, 0, True) for (g, s), (sh, ntok) in tot.items()]
        bad = epoch_violations(spec, merged, a.anneal_tokens)
        if bad:
            msg = f"ramp {a.ramp}: epoch caps exceeded over the whole anneal:\n  " + "\n  ".join(bad)
            if a.epoch_caps == "error":
                print(msg, file=sys.stderr, flush=True)
                return 2
            warnings.warn(msg)
    if violations and a.epoch_caps == "error":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
