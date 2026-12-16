#!/usr/bin/env python3
"""Token ledger of the anneal (docs/nucleus_hybrid_posttraining/todo.md §3): per scenario and phase, the unique /
sampled / kept-after-packing / supervised (loss) tokens, effective epochs per source and the GPU-h per 1B supervised
tokens; and per data component (chat blocks, G2e, G4-IF, G5, G7) the unique tokens each scenario NEEDS at its epoch cap
against what EXISTS.

    # 1. inventory (MN5, read-only; chunked under the login node's 300 s CPU limit: exit 3 = run again)
    python scripts/posttrain/anneal/token_ledger.py scan --config config/posttrain/anneal_ledger/v1.yaml
    # 2. the tables (anywhere: needs only the inventory JSON + the spec)
    python scripts/posttrain/anneal/token_ledger.py table --config config/posttrain/anneal_ledger/v1.yaml \
        [--inventory <json>] [--out-md <file>] [--out-json <file>]
    # both (the bash-backend job: config/experiments/korbi/posttrain/anneal_token_ledger_mn5.yaml)
    python scripts/posttrain/anneal/token_ledger.py run --config ...

Inventory (scan): every shard of the spec's base mix -> its source / group and its tokens (the .idx sequence lengths;
views share the .bin, so the file size would be wrong); every extra of the spec (globs) -> tokens, loss tokens (the
.lossmask.json `loss_tokens`; plain data: = tokens), documents, per dataset directory. Resumable (the JSON is
rewritten after every shard).

Model (table):
  group shares   = build_anneal_mix.py's arm logic (reference = base + default_shares, then the phase's `arm` /
                   `shares` / `boost`) on the inventory's base weights
  sampled        = group share x phase tokens; inside a group: base sources by base weight, extras by their
                   group_fraction (planned split, every block present: the NEEDS) -- and, separately, the split a build
                   would make TODAY (fractions renormalized over the extras that exist: the epochs on today's data)
  kept           = sampled loss tokens x the packing retention of the block (config `retention.<plan|plain>`, from
                   chat_packing_sim.py on the real shards); text: 1
  supervised     = sampled x loss fraction (measured per block; planning default for blocks without data) x retention
  epochs         = sampled / unique (base sources: per source, the max per group is shown)
  needed unique  = sampled over the whole scenario (phases summed) / the component's epoch cap
  GPU-h          = tokens / 1e9 x gpu_h_per_btok (71 on the 84B, cooldown_schedule.md); per 1B supervised tokens.
  masked views   = a phase's `masked_views` moves base sources (G4's ChatML SFT sets) OUT of their group into CH as
                   assistant-only-loss views "CHv:<source>" (no double counting: the group loses their base weight,
                   its freed share goes to the other non-fixed groups pro rata; CH_v8_sft_masked, the same documents,
                   is dropped). Unique / loss tokens per view from the g4_chat_audit.py report (`audit`), cap
                   `masked_view_cap`; the views take `fraction` of CH, split by base weight or by usable tokens.
  generation     = per component of `generation.cost` (generated teacher tokens per kept token): the gap (needed
                   unique - exists) x ratio -> GPU-h at the measured teacher speed (x prefill factor) and days on
                   `generation.servers` servers.
"""

from __future__ import annotations

import argparse
import fnmatch
import glob
import json
import os
import resource
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import build_anneal_mix as bam  # noqa: E402


# ------------------------------------------------------------------------------------------------ typed config
@dataclass
class MaskedViews:
    fraction: float                               # of the CH group taken by the masked views
    sources: list = field(default_factory=list)   # base sources; or one of the selectors below
    select: str = ""                              # chatml_clean | chatml_all (from the audit; ChatML tokens >= 50 %)
    split: str = "weight"                         # weight (base weight) | tokens (usable masked tokens)
    exclude: list = field(default_factory=list)   # sources never moved (e.g. benchmark-derived P3)


@dataclass
class Phase:
    name: str
    frac: float                                   # of the scenario's tokens
    arm: str = ""                                 # an arm of the spec ...
    shares: dict = field(default_factory=dict)    # ... and / or absolute group shares on top (e.g. {CH: 0.02, G5: 0.02})
    extra_fractions: dict = field(default_factory=dict)
    extras: list = field(default_factory=list)    # groups whose extras are planned in (default: groups with share > 0)
    masked_views: dict = field(default_factory=dict)   # -> MaskedViews (empty: none)
    nodes: int = 0                                # informational (schedules): nodes the phase trains on


@dataclass
class Generation:
    tok_s_per_server: float = 6304.0              # DS-V4.1-Flash + DSpark, 2 nodes (teacher_speed_mn5.md)
    gpus_per_server: int = 8
    servers: int = 64
    prefill_factor: float = 1.2                   # uncached prefill on top of decode (tool_traces.md §7 rule)
    cost: dict = field(default_factory=dict)      # component label -> generated teacher tokens per kept token
    scenarios: list = field(default_factory=list)  # scenarios of the budget table (default: non-reference)


@dataclass
class Scenario:
    name: str
    tokens: float
    phases: list
    note: str = ""
    reference: bool = False


@dataclass
class LedgerConfig:
    spec: str
    inventory: str
    gpu_h_per_btok: float = 71.0
    packing: str = "plan"
    retention: dict = field(default_factory=dict)        # {plan|plain: {block or 'default': fraction}}
    loss_frac_default: dict = field(default_factory=dict)  # {extra name or 'chat' / 'text': loss fraction}
    components: dict = field(default_factory=dict)       # {label: [extra names]} for the needs table
    scenarios: list = field(default_factory=list)
    path_map: list = field(default_factory=list)
    max_cpu_s: float = 240.0
    audit: str = ""                                      # g4_chat_audit.py report JSON (masked views)
    masked_view_cap: float = 2.0
    generation: dict = field(default_factory=dict)       # -> Generation

    @staticmethod
    def load(path: str) -> "LedgerConfig":
        d = yaml.safe_load(open(path))
        known = set(LedgerConfig.__dataclass_fields__)
        unknown = set(d) - known
        if unknown:
            raise SystemExit(f"{path}: unknown keys {sorted(unknown)}")
        scen = []
        for s in d.get("scenarios") or []:
            phases = [Phase(**p) for p in s.pop("phases")]
            for p in phases:       # YAML 1.1 reads 2.0e12 (no sign in the exponent) as a string
                p.frac = float(p.frac)
                p.shares = {k: float(v) for k, v in p.shares.items()}
                p.extra_fractions = {k: float(v) for k, v in p.extra_fractions.items()}
                if p.masked_views:
                    p.masked_views = MaskedViews(**p.masked_views)
                    p.masked_views.fraction = float(p.masked_views.fraction)
                    assert p.masked_views.split in ("weight", "tokens"), p.masked_views.split
                    assert p.masked_views.sources or p.masked_views.select in ("chatml_clean", "chatml_all"), \
                        f"scenario {s['name']}: masked_views needs sources or select"
            s["tokens"] = float(s["tokens"])
            if abs(sum(p.frac for p in phases) - 1) > 1e-9:
                raise SystemExit(f"scenario {s['name']}: phase fractions sum to {sum(p.frac for p in phases)}")
            scen.append(Scenario(phases=phases, **s))
        d["scenarios"] = scen
        if d.get("generation"):
            d["generation"] = Generation(**d["generation"])
        cfg = LedgerConfig(**d)
        cfg.gpu_h_per_btok, cfg.max_cpu_s = float(cfg.gpu_h_per_btok), float(cfg.max_cpu_s)
        cfg.masked_view_cap = float(cfg.masked_view_cap)
        for p in ("spec", "inventory", "audit"):
            v = getattr(cfg, p)
            if v and not os.path.isabs(v):
                setattr(cfg, p, os.path.join(ROOT, v))
        assert cfg.packing in ("plan", "plain"), cfg.packing
        return cfg


# ------------------------------------------------------------------------------------------------ inventory
def idx_tokens(prefix: str) -> tuple[int, int]:
    """(tokens, documents) of a shard from its .idx (sequence lengths), as Megatron reads it."""
    import numpy as np

    with open(prefix + ".idx", "rb") as f:
        head = f.read(34)
    assert head[:9] == b"MMIDIDX\x00\x00", prefix
    seq_count = int(np.frombuffer(head[18:26], np.uint64)[0])
    doc_count = int(np.frombuffer(head[26:34], np.uint64)[0])
    lengths = np.memmap(prefix + ".idx", mode="r", dtype=np.int32, offset=34, shape=(seq_count,))
    return int(lengths.sum(dtype=np.int64)), doc_count - 1


def cpu_s() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def scan(cfg: LedgerConfig) -> int:
    spec = bam.Spec(cfg.spec)
    inv = json.load(open(cfg.inventory)) if os.path.exists(cfg.inventory) else {}
    shards = inv.setdefault("shards", {})
    rows = bam.load_base(spec)
    path_map = [tuple(x.split("=", 1)) for x in cfg.path_map]
    base = []
    for w, p, src, g in rows:
        base.append((w, bam.map_path(p, path_map), src, g))
    extras = []
    for g, gd in spec.groups.items():
        for e in gd.get("extra") or []:
            pat = e["glob"] if os.path.isabs(e["glob"]) else os.path.join(spec.data_root, e["glob"])
            if pat.endswith(".idx"):
                idx = sorted(glob.glob(pat, recursive=True))
            else:
                idx = sorted(glob.glob(pat + ".idx", recursive=True)) or sorted(
                    glob.glob(pat.rstrip("/") + "/**/*.idx", recursive=True))
            # held-out valid splits of the chat tool are not training data
            idx = [i for i in idx if "/valid/" not in i]
            extras.append((g, e["name"], [i[:-4] for i in idx]))
    todo = [p for _, p, _, _ in base] + [p for _, _, ps in extras for p in ps]
    t0 = cpu_s()
    n_new = 0
    for p in todo:
        if p in shards:
            continue
        if cpu_s() - t0 > cfg.max_cpu_s:
            break
        if not os.path.exists(p + ".idx"):
            shards[p] = None
            continue
        tok, docs = idx_tokens(p)
        loss = tok
        if os.path.exists(p + ".lossmask.json"):
            lm = json.load(open(p + ".lossmask.json"))
            loss = int(lm.get("loss_tokens", tok))
        shards[p] = [tok, loss, docs]
        n_new += 1
        if n_new % 20 == 0:
            _save(cfg.inventory, inv)
    done = all(p in shards for p in todo)
    inv["base"] = [[w, p, s, g] for w, p, s, g in base]
    inv["extras"] = [[g, n, ps] for g, n, ps in extras]
    inv.update({"spec": cfg.spec, "spec_sha256": bam.sha256_file(cfg.spec), "path_map": cfg.path_map,
                "complete": done, "updated": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    _save(cfg.inventory, inv)
    left = sum(p not in shards for p in todo)
    print(f"scan: {len(todo) - left}/{len(todo)} shards ({n_new} new, {cpu_s() - t0:.0f} s CPU)"
          + ("" if done else " -> run again (exit 3)"), flush=True)
    return 0 if done else 3


def _save(path: str, inv: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    bam.write_atomic(path, json.dumps(inv))


# ------------------------------------------------------------------------------------------------ model
class Inventory:
    def __init__(self, path: str):
        d = json.load(open(path))
        if not d.get("complete"):
            raise SystemExit(f"{path}: the scan is not complete (run scan again)")
        sh = d["shards"]
        self.src_tokens: dict[str, int] = {}
        self.src_group: dict[str, str] = {}
        self.base_w: dict[str, float] = {}
        for w, p, s, g in d["base"]:
            self.src_tokens[s] = self.src_tokens.get(s, 0) + (sh[p][0] if sh.get(p) else 0)
            self.src_group[s] = g
            self.base_w[s] = self.base_w.get(s, 0.0) + w
        self.extra: dict[str, dict] = {}
        for g, n, ps in d["extras"]:
            got = [sh[p] for p in ps if sh.get(p)]
            per_ds: dict[str, list] = {}
            for p in ps:
                if sh.get(p):
                    ds = os.path.basename(os.path.dirname(p))
                    a = per_ds.setdefault(ds, [0, 0, 0])
                    for i in range(3):
                        a[i] += sh[p][i]
            self.extra[n] = {"group": g, "tokens": sum(x[0] for x in got), "loss": sum(x[1] for x in got),
                             "docs": sum(x[2] for x in got), "datasets": per_ds}
        self.updated = d.get("updated", "")

    def base_group_shares(self) -> OrderedDict:
        tot = sum(self.base_w.values())
        out: OrderedDict[str, float] = OrderedDict()
        for s, w in self.base_w.items():
            g = self.src_group[s]
            out[g] = out.get(g, 0.0) + w / tot
        return out


def phase_group_shares(spec: bam.Spec, inv: Inventory, ph: Phase) -> OrderedDict:
    arm = dict(spec.arms[ph.arm]) if ph.arm else {}
    if ph.shares:
        arm = {k: v for k, v in arm.items() if k not in ("boost",)}
        arm["shares"] = {**(arm.get("shares") or {}), **ph.shares}
    ref = bam.reference_shares(spec, inv.base_group_shares(), arm)
    return bam.arm_group_shares(spec, ref, arm)


VIEW = "CHv:"          # prefix of a masked view's extra name


def load_audit(cfg: LedgerConfig, inv: Inventory) -> dict:
    """The audit's per-source results; adds every source's masked view to the inventory as an extra of CH."""
    if not cfg.audit:
        return {}
    if not os.path.exists(cfg.audit):
        print(f"[ledger] no audit report at {cfg.audit}: scenarios with masked_views will fail", file=sys.stderr)
        return {}
    a = json.load(open(cfg.audit))["sources"]
    for s, r in a.items():
        inv.extra[VIEW + s] = {"group": "CH", "tokens": int(r["masked_tokens"]), "loss": int(r["loss_tokens"]),
                               "docs": 0, "datasets": {}}
    return a


def moved_sources(mv: MaskedViews, audit: dict, inv: Inventory) -> list[str]:
    """The selection rule of build_anneal_mix.select_view_sources (chatml_clean = scope clean, chatml_all = all)."""
    scope = "all" if mv.select == "chatml_all" else "clean"
    out = bam.select_view_sources(audit, scope, mv.exclude, set(inv.src_group), 0.5, mv.sources)
    missing = [s for s in out if VIEW + s not in inv.extra]
    if missing:
        raise SystemExit(f"masked views without audit data: {missing}")
    return sorted(out)


def apply_masked_views(spec: bam.Spec, inv: Inventory, ph: Phase, shares: OrderedDict, moved: list[str]) -> OrderedDict:
    """Moved sources leave their base group; the freed share goes to the other non-fixed groups pro rata
    (build_anneal_mix.move_view_sources; fixed = the spec's / arm's fixed groups + the groups the phase sets)."""
    arm = spec.arms.get(ph.arm, {}) if ph.arm else {}
    fixed = set(arm.get("fixed", spec.fixed)) | set(arm.get("shares") or {}) | set(ph.shares)
    return bam.move_view_sources(shares, inv.src_group, inv.base_w, moved, fixed)


def ledger(cfg: LedgerConfig, inv: Inventory) -> dict:
    spec = bam.Spec(cfg.spec)
    ret = cfg.retention.get(cfg.packing, {})
    out = {"scenarios": [], "components": {}, "inventory_updated": inv.updated, "packing": cfg.packing}
    audit = load_audit(cfg, inv)

    def loss_frac(name: str, g: str) -> float:
        e = inv.extra.get(name)
        if e and e["tokens"]:
            return e["loss"] / e["tokens"]
        return float(cfg.loss_frac_default.get(name, cfg.loss_frac_default.get("chat" if g == "CH" else "text", 1.0)))

    def retention(name: str, g: str) -> float:
        if g != "CH":
            return 1.0
        for k, v in ret.items():
            if k != "default" and k in name:
                return float(v)
        return float(ret.get("default", 1.0))

    for sc in cfg.scenarios:
        S = {"name": sc.name, "tokens": sc.tokens, "note": sc.note, "reference": sc.reference, "phases": [],
             "extra_sampled": {}, "extra_sampled_today": {}, "src_sampled": {}}
        for ph in sc.phases:
            T = sc.tokens * ph.frac
            shares = phase_group_shares(spec, inv, ph)
            moved = moved_sources(ph.masked_views, audit, inv) if ph.masked_views else []
            if moved:
                shares = apply_masked_views(spec, inv, ph, shares, moved)
            arm = spec.arms.get(ph.arm, {}) if ph.arm else {}
            over = {**(arm.get("extra_fractions") or {}), **ph.extra_fractions}
            if ph.extras:
                use_extras = set(ph.extras)
            else:   # as build_anneal_mix.build_arm: the groups the phase changes against its reference
                ref = bam.reference_shares(spec, inv.base_group_shares(), {"shares": dict(ph.shares)} if ph.shares
                                           else dict(arm))
                named = set(arm.get("shares") or {}) | set(arm.get("boost") or {}) | set(ph.shares)
                use_extras = set(arm.get("extras", [g for g in spec.groups
                                                    if (g in named and abs(shares[g] - ref.get(g, 0.0)) > 1e-12)
                                                    or (g in spec.default_shares and shares[g] > 0)]))
            P = {"name": ph.name, "frac": ph.frac, "tokens": T, "shares": dict(shares), "groups": {},
                 "nodes": ph.nodes, "moved": moved}
            sup_tot = kept_tot = 0.0
            for g, gs in shares.items():
                if gs <= 0:
                    continue
                gd = spec.groups[g]
                ext = [(e["name"], float(over.get(e["name"], e["group_fraction"])))
                       for e in (gd.get("extra") or [])] if g in use_extras else []
                if g == "CH" and moved:
                    # the views replace CH_v8_sft_masked (the same documents) and take `fraction` of CH
                    mv = ph.masked_views
                    ext = [(n, f) for n, f in ext if n not in spec.views["replaces"] and f > 0]
                    fe = sum(f for _, f in ext)
                    ext = [(n, (1 - mv.fraction) * f / fe) for n, f in ext] if fe else []
                    wv = {s: (inv.base_w[s] if mv.split == "weight" else inv.extra[VIEW + s]["tokens"]) for s in moved}
                    tw = sum(wv.values())
                    ext += [(VIEW + s, (mv.fraction if fe else 1.0) * wv[s] / tw) for s in moved]
                srcs = [s for s in inv.src_group if inv.src_group[s] == g and s not in moved]
                ext_frac = sum(f for _, f in ext)
                base_frac = (1.0 - ext_frac) if srcs else 0.0
                planned = {n: (f if srcs else f / ext_frac) for n, f in ext} if ext_frac else {}
                exist = {n: f for n, f in ext if inv.extra.get(n, {}).get("tokens")}
                if g == "CH" and moved:
                    # as build_anneal_mix: the views keep `fraction` of CH (all of it when no other block exists);
                    # the blocks that exist share the rest
                    fv = sum(f for n, f in exist.items() if not n.startswith(VIEW))
                    vf = ph.masked_views.fraction if fv > 0 else 1.0
                    wv = sum(f for n, f in exist.items() if n.startswith(VIEW))
                    exist = {n: (vf * f / wv if n.startswith(VIEW) else (1 - vf) * f / fv) for n, f in exist.items()}
                ex_frac = sum(exist.values())
                today = ({n: f for n, f in exist.items()} if srcs else
                         {n: f / ex_frac for n, f in exist.items()}) if ex_frac else {}
                Gd = {"share": gs, "sampled": gs * T, "extras": {}, "base": {}}
                sup = kept = 0.0
                for n, f in planned.items():
                    smp = gs * T * f
                    lf, rt = loss_frac(n, g), retention(n, g)
                    e = inv.extra.get(n, {})
                    Gd["extras"][n] = {"sampled": smp, "unique": e.get("tokens", 0), "loss_frac": lf,
                                       "retention": rt, "supervised": smp * lf * rt,
                                       "sampled_today": gs * T * today.get(n, 0.0)}
                    S["extra_sampled"][n] = S["extra_sampled"].get(n, 0.0) + smp
                    S["extra_sampled_today"][n] = S["extra_sampled_today"].get(n, 0.0) + gs * T * today.get(n, 0.0)
                    sup += smp * lf * rt
                    kept += smp * lf * rt
                if srcs:
                    wtot = sum(inv.base_w[s] for s in srcs)
                    for s in srcs:
                        smp = gs * T * base_frac * inv.base_w[s] / wtot
                        Gd["base"][s] = {"sampled": smp, "unique": inv.src_tokens[s]}
                        S["src_sampled"][s] = S["src_sampled"].get(s, 0.0) + smp
                        sup += smp
                        kept += smp
                Gd["supervised"] = sup
                P["groups"][g] = Gd
                sup_tot += sup
                kept_tot += kept
            P["supervised"] = sup_tot
            P["gpu_h"] = T / 1e9 * cfg.gpu_h_per_btok
            P["gpu_h_per_b_sup"] = P["gpu_h"] / (sup_tot / 1e9) if sup_tot else None
            ch = P["groups"].get("CH")
            P["chat_sampled"] = ch["sampled"] if ch else 0.0
            P["chat_supervised"] = ch["supervised"] if ch else 0.0
            P["gpu_h_per_b_chat_sup"] = (P["chat_sampled"] / 1e9 * cfg.gpu_h_per_btok / (P["chat_supervised"] / 1e9)
                                         if ch and ch["supervised"] else None)
            S["phases"].append(P)
        # scenario totals + epochs
        S["supervised"] = sum(p["supervised"] for p in S["phases"])
        S["gpu_h"] = sum(p["gpu_h"] for p in S["phases"])
        S["chat_sampled"] = sum(p["chat_sampled"] for p in S["phases"])
        S["chat_supervised"] = sum(p["chat_supervised"] for p in S["phases"])
        S["epochs_today"] = {n: (v / inv.extra[n]["tokens"]) for n, v in S["extra_sampled_today"].items()
                             if inv.extra.get(n, {}).get("tokens")}
        S["max_base_epochs"] = {}
        for s, v in S["src_sampled"].items():
            g = inv.src_group[s]
            ep = v / inv.src_tokens[s] if inv.src_tokens[s] else float("inf")
            if ep > S["max_base_epochs"].get(g, (0, ""))[0]:
                S["max_base_epochs"][g] = (ep, s)
        vw = {n: v / inv.extra[n]["tokens"] for n, v in S["extra_sampled"].items()
              if n.startswith(VIEW) and inv.extra[n]["tokens"]}
        S["max_view_epochs"] = max(((e, n) for n, e in vw.items()), default=None)
        S["needs"] = {}
        for n, v in S["extra_sampled"].items():
            cap = cfg.masked_view_cap if n.startswith(VIEW) else (spec.extra_cap.get(n) or 1.0)
            have = inv.extra.get(n, {}).get("tokens", 0)
            S["needs"][n] = {"sampled": v, "cap": cap, "needed_unique": v / cap, "exists": have,
                             "gap": max(0.0, v / cap - have)}
        out["scenarios"].append(S)
    return out


# ------------------------------------------------------------------------------------------------ tables
def B(x) -> str:
    return "–" if x is None else (f"{x / 1e9:,.1f}" if abs(x) >= 1e10 else f"{x / 1e9:,.2f}")


def markdown(cfg: LedgerConfig, L: dict, inv: Inventory) -> str:
    out = []
    out.append(f"Inventory scanned {L['inventory_updated']}; packing `{L['packing']}`; {cfg.gpu_h_per_btok:g} GPU-h per 1B "
               "tokens. B = billions of tokens.\n")
    out.append("| scenario | tokens | phases: CH share | chat sampled | supervised (all) | chat supervised | GPU-h | "
               "GPU-h / 1B sup. | GPU-h / 1B chat sup. | max epochs of an existing extra (a build today) |")
    out.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|")
    for S in L["scenarios"]:
        ph = ", ".join(f"{p['name']} {100 * p['frac']:.0f} %: {100 * p['shares'].get('CH', 0):.0f} %" for p in S["phases"])
        ch_gpu = S["chat_sampled"] / 1e9 * cfg.gpu_h_per_btok
        ep = max(S["epochs_today"].items(), key=lambda x: x[1]) if S["epochs_today"] else None
        name = S["name"] + (" (ref.)" if S["reference"] else "")
        out.append(f"| {name} | {B(S['tokens'])} | {ph} | {B(S['chat_sampled'])} | {B(S['supervised'])} | "
                   f"{B(S['chat_supervised'])} | {S['gpu_h']:,.0f} | "
                   f"{S['gpu_h'] / (S['supervised'] / 1e9):.1f} | "
                   f"{(ch_gpu / (S['chat_supervised'] / 1e9)) if S['chat_supervised'] else float('nan'):.1f} | "
                   f"{'' if not ep else f'{ep[1]:.1f}x {ep[0]}'} |")
    # needs vs exists
    comps = cfg.components or {}
    names = [S["name"] for S in L["scenarios"]]
    out.append("\nNeeded unique tokens at the epoch cap (phases summed) vs what exists (B; **bold** = gap):\n")
    out.append("| component | cap | exists | " + " | ".join(names) + " |")
    out.append("|---|---:|---:|" + "---:|" * len(names))
    for label, members in comps.items():
        members = expand_members(members, inv)
        have = sum(inv.extra.get(m, {}).get("tokens", 0) for m in members)
        caps = {L["scenarios"][0]["needs"].get(m, {}).get("cap") for m in members} if L["scenarios"] else set()
        cells = []
        for S in L["scenarios"]:
            need = sum(S["needs"].get(m, {}).get("needed_unique", 0.0) for m in members)
            cells.append(f"**{B(need)}**" if need > have * (1 + 1e-9) else B(need))
        cap = "/".join(f"{c:g}" for c in sorted(c for c in caps if c))
        out.append(f"| {label} | {cap} | {B(have)} | " + " | ".join(cells) + " |")
    # per phase detail of the non-reference scenarios
    out.append("\nPer phase (sampled / supervised B; epochs = sampled / unique, base sources: the max per group):\n")
    out.append("| scenario / phase | tokens | " + " | ".join(spec_groups(L)) + " | supervised | GPU-h / 1B sup. |")
    out.append("|---|---:|" + "---:|" * len(spec_groups(L)) + "---:|---:|")
    for S in L["scenarios"]:
        for p in S["phases"]:
            cells = []
            for g in spec_groups(L):
                Gd = p["groups"].get(g)
                cells.append("–" if not Gd else f"{100 * Gd['share']:.1f} % · {B(Gd['sampled'])} / {B(Gd['supervised'])}")
            out.append(f"| {S['name']} / {p['name']} | {B(p['tokens'])} | " + " | ".join(cells) +
                       f" | {B(p['supervised'])} | {p['gpu_h_per_b_sup']:.1f} |")
    mv = [S for S in L["scenarios"] if any(p.get("moved") for p in S["phases"])]
    if mv:
        out.append("\nMasked G4 views (moved out of G4 into CH; sampled B / unique B = epochs):\n")
        for S in mv:
            moved = sorted({m for p in S["phases"] for m in p.get("moved", [])})
            cells = []
            for m in moved:
                n = VIEW + m
                u = inv.extra[n]["tokens"]
                smp = S["extra_sampled"].get(n, 0.0)
                cells.append(f"{m} {B(smp)}/{B(u)} = {smp / u if u else float('inf'):.2f}x")
            out.append(f"- {S['name']}: " + "; ".join(cells))
    out += generation_markdown(cfg, L.get("generation", {}))
    out.append("\nEffective epochs of the base groups' most-repeated source per scenario: " + "; ".join(
        f"{S['name']}: " + ", ".join(f"{g} {ep:.3f} ({s})" for g, (ep, s) in sorted(S["max_base_epochs"].items()))
        for S in L["scenarios"] if not S["reference"]) + ".")
    return "\n".join(out) + "\n"


def expand_members(members: list, inv: Inventory) -> list[str]:
    """Component members; shell patterns (e.g. "CHv:*") match the inventory's extras."""
    out: list[str] = []
    for m in members:
        out += sorted(n for n in inv.extra if fnmatch.fnmatchcase(n, m)) if any(c in m for c in "*?[") else [m]
    return out


def generation_budget(cfg: LedgerConfig, L: dict, inv: Inventory) -> dict:
    """Per scenario and component of generation.cost: the unique-token gap and what generating it costs."""
    G = cfg.generation
    if not G or not G.cost:
        return {}
    gph = G.gpus_per_server * 1e9 / G.tok_s_per_server / 3600 * G.prefill_factor   # GPU-h per 1B generated
    fleet_per_day = G.servers * G.tok_s_per_server * 86400 / G.prefill_factor       # generated tokens per day
    names = G.scenarios or [S["name"] for S in L["scenarios"] if not S["reference"]]
    out = {"gpu_h_per_b_generated": gph, "fleet_generated_per_day": fleet_per_day, "scenarios": {}}
    for S in L["scenarios"]:
        if S["name"] not in names:
            continue
        rows, tot = {}, {"gap": 0.0, "generated": 0.0, "gpu_h": 0.0}
        for label, ratio in G.cost.items():
            members = expand_members(cfg.components.get(label, [label]), inv)
            have = sum(inv.extra.get(m, {}).get("tokens", 0) for m in members)
            need = sum(S["needs"].get(m, {}).get("needed_unique", 0.0) for m in members)
            gap = sum(S["needs"].get(m, {}).get("gap", 0.0) for m in members)     # per member: no netting
            gen = gap * float(ratio)
            r = {"need": need, "have": have, "gap": gap, "ratio": float(ratio), "generated": gen,
                 "gpu_h": gen / 1e9 * gph, "fleet_days": gen / fleet_per_day}
            rows[label] = r
            for k in tot:
                tot[k] += r[k]
        tot["fleet_days"] = tot["generated"] / fleet_per_day
        out["scenarios"][S["name"]] = {"rows": rows, "total": tot}
    return out


def generation_markdown(cfg: LedgerConfig, gb: dict) -> list[str]:
    if not gb:
        return []
    G = cfg.generation
    out = [f"\nGeneration budget (gap = needed unique - exists, B; generated = gap x generated-per-kept; "
           f"{gb['gpu_h_per_b_generated']:.0f} GPU-h per 1B generated = {G.gpus_per_server} GPUs / "
           f"{G.tok_s_per_server:,.0f} tok/s per server x {G.prefill_factor:g} prefill; fleet = {G.servers} servers = "
           f"{gb['fleet_generated_per_day'] / 1e9:.1f} B generated per day):\n"]
    for name, d in gb["scenarios"].items():
        out.append(f"**{name}**\n")
        out.append("| component | needed | exists | gap | generated / kept | generated | GPU-h | fleet days |")
        out.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, r in d["rows"].items():
            out.append(f"| {label} | {B(r['need'])} | {B(r['have'])} | {B(r['gap'])} | {r['ratio']:.2f} | "
                       f"{B(r['generated'])} | {r['gpu_h']:,.0f} | {r['fleet_days']:.1f} |")
        t = d["total"]
        out.append(f"| **total** | | | **{B(t['gap'])}** | | **{B(t['generated'])}** | **{t['gpu_h']:,.0f}** | "
                   f"**{t['fleet_days']:.1f}** |\n")
    return out


def spec_groups(L: dict) -> list[str]:
    gs: list[str] = []
    for S in L["scenarios"]:
        for p in S["phases"]:
            for g in p["shares"]:
                if g not in gs:
                    gs.append(g)
    return gs


def table(cfg: LedgerConfig, inventory: str, out_md: str, out_json: str) -> int:
    inv = Inventory(inventory or cfg.inventory)
    L = ledger(cfg, inv)
    L["generation"] = generation_budget(cfg, L, inv)
    md = markdown(cfg, L, inv)
    if out_md:
        bam.write_atomic(out_md, md)
    if out_json:
        bam.write_atomic(out_json, json.dumps(L, indent=1, default=str))
    print(md)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "table", "run"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--inventory", default="", help="override the config's inventory path")
    ap.add_argument("--audit", default="", help="override the config's g4_chat_audit report path")
    ap.add_argument("--out-md", default="")
    ap.add_argument("--out-json", default="")
    a = ap.parse_args(argv)
    cfg = LedgerConfig.load(a.config)
    if a.inventory:
        cfg.inventory = a.inventory
    if a.audit:
        cfg.audit = a.audit
    if a.cmd in ("scan", "run"):
        rc = scan(cfg)
        if rc or a.cmd == "scan":
            return rc
    return table(cfg, cfg.inventory, a.out_md, a.out_json)


if __name__ == "__main__":
    sys.exit(main())
