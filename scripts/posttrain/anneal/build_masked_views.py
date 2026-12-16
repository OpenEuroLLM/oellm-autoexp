#!/usr/bin/env python3
"""Masked chat views of G4's ChatML SFT sets over the FRESH document views (cooldown_2t_plan.md §4 step 1):
which sets = build_anneal_mix.py's rule (the g4_chat_audit.py report + the licence scope), the masking =
mask_chatml_shards.py (assistant-only loss sidecars from the token ids; bad targets zeroed), one call per set.

    # plan only (writes nothing): sets, shards, fresh views present, views already masked, tokens
    python scripts/posttrain/anneal/build_masked_views.py --spec config/posttrain/anneal_groups_v1.yaml \
        --scope clean --fresh-tag -137300 --dry-run [--count-tokens]
    # build (the bash-backend job anneal_masked_views_mn5.yaml; CPU, the training image)
    python scripts/posttrain/anneal/build_masked_views.py --spec ... --scope clean --fresh-tag -137300 --workers 16

Paths: every base shard <data_root>/v8ml-stages/s3/<rel> of a chosen set -> its fresh view
<data_root>/v8ml-fresh<TAG>/s3/<rel> (fresh_doc_views.py --out-tag TAG; the decay start decides it) -> its masked view
<data_root>/v8ml-fresh<TAG>-masked/s3/<rel>. The mix builder then uses ``--view-path-map
v8ml-stages/s3=v8ml-fresh<TAG>-masked/s3`` (and ``--path-map v8ml-stages/s3=v8ml-fresh<TAG>/s3`` for the rest).

Resumable (mask_chatml_shards.py skips a view whose .lossmask.json exists); ``--part i --nparts n`` splits the shards
over tasks (default SLURM_PROCID / SLURM_NTASKS). A missing fresh view is an error (run fresh_doc_views.py first;
``--allow-missing`` skips it). Outputs: the views, <out-root>/mask_chatml_summary.tsv (mask_chatml_shards.py) and
<out-root>/masked_views_manifest.<scope>.json (sets, per-set shards / documents with turns / masked fraction /
zeroed bad-target documents from the views' .lossmask.json, the audit sha256, provenance). The plan of a dry run goes
to stdout (and --plan-out).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_anneal_mix as bam  # noqa: E402

STAGE = "v8ml-stages/s3"


def idx_tokens(prefix: str) -> tuple[int, int]:
    """(tokens, documents) of a shard's .idx (token_ledger.idx_tokens)."""
    import token_ledger

    return token_ledger.idx_tokens(prefix)


def plan_views(spec: bam.Spec, rows, audit: dict, scope: str, exclude, sources, fresh_root: str,
               out_root: str) -> dict:
    """{set: [(base prefix, rel, fresh prefix, view prefix)]} of the chosen sets."""
    stage_root = os.path.join(spec.data_root, STAGE)
    chosen = bam.select_view_sources(audit, scope, exclude, {s for *_, s, _ in rows}, spec.views["min_chat_tok"],
                                     sources)
    out: dict[str, list] = {s: [] for s in chosen}
    for _, p, s, _ in rows:
        if s not in out:
            continue
        if not p.startswith(stage_root + "/"):
            raise SystemExit(f"{s}: base shard {p} is not below {stage_root}")
        rel = p[len(stage_root) + 1:]
        out[s].append((p, rel, os.path.join(fresh_root, rel), os.path.join(out_root, rel)))
    return out


def status(plan: dict, count_tokens: bool) -> dict:
    rep = {}
    for s, shards in plan.items():
        r = {"shards": len(shards), "fresh_present": 0, "masked": 0}
        if count_tokens:
            r.update(stage_tokens=0, fresh_tokens=0, fresh_docs=0)
        for p, _, fp, vp in shards:
            fresh = os.path.exists(fp + ".idx")
            r["fresh_present"] += fresh
            r["masked"] += os.path.exists(vp + ".lossmask.json")
            if count_tokens:
                r["stage_tokens"] += idx_tokens(p)[0] if os.path.exists(p + ".idx") else 0
                if fresh:
                    t, d = idx_tokens(fp)
                    r["fresh_tokens"] += t
                    r["fresh_docs"] += d
        rep[s] = r
    return rep


def view_meta(plan: dict) -> dict:
    """Per set: the .lossmask.json counts of its views (written by mask_chatml_shards.py)."""
    out = {}
    for s, shards in plan.items():
        m = {"views": 0, "num_tokens": 0, "docs_with_turns": 0, "zeroed_bad_target_docs": 0, "masked_tokens": 0.0}
        for _, _, _, vp in shards:
            f = vp + ".lossmask.json"
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            m["views"] += 1
            m["num_tokens"] += int(d.get("num_tokens") or 0)
            m["docs_with_turns"] += int(d.get("docs_with_turns") or 0)
            m["zeroed_bad_target_docs"] += int(d.get("zeroed_bad_target_docs") or 0)
            m["masked_tokens"] += float(d.get("masked_fraction") or 0.0) * int(d.get("num_tokens") or 0)
        m["masked_fraction"] = m["masked_tokens"] / m["num_tokens"] if m["num_tokens"] else None
        out[s] = m
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--scope", default="", choices=["", *bam.VIEW_SCOPES],
                    help="licence scope (default: the spec's masked_views.scope)")
    ap.add_argument("--sources", nargs="*", default=None, help="explicit sets instead of the audit rule")
    ap.add_argument("--exclude", nargs="*", default=[], help="excluded on top of the spec's masked_views.exclude")
    ap.add_argument("--audit", default="", help="override the spec's masked_views.audit")
    ap.add_argument("--fresh-tag", default=None, help="fresh views at <data_root>/v8ml-fresh<TAG>/s3 (e.g. -137300)")
    ap.add_argument("--fresh-root", default="", help="instead of --fresh-tag: the fresh view root")
    ap.add_argument("--out-root", default="", help="default: <fresh root>-masked (v8ml-fresh<TAG>-masked/s3)")
    ap.add_argument("--tokenizer", default="/gpfs/projects/ehpc533/users/korbip/data/tokenizers/tokenizer-256k-agent")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--part", type=int, default=int(os.environ.get("SLURM_PROCID", 0)))
    ap.add_argument("--nparts", type=int, default=int(os.environ.get("SLURM_NTASKS", 1)))
    ap.add_argument("--allow-missing", action="store_true", help="skip shards without a fresh view")
    ap.add_argument("--dry-run", action="store_true", help="print the plan, write nothing")
    ap.add_argument("--count-tokens", action="store_true", help="dry run: read the stage / fresh .idx token counts")
    ap.add_argument("--plan-out", default="", help="also write the dry-run plan JSON here")
    a = ap.parse_args(argv)

    spec = bam.Spec(a.spec)
    scope = a.scope or spec.views["scope"]
    audit_path = a.audit or spec.views["audit"]
    audit = bam.load_audit(audit_path)
    if a.fresh_root:
        fresh_root = a.fresh_root.rstrip("/")
    elif a.fresh_tag is not None:
        fresh_root = os.path.join(spec.data_root, f"v8ml-fresh{a.fresh_tag}", "s3")
    else:
        raise SystemExit("--fresh-tag or --fresh-root is required (the fresh views of the decay start)")
    if fresh_root.endswith("/s3"):
        default_out = fresh_root[:-3] + "-masked/s3"
    else:
        default_out = fresh_root + "-masked"
    out_root = (a.out_root or default_out).rstrip("/")
    rows = bam.load_base(spec)
    exclude = sorted(set(spec.views["exclude"]) | set(a.exclude))
    plan = plan_views(spec, rows, audit, scope, exclude, a.sources, fresh_root, out_root)
    rel = os.path.relpath(out_root, spec.data_root)
    head = {"scope": scope, "sets": sorted(plan), "exclude": exclude, "fresh_root": fresh_root, "out_root": out_root,
            "view_path_map": f"{STAGE}={rel}", "audit": audit_path, "audit_sha256": bam.sha256_file(audit_path),
            "audit_usable_B": {s: round(float(audit[s]["masked_tokens"]) / 1e9, 3) for s in plan if s in audit}}

    if a.dry_run:
        rep = {**head, "status": status(plan, a.count_tokens)}
        txt = json.dumps(rep, indent=1)
        print(txt)
        if a.plan_out:
            bam.write_atomic(a.plan_out, txt + "\n")
        tot = sum(r["shards"] for r in rep["status"].values())
        fresh = sum(r["fresh_present"] for r in rep["status"].values())
        done = sum(r["masked"] for r in rep["status"].values())
        print(f"[masked-views] DRY RUN scope {scope}: {len(plan)} sets, {tot} shards, fresh views present {fresh}, "
              f"masked {done}; view path map {head['view_path_map']}", flush=True)
        return 0

    # ---- build: this task's shards, per set one mask_chatml_shards.py call (resumable) ----
    import mask_chatml_shards as mcs

    jobs = [(s, x) for s in sorted(plan) for x in plan[s]]
    mine = jobs[a.part::a.nparts]
    missing = [fp for _, (_, _, fp, _) in mine if not os.path.exists(fp + ".idx")]
    if missing and not a.allow_missing:
        raise SystemExit(f"{len(missing)} fresh view(s) missing (run fresh_doc_views.py --out-tag first), "
                         f"e.g. {missing[0]}")
    t0 = time.time()
    for s in sorted({s for s, _ in mine}):
        rels = [r for s2, (_, r, fp, _) in mine if s2 == s and os.path.exists(fp + ".idx")]
        if not rels:
            continue
        print(f"[masked-views] {s}: {len(rels)} shard(s) -> {out_root}", flush=True)
        mcs.main(["--tokenizer", a.tokenizer, "--src-root", fresh_root, "--out-root", out_root,
                  "--workers", str(a.workers), *[x for r in rels for x in ("--prefix-glob", r)]])
    # the manifest (any task may write it; it reads every view's metadata, so the last writer has the full set)
    man = {**head, "format": "oellm-masked-views-v1", "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "sets_meta": view_meta(plan), "shards": {s: len(v) for s, v in plan.items()},
           "complete": all(os.path.exists(vp + ".lossmask.json") for v in plan.values() for *_, vp in v),
           "provenance": bam.provenance(), "wall_s": round(time.time() - t0)}
    os.makedirs(out_root, exist_ok=True)
    bam.write_atomic(os.path.join(out_root, f"masked_views_manifest.{scope}.json"), json.dumps(man, indent=1) + "\n")
    print(f"[masked-views] part {a.part}/{a.nparts}: {len(mine)} shard(s), complete={man['complete']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
