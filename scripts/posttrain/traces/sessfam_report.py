#!/usr/bin/env python3
"""Probe report of the session families (docs/nucleus_hybrid_posttraining/session_families.md §4).

    python scripts/posttrain/traces/sessfam_report.py --records output/sessfam_probe/*/sess_*.jsonl \
        --out output/sessfam_probe/report.json [--samples output/sessfam_probe/samples.md] [--tokenizer DIR]

Per family (record ``generator``): attempted, design yield (designs that passed validation / attempted), solve yield
(kept / validated), drop reasons, kept tokens per kept item (tokenizer over the rendered conversation incl. reasoning
and tool turns), generated tokens (all roles' completion tokens, design + assistant + simulators) per kept token,
teacher tokens per attempted item, and diversity: distinct openings (first user message; and its first 6 words),
distinct files / tool-name sets / seed pages. ``--samples`` writes one abridged kept transcript per family.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

DESIGN_DROPS = ("design_invalid", "solution_failed:generate", "solution_failed:reference", "solution_failed:base",
                "solution_failed:feature", "solution_failed:init", "solution_failed:internal",
                "solution_failed:reference_refs", "solution_failed:refusal", "solution_failed:missing_answer",
                "no_readme", "trivial_", "few_cases", "no_task", "hidden_heldout", "no_agreement",
                "design_invalid:plan_request")


def is_design_drop(r: dict) -> bool:
    if r.get("conversation"):
        return False
    return any(str(x).startswith(DESIGN_DROPS) for x in r.get("drop_reasons") or []) or not r.get("conversation")


def render(conv: list) -> str:
    return "\n".join(f"<|{m['role']}|>\n{m.get('content') or ''}" for m in conv)


def opening(r: dict) -> str:
    conv = r.get("conversation") or []
    return next((str(m.get("content") or "") for m in conv if m["role"] == "user"), "")


def skeleton(text: str, n: int = 6) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split()[:n])


def q(xs):
    xs = sorted(xs)
    if not xs:
        return None
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1), "p50": xs[len(xs) // 2], "min": xs[0], "max": xs[-1]}


def summarize(recs: list[dict], tok=None) -> dict:
    out: dict = {}
    by = collections.defaultdict(list)
    for r in recs:
        by[r.get("generator", "?")].append(r)
    for gen, rs in sorted(by.items()):
        designed = [r for r in rs if not is_design_drop(r)]
        kept = [r for r in rs if r.get("keep")]
        drops = collections.Counter()
        for r in rs:
            for x in (r.get("drop_reasons") or (["error"] if r.get("error") else [])):
                drops[str(x).split(":")[0] + (":" + str(x).split(":")[1] if ":" in str(x) else "")] += 1
        gen_tok = sum(int(u.get("completion_tokens", 0)) for r in rs for u in (r.get("usage") or {}).values())
        role_tok = collections.Counter()
        for r in rs:
            for role, u in (r.get("usage") or {}).items():
                role_tok[role] += int(u.get("completion_tokens", 0))
        g = {"attempted": len(rs), "designed": len(designed), "kept": len(kept),
             "design_yield": round(len(designed) / max(1, len(rs)), 3),
             "solve_yield": round(len(kept) / max(1, len(designed)), 3),
             "keep_rate": round(len(kept) / max(1, len(rs)), 3),
             "drop_reasons": dict(drops.most_common()), "completion_tokens_by_role": dict(role_tok),
             "completion_tokens_per_attempt": round(gen_tok / max(1, len(rs))),
             "repair_rounds": dict(collections.Counter(
                 str(((r.get("meta") or {}).get("validation") or {}).get("repair_rounds")) for r in rs))}
        if tok is not None and kept:
            kt = [len(tok.encode(render(r["conversation"]))) for r in kept]
            g["kept_tokens"] = q(kt)
            g["generated_per_kept_token"] = round(gen_tok / max(1, sum(kt)), 2)
            g["kept_tokens_per_attempt"] = round(sum(kt) / max(1, len(rs)))
        ops = [opening(r) for r in kept]
        g["diversity"] = {
            "kept_distinct_openings": len(set(ops)), "kept_distinct_opening_skeletons": len({skeleton(o) for o in ops}),
            "designed_distinct_files": len({h for r in rs for h in ((r.get("meta") or {}).get("file_sha") or [])}),
            "kept_distinct_tool_sets": len({tuple(sorted(t["function"]["name"] for t in r.get("tools") or []))
                                            for r in kept}),
            "kept_distinct_services": len({(r.get("meta") or {}).get("service") for r in kept}),
            "kept_distinct_seed_pages": len({(r.get("meta") or {}).get("seed_url") for r in kept} - {None}),
            "kept_user_turns": q([sum(m["role"] == "user" for m in r["conversation"]) for r in kept]),
            "kept_tool_calls": q([int((r.get("stats") or {}).get("tool_calls", 0)) for r in kept]),
        }
        searched = [r for r in rs if (r.get("meta") or {}).get("search")]
        if searched:      # context-gathering families (sess_explore_*): search efficiency + sample selection
            kq = [qq for r in kept for qq in r["meta"]["search"]["per_question"]]
            smp = [r["meta"].get("samples") or [] for r in searched]
            g["search"] = {
                "calls_per_question": q([x["calls"] for x in kq]),
                "discovery_per_question": q([x["discovery"] for x in kq]),
                "reads_per_question": q([x["reads"] for x in kq]),
                "results_to_needle": q([x["calls_to_needle"] for x in kq if x["calls_to_needle"]]),
                "evidence_read_share": round(sum(x["evidence_read"] for x in kq) / max(1, len(kq)), 3),
                "workspace_files": q([int((r["meta"].get("validation") or {}).get("n_files") or 0) for r in kept]),
                "first_sample_kept": sum(bool(sm and sm[0]["keep"]) for sm in smp),
                "any_sample_kept": sum(any(x["keep"] for x in sm) for sm in smp),
                "first_sample_calls": q([sm[0]["calls"] for sm in smp if sm and sm[0]["keep"]]),
                "selected_calls": q([r["meta"]["search"]["calls"] for r in kept]),
                "sample_drops": dict(collections.Counter(d for sm in smp for x in sm for d in (x["drop"] or []))),
            }
        out[gen] = g
    return out


def samples_md(recs: list[dict], max_chars: int = 900) -> str:
    out = []
    seen = set()
    for r in recs:
        gen = r.get("generator")
        if not r.get("keep") or gen in seen:
            continue
        seen.add(gen)
        out.append(f"### {gen} -- {r['item_id']}\n")
        out.append(f"facets: `{json.dumps((r.get('meta') or {}).get('facets'), ensure_ascii=False)[:400]}`\n")
        for m in r["conversation"]:
            c = str(m.get("content") or "")
            if m["role"] == "system":
                c = c[:300] + " [...]"
            elif len(c) > max_chars:
                c = c[: max_chars // 2] + f"\n[... {len(c) - max_chars} chars ...]\n" + c[-max_chars // 2:]
            out.append(f"**{m['role']}**\n\n```\n{c}\n```\n")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--tokenizer", default=os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"))
    a = ap.parse_args(argv)
    recs = []
    for pat in a.records:
        for p in sorted(glob.glob(pat)):
            recs += [json.loads(line) for line in open(p) if line.strip()]
    tok = None
    if a.tokenizer and os.path.exists(os.path.join(a.tokenizer, "tokenizer.json")):
        from tokenizers import Tokenizer

        class _T:
            def __init__(self, t):
                self.t = t

            def encode(self, s):
                return self.t.encode(s).ids

        tok = _T(Tokenizer.from_file(os.path.join(a.tokenizer, "tokenizer.json")))
    s = summarize(recs, tok)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(s, indent=1, ensure_ascii=False))
    print(json.dumps(s, indent=1, ensure_ascii=False))
    if a.samples:
        Path(a.samples).write_text(samples_md(recs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
