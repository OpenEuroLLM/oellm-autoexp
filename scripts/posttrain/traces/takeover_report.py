#!/usr/bin/env python3
"""Student-takeover records -> first-error rates, takeover success, examples (student_takeover.md §7).

    python scripts/posttrain/traces/takeover_report.py report --records 'output/takeover_probe/*/*.jsonl' \
        --out output/takeover_probe/report.json --samples output/takeover_probe/samples.md
    # probe items: the written prompts of earlier spec probes ({"id", "prompt"[, "lang"]})
    python scripts/posttrain/traces/takeover_report.py items --records output/cool2t_spec_probe/mtif_spec/spec_mtif.jsonl \
        --out output/takeover_probe/items/mtif.jsonl [--n 20]

Per task (record ``gen``): records, design drops (sessions), student rollouts, student clean / first error (rate,
kinds, turn / step), takeover rows kept, takeover failed (reasons), student turns per kept row, tokens per role.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def read(patterns: list[str]) -> list[dict]:
    out = []
    for p in patterns:
        for f in sorted(glob.glob(p)):
            if f.endswith((".steps.jsonl", "_provenance.jsonl")):
                continue
            for line in open(f, encoding="utf-8"):
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if str(r.get("gen", "")).startswith("takeover_"):
                        out.append(r)
    return out


def _rate(a: int, b: int) -> float | None:
    return round(a / b, 3) if b else None


def summarize(recs: list[dict]) -> dict:
    by = collections.defaultdict(list)
    for r in recs:
        by[r["gen"]].append(r)
    res = {}
    for gen, rs in sorted(by.items()):
        design = [r for r in rs if (r.get("meta") or {}).get("stage") == "design"]
        err = [r for r in rs if any(str(d).startswith("exception") for d in r.get("drop") or [])]
        rolled = [r for r in rs if r not in design and r not in err and "student_clean" in (r.get("meta") or {})]
        clean = [r for r in rolled if r["meta"].get("student_clean")]
        failed = [r for r in rolled if not r["meta"].get("student_clean")]
        kept = [r for r in rs if r.get("keep")]
        tried = [r for r in failed if r["meta"].get("takeover_mode") or "takeover:failed" in (r.get("drop") or [])]
        kinds = collections.Counter((r["meta"].get("first_error") or {}).get("kind") for r in failed)
        where = collections.Counter(str((r["meta"].get("first_error") or {}).get("turn",
                                        (r["meta"].get("first_error") or {}).get("step"))) for r in failed)
        drops = collections.Counter(d for r in rs if not r.get("keep") for d in (r.get("drop") or ["?"]))
        usage: dict = {}
        for r in rs:
            for role, d in (r.get("usage") or {}).items():
                acc = usage.setdefault(role, {"prompt": 0, "completion": 0})
                acc["prompt"] += int(d.get("prompt", 0))
                acc["completion"] += int(d.get("completion", 0))
        stu = [r["meta"].get("n_student_turns", 0) for r in kept]
        trained = [sum(m.get("role") == "assistant" and m.get("train") is not False
                       for m in r["rows"][0]["messages"]) for r in kept if r.get("rows")]
        res[gen] = {
            "records": len(rs), "design_drops": len(design), "exceptions": len(err), "student_rollouts": len(rolled),
            "student_clean": len(clean), "first_error_rate": _rate(len(failed), len(rolled)),
            "first_error_kinds": dict(kinds.most_common()), "first_error_at": dict(sorted(where.items())),
            "takeover_attempted": len(tried), "takeover_kept": len(kept),
            "takeover_success": _rate(len(kept), len(tried)),
            "takeover_modes": dict(collections.Counter(r["meta"].get("takeover_mode") for r in kept)),
            "student_turns_per_kept_row": round(sum(stu) / len(stu), 2) if stu else None,
            "trained_turns_per_kept_row": round(sum(trained) / len(trained), 2) if trained else None,
            "drop_reasons": dict(drops.most_common()), "usage": usage,
            "completion_tokens_per_kept_row": {role: round(d["completion"] / max(1, len(kept)))
                                               for role, d in usage.items()},
        }
    return res


def _clip(x, n=700) -> str:
    s = str(x or "")
    return s if len(s) <= n else s[:n] + f" [... {len(s) - n} chars]"


def samples(recs: list[dict], k: int = 2) -> str:
    out = ["# Student takeover: sample rows\n"]
    by = collections.defaultdict(list)
    for r in recs:
        if r.get("keep") and r.get("rows"):
            by[r["gen"]].append(r)
    for gen, rs in sorted(by.items()):
        for r in rs[:k]:
            m = r["meta"]
            out.append(f"## {gen} / {r['item_id']}\n\nfirst error: `{json.dumps(m.get('first_error'))[:300]}`; "
                       f"takeover mode {m.get('takeover_mode')}, student turns {m.get('n_student_turns')}\n")
            for msg in r["rows"][0]["messages"]:
                who = msg["role"] + (" (student, untrained)" if msg.get("train") is False else
                                     " (teacher, trained)" if msg["role"] == "assistant" else "")
                body = _clip(msg.get("content"), 900 if msg["role"] != "system" else 300)
                calls = json.dumps(msg.get("tool_calls"))[:400] if msg.get("tool_calls") else ""
                rsn = f"\n> reasoning: {_clip(msg.get('reasoning_content'), 300)}" if msg.get("reasoning_content") \
                    else ""
                out.append(f"**{who}**{rsn}\n\n```\n{body}{chr(10) + calls if calls else ''}\n```\n")
    return "\n".join(out)


def cmd_report(a) -> int:
    recs = read(a.records)
    res = summarize(recs)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    if a.samples:
        Path(a.samples).write_text(samples(recs, a.k))
    print(json.dumps(res, indent=1))
    return 0


def cmd_items(a) -> int:
    """Written prompts of earlier spec probes -> takeover probe items ({"id", "prompt", "lang"})."""
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as fo:
        for f in a.records:
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                meta = r.get("meta") or {}
                p = meta.get("written_prompt") or meta.get("prompt")
                if not p and r.get("rows") and not meta.get("has_constraints"):    # else the row's first user turn
                    p = next((m["content"] for m in r["rows"][0]["messages"] if m["role"] == "user"), None)
                if not p:
                    continue
                item = {"id": f"to/{r['id']}", "prompt": p, "source": "spec_probe"}
                lang = meta.get("lang") or (meta.get("spec") or {}).get("lang")
                if lang:
                    item["lang"] = lang
                fo.write(json.dumps(item, ensure_ascii=False) + "\n")
                n += 1
                if a.n and n >= a.n:
                    break
    print(n, "items ->", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report")
    p.add_argument("--records", nargs="+", required=True, help="files or globs")
    p.add_argument("--out", default=None)
    p.add_argument("--samples", default=None)
    p.add_argument("--k", type=int, default=2, help="sample rows per task")
    p.set_defaults(fn=cmd_report)
    p = sub.add_parser("items")
    p.add_argument("--records", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=0)
    p.set_defaults(fn=cmd_items)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
