#!/usr/bin/env python
"""Per-condition report of the bridge reasoning-language policy (synthetic_data.md §1.4) + the prior-context rate of
written spec prompts (cool2t_items.md §8.5). Reads synthgen records (SpecGenerator mode bridge / nothink); tokens
with tokenizer-256k-agent (chars / 4 without it).

    python scripts/posttrain/traces/bridge_lang_report.py --records NEW_BRIDGE.jsonl [--baseline OLD_BRIDGE.jsonl] \
        [--prompts NEW_NOTHINK.jsonl ...] [--prompts-baseline OLD_NOTHINK.jsonl ...] --out conditions.json
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def read(path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def counter(tokenizer: str):
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(Path(tokenizer).expanduser()))
        return lambda s: len(tok(s, add_special_tokens=False)["input_ids"]) if s else 0
    except Exception as e:  # noqa: BLE001
        print("tokenizer unavailable, chars/4:", e, file=sys.stderr)
        return lambda s: max(1, len(s) // 4) if s else 0


def group_stats(recs: list[dict], count) -> dict:
    from oellm_autoexp.traces.synth.stats import record_stats

    if not recs:
        return {}
    st = next(iter(record_stats(recs, count).values()))
    n = len(recs)
    kept = [r for r in recs if r.get("keep")]
    return {"attempted": n, "kept": len(kept), "kept_rate": round(len(kept) / n, 3),
            "kept_tokens_per_item": round(st["tokens_total"] / n), "tokens_per_kept": st["tokens_per_conv_mean"],
            "generated_per_kept_token": st["generated_per_kept_token"],
            "gpuh_per_1b_kept_tokens": st["gpuh_per_1b_kept_tokens"],
            "drops": dict(collections.Counter(d for r in recs for d in r.get("drop", []))),
            "reasoning_lang": dict(collections.Counter(
                "input" if (r["meta"].get("reasoning_lang") == r["meta"].get("lang") and r["meta"].get("lang") != "en")
                else str(r["meta"].get("reasoning_lang")) for r in kept)),
            "tries": dict(collections.Counter(int(r["meta"].get("tries") or 1) for r in kept)),
            "lang_check": dict(collections.Counter(str(r["meta"].get("lang_check")) for r in kept))}


def bridge_report(recs: list[dict], count) -> dict:
    out = {"all": group_stats(recs, count)}
    writer = [r for r in recs if r.get("meta", {}).get("reasoning_condition")]
    out["writer_dropped"] = len(recs) - len(writer)
    by = collections.defaultdict(list)
    for r in writer:
        m = r["meta"]
        key = m["reasoning_condition"]
        if key == "free":
            key += "+hidden_note" if m.get("hidden_note") else "+no_note"
        if key == "instr_other":
            key += "=input" if m.get("instructed_reasoning_lang") == m.get("lang") else "=other"
        by[key].append(r)
    out["by_condition"] = {k: group_stats(v, count) for k, v in sorted(by.items())}
    out["by_placement"] = {k: group_stats([r for r in writer if r["meta"].get("instruction_placement") == k], count)
                           for k in ("system", "user")}
    langs = collections.defaultdict(lambda: [0, 0])
    for r in writer:
        langs[r["meta"].get("lang")][0] += 1
        langs[r["meta"].get("lang")][1] += bool(r.get("keep"))
    out["by_lang_attempted_kept"] = {k: v for k, v in sorted(langs.items(), key=lambda kv: str(kv[0]))}
    return out


def prompt_report(recs: list[dict]) -> dict:
    from oellm_autoexp.synthgen.generators.spec import PRIOR_CONTEXT

    prompts = []
    for r in recs:
        p = (r.get("meta") or {}).get("written_prompt")
        if not p and r.get("rows"):
            p = next((m.get("content") for m in r["rows"][0]["messages"] if m.get("role") == "user"), None)
        if p:
            prompts.append(p)
    hits = [p[:160] for p in prompts if PRIOR_CONTEXT.search(p)]
    drops = collections.Counter(d for r in recs for d in r.get("drop", []))
    return {"records": len(recs), "written": len(prompts), "prior_context_refs": len(hits), "examples": hits[:5],
            "prompt_prior_context_drops": drops.get("prompt_prior_context", 0),
            "style_remapped": sum(bool((r.get("meta") or {}).get("style_written")) for r in recs),
            "kept": sum(bool(r.get("keep")) for r in recs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", required=True)
    ap.add_argument("--baseline", default=None, help="bridge records of an earlier probe (old policy)")
    ap.add_argument("--prompts", nargs="*", default=[])
    ap.add_argument("--prompts-baseline", nargs="*", default=[])
    ap.add_argument("--tokenizer", default="~/.cache/oellm/tokenizers/tokenizer-256k-agent")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    count = counter(a.tokenizer)
    rep = {"bridge": bridge_report(read(a.records), count)}
    if a.baseline:
        rep["bridge_baseline"] = {"all": group_stats(read(a.baseline), count)}
    rep["prompts"] = {Path(p).parent.name: prompt_report(read(p)) for p in a.prompts}
    rep["prompts_baseline"] = {Path(p).parent.name: prompt_report(read(p)) for p in a.prompts_baseline}
    Path(a.out).write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
