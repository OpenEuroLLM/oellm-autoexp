#!/usr/bin/env python3
"""Probe report of the wave-2 RC / long-document tasks (docs/nucleus_hybrid_posttraining/rc_longctx_tools_wave2.md §5).

    rclong_report.py --records 'output/rclong_probe/*/*.jsonl' --out output/rclong_probe/report.json \
        [--samples output/rclong_probe/samples.md] [--tokenizer DIR]

Per task: ``rc.summarize`` (keep rate, drops, unanswerable share planned / after labels / kept, label and blind-check
rates, first failing check per dropped conversation, quote verification) plus the volume numbers the plan needs:
kept tokens per kept item and per attempt (tokenizer over the rendered conversation incl. reasoning; context
included), assistant (loss) tokens per kept item, generated (completion) tokens per kept token over ALL attempts,
prompt tokens per attempt (prefill), by role.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def _tok(path: str):
    if path and os.path.exists(os.path.join(path, "tokenizer.json")):
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(os.path.join(path, "tokenizer.json"))
        return lambda s: len(t.encode(s, add_special_tokens=False).ids)
    return lambda s: max(1, len(s) // 4)


def conv_tokens(msgs, count) -> tuple[int, int]:
    """(all tokens, assistant tokens) of a conversation, ~ChatML framing (5 tokens per message)."""
    tot = ast = 0
    for m in msgs:
        n = count((m.get("reasoning_content") or "") + (m.get("content") or "")) + 5
        tot += n
        if m["role"] == "assistant":
            ast += n
    return tot, ast


def report(files: list[str], tokenizer: str) -> dict:
    from oellm_autoexp.synthgen.generators import rc

    count = _tok(tokenizer)
    by_task: dict[str, list[dict]] = collections.defaultdict(list)
    for f in files:
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                by_task[r.get("task") or Path(f).parent.name].append(r)
    out = {}
    for task, recs in sorted(by_task.items()):
        s = rc.summarize(recs)
        kept = [r for r in recs if r.get("keep")]
        toks = [conv_tokens(r["rows"][0]["messages"], count) for r in kept if r.get("rows")]
        comp = collections.Counter()
        prompt = collections.Counter()
        for r in recs:
            for role, u in (r.get("usage") or {}).items():
                comp[role] += int(u.get("completion", 0))
                prompt[role] += int(u.get("prompt", 0))
        kept_tok = sum(t for t, _a in toks)
        s.update({
            "kept_tokens_per_kept": round(kept_tok / max(1, len(toks))),
            "assistant_tokens_per_kept": round(sum(a for _t, a in toks) / max(1, len(toks))),
            "kept_tokens_per_attempt": round(kept_tok / max(1, len(recs))),
            "generated_per_kept_token": round(sum(comp.values()) / max(1, kept_tok), 3),
            "completion_tokens_per_attempt": round(sum(comp.values()) / max(1, len(recs))),
            "prompt_tokens_per_attempt": round(sum(prompt.values()) / max(1, len(recs))),
            "completion_by_role": dict(comp), "prompt_by_role": dict(prompt),
        })
        out[task] = s
    return out


def samples(files: list[str], path: str, per_task: int = 2) -> None:
    lines = ["# RC / long-document probe samples\n"]
    seen = collections.Counter()
    for f in files:
        for line in open(f):
            r = json.loads(line)
            t = r.get("task")
            if not r.get("keep") or seen[t] >= per_task:
                continue
            seen[t] += 1
            lines.append(f"## {t} / {r['id']} ({r['meta'].get('lang')}, {r['meta'].get('kind')}, "
                         f"task {r['meta'].get('task')})\n")
            for m in r["rows"][0]["messages"]:
                c = m.get("content") or ""
                if len(c) > 1500:
                    c = c[:700] + f"\n[... {len(c) - 1400} characters ...]\n" + c[-700:]
                lines.append(f"**{m['role']}**: {c}\n")
    Path(path).write_text("\n".join(lines))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--records", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default=None)
    ap.add_argument("--tokenizer", default=os.path.expanduser("~/.cache/oellm/tokenizers/tokenizer-256k-agent"))
    a = ap.parse_args(argv)
    files = sorted({f for g in a.records for f in glob.glob(g)})
    rep = report(files, a.tokenizer)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    if a.samples:
        samples(files, a.samples)
    for t, s in rep.items():
        print(f"{t}: {s['kept']}/{s['records']} kept, unanswerable kept {s['unanswerable_share_kept']}, "
              f"kept tok/attempt {s['kept_tokens_per_attempt']}, gen/kept {s['generated_per_kept_token']}, "
              f"first failure {s['first_failure']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
