"""Statistics of generator records: kept / dropped (top reasons), turns, tokens of the kept conversations
(total, assistant = loss tokens incl. reasoning, reasoning), generated tokens (all roles, all records incl. the
dropped ones) per kept token, and the GPU-h estimate per 1B kept tokens on the MN5 teacher deployment.

Token counts here are the plain text of the turns with the given counter (the 256k-agent tokenizer in the CLI);
build_chat_mask_data.py's manifest has the exact rendered / loss tokens (template tokens included).
"""

from __future__ import annotations

import collections
from typing import Callable, Mapping, Sequence


def _pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def record_stats(records: Sequence[Mapping], count: Callable[[str], int], gpuh_per_1b_generated: float = 444.0,
                 prefill_overhead: float = 0.2, prefill_cost_ratio: float = 0.1) -> dict:
    """``gpuh_per_1b_kept_tokens`` = generated / kept x gpuh_per_1b_generated x (1 + prefill_overhead), the
    tool_traces.md §7 rule; ``gpuh_per_1b_kept_tokens_prefill`` charges the uncached prompt tokens explicitly at
    ``prefill_cost_ratio`` of a decode token instead (what matters for long-context generation)."""
    by_gen: dict[str, list] = collections.defaultdict(list)
    for r in records:
        by_gen[r["gen"]].append(r)
    out = {}
    for gen, recs in sorted(by_gen.items()):
        kept = [r for r in recs if r.get("keep")]
        drops = collections.Counter(d.split(":")[0] if not d.startswith(("turn", "user", "assistant")) else d
                                    for r in recs for d in r.get("drop", []))
        rows = [row for r in kept for row in r.get("rows", [])]
        tot, asst, reas, users, assts, ans_tok = [], [], [], [], [], []
        modes = collections.Counter()
        langs = collections.Counter()
        levels = collections.Counter()
        for row in rows:
            msgs = row["messages"]
            t = a = rz = 0
            for m in msgs:
                c = count(m.get("content") or "")
                r_ = count(m.get("reasoning_content") or "")
                t += c + r_
                if m["role"] == "assistant":
                    a += c + r_
                    rz += r_
                    ans_tok.append(c)
            tot.append(t)
            asst.append(a)
            reas.append(rz)
            users.append(sum(m["role"] == "user" for m in msgs))
            assts.append(sum(m["role"] == "assistant" for m in msgs))
            meta = row.get("meta") or {}
            lvl = meta.get("thinking_level")
            levels[lvl or ("think" if rz else "no_think")] += 1
            modes["think" if rz else "no_think"] += 1
            langs[meta.get("language") or "en"] += 1
        gen_tok = sum(d.get("completion", 0) for r in recs for d in (r.get("usage") or {}).values())
        prompt_tok = sum(d.get("prompt", 0) for r in recs for d in (r.get("usage") or {}).values())
        cached_tok = sum(d.get("cached", 0) for r in recs for d in (r.get("usage") or {}).values())
        per_role = collections.Counter()
        for r in recs:
            for role, d in (r.get("usage") or {}).items():
                per_role[role] += d.get("completion", 0)
        kept_tok = sum(tot)
        g_per_k = gen_tok / kept_tok if kept_tok else None
        res = {
            "records": len(recs), "kept_records": len(kept), "kept_rate": round(len(kept) / len(recs), 3) if recs else 0,
            "conversations": len(rows),
            "drop_reasons": dict(drops.most_common(12)),
            "user_turns_mean": round(sum(users) / len(users), 2) if users else 0,
            "assistant_turns_mean": round(sum(assts) / len(assts), 2) if assts else 0,
            "tokens_total": kept_tok, "tokens_assistant": sum(asst), "tokens_reasoning": sum(reas),
            "tokens_per_conv_mean": round(kept_tok / len(rows)) if rows else 0,
            "tokens_per_conv_p50": _pct(tot, 0.5), "tokens_per_conv_p90": _pct(tot, 0.9),
            "answer_tokens_p10_p50_p90": [_pct(ans_tok, 0.1), _pct(ans_tok, 0.5), _pct(ans_tok, 0.9)],
            "assistant_fraction": round(sum(asst) / kept_tok, 3) if kept_tok else 0,
            "modes": dict(modes), "levels": dict(levels), "languages": dict(langs.most_common()),
            "generated_tokens": gen_tok, "prompt_tokens": prompt_tok,
            "generated_by_role": dict(per_role),
            "generated_per_kept_token": round(g_per_k, 2) if g_per_k else None,
            "prompt_per_kept_token": round(prompt_tok / kept_tok, 2) if kept_tok else None,
            "gpuh_per_1b_kept_tokens": round(g_per_k * gpuh_per_1b_generated * (1 + prefill_overhead))
            if g_per_k else None,
            "cached_prompt_tokens": cached_tok,
            "gpuh_per_1b_kept_tokens_prefill": round((gen_tok + prefill_cost_ratio * (prompt_tok - cached_tok))
                                                     / kept_tok * gpuh_per_1b_generated) if kept_tok else None,
        }
        out[gen] = res
    return out
