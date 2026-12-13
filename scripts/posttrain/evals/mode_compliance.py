#!/usr/bin/env python3
"""Mode-flag compliance gate: does the model obey "/think" and "/no_think" (docs/nucleus_hybrid_posttraining/
anneal_hub_actions.md §2, README §7)?

The prompt carries ONLY the flag (oellm_autoexp/hf_export/chat_template.py apply_mode_flag = the training data's
form) and the generation prompt "<|im_start|>assistant\\n" without the empty-think prefill, so the model has to
choose the mode itself. Three arms per prompt: think, no_think, and unflagged (the default behaviour).

    # generate (a served export, OpenAI /v1/completions) + score
    python scripts/posttrain/evals/mode_compliance.py run --url http://host:8000 --tokenizer <export dir> \
        --prompts prompts.jsonl [--limit 300] [--max-tokens 4096] --out mode_compliance/
    # score existing generations (rows {"id", "mode": "think"|"no_think"|"none", "samples": [{"text",
    # "finish_reason"}]}, e.g. the chatevals runner's samples.jsonl plus a mode field)
    python scripts/posttrain/evals/mode_compliance.py score --samples a.jsonl [--samples b.jsonl]

prompts.jsonl: {"id", "messages": [...]} or {"id", "prompt": "..."} per line (a "lang" field groups the report).
A sample (the text after "<|im_start|>assistant\\n") complies when
  think:    it opens <think>, the reasoning is non-empty and </think> closes it;
  no_think: it opens with the EMPTY think block "<think>\\n\\n</think>" (or no think block at all).
Reported per mode (and per lang): compliance, unclosed think, cap hits (finish_reason length), median
reasoning chars; unflagged: the think rate. Gate (README §7): compliance >= 0.99 in both modes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

GATE = 0.99


def classify(text: str) -> dict:
    """{'opened', 'closed', 'reasoning_chars', 'empty_think'} of a generated assistant turn."""
    t = text.lstrip()
    if not t.startswith("<think>"):
        return {"opened": False, "closed": False, "reasoning_chars": 0, "empty_think": False}
    body, sep, _ = t[len("<think>"):].partition("</think>")
    return {"opened": True, "closed": bool(sep), "reasoning_chars": len(body.strip()),
            "empty_think": bool(sep) and not body.strip()}


def complies(mode: str, c: dict) -> bool | None:
    if mode == "think":
        return c["opened"] and c["closed"] and c["reasoning_chars"] > 0
    if mode == "no_think":
        return c["empty_think"] or not c["opened"]
    return None


def score(rows: list[dict]) -> dict:
    agg: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        mode = r.get("mode", "none")
        for s in r.get("samples", []):
            c = classify(s.get("text", ""))
            for key in (mode, f"{mode}/{r['lang']}" if r.get("lang") else None):
                if key is None:
                    continue
                a = agg[key]
                a["comply"].append(complies(mode, c))
                a["unclosed"].append(c["opened"] and not c["closed"])
                a["cap"].append(s.get("finish_reason") == "length")
                a["think"].append(c["opened"] and not c["empty_think"])
                a["rchars"].append(c["reasoning_chars"])
    out = {}
    for key, a in sorted(agg.items()):
        n = len(a["unclosed"])
        rc = sorted(a["rchars"])
        res = {"n": n, "unclosed": round(sum(a["unclosed"]) / n, 4), "cap_hits": round(sum(a["cap"]) / n, 4),
               "think_rate": round(sum(a["think"]) / n, 4), "median_reasoning_chars": rc[n // 2]}
        if not key.startswith("none"):
            res["compliance"] = round(sum(bool(x) for x in a["comply"]) / n, 4)
        out[key] = res
    worst = {m: min((v["compliance"], k) for k, v in out.items() if k.split("/")[0] == m and "compliance" in v)
             for m in ("think", "no_think") if m in out}
    out["gate"] = {"threshold": GATE, "pass": all(out[m]["compliance"] >= GATE for m in worst),
                   "worst": {m: {"compliance": w[0], "set": w[1]} for m, w in worst.items()}}
    return out


def _messages(p: dict) -> list[dict]:
    """The prompt turns (trailing assistant turns of a reference conversation cut)."""
    msgs = list(p.get("messages") or [{"role": "user", "content": p["prompt"]}])
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    return msgs


def run(a) -> dict:
    from transformers import AutoTokenizer

    from chatevals.client import CompletionClient
    from oellm_autoexp.hf_export.chat_template import apply_mode_flag, chat_template

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    tpl = chat_template()
    client = CompletionClient(a.url, model=a.model)
    prompts = [json.loads(line) for line in open(a.prompts) if line.strip()][: a.limit or None]
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for p in prompts:
        msgs = _messages(p)
        for mode in ("think", "no_think", "none"):
            m = msgs if mode == "none" else apply_mode_flag(msgs, mode == "think")
            text = tok.apply_chat_template(m, chat_template=tpl, add_generation_prompt=True, tokenize=False)
            ids = tok.encode(text, add_special_tokens=False)
            out = client.complete(ids, n=a.n, max_tokens=a.max_tokens, temperature=a.temperature,
                                  top_p=a.top_p, stop=["<|im_end|>"])
            rows.append({"id": p.get("id"), "lang": p.get("lang"), "mode": mode, "samples": out["samples"]})
    with open(os.path.join(a.out, "samples.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = score(rows)
    with open(os.path.join(a.out, "mode_compliance.json"), "w") as f:
        json.dump(res, f, indent=1)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--url", required=True)
    r.add_argument("--model", default=None)
    r.add_argument("--tokenizer", required=True)
    r.add_argument("--prompts", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--n", type=int, default=1)
    r.add_argument("--max-tokens", type=int, default=4096)
    r.add_argument("--temperature", type=float, default=0.6)
    r.add_argument("--top-p", type=float, default=0.95)
    s = sub.add_parser("score")
    s.add_argument("--samples", action="append", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run(a)
    else:
        rows = [json.loads(line) for p in a.samples for line in open(p) if line.strip()]
        res = score(rows)
    print(json.dumps(res, indent=1))
    return 0 if res["gate"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
