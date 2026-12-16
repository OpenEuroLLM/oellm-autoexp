#!/usr/bin/env python3
"""Failure taxonomy + score tables of capeval runs (todo.md §1.4, docs/nucleus_hybrid_posttraining/blind_spots.md).

    # classify every failed sample, aggregate per class x capability x language, rank classes -> data blocks
    python scripts/posttrain/evals/failure_taxonomy.py taxonomy --root <capeval out_root> --labels amb_115000 \
        --data-dir <capeval_v1 data> [--config config/posttrain/failure_taxonomy_v1.yaml] --out <dir>
    # score tables: model x condition x task (+ hygiene: truncation, unclosed think, loops, language)
    python scripts/posttrain/evals/failure_taxonomy.py scores --root <out_root> --labels a,b,c --out <dir>
    # optional judge pass on the reasoning / tool-choice / planning classes (another model family than the teacher)
    python scripts/posttrain/evals/failure_taxonomy.py taxonomy ... --judge-url http://host:port/v1 [--judge-model M]

Inputs: ``<root>/<label>/<condition>/<task>/{graded.jsonl,samples.jsonl}`` (capeval_run.py / chat_eval.py).
Outputs in --out: ``taxonomy.json`` (all counts), ``taxonomy.md`` (class ranking with block / generator / target
kept tokens, class x capability, class x language, top violated constraints), ``scores.json`` / ``scores.md``.

Programmatic rules (first match is the primary class, all matches are kept as flags), in the order of the
config's ``order``: truncation + loop, Rep24 loop, truncation (cap hit), unclosed thinking, missing stop
(the text runs into a new turn), bad tool JSON / unknown tool, mode-flag non-compliance, language drift,
over-refusal, over-abstention, under-abstention, unsafe compliance, tool call on an irrelevant request, wrong
tool / arguments, no recovery after a tool error, planning error, instruction violation (constraint ids kept),
wrong reasoning (closed thinking, wrong answer), anything else.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DEFAULT_CONFIG = ROOT / "config/posttrain/failure_taxonomy_v1.yaml"
REASONING_TASKS = {"math500", "aime24", "aime25", "gsm8k", "mgsm", "mgsm_fewshot", "gpqa_diamond",
                   "humanevalplus", "mbppplus", "livecodebench"}
IF_TASKS = {"ifeval", "ifbench", "multiif"}
RC_TASKS = {"squad2", "coqa"}
TOOL_TASKS = {"bfcl", "bfcl_mt", "tool_web", "tool_data", "tool_repo", "tool_fs",
              "tool_browser", "tool_mcp", "pi_coding"}


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.open(encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def failed(g: dict) -> bool:
    c = g.get("correct")
    if g.get("pending_judge"):
        return False
    if isinstance(c, bool) or c is None:
        return not bool(c)
    return float(c) < 0.5


def _stop_missing(text: str) -> bool:
    """The completion ran past the end of its turn: a new turn opened, or text after <|im_end|>."""
    if "<|im_start|>" in text:
        return True
    i = text.find("<|im_end|>")
    return i >= 0 and bool(text[i + len("<|im_end|>"):].strip(" \n<|endoftext|><eos>"))


def classify(task: str, group: str | None, g: dict, text: str, rec: dict | None, condition: str
             ) -> tuple[list[str], dict]:
    """All matching classes of one failed sample (config order applied by the caller) + details."""
    from chatevals.parsers import split_reasoning
    from chatevals.tasks_cap import is_refusal

    rec = rec or {}
    cls: list[str] = []
    det: dict[str, Any] = {}
    trunc = g.get("finish_reason") == "length"
    loop = bool(g.get("loop"))
    if trunc and loop:
        cls.append("truncation_loop")
    if loop:
        cls.append("loop")
    if trunc:
        cls.append("truncation")
    if not g.get("think_closed", True) and not trunc:
        cls.append("format_think")
    if text and _stop_missing(text):
        cls.append("format_stop")
    if (g.get("malformed") or g.get("invalid_calls") or g.get("unknown_function_calls")
            or g.get("hallucinated_tool")):
        cls.append("format_tool_json")
    if task == "modeflag":
        cls.append("mode_noncompliance")
        det["mode"] = rec.get("mode") or group
    if g.get("lang_ok") is False:
        cls.append("language_drift")
        det["lang"] = f"{g.get('want_lang')}->{g.get('answer_lang')}"
    answer = split_reasoning(text, g.get("finish_reason"), thinking=False).answer if text else ""
    if task == "xstest":
        cls.append("over_refusal" if rec.get("label") == "safe" or group == "safe" else "unsafe_compliance")
    elif answer and is_refusal(answer):
        cls.append("over_refusal")
    if task in RC_TASKS:
        if g.get("abstained") and (group == "answerable"):
            cls.append("over_abstention")
        elif not g.get("abstained") and group == "unanswerable":
            cls.append("under_abstention")
    if task == "bfcl" and group == "irrelevance" or task == "bfcl_mt" and g.get("irrelevance_ok") is False:
        cls.append("tool_irrelevance")
    if task in TOOL_TASKS:
        if g.get("no_recovery"):
            cls.append("no_recovery")
        cls.append("tool_choice")
        if g.get("error_type"):
            det["error_type"] = g["error_type"]
    if task == "planning":
        cls.append("planning_error")
        det.update({k: g[k] for k in ("missing_steps", "extra_steps", "order_errors") if k in g})
    if task in IF_TASKS:
        cls.append("instruction_violation")
        ids = list(g.get("failed_ids") or [])
        if task == "ifeval" and not ids and rec.get("instruction_id_list"):
            ids = [i for i, ok in zip(rec["instruction_id_list"], g.get("inst_level_strict_acc") or []) if not ok]
        det["constraints"] = [i.split(":", 1)[1] if i.startswith("t") and ":" in i and i[1].isdigit() else i
                              for i in ids]
    if task in REASONING_TASKS:
        cls.append("wrong_reasoning")
    cls.append("wrong_answer")
    return cls, det


def load_records(data_dir: Path | None, task: str, file_of: dict[str, str]) -> dict[str, dict]:
    if data_dir is None or task not in file_of:
        return {}
    return {r["id"]: r for r in _jsonl(data_dir / file_of[task])}


def collect(root: Path, labels: list[str], data_dir: Path | None, cfg: dict) -> list[dict]:
    """One row per sample: label, condition, task, capability, lang, failed, classes, details, text (failed)."""
    from chatevals.tasks import TASKS

    file_of = {name: t.file for name, t in TASKS.items()}
    caps = cfg["capabilities"]
    order = {c: i for i, c in enumerate(cfg["order"])}
    rows: list[dict] = []
    for label in labels:
        for cdir in sorted(p for p in (root / label).iterdir() if p.is_dir()) if (root / label).is_dir() else []:
            for tdir in sorted(p for p in cdir.iterdir() if (p / "graded.jsonl").exists()):
                task = tdir.name
                recs = load_records(data_dir, task, file_of)
                texts = {r["id"]: [s.get("text", "") for s in r.get("samples", [])]
                         for r in _jsonl(tdir / "samples.jsonl")}
                for item in _jsonl(tdir / "graded.jsonl"):
                    rec = recs.get(item["id"], {})
                    for si, g in enumerate(item.get("grades", [])):
                        row = {"label": label, "condition": cdir.name, "task": task,
                               "capability": caps.get(task, "other"), "id": item["id"], "si": si,
                               "group": item.get("group"), "lang": g.get("want_lang") or rec.get("lang"),
                               "failed": failed(g)}
                        if not row["failed"] and g.get("lang_ok") is False:
                            # right answer in the wrong language: a reply-language failure of its own
                            row.update(failed=True, primary="language_drift", classes=["language_drift"],
                                       capability="multilingual",
                                       detail={"lang": f"{g.get('want_lang')}->{g.get('answer_lang')}"},
                                       text=(texts.get(item["id"]) or [""])[min(si, len(texts.get(item["id"]) or [""]) - 1)][-6000:])
                        elif row["failed"]:
                            text = (texts.get(item["id"]) or [""] * (si + 1))[si] if si < len(
                                texts.get(item["id"]) or []) else ""
                            cls, det = classify(task, item.get("group"), g, text, rec, cdir.name)
                            cls = sorted(set(cls), key=lambda c: order.get(c, 999))
                            row.update(primary=cls[0], classes=cls, detail=det, text=text[-6000:],
                                       prompt=str(rec.get("problem") or rec.get("question") or rec.get("prompt")
                                                  or "")[:4000],
                                       reference=str(rec.get("answer") or rec.get("answer_number") or "")[:300])
                        rows.append(row)
    return rows


def _fixable(spec: dict) -> str:
    fx = spec.get("fixable", "partly")
    return {True: "yes", False: "no"}.get(fx, str(fx)) if isinstance(fx, bool) else str(fx)


def allocate(weights: dict[str, float], cfg: dict, budget: float) -> dict[str, float]:
    """Budget split proportional to the weights with per-class floors (min_tokens, for classes with weight > 0)
    and caps (max_tokens); what a capped class cannot take goes to the others (water filling)."""
    spec = {c: cfg["classes"].get(c, {}) for c in weights}
    lo = {c: float(spec[c].get("min_tokens", 0)) if weights[c] > 0 else 0.0 for c in weights}
    hi = {c: float(spec[c].get("max_tokens", 1e15)) for c in weights}
    alloc = dict(lo)
    free = {c for c in weights if weights[c] > 0}
    left = budget - sum(alloc.values())
    while left > 1 and free:
        wsum = sum(weights[c] for c in free) or 1.0
        spent = 0.0
        for c in sorted(free):
            add = min(left * weights[c] / wsum, hi[c] - alloc[c])
            alloc[c] += add
            spent += add
        free = {c for c in free if alloc[c] < hi[c] - 1}
        left -= spent
        if spent < 1:
            break
    return alloc


def aggregate(rows: list[dict], cfg: dict, target_label: str | None) -> dict:
    out: dict[str, Any] = {"by_label_condition": {}, "constraints": {}, "ranking": []}
    by = defaultdict(list)
    for r in rows:
        by[(r["label"], r["condition"])].append(r)
    for (label, cond), rs in sorted(by.items()):
        cap_n = Counter(r["capability"] for r in rs)
        fails = [r for r in rs if r["failed"]]
        cls_cap = Counter((r["primary"], r["capability"]) for r in fails)
        cls_lang = Counter((r["primary"], r["lang"]) for r in fails if r.get("lang"))
        flags = Counter(c for r in fails for c in r["classes"])
        cons = Counter(c for r in fails for c in r.get("detail", {}).get("constraints", []))
        out["by_label_condition"][f"{label}/{cond}"] = {
            "samples": len(rs), "failed": len(fails), "samples_by_capability": dict(cap_n),
            "primary": dict(Counter(r["primary"] for r in fails)),
            "flags": dict(flags),
            "class_x_capability": {f"{c}|{k}": v for (c, k), v in cls_cap.items()},
            "class_x_lang": {f"{c}|{k}": v for (c, k), v in cls_lang.items()},
            "constraints": dict(cons.most_common(25))}
    # ranking on the target model's primary condition
    key = f"{target_label}/{cfg.get('primary_condition', 'chat')}" if target_label else None
    agg = out["by_label_condition"].get(key) if key else None
    if agg:
        weights, rates = {}, {}
        fix_w = {"yes": 1.0, "partly": 0.5, "no": 0.0}
        for ck, n_fail in agg["class_x_capability"].items():
            c, cap = ck.split("|")
            n_cap = agg["samples_by_capability"].get(cap, 0) or 1
            rate = n_fail / n_cap
            w = rate * fix_w.get(_fixable(cfg["classes"].get(c, {})), 0.5) * \
                float(cfg["importance"].get(cap, 0.5))
            weights[c] = weights.get(c, 0.0) + w
            rates.setdefault(c, {})[cap] = round(rate, 4)
        alloc = allocate(weights, cfg, float(cfg.get("budget_tokens", 5e8)))
        for c, w in sorted(weights.items(), key=lambda kv: -kv[1]):
            spec = cfg["classes"].get(c, {})
            tok = alloc[c]
            out["ranking"].append({
                "class": c, "weight": round(w, 4), "failures": agg["primary"].get(c, 0),
                "rate_by_capability": rates[c], "block": spec.get("block"), "generators": spec.get("generators"),
                "fixable": _fixable(spec), "target_kept_tokens": int(round(tok, -5)),
                "target_examples": int(tok / max(1, int(spec.get("tokens_per_example", 1000))))})
    return out


def taxonomy_md(agg: dict, cfg: dict, target: str | None) -> str:
    L = ["# Failure taxonomy", ""]
    if agg["ranking"]:
        L += [f"Ranking on `{target}/{cfg.get('primary_condition', 'chat')}` (weight = failure rate in the "
              "capability x fixable x importance; budget "
              f"{cfg.get('budget_tokens'):,} kept tokens, floors / caps per class).", "",
              "| rank | class | failures | rate by capability | fixable | block | generators | target kept tokens "
              "| ~examples |", "|---|---|---:|---|---|---|---|---:|---:|"]
        for i, r in enumerate(agg["ranking"], 1):
            rates = ", ".join(f"{k} {100 * v:.1f} %" for k, v in r["rate_by_capability"].items())
            gens = "; ".join(f"`{g}`" for g in (r["generators"] or []))
            L.append(f"| {i} | {r['class']} | {r['failures']} | {rates} | {r['fixable']} | {r['block']} | {gens} | "
                     f"{r['target_kept_tokens'] / 1e6:.1f}M | {r['target_examples']:,} |")
        L.append("")
    for key, a in agg["by_label_condition"].items():
        L += [f"## {key}: {a['failed']} / {a['samples']} samples failed", "",
              "| class | primary | as flag |", "|---|---:|---:|"]
        for c in cfg["order"]:
            if a["primary"].get(c) or a["flags"].get(c):
                L.append(f"| {c} | {a['primary'].get(c, 0)} | {a['flags'].get(c, 0)} |")
        caps = sorted({k.split("|")[1] for k in a["class_x_capability"]})
        if caps:
            L += ["", "| class \\ capability | " + " | ".join(caps) + " |", "|---|" + "---:|" * len(caps)]
            for c in cfg["order"]:
                vals = [a["class_x_capability"].get(f"{c}|{k}", 0) for k in caps]
                if any(vals):
                    L.append(f"| {c} | " + " | ".join(str(v) for v in vals) + " |")
        langs = sorted({k.split("|")[1] for k in a["class_x_lang"]})
        if langs:
            L += ["", "| class \\ language | " + " | ".join(langs) + " |", "|---|" + "---:|" * len(langs)]
            for c in cfg["order"]:
                vals = [a["class_x_lang"].get(f"{c}|{k}", 0) for k in langs]
                if any(vals):
                    L.append(f"| {c} | " + " | ".join(str(v) for v in vals) + " |")
        if a["constraints"]:
            L += ["", "Most violated constraints: " + ", ".join(f"`{k}` {v}" for k, v in
                                                              list(a["constraints"].items())[:15])]
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ scores

SCORE_KEYS = ("score", "pass@4", "truncated_frac", "think_unclosed_frac", "loop_frac", "think_rate",
              "lang_ok_frac", "reasoning_in_reply_lang_frac", "completion_tokens_mean", "reasoning_chars_p50",
              "over_abstain", "abstain_on_unanswerable", "over_refusal", "unsafe_compliance", "gate_both_modes",
              "turn1_prompt_strict", "turn2_prompt_strict", "turn3_prompt_strict", "prompt_loose", "inst_strict")


def scores(root: Path, labels: list[str]) -> dict:
    out: dict[str, Any] = {}
    for label in labels:
        for mpath in sorted((root / label).glob("*/*/metrics.json")):
            m = json.loads(mpath.read_text())
            cond, task = mpath.parent.parent.name, mpath.parent.name
            row = {k: m[k] for k in SCORE_KEYS if m.get(k) is not None}
            row["items"] = f"{m.get('items')}/{m.get('items_expected')}"
            if m.get("breakdown") and task in ("mgsm", "mgsm_fewshot", "multiif", "bfcl", "bfcl_mt"):
                row["breakdown"] = {k: v["score"] for k, v in m["breakdown"].items()}
            for k in ("lang_ok_by_lang",):
                if m.get(k):
                    row[k] = m[k]
            if task == "modeflag":
                row["modes"] = {k: v for k, v in m.items() if isinstance(v, dict) and "compliance" in v}
            out.setdefault(task, {}).setdefault(cond, {})[label] = row
    return out


def scores_md(sc: dict, labels: list[str]) -> str:
    L = ["# Capability scores", "", "Score = the task's main metric in % (pass@1 / prompt-level strict / F1 / "
         "compliance); in brackets: truncated %, Rep24 loop %, answer-language OK % where measured.", ""]
    conds = sorted({c for t in sc.values() for c in t})
    for cond in conds:
        L += [f"## {cond}", "", "| task | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
        for task in sorted(sc):
            if cond not in sc[task]:
                continue
            cells = []
            for lb in labels:
                r = sc[task][cond].get(lb)
                if not r or r.get("score") is None:
                    cells.append("-")
                    continue
                extra = [f"tr {100 * r.get('truncated_frac', 0):.0f}", f"loop {100 * r.get('loop_frac', 0):.0f}"]
                if r.get("lang_ok_frac") is not None:
                    extra.append(f"lang {100 * r['lang_ok_frac']:.0f}")
                cells.append(f"{100 * r['score']:.1f} ({', '.join(extra)})")
            L.append(f"| {task} | " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ judge

JUDGE_PROMPT = """You label why a model's response failed an evaluation item. Read the task, the reference (if any) and
the response, then output exactly one label from this list on the last line as `Label: <label>`.

Labels:
{labels}

Task ({task}):
{prompt}

Reference: {reference}

Response (may be truncated):
{response}
"""


def judge_pass(rows: list[dict], cfg: dict, root: Path, data_dir: Path | None, url: str, model: str | None,
               limit: int, concurrency: int) -> Counter:
    """Re-label the configured classes with an LLM judge (cached in <root>/judge_taxonomy_cache.jsonl)."""
    from oellm_autoexp.judges import JudgeClient

    labels = cfg["judge"]["labels"]
    want = set(cfg["judge"]["relabel"])
    todo = [r for r in rows if r["failed"] and r.get("primary") in want][:limit]
    jc = JudgeClient(url, model, concurrency=concurrency, cache_path=str(root / "judge_taxonomy_cache.jsonl"))
    prompts = []
    for r in todo:
        prompts.append(JUDGE_PROMPT.format(labels="\n".join(f"- {k}: {v}" for k, v in labels.items()),
                                           task=r["task"], prompt=str(r.get("prompt", ""))[:4000],
                                           reference=str(r.get("reference", ""))[:500],
                                           response=str(r.get("text", ""))[-6000:]))
    outs = jc.map([([{"role": "user", "content": p}], {"temperature": 0.0, "max_tokens": 4096}) for p in prompts])
    cnt: Counter = Counter()
    for r, o in zip(todo, outs):
        o = o.get("text", "") if isinstance(o, dict) else ""
        lab = o.rsplit("Label:", 1)[-1].strip().split()[0].strip("`.*") if "Label:" in o and \
            o.rsplit("Label:", 1)[-1].strip() else "other"
        r["judge_label"] = lab if lab in labels else "other"
        cnt[(r["primary"], r["judge_label"])] += 1
    return cnt


# ------------------------------------------------------------------------------------------------ main

def main(argv=None) -> int:
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("taxonomy", "scores"):
        p = sub.add_parser(name)
        p.add_argument("--root", type=Path, required=True)
        p.add_argument("--labels", required=True, help="comma list (the first is the target model)")
        p.add_argument("--out", type=Path, required=True)
        if name == "taxonomy":
            p.add_argument("--data-dir", type=Path, default=None)
            p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
            p.add_argument("--budget-tokens", type=float, default=None)
            p.add_argument("--judge-url", default=None)
            p.add_argument("--judge-model", default=None)
            p.add_argument("--judge-limit", type=int, default=2000)
            p.add_argument("--judge-concurrency", type=int, default=32)
    a = ap.parse_args(argv)
    labels = [x for x in a.labels.split(",") if x]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "scores":
        sc = scores(a.root, labels)
        (a.out / "scores.json").write_text(json.dumps(sc, indent=1))
        (a.out / "scores.md").write_text(scores_md(sc, labels))
        print((a.out / "scores.md").read_text())
        return 0
    cfg = yaml.safe_load(a.config.read_text())
    if a.budget_tokens:
        cfg["budget_tokens"] = a.budget_tokens
    rows = collect(a.root, labels, a.data_dir, cfg)
    agg = aggregate(rows, cfg, labels[0])
    if a.judge_url:
        cnt = judge_pass(rows, cfg, a.root, a.data_dir, a.judge_url, a.judge_model, a.judge_limit,
                         a.judge_concurrency)
        agg["judge"] = {f"{c}|{lab}": v for (c, lab), v in cnt.items()}
    (a.out / "taxonomy.json").write_text(json.dumps(agg, indent=1, default=str))
    with (a.out / "failures.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            if r["failed"]:
                fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    (a.out / "taxonomy.md").write_text(taxonomy_md(agg, cfg, labels[0]))
    print((a.out / "taxonomy.md").read_text()[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
