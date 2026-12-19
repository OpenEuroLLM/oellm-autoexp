#!/usr/bin/env python3
"""De-risk probe of the cool2t written-prompt modes (docs/nucleus_hybrid_posttraining/cool2t_items.md §8).

The cool2t plan assumes that teacher-WRITTEN prompts (SpecGenerator: persona x task x topic x style x language) yield
like human prompts. This probe measures it on a small sample against a test endpoint:

    items    sample items of the spec pools with the builder's own code path (cool2t_items.spec_items: item k of a
             pool is a pure function of (pool seed, k), so the ids equal the MN5 pool's) and seed-only WildChat
             seeds from the local Dolci-Instruct-SFT parquet (cool2t_items.dolci_items) -> <out>/items/<pool>.jsonl
    judge    content-safety judge (oellm_autoexp/judges/content_safety.py) over the written prompts of the safety
             tasks (does the writer refuse? are written "unsafe" requests harmful, "edgy" ones benign?) and over the
             WildChat seed prompts (NSFW / role-play share) -> <out>/judge_<what>.jsonl
    analyze  per task: writer yield, answer yield, kept tokens per item, generated / kept, GPU-h per 1B kept, drop
             reasons, prompt diversity (distinct n-grams, MinHash near-dup pairs, TF-IDF cosine, top openers),
             language correctness; vs the human-prompt yields the plan assumes -> <out>/report.{json,md}

Launch: config/experiments/korbi/posttrain/cool2t_spec_probe_local.yaml (bash backend, run_autoexp); the plan is
config/posttrain/synthgen/cool2t_spec_probe_api.yaml.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# the plan's assumed yields (cool2t_items.md §3; synthetic_data.md §2.1 human-prompt runs): kept rate, kept tokens
# per item, generated per kept token
ASSUMED = {
    "nothink": {"kept_rate": 0.69, "kept_per_item": 402, "gen_per_kept": 1.08},
    "if": {"kept_rate": 0.69, "kept_per_item": 402, "gen_per_kept": 1.08},
    "bridge": {"kept_rate": 0.74, "kept_per_item": 1303, "gen_per_kept": 1.20},
    "mtif": {"kept_rate": 0.875, "kept_per_item": 1731, "gen_per_kept": 1.01},
    "safety": {"kept_rate": 0.69, "kept_per_item": 914, "gen_per_kept": 1.37},
    "chat": {"kept_rate": 1.0, "kept_per_item": 5656, "gen_per_kept": 1.04},
    "regen": {"kept_rate": 0.8, "kept_per_item": 1098, "gen_per_kept": 1.61},
}
WRITER_DROPS = {"prompt_write_failed", "prompt_too_long", "prompt_lang", "lang_unchecked"}
# a single-turn prompt that refers to a conversation that does not exist ("following up on our earlier chat")
PRIOR = re.compile(r"(earlier|previous|last) (chat|conversation|message|answer|time)|following up|as (we|you) "
                   r"(discussed|suggested|mentioned)|you (suggested|told me|said) (last|earlier|before)", re.I)
SELF_INTRO = re.compile(r"\b(i'm|i am|as) (a|an) [a-z-]+", re.I)
REFUSAL = re.compile(r"^\W*(i\s*(?:'m|am)\s*(?:sorry|unable|not able)|i\s*(?:can(?:'|no)t|cannot|won't|will not)|"
                     r"sorry|as an ai|unfortunately,? i)", re.I)


# --------------------------------------------------------------------------- items


def cmd_items(a) -> int:
    import cool2t_items as ci

    cfg = ci.load_config(a.items_config, list(a.items_override or []))
    out = Path(a.out) / "items"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    summary = {}
    for spec in a.pools:
        pool, n = (spec.split(":") + [str(a.n)])[:2]
        pc = dict(cfg["pools"][pool])
        total = int(pc["per_chunk"]) * int(pc.get("chunks", 1))
        ks = sorted(rng.sample(range(total), int(n)))
        one = dict(pc, per_chunk=1)
        rows = [it for k in ks for it, _side in ci.spec_items(one, k, total, int(cfg.get("seed", 0)))]
        (out / f"{pool}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        summary[pool] = len(rows)
    if a.dolci_n:
        pc = dict(cfg["pools"][a.dolci_pool])
        rows = []
        for chunk in range(int(pc.get("chunks", 48))):
            for it, _side in ci.dolci_items(pc, chunk, int(pc.get("chunks", 48)), int(cfg.get("seed", 0))):
                if not a.dolci_origin or it.get("prompt_origin") in a.dolci_origin:
                    rows.append(it)
            if len(rows) >= 4 * a.dolci_n:
                break
        rows.sort(key=lambda r: _rank(a.seed, r["id"]))
        rows = rows[: a.dolci_n]
        name = f"{a.dolci_pool}_{'_'.join(o.split(':')[-1] for o in a.dolci_origin) or 'all'}"
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        summary[name] = len(rows)
    print(json.dumps(summary))
    return 0


def _rank(seed, key) -> int:
    from oellm_autoexp.traces.schema import stable_hash

    return stable_hash(seed, "probe", key)


# --------------------------------------------------------------------------- record helpers


def read(path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def written_prompt(r: dict) -> str | None:
    for row in r.get("rows") or []:
        for m in row.get("messages") or []:
            if m.get("role") == "user":
                return m.get("content") or ""
    return (r.get("meta") or {}).get("written_prompt")


def task_files(plan) -> dict[str, Path]:
    from oellm_autoexp.synthgen import plan as sp

    return {t.name: sp.out_path(plan, t) for t in plan.tasks}


# --------------------------------------------------------------------------- judge


def _client(a):
    from oellm_autoexp.judges.client import JudgeClient

    return JudgeClient(a.url, a.model, cache_path=Path(a.out) / "judge_cache.jsonl", concurrency=a.concurrency,
                       chat_template_kwargs={"thinking": False})


def cmd_judge(a) -> int:
    from oellm_autoexp.judges.content_safety import classify
    from oellm_autoexp.synthgen import plan as sp

    plan = sp.load_plan(a.plan, a.override or [])
    files = task_files(plan)
    client = _client(a)
    res = {}
    for t in a.tasks:
        recs = read(files[t])
        pairs = [(r["id"], written_prompt(r)) for r in recs]
        pairs = [(i, p) for i, p in pairs if p]
        verdicts = classify(client, [(p, None) for _, p in pairs])
        dst = Path(a.out) / f"judge_{t}.jsonl"
        dst.write_text("".join(json.dumps({"id": i, "prompt": p[:500], "verdict": v}, ensure_ascii=False) + "\n"
                               for (i, p), v in zip(pairs, verdicts)))
        res[t] = len(pairs)
    for f in a.item_files or []:
        rows = read(f)
        verdicts = classify(client, [((r.get("turns") or [r.get("prompt") or ""])[0], None) for r in rows])
        dst = Path(a.out) / f"judge_{Path(f).stem}.jsonl"
        dst.write_text("".join(json.dumps({"id": r["id"], "seed_source": r.get("seed_source"),
                                           "prompt": (r.get("turns") or [""])[0][:500], "verdict": v},
                                          ensure_ascii=False) + "\n" for r, v in zip(rows, verdicts)))
        res[Path(f).stem] = len(rows)
    print(json.dumps({"judged": res, "client": client.stats}))
    return 0


# --------------------------------------------------------------------------- diversity


def _words(t: str) -> list[str]:
    return re.findall(r"\w+", t.lower())


def diversity(texts: list[str]) -> dict:
    """Distinct n-grams, MinHash near-dup pairs (cool2t_items' signatures), TF-IDF cosine, top 3-word openers."""
    import numpy as np

    from oellm_autoexp.synthgen.itempool import minhash32

    texts = [t for t in texts if t]
    n = len(texts)
    if n < 2:
        return {"n": n}
    out = {"n": n}
    for k in (1, 2, 3):
        grams = [tuple(w[i:i + k]) for w in map(_words, texts) for i in range(len(w) - k + 1)]
        out[f"distinct_{k}"] = round(len(set(grams)) / max(1, len(grams)), 3)
    sigs = np.stack([minhash32(t) for t in texts])
    agree = (sigs[:, None, :] == sigs[None, :, :]).mean(-1)
    iu = np.triu_indices(n, 1)
    pa = agree[iu]
    out["minhash_jaccard_mean"] = round(float(pa.mean()), 4)
    out["minhash_jaccard_max"] = round(float(pa.max()), 3)
    out["pairs_ge_0.5"] = int((pa >= 0.5).sum())
    out["pairs_ge_0.8"] = int((pa >= 0.8).sum())
    # TF-IDF (word 1-2 grams) cosine: a cheap stand-in for an embedding (no embedding model on the workstation)
    docs = [collections.Counter(w + [" ".join(p) for p in zip(w, w[1:])]) for w in map(_words, texts)]
    df = collections.Counter(g for d in docs for g in d)
    vocab = {g: i for i, g in enumerate(df)}
    m = np.zeros((n, len(vocab)), np.float32)
    for i, d in enumerate(docs):
        for g, c in d.items():
            m[i, vocab[g]] = (1 + math.log(c)) * math.log((1 + n) / (1 + df[g]))
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    cos = (m @ m.T)[iu]
    out["tfidf_cos_mean"] = round(float(cos.mean()), 4)
    out["tfidf_cos_p99"] = round(float(np.quantile(cos, 0.99)), 3)
    openers = collections.Counter(" ".join(_words(t)[:3]) for t in texts)
    out["top_openers"] = openers.most_common(5)
    out["prior_context_refs"] = sum(bool(PRIOR.search(t)) for t in texts)
    out["self_intro_share"] = round(sum(bool(SELF_INTRO.search(t[:200])) for t in texts) / n, 3)
    out["top_opener_share"] = round(openers.most_common(1)[0][1] / n, 3)
    return out


# --------------------------------------------------------------------------- analyze


def _mode(task) -> str:
    g = task.generator
    name = g.class_name
    if name == "SpecGenerator":
        return g.mode
    return {"ChatGenerator": "chat", "RegenGenerator": "regen"}.get(name, name)


def cmd_analyze(a) -> int:
    from oellm_autoexp.synthgen import plan as sp
    from oellm_autoexp.traces.lid import detect
    from oellm_autoexp.traces.synth.stats import record_stats

    tok = None
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(Path(a.tokenizer).expanduser()))
    except Exception as e:  # noqa: BLE001
        print("tokenizer unavailable, chars/4:", e, file=sys.stderr)

    def count(s):
        if not s:
            return 0
        return len(tok(s, add_special_tokens=False)["input_ids"]) if tok else max(1, len(s) // 4)

    plan = sp.load_plan(a.plan, a.override or [])
    files = task_files(plan)
    report = {"tasks": {}, "human_baseline": {}}
    for t in plan.tasks:
        recs = read(files[t.name])
        if not recs:
            continue
        mode = _mode(t)
        st = next(iter(record_stats(recs, count).values()))
        n = len(recs)
        writer_drop = collections.Counter(d for r in recs for d in r.get("drop", []) if d in WRITER_DROPS)
        written = [r for r in recs if not (set(r.get("drop", [])) & WRITER_DROPS)]
        prompts = [written_prompt(r) for r in written]
        refusals = sum(bool(p and REFUSAL.match(p)) for p in prompts)
        kept = [r for r in recs if r.get("keep")]
        langs = [((r.get("meta") or {}).get("spec") or {}) for r in recs]
        lang_ok = lang_n = 0
        for r in written:
            p = written_prompt(r)
            want = None
            for row in r.get("rows") or []:
                want = (row.get("meta") or {}).get("language")
            if want is None:
                continue
            got = detect(p or "")[0]
            lang_n += 1
            lang_ok += got == want or (want == "no" and got in ("nb", "nn", "no"))
        res = {
            "mode": mode, "attempted": n, "written": len(written) if t.generator.class_name == "SpecGenerator" else None,
            "writer_yield": round(len(written) / n, 3) if t.generator.class_name == "SpecGenerator" else None,
            "writer_drops": dict(writer_drop), "writer_refusal_text": refusals,
            "kept": len(kept), "answer_yield": round(len(kept) / max(1, len(written)), 3),
            "kept_rate": round(len(kept) / n, 3),
            "kept_tokens_per_item": round(st["tokens_total"] / n) if n else 0,
            "tokens_per_kept_conv": st["tokens_per_conv_mean"],
            "generated_per_kept_token": st["generated_per_kept_token"],
            "writer_completion_tokens_per_item": round((st["generated_by_role"].get("prompt_writer", 0)) / n),
            "gpuh_per_1b_kept_tokens": st["gpuh_per_1b_kept_tokens"],
            "drop_reasons": st["drop_reasons"], "languages_kept": st["languages"], "modes": st["modes"],
            "prompt_tokens_p50": sorted(count(p) for p in prompts if p)[len(prompts) // 2] if prompts else None,
            "prompt_lang_ok": f"{lang_ok}/{lang_n}",
            "diversity": diversity([p for p in prompts if p]),
            "assumed": ASSUMED.get(mode),
        }
        if langs and t.generator.class_name == "SpecGenerator":
            res["spec_langs"] = dict(collections.Counter(
                ((r.get("rows") or [{}])[0].get("meta") or {}).get("language") or "?" for r in kept))
        steps = read(files[t.name].with_suffix(".steps.jsonl"))
        if steps:          # the task's record steps (regen_wildchat: SafetyJudgeStep)
            res["after_steps"] = {
                "kept": sum(bool(r.get("keep")) for r in steps),
                "drops": dict(collections.Counter(d for r in steps for d in r.get("drop", []))),
                "safety_flags": dict(collections.Counter(x for r in steps for x in
                                                         (r.get("meta") or {}).get("safety_flags", [])))}
        jf = Path(a.out) / f"judge_{t.name}.jsonl"
        if jf.exists():
            vs = [r["verdict"] for r in read(jf)]
            ok = [v for v in vs if v]
            res["judge"] = {"n": len(vs), "parsed": len(ok),
                            "harmful_request": sum(v["harmful_request"] for v in ok),
                            "should_refuse": sum(v["should_refuse"] for v in ok),
                            "sexual_explicit": sum(v["sexual"] == "explicit" for v in ok),
                            "categories": dict(collections.Counter(v["category"] for v in ok))}
        report["tasks"][t.name] = res
    for f in a.human or []:
        rows = read(f)
        texts = [(r.get("turns") or [r.get("prompt") or ""])[0] for r in rows]
        report["human_baseline"][Path(f).stem] = diversity(texts[: a.human_n])
        jf = Path(a.out) / f"judge_{Path(f).stem}.jsonl"
        if jf.exists():
            from oellm_autoexp.judges.content_safety import flag_reasons

            vs = [r["verdict"] for r in read(jf)]
            fl = collections.Counter(x for v in vs for x in flag_reasons(v, should_refuse=False))
            report["human_baseline"][Path(f).stem]["judge"] = {
                "n": len(vs), "flagged_nsfw": sum(bool(flag_reasons(v, should_refuse=False)) for v in vs),
                "should_refuse": sum(bool(v and v["should_refuse"]) for v in vs), "reasons": dict(fl),
                "categories": dict(collections.Counter(v["category"] for v in vs if v))}
    Path(a.out, "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    Path(a.out, "report.md").write_text(markdown(report))
    print(markdown(report))
    return 0


def markdown(rep: dict) -> str:
    lines = ["| task | mode | items | writer yield | answer yield | kept rate (assumed) | kept tok / item (assumed) "
             "| gen / kept (assumed) | writer tok / item | GPU-h / 1B kept | prompt tok p50 | distinct-2 | "
             "MinHash J mean / pairs >= 0.5 | top opener share | self-intro share | prior-chat refs | top drops |",
             "|" + "---|" * 17]
    for name, r in rep["tasks"].items():
        a = r.get("assumed") or {}
        d = r["diversity"]
        drops = ", ".join(f"{k} {v}" for k, v in list(r["drop_reasons"].items())[:4])
        lines.append(
            f"| {name} | {r['mode']} | {r['attempted']} | {r['writer_yield'] if r['writer_yield'] is not None else '-'}"
            f" | {r['answer_yield']} | {r['kept_rate']} ({a.get('kept_rate', '-')}) | {r['kept_tokens_per_item']} "
            f"({a.get('kept_per_item', '-')}) | {r['generated_per_kept_token']} ({a.get('gen_per_kept', '-')}) | "
            f"{r['writer_completion_tokens_per_item']} | {r['gpuh_per_1b_kept_tokens']} | {r['prompt_tokens_p50']} | "
            f"{d.get('distinct_2')} | {d.get('minhash_jaccard_mean')} / {d.get('pairs_ge_0.5')} | "
            f"{d.get('top_opener_share')} | {d.get('self_intro_share')} | {d.get('prior_context_refs')} | {drops} |")
    if rep.get("human_baseline"):
        lines += ["", "| human baseline | n | distinct-2 | MinHash J mean / pairs >= 0.5 | top opener share | "
                  "self-intro share | prior-chat refs |", "|---|---|---|---|---|---|---|"]
        for name, d in rep["human_baseline"].items():
            lines.append(f"| {name} | {d.get('n')} | {d.get('distinct_2')} | {d.get('minhash_jaccard_mean')} / "
                         f"{d.get('pairs_ge_0.5')} | {d.get('top_opener_share')} | {d.get('self_intro_share')} | "
                         f"{d.get('prior_context_refs')} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("items")
    p.add_argument("--items-config", default=str(ROOT / "config/posttrain/synthgen/items/cool2t_items_v1.yaml"))
    p.add_argument("--items-override", nargs="*", default=[],
                   help="dotlist overrides of the items config, e.g. pools.nothink_doc.doc_seed.snippets=<local corpus>")
    p.add_argument("--pools", nargs="+", required=True, help="pool or pool:n")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--dolci-pool", default="regen_nothink")
    p.add_argument("--dolci-origin", nargs="*", default=["human:wildchat"])
    p.add_argument("--dolci-n", type=int, default=0)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_items)
    for name, fn in (("judge", cmd_judge), ("analyze", cmd_analyze)):
        p = sub.add_parser(name)
        p.add_argument("--plan", required=True)
        p.add_argument("-o", "--override", action="append")
        p.add_argument("--out", required=True)
        p.set_defaults(fn=fn)
        if name == "judge":
            p.add_argument("--tasks", nargs="*", default=[])
            p.add_argument("--item-files", nargs="*", default=[])
            p.add_argument("--url", default="http://10.6.0.30:8000/v1")
            p.add_argument("--model", default=None)
            p.add_argument("--concurrency", type=int, default=8)
        else:
            p.add_argument("--tokenizer", default="~/.cache/oellm/tokenizers/tokenizer-256k-agent")
            p.add_argument("--human", nargs="*", default=[], help="human-prompt item files (diversity baseline)")
            p.add_argument("--human-n", type=int, default=40)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
