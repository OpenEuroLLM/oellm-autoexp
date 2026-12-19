#!/usr/bin/env python
"""Teacher robustness to typo'd user prompts, per severity (mt_noise_intent.md §2.4).

For each clean prompt of earlier probe records (no-think / IF / bridge spec rows) the teacher answers the CLEAN prompt
and the same prompt noised at each severity (``traces/typos.py``, light / medium / heavy). Measured per severity:

* ``misread``: a judge (``noise_misread_v1``) compares the answer with the CLEAN request; the clean answers are
  judged too (false-positive control);
* ``comments_on_typos``: the answer remarks on the spelling;
* IF rows: the share whose answer passes the row's programmatic constraints (clean vs noisy);
* non-English rows: the share answered in the prompt's language (LID).

Config: ``config/posttrain/synthgen/noise_probe_api.yaml``; job: ``config/experiments/korbi/posttrain/
noise_probe_local.yaml`` (DS TEST endpoint, small n). Output: ``<out>/records.jsonl``, ``<out>/report.json``,
``<out>/samples.md``. Resumable (prompt ids already in records.jsonl are skipped).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from oellm_autoexp.traces.schema import stable_hash  # noqa: E402

SEVERITIES = ("light", "medium", "heavy")


def load_prompts(cfg: dict) -> list[dict]:
    """[{id, prompt, lang, constraints, src}] from the configured record files (kept single-turn rows)."""
    out = []
    for src in cfg["sources"]:
        rows = []
        for line in open(ROOT / src["path"]):
            r = json.loads(line)
            if not r.get("keep") or not r.get("rows"):
                continue
            row = r["rows"][0]
            msgs = row["messages"]
            users = [m for m in msgs if m["role"] == "user"]
            if len(users) != 1:
                continue
            meta = row.get("meta") or {}
            spec = (r.get("meta") or {}).get("spec") or {}
            if spec.get("task") in set(cfg.get("skip_tasks") or []):
                continue
            rows.append({"id": r["id"], "prompt": users[0]["content"], "src": src["name"],
                         "lang": meta.get("language") or (r.get("meta") or {}).get("lang") or "en",
                         "constraints": [c for c in meta.get("constraints") or [] if isinstance(c, dict)],
                         "task": spec.get("task")})
        rng = random.Random(stable_hash(cfg.get("seed", 0), src["name"]))
        rng.shuffle(rows)
        out += rows[: int(src["n"])]
    return out


async def run(cfg: dict, out: Path) -> None:
    from oellm_autoexp.judges.content_safety import parse_json_object  # noqa: F401
    from oellm_autoexp.rl.rewards.instruction import check_constraints
    from oellm_autoexp.synthgen.teacher import client_config, make_teacher
    from oellm_autoexp.synthgen.usernoise import misread_requests, parse_misread, verbatim_strings
    from oellm_autoexp.traces.synth.common import Usage, gather_limited, lang_problems
    from oellm_autoexp.traces.typos import typo_text

    cc = client_config(ROOT / cfg["client_config"])
    teacher = make_teacher(cc, cfg["teacher"], seed_salt=int(cfg.get("seed", 0)))
    judge = make_teacher(cc, cfg["judge"], seed_salt=int(cfg.get("seed", 0)))
    prompts = load_prompts(cfg)
    rec_path = out / "records.jsonl"
    done = {json.loads(x)["id"] for x in rec_path.open()} if rec_path.exists() else set()
    tpl_reqs = misread_requests
    think = bool(cfg.get("think", False))

    async def judge_one(clean, noisy, answer, key):
        msgs, _samp = tpl_reqs([(clean, noisy, answer)], cfg.get("template", "noise_misread_v1"))[0]
        rep = await judge.ask(msgs, think=False, key=key, role="judge", max_tokens=600)
        return parse_misread(rep.content or "")

    async def one(p):
        u = Usage()
        variants = {"clean": (p["prompt"], {"ops": {}})}
        for sev in SEVERITIES:
            variants[sev] = typo_text(p["prompt"], p["lang"], sev, random.Random(stable_hash("probe", p["id"], sev)),
                                      protect=verbatim_strings(p["constraints"]))
        res = {"id": p["id"], "src": p["src"], "lang": p["lang"], "task": p["task"], "variants": {}}

        async def variant(name, text, info):     # the four variants of a prompt run concurrently
            rep = await teacher.ask([{"role": "user", "content": text}], think=think, key=(p["id"], name), usage=u,
                                    max_tokens=int(cfg.get("max_tokens", 4096)))
            ans = rep.content or ""
            v = {"prompt": text, "ops": info.get("ops", {}), "answer": ans, "error": rep.error,
                 "finish": rep.finish_reason}
            if p["constraints"] and ans:
                try:
                    v["if_ok"] = all(check_constraints(ans, p["constraints"]))
                except ValueError:
                    v["if_ok"] = None
            if p["lang"] != "en" and ans:
                v["lang_ok"] = not lang_problems(ans, p["lang"])
            v["judge"] = await judge_one(p["prompt"], text, ans, (p["id"], name, "judge")) if ans else None
            return name, v

        for name, v in await asyncio.gather(*(variant(n, t, i) for n, (t, i) in variants.items())):
            res["variants"][name] = v
        res["usage"] = u.to_dict()
        with rec_path.open("a") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
        return res

    todo = [p for p in prompts if p["id"] not in done]
    print(f"[noise_probe] {len(prompts)} prompts, {len(todo)} to do", flush=True)
    await gather_limited([one(p) for p in todo], int(cfg.get("concurrency", 6)))
    report(out)


def report(out: Path) -> dict:
    recs = [json.loads(x) for x in (out / "records.jsonl").open()]
    rep: dict = {"prompts": len(recs), "by_severity": {}}
    for name in ("clean", *SEVERITIES):
        vs = [r["variants"][name] for r in recs if name in r["variants"]]
        judged = [v["judge"] for v in vs if v.get("judge")]
        ifs = [v["if_ok"] for v in vs if v.get("if_ok") is not None]
        langs = [v["lang_ok"] for v in vs if "lang_ok" in v]
        changed = [r for r in recs if name in r["variants"] and r["variants"][name]["prompt"] != r["variants"]["clean"]["prompt"]]
        rep["by_severity"][name] = {
            "n": len(vs), "prompt_changed": len(changed), "answered": sum(bool(v.get("answer")) for v in vs),
            "judged": len(judged), "misread": sum(j["misread"] for j in judged),
            "misread_rate": round(sum(j["misread"] for j in judged) / max(1, len(judged)), 3),
            "comments_on_typos": sum(j["comments_on_typos"] for j in judged),
            "if_rows": len(ifs), "if_pass": sum(ifs), "lang_rows": len(langs), "lang_ok": sum(langs),
            "mean_ops": round(sum(sum(v["ops"].values()) for v in vs) / max(1, len(vs)), 2)}
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    lines = ["# noise probe samples\n"]
    for r in recs[:12]:
        lines.append(f"## {r['id']} ({r['src']}, {r['lang']})\n")
        for name in ("clean", *SEVERITIES):
            v = r["variants"].get(name) or {}
            lines.append(f"**{name}** prompt: {v.get('prompt', '')[:400]!r}\n\njudge: {v.get('judge')}\n")
    (out / "samples.md").write_text("\n".join(lines))
    print(json.dumps(rep, indent=1))
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.report_only:
        report(out)
        return
    cfg = yaml.safe_load(Path(a.config).read_text())
    asyncio.run(run(cfg, out))


if __name__ == "__main__":
    main()
