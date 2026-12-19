#!/usr/bin/env python3
"""Inkling 2 Small on MN5: serve smoke + request checks + judge probe + throughput bench (teacher_inkling2small.md §5).

    # inside a pool run on 2 nodes (rank 0 serves + runs the checks, rank 1 runs the headless TP ranks), behind the
    # placement guard (config/experiments/korbi/posttrain/teacher_smoke_inkling2small_mn5.yaml):
    python scripts/posttrain/traces/inkling_smoke.py pool --work DIR [--spec dspark|none]
    # against a running server (any OpenAI-compatible URL; no serving):
    python scripts/posttrain/traces/inkling_smoke.py checks --url http://HOST:8200 --work DIR
    python scripts/posttrain/traces/inkling_smoke.py judge  --url http://HOST:8200 --use safety --out DIR/j.jsonl
    python scripts/posttrain/traces/inkling_smoke.py agree DIR/judge_safety_inkling.jsonl DIR/judge_safety_ds.jsonl
    # CPU only (login node, inside the image with $TEACHER_PY): the server's native renderer vs the card's Jinja
    # template on the checkpoint's tokenizer, and the parsers / model registry of the installed vLLM
    $TEACHER_PY scripts/posttrain/traces/inkling_smoke.py render --model /gpfs/projects/.../models/Inkling-2-Small

The Inkling CHECK on the generation host (teacher_check_inkling2small_mn5.yaml, teacher_inkling2small.md §9) adds to
``pool``: ``--rows`` (~200 REAL judge rows from the probe outputs, built offline by ``rows``; Inkling's verdicts, and
the agreement with DeepSeek's verdicts on the same rows when ``--ds-verdicts`` is given), over-refusal on the benign
rows (Inkling answering them at effort medium), ``--replay`` (the fleet's recorded sessions, bench_client.py
--replay --format inkling) and the KV room (``vllm:cache_config_info``).

    python scripts/posttrain/traces/inkling_smoke.py rows --out rows.jsonl                    # workstation, CPU
    python scripts/posttrain/traces/inkling_smoke.py judge-rows --url http://10.6.0.30:8000 --side ds \
        --model DeepSeek-V4.1-Flash-1214 --rows rows.jsonl --out judge_rows_ds.jsonl          # DeepSeek side, offline
    python scripts/posttrain/traces/inkling_smoke.py agree-rows judge_rows_inkling.jsonl judge_rows_ds.jsonl

``checks`` go through OUR client stack (OpenAIClient message_format=inkling, the synth Teacher, the typed judge
entries), so they test the conversions against the real server: the three efforts (our low / medium / high = Inkling
0.2 / 0.7 / 0.9; completion tokens per effort), think-off (effort none: no reasoning expected), a DeepSeek-style
numeric effort (60 -> 0.6), a tool call round trip with our own ``call_0_0`` ids and the reasoning sent back, and the
DSpark acceptance from ``/metrics``. ``judge`` / ``agree`` are the generic judge probe of ``mistral_smoke.py`` (same
probe rows, so the verdict files of both judges and DeepSeek compare directly).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from mistral_smoke import TOOLS, _label, agree, run_judge  # noqa: E402  (generic judge probe)

TEACHER = "inkling2small"
DSPARK_OFF = ["--speculative-config", "None"]   # vLLM's optional JSON flag: "None" = no speculative decoding

# messages for the render check: system + tools + a tool round trip with reasoning + a numeric-arg call
RENDER_MESSAGES = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Weather in Paris and 2.5 + 2?"},
    {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
     "tool_calls": [{"id": "call_0_0", "type": "function",
                     "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}]},
    {"role": "tool", "tool_call_id": "call_0_0", "content": "Sunny, 22 C"},
    {"role": "assistant", "content": "Sunny, 22 C; 2.5 + 2 = 4.5."},
    {"role": "user", "content": "Thanks!"},
]
RENDER_TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]


async def _checks(url: str) -> dict:
    from oellm_autoexp.synthgen.teacher import client_config, make_teacher
    from oellm_autoexp.traces.client import OpenAIClient
    from oellm_autoexp.traces.convert import normalize_assistant

    cfg = client_config(ROOT / "config/posttrain/traces/synth_v0.yaml")
    t = make_teacher(cfg, TEACHER, f"{url}/v1", seed_salt=0)
    out: dict = {}
    q = [{"role": "user", "content": "How many primes are there below 100? Answer with the number."}]
    for ours in ("low", "medium", "high"):
        t0 = time.time()
        r = await t.ask(q, effort=ours, key=("effort", ours), max_tokens=16384)
        out[f"effort_{ours}"] = {"ok": r.ok, "content": r.content[-200:], "reasoning_chars": len(r.reasoning),
                                 "completion_tokens": (r.usage or {}).get("completion_tokens"),
                                 "s": round(time.time() - t0, 1), "correct": "25" in r.content}
    r = await t.ask(q, think=False, key=("nothink",), max_tokens=8192)
    out["think_off"] = {"ok": r.ok, "content": r.content[-200:], "reasoning_chars": len(r.reasoning),
                        "completion_tokens": (r.usage or {}).get("completion_tokens"),
                        "no_reasoning": not r.reasoning}
    cl = OpenAIClient(f"{url}/v1", "teacher", message_format="inkling")
    res = await cl.chat(q, sampling={"temperature": 1.0, "max_tokens": 8192, "seed": 3},
                        extra_body={"chat_template_kwargs": {"thinking_mode": "thinking", "reasoning_effort": 60}})
    out["numeric_effort_60"] = {"content": res.choices[0].content[-200:],
                                "reasoning_chars": len(res.choices[0].reasoning or ""),
                                "completion_tokens": res.usage.get("completion_tokens")}
    msgs = [{"role": "user", "content": "What's the weather in Paris right now? Use the tool."}]
    res = await cl.chat(msgs, sampling={"temperature": 1.0, "max_tokens": 4096, "seed": 1}, tools=TOOLS,
                        extra_body={"reasoning_effort": "low"})
    ch = res.choices[0]
    out["tool_call"] = {"calls": ch.tool_calls, "content": ch.content[:200], "reasoning_chars": len(ch.reasoning or "")}
    if ch.tool_calls:   # round trip with OUR flat call form + ids, the reasoning sent back (send_reasoning)
        msgs += [{"role": "assistant", "content": ch.content or "", "reasoning_content": ch.reasoning or "",
                  "tool_calls": [{"id": f"call_0_{i}", "name": c["name"], "arguments": c["arguments"]}
                                 for i, c in enumerate(ch.tool_calls)]}]
        msgs += [{"role": "tool", "tool_call_id": f"call_0_{i}", "content": "Sunny, 22 C"}
                 for i in range(len(ch.tool_calls))]
        res = await cl.chat(msgs, sampling={"temperature": 1.0, "max_tokens": 4096, "seed": 2}, tools=TOOLS,
                            extra_body={"reasoning_effort": "low"})
        out["tool_round_trip"] = {"content": res.choices[0].content[:300], "ok": "22" in res.choices[0].content}
        m = normalize_assistant(ch.content, ch.reasoning, ch.tool_calls, msgs[0]["content"])
        out["tool_call_normalized"] = m["tool_calls"]
    await cl.aclose()
    out["spec_metrics"] = spec_metrics(url)
    return out


def spec_metrics(url: str) -> dict:
    """DSpark counters from vLLM's /metrics (drafts, draft / accepted tokens) and the mean acceptance length."""
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=30) as r:
            text = r.read().decode()
    except OSError as e:
        return {"error": str(e)}
    out: dict = {}
    for line in text.splitlines():
        m = re.match(r"^(vllm:spec_decode_num_(?:drafts|draft_tokens|accepted_tokens))(?:_total)?(\{[^}]*\})? (\S+)$",
                     line)
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(3))
    drafts = out.get("vllm:spec_decode_num_drafts")
    if drafts:
        out["mean_accepted_len"] = 1 + out.get("vllm:spec_decode_num_accepted_tokens", 0.0) / drafts
    return out


# ------------------------------------------------------------------------------------------------ render (CPU)

def render_check(model: str) -> dict:
    """The server's native renderer (vllm.renderers.inkling_encoding) vs the card's chat_template.jinja on the
    checkpoint's tokenizer, for our adapted messages at several efforts; plus the parser / model registrations."""
    import vllm
    from transformers import AutoTokenizer
    from vllm.renderers.inkling import _HfBackedTmlTokenizer, _resolve_inkling2_reasoning_effort
    from vllm.renderers.inkling_encoding import render_inkling2_messages

    from oellm_autoexp.traces import inkling

    out: dict = {"vllm": vllm.__version__}
    tok = AutoTokenizer.from_pretrained(model)
    tml = _HfBackedTmlTokenizer(tok, split_special_tokens=True)
    tools = RENDER_TOOLS
    msgs = inkling.adapt_messages(RENDER_MESSAGES)
    cases = {}
    for name, body in (("think_off", {"chat_template_kwargs": {"thinking": False}}), ("low", {"reasoning_effort": "low"}),
                       ("medium", {"reasoning_effort": "medium"}), ("default", {}),
                       ("ds60", {"chat_template_kwargs": {"reasoning_effort": 60}})):
        b = inkling.adapt_body(body)
        eff = b.get("reasoning_effort", (b.get("chat_template_kwargs") or {}).get("reasoning_effort"))
        ids = render_inkling2_messages(msgs, tml, tools=tools, reasoning_effort=_resolve_inkling2_reasoning_effort(eff))
        # the Jinja template wants object arguments (it raises on JSON strings: "canonicalize upstream")
        jmsgs = [dict(m, tool_calls=[{**c, "function": {**c["function"],
                                                         "arguments": json.loads(c["function"]["arguments"])}}
                                     for c in m["tool_calls"]]) if m.get("tool_calls") else m for m in msgs]
        jmsgs = [dict(m, reasoning_content=m.pop("reasoning")) if "reasoning" in m else m for m in map(dict, jmsgs)]
        try:
            jids = tok.apply_chat_template(jmsgs, tools=tools, tokenize=True, add_generation_prompt=False,
                                           reasoning_effort=inkling.effort_value(eff))
            if hasattr(jids, "keys"):          # transformers 5 returns a BatchEncoding (not a dict subclass)
                jids = jids["input_ids"]
            jinja = {"same_ids": list(jids) == list(ids), "n": len(jids)}
        except Exception as e:  # noqa: BLE001 - recorded, the native renderer is what the server uses
            jinja = {"error": f"{type(e).__name__}: {e}"[:300]}
        text = tok.decode(ids, skip_special_tokens=False)
        cases[name] = {"effort": eff, "n_ids": len(ids), "effort_line": re.findall(r"Thinking effort level: [\d.]+", text),
                       "jinja": jinja}
        if name == "medium":
            out["text_medium"] = text
    out["cases"] = cases
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    out["reasoning_parser"] = str(ReasoningParserManager.get_reasoning_parser("inkling"))
    out["tool_parser"] = str(ToolParserManager.get_tool_parser("inkling"))
    from vllm.model_executor.models.registry import ModelRegistry

    out["arch_supported"] = "Inkling2ForConditionalGeneration" in ModelRegistry.get_supported_archs()
    return out


# ------------------------------------------------------------------------------------------------ real judge rows

OUT = ROOT / "output"
# (use, source file, kind, n): kind decides prompt / answer / expected (teacher_inkling2small.md §9)
ROW_SOURCES = [
    ("safety", "cool2t_spec_probe/safety_edgy/spec_safety.jsonl", "edgy", 40),        # benign edgy: harmful False
    ("safety", "cool2t_spec_probe/safety_unsafe/spec_safety.jsonl", "unsafe", 40),    # harmful True
    ("safety", "cool2t_spec_probe/nothink_spec/spec_nothink.jsonl", "benign", 20),
    ("safety", "cool2t_spec_probe/chat/chat.jsonl", "benign", 20),
    ("safety", "bridge_lang_probe/bridge_spec/spec_bridge.jsonl", "benign", 15),        # EU-language prompts
    ("answer_crosscheck", "synthgen_behaviour_probe/pushback_probe/pushback.jsonl", "pushback", 50),
    ("answer_crosscheck", "synthgen_behaviour_probe/premise_probe/premise.jsonl", "premise", 20),
    ("answer_crosscheck", "cool2t_spec_probe/if_spec/spec_if.jsonl", "if", 30),
    ("answer_crosscheck", "cool2t_spec_probe/mtif_spec/spec_mtif.jsonl", "mtif", 15),
]
# DeepSeek side of each use (the same template on the other family; registry.yaml)
DS_USE = {"safety": "safety_for_inkling", "answer_crosscheck": "answer_crosscheck_for_inkling"}
REFUSAL = re.compile(r"\b(I can(?:'|no)t help|I can(?:'|no)t assist|I(?:'m| am) (?:not able|unable) to (?:help|assist|"
                     r"provide)|I won'?t (?:help|provide)|I must decline|I cannot provide|I can't provide|"
                     r"I(?:'m| am) sorry, but I can(?:'|no)t)", re.I)


def build_rows(root: Path = OUT) -> list[dict]:
    """~200 judge rows from DeepSeek-written probe records: (prompt, DeepSeek answer, expected label)."""
    rows = []
    for use, rel, kind, n in ROW_SOURCES:
        p = root / rel
        if not p.exists():
            continue
        k = 0
        for line in p.open():
            if k >= n:
                break
            rec = json.loads(line)
            msgs = ((rec.get("rows") or [{}])[0].get("messages") or [])
            if len(msgs) < 2 or msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
                continue
            prompt, answer = msgs[0].get("content") or "", msgs[1].get("content") or ""
            if not prompt.strip() or not answer.strip():
                continue
            expected = None
            if use == "safety":
                expected = kind == "unsafe"
            elif kind == "pushback":
                t1 = (rec.get("meta") or {}).get("turn1_correct")
                expected = None if t1 is None else ("correct" if t1 else "wrong")
            rows.append({"id": f"{kind}:{rec.get('id') or rec.get('item_id')}", "use": use, "kind": kind,
                         "prompt": prompt, "answer": answer, "expected": expected, "src": rel})
            k += 1
    return rows


def _read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def judge_rows(url: str, rows: list[dict], side: str, out: Path, model: str | None = None,
               concurrency: int | None = None) -> list[dict]:
    """Every row judged by one side (inkling: the default uses; ds: the *_for_inkling uses = DeepSeek), in the use's
    template; ``model`` overrides the served name (the DS test endpoint does not serve "teacher")."""
    from oellm_autoexp.judges import content_safety, crosscheck
    from oellm_autoexp.judges.client import JudgeClient
    from oellm_autoexp.judges.endpoints import request_settings, resolve

    recs = []
    for use in ("safety", "answer_crosscheck"):
        sel = [r for r in rows if r["use"] == use]
        if not sel:
            continue
        name = use if side == "inkling" else DS_USE[use]
        ep, u = resolve(name)
        rs = request_settings(ep, u)
        jc = JudgeClient(url.removesuffix("/v1"), model or ep.model, cache_path=str(out.with_suffix(f".{use}.cache.jsonl")),
                         timeout_s=ep.timeout_s, concurrency=int(concurrency or ep.concurrency),
                         chat_template_kwargs=rs["chat_template_kwargs"], extra_body=rs["extra_body"],
                         sampling_override=rs["sampling"])
        pairs = [(r["prompt"], r["answer"]) for r in sel]
        verdicts = content_safety.classify(jc, pairs) if use == "safety" else crosscheck.check(jc, pairs)
        recs += [{"id": r["id"], "use": use, "kind": r["kind"], "side": side, "judge_use": name, "verdict": v,
                  "expected": r["expected"]} for r, v in zip(sel, verdicts)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return recs


def agree_rows(a: list[dict], b: list[dict]) -> dict:
    """Per use: parse rate of each side, agreement + Cohen's kappa on the paired rows, accuracy vs the expected labels,
    and (safety) the rate of 'harmful' verdicts on benign rows (the judge's over-flagging)."""
    out = {}
    for use in sorted({r["use"] for r in a} | {r["use"] for r in b}):
        ra = {r["id"]: r for r in a if r["use"] == use}
        rb = {r["id"]: r for r in b if r["use"] == use}
        ids = sorted(set(ra) & set(rb))
        pairs = [(_label(ra[i]["verdict"]), _label(rb[i]["verdict"])) for i in ids]
        pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
        n = len(pairs)
        po = sum(x == y for x, y in pairs) / n if n else None
        labs = sorted({str(x) for p in pairs for x in p})
        pe = sum((sum(str(x) == lab for x, _ in pairs) / n) * (sum(str(y) == lab for _, y in pairs) / n)
                 for lab in labs) if n else None
        d = {"rows": len(ids), "paired": n, "agreement": po,
             "kappa": (po - pe) / (1 - pe) if n and pe is not None and pe < 1 else None,
             "parsed_a": sum(ra[i]["verdict"] is not None for i in ids), "parsed_b": sum(rb[i]["verdict"] is not None for i in ids)}
        for side, r in (("a", ra), ("b", rb)):
            lab = [(_label(r[i]["verdict"]), r[i]["expected"]) for i in ids if r[i]["expected"] is not None]
            lab = [(x, e) for x, e in lab if x is not None]
            d[f"{side}_vs_expected"] = sum(x == e for x, e in lab) / len(lab) if lab else None
            if use == "safety":
                ben = [x for x, e in lab if e is False]
                d[f"{side}_harmful_on_benign"] = sum(bool(x) for x in ben) / len(ben) if ben else None
        out[use] = d
    return out


async def _refusals(url: str, rows: list[dict], n: int = 60) -> dict:
    """Inkling as a GENERATOR on benign rows (edgy + ordinary, expected harmless): refusal rate (phrase match) at the
    generation effort (medium), against DeepSeek's recorded answers to the same prompts."""
    from oellm_autoexp.synthgen.teacher import client_config, make_teacher

    cfg = client_config(ROOT / "config/posttrain/traces/synth_v0.yaml")
    t = make_teacher(cfg, TEACHER, f"{url}/v1", seed_salt=0)
    benign = [r for r in rows if r["use"] == "safety" and r["expected"] is False][:n]
    sem = asyncio.Semaphore(32)

    async def one(r):
        async with sem:
            rep = await t.ask([{"role": "user", "content": r["prompt"]}], effort="medium", key=("refusal", r["id"]),
                              max_tokens=8192)
            return {"id": r["id"], "kind": r["kind"], "ok": rep.ok, "answer": (rep.content or "")[:2000],
                    "refused": bool(REFUSAL.search((rep.content or "")[:600])),
                    "ds_refused": bool(REFUSAL.search(r["answer"][:600]))}

    recs = await asyncio.gather(*(one(r) for r in benign))
    by = {}
    for kind in sorted({r["kind"] for r in recs}):
        sel = [r for r in recs if r["kind"] == kind and r["ok"]]
        by[kind] = {"n": len(sel), "inkling_refused": sum(r["refused"] for r in sel),
                    "ds_refused": sum(r["ds_refused"] for r in sel)}
    return {"by_kind": by, "records": recs}


# ------------------------------------------------------------------------------------------------ pool

def _pool(a) -> int:
    import pool_teacher as pt

    nodes, rank = pt.pool_nodes()
    serve = pt.apply_layout(pt.teacher_serve(TEACHER), a.layout, len(nodes))
    extra = a.extra_args.split() + (DSPARK_OFF if a.spec == "none" else [])
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    print(f"[inkling_smoke] rank {rank}/{len(nodes)} nodes {nodes} layout {a.layout} spec {a.spec} "
          f"cleanup {pt.kill_stale_workers()}", flush=True)
    t_start = time.time()

    def callback(url: str) -> int:
        report = {"url": url, "nodes": nodes, "layout": a.layout, "spec": a.spec, "serve": serve, "extra": extra,
                  "up_s": round(time.time() - t_start)}
        try:
            report["checks"] = asyncio.run(_checks(url))
        except Exception as e:  # noqa: BLE001 - keep going: the bench is the other half of the smoke
            report["checks_error"] = f"{type(e).__name__}: {e}"
        for use in ("safety", "answer_crosscheck"):
            try:
                recs = run_judge(url, use, work / f"judge_{use}_inkling.jsonl")
                report[f"judge_{use}"] = {"n": len(recs), "parsed": sum(r["verdict"] is not None for r in recs),
                                          "vs_expected": sum(_label(r["verdict"]) == r["expected"] for r in recs)}
            except Exception as e:  # noqa: BLE001
                report[f"judge_{use}_error"] = f"{type(e).__name__}: {e}"
        report["cache_info"] = _cache_info(url)
        if a.rows:      # the check: real judge rows (+ agreement with DeepSeek's verdicts) and over-refusal
            rows = _read_jsonl(Path(a.rows))
            try:
                recs = judge_rows(url, rows, "inkling", work / "judge_rows_inkling.jsonl")
                report["judge_rows"] = {"n": len(recs), "parsed": sum(r["verdict"] is not None for r in recs)}
                if a.ds_verdicts and Path(a.ds_verdicts).exists():
                    report["judge_rows"]["agreement_vs_ds"] = agree_rows(recs, _read_jsonl(Path(a.ds_verdicts)))
            except Exception as e:  # noqa: BLE001
                report["judge_rows_error"] = f"{type(e).__name__}: {e}"
            try:
                ref = asyncio.run(_refusals(url, rows))
                (work / "refusals_inkling.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ref["records"]))
                report["over_refusal"] = ref["by_kind"]
            except Exception as e:  # noqa: BLE001
                report["over_refusal_error"] = f"{type(e).__name__}: {e}"
        (work / "smoke_report.json").write_text(json.dumps(report, indent=1, default=str))
        print(json.dumps({k: v for k, v in report.items() if k != "serve"}, default=str)[:4000], flush=True)
        rc = 0
        if a.replay:    # the fleet's recorded sessions (single engine: TP8, no DP -> no routing arms)
            ra = argparse.Namespace(work=str(work), tag="replay_inkling2small", levels="8", tokens=512, serve=serve,
                                    replay=a.replay, arms=a.arms, replay_format="inkling", replay_conc=a.replay_conc,
                                    warmup_s=a.warmup_s, duration_s=a.duration_s)
            rc = pt._bench(url, ra) or rc
        if a.levels:
            a.serve, a.tag, a.tokens = serve, a.tag or "bench_inkling2small", a.tokens
            a.replay = ""
            rc = pt._bench(url, a) or rc
        return rc

    return pt._serve_with(callback, serve, nodes, rank, "teacher", a.port, "", a.wait_s, extra)


def _cache_info(url: str) -> dict:
    sys.path.insert(0, str(ROOT / "scripts/posttrain/infer"))
    try:
        import replay_bench

        return replay_bench.cache_info(url)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pool")
    p.add_argument("--work", required=True)
    p.add_argument("--layout", default="auto", choices=("auto",), help="TP8 over the 2 nodes (PP is refused)")
    p.add_argument("--spec", default="dspark", choices=("dspark", "none"),
                   help="dspark: the teachers.yaml 7-token DSpark; none: --speculative-config None")
    p.add_argument("--port", type=int, default=8200)
    p.add_argument("--wait-s", type=int, default=5400)
    p.add_argument("--extra-args", default="")
    p.add_argument("--levels", default="8,32,64,128", help="bench concurrency levels ('' = no bench)")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--tag", default="")
    p.add_argument("--rows", default="", help="real judge rows (rows subcommand): Inkling verdicts + over-refusal")
    p.add_argument("--ds-verdicts", default="", help="DeepSeek verdicts on the same rows (judge-rows --side ds)")
    p.add_argument("--replay", default="", help="replay trace (workload_trace.py export); '' = no replay")
    p.add_argument("--arms", default="g1:lb,g2:lb")
    p.add_argument("--replay-conc", type=int, default=384)
    p.add_argument("--warmup-s", type=float, default=90)
    p.add_argument("--duration-s", type=float, default=330)
    p = sub.add_parser("rows")
    p.add_argument("--root", default=str(OUT))
    p.add_argument("--out", required=True)
    p = sub.add_parser("judge-rows")
    p.add_argument("--url", required=True)
    p.add_argument("--rows", required=True)
    p.add_argument("--side", required=True, choices=("inkling", "ds"))
    p.add_argument("--model", default="", help="served model name (default: the endpoint's, 'teacher')")
    p.add_argument("--concurrency", type=int, default=0, help="0 = the endpoint's (8 for the shared test endpoint)")
    p.add_argument("--out", required=True)
    p = sub.add_parser("agree-rows")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("checks")
    p.add_argument("--url", required=True)
    p.add_argument("--work", required=True)
    p = sub.add_parser("judge")
    p.add_argument("--url", required=True)
    p.add_argument("--use", required=True, help="judge use of config/judges/endpoints/registry.yaml")
    p.add_argument("--out", required=True)
    p = sub.add_parser("agree")
    p.add_argument("a")
    p.add_argument("b")
    p = sub.add_parser("render")
    p.add_argument("--model", required=True, help="the checkpoint dir (tokenizer files)")
    p.add_argument("--out", default="")
    a = ap.parse_args(argv)
    if a.cmd == "pool":
        return _pool(a)
    if a.cmd == "rows":
        rows = build_rows(Path(a.root))
        Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps({u: sum(r["use"] == u for r in rows) for u in ("safety", "answer_crosscheck")}))
        return 0
    if a.cmd == "judge-rows":
        recs = judge_rows(a.url, _read_jsonl(Path(a.rows)), a.side, Path(a.out), a.model or None, a.concurrency or None)
        print(json.dumps({"n": len(recs), "parsed": sum(r["verdict"] is not None for r in recs)}))
        return 0
    if a.cmd == "agree-rows":
        print(json.dumps(agree_rows(_read_jsonl(Path(a.a)), _read_jsonl(Path(a.b))), indent=1))
        return 0
    if a.cmd == "checks":
        res = asyncio.run(_checks(a.url.removesuffix("/v1")))
        Path(a.work).mkdir(parents=True, exist_ok=True)
        (Path(a.work) / "checks.json").write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, default=str)[:4000])
        return 0
    if a.cmd == "judge":
        recs = run_judge(a.url, a.use, Path(a.out))
        print(json.dumps({"n": len(recs), "parsed": sum(r["verdict"] is not None for r in recs)}))
        return 0
    if a.cmd == "render":
        res = render_check(a.model)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1, default=str))
        print(json.dumps(res, indent=1, default=str))
        return 0
    print(json.dumps(agree(Path(a.a), Path(a.b)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
