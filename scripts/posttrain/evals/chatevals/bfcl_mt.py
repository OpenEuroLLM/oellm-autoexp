"""BFCL v4 multi-turn (base, miss_func, miss_param, long_context) in our tool format.

The model sees the BFCL function docs as tools through its chat template (FC mode: no BFCL system prompt), emits
``<tool_call>`` blocks (JSON or the Qwen XML form, ``parsers.parse_tool_calls``), and the calls run against the
BFCL API classes (``vendor_bfcl``: file system, math, messaging, posting, tickets, trading, travel, vehicle);
results come back as ``tool`` turns. A user turn ends when the model answers without a call or after
``MAX_STEPS`` steps (BFCL's limit, 20; ``tr.max_turns`` overrides); exceeding it force-terminates the episode
(BFCL: ``multi_turn:force_terminated``). miss_func turns add the held-out function to the tools with BFCL's
"I have updated some more functions ..." user message. Grading is BFCL's own ``multi_turn_checker`` (state of
every API instance + execution-result subsequence after each turn vs the ground truth executed on fresh
instances).

Data: ``DATA_BUILDERS["bfcl_mt"]`` (prepare_capeval_data.py --only bfcl_mt) writes self-contained records from a
``bfcl_eval`` wheel (pip download bfcl-eval --no-deps; unpacked, on PYTHONPATH or $OELLM_BFCL_DATA = its
``bfcl_eval/data``), so the eval nodes need only the vendored code.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import uuid
from collections import Counter
from pathlib import Path

from . import graders as G
from .parsers import parse_tool_calls, split_reasoning
from .tasks import Task
from .vendor_bfcl import multi_turn_utils as MU
from .vendor_bfcl.multi_turn_checker import multi_turn_checker

MAX_STEPS = 20
CATEGORIES = ("base", "miss_func", "miss_param", "long_context")
ADDITIONAL_FUNCTION_PROMPT = "I have updated some more functions you can choose from. What about now?"
FUNC_DOC_FILE = {
    "GorillaFileSystem": "gorilla_file_system.json", "MathAPI": "math_api.json",
    "MessageAPI": "message_api.json", "TwitterAPI": "posting_api.json", "TicketAPI": "ticket_api.json",
    "TradingBot": "trading_bot.json", "TravelAPI": "travel_booking.json",
    "VehicleControlAPI": "vehicle_control.json",
}


def call_string(name: str, arguments: dict) -> str:
    """BFCL's call form: name(k=repr(v), ...)."""
    return f"{name}(" + ", ".join(f"{k}={v!r}" for k, v in arguments.items()) + ")"


class BFCLMultiTurnTask(Task):
    name, file, breakdown = "bfcl_mt", "bfcl_mt.jsonl", "category"
    multi_turn = True

    def episode(self, rec, gen, tr, si):
        ns = f"bfclmt_{uuid.uuid4().hex}"
        functions = list(rec["functions"])
        missed = {int(k): v for k, v in (rec.get("missed_function") or {}).items()}
        limit = int(tr.max_turns or MAX_STEPS)
        msgs: list[dict] = []
        turns, total = [], 0
        last = {"text": "", "finish_reason": "stop"}
        invalid = unknown = 0
        forced = False
        try:
            for t, user_msgs in enumerate(rec["question"]):
                if t in missed:
                    functions = functions + missed[t]
                    user_msgs = [{"role": "user", "content": ADDITIONAL_FUNCTION_PROMPT}]
                msgs += [dict(m) for m in user_msgs]
                tools = [G.bfcl_tool_schema(f) for f in functions]
                names = {f["name"] for f in functions}
                steps, texts = [], []
                for step in range(limit + 1):
                    if step == limit:  # BFCL: count > MAXIMUM_STEP_LIMIT -> force quit
                        forced = True
                        break
                    out = gen(msgs, tools, key=f"{rec['id']}/{si}/{t}/{step}")
                    total += out["completion_tokens"]
                    last = out
                    texts.append(out["text"])
                    p = split_reasoning(out["text"], out["finish_reason"], thinking=bool(tr.thinking))
                    calls, bad, _ = parse_tool_calls(p.answer) if p.scorable else ([], 0, "")
                    invalid += bad
                    msgs.append({"role": "assistant", "content": p.answer})
                    if not calls:
                        break
                    strs = [call_string(c.name, c.arguments) for c in calls]
                    unknown += sum(1 for c in calls if c.name not in names)
                    results, _ = MU.execute_multi_turn_func_call(
                        strs, rec["initial_config"], rec["involved_classes"], ns, rec["bfcl_id"],
                        long_context=bool(rec.get("long_context")))
                    steps.append(strs)
                    msgs += [{"role": "tool", "content": r} for r in results]
                turns.append({"steps": steps, "texts": texts})
                if forced:
                    break
        finally:
            MU.reset(ns)
        return {"text": last["text"], "finish_reason": last["finish_reason"], "completion_tokens": total,
                "turns": turns, "force_terminated": forced, "invalid_calls": invalid,
                "unknown_function_calls": unknown}

    def grade_episode(self, rec, sample, tr):
        gt = rec["ground_truth"]
        base = {"invalid_calls": sample.get("invalid_calls", 0),
                "unknown_function_calls": sample.get("unknown_function_calls", 0)}
        decoded = [[s for s in turn["steps"] if s] for turn in sample.get("turns", [])]
        # informational: no call on a turn whose ground truth is empty (miss_func / miss_param)
        irr = [not decoded[i] for i, g in enumerate(gt) if not g and i < len(decoded)]
        base["irrelevance_ok"] = all(irr) if irr else None
        if sample.get("force_terminated") or len(decoded) != len(gt):
            return {"correct": False, "error_type": "multi_turn:force_terminated", **base}
        ns = f"bfclgr_{uuid.uuid4().hex}"
        try:
            res = multi_turn_checker(decoded, gt, {"initial_config": rec["initial_config"],
                                                   "involved_classes": rec["involved_classes"],
                                                   "id": rec["bfcl_id"]}, rec["category"], ns)
        finally:
            MU.reset(ns)
        return {"correct": bool(res.get("valid")), "error_type": res.get("error_type"), **base}

    def extra_metrics(self, items):
        g = [s for it in items for s in it["grades"]]
        errs = Counter(s.get("error_type") for s in g if not s.get("correct"))
        return {"error_types": dict(errs.most_common()),
                "invalid_calls_per_episode": sum(s.get("invalid_calls", 0) for s in g) / max(1, len(g)),
                "unknown_calls_per_episode": sum(s.get("unknown_function_calls", 0) for s in g) / max(1, len(g))}


TASKS_EXT = [BFCLMultiTurnTask()]

# ------------------------------------------------------------------------------------------------ data


def bfcl_data_dir() -> Path:
    env = os.environ.get("OELLM_BFCL_DATA")
    if env:
        return Path(env)
    spec = importlib.util.find_spec("bfcl_eval")  # no import: the package __init__ pulls heavy deps
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("bfcl_mt: set $OELLM_BFCL_DATA to an unpacked bfcl_eval wheel's bfcl_eval/data")
    return Path(list(spec.submodule_search_locations)[0]) / "data"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open(encoding="utf-8") if x.strip()]


def build_records(data: Path, per_category: int = 50) -> list[dict]:
    docs = {c: _jsonl(data / "multi_turn_func_doc" / f) for c, f in FUNC_DOC_FILE.items()}
    recs = []
    for cat in CATEGORIES:
        entries = _jsonl(data / f"BFCL_v4_multi_turn_{cat}.json")
        gts = {r["id"]: r["ground_truth"] for r in _jsonl(data / "possible_answer" / f"BFCL_v4_multi_turn_{cat}.json")}
        rng = random.Random(f"bfcl_mt/{cat}")
        pick = sorted(rng.sample(range(len(entries)), min(per_category, len(entries))))
        for i in pick:
            e = entries[i]
            funcs = [d for c in e["involved_classes"] for d in docs[c]]
            missed = {}
            for turn, names in (e.get("missed_function") or {}).items():
                missed[turn] = [d for d in funcs if d["name"] in names]
                funcs = [d for d in funcs if d["name"] not in names]
            recs.append({"id": f"bfcl_mt/{e['id']}", "bfcl_id": e["id"], "category": cat,
                         "question": e["question"], "initial_config": e["initial_config"],
                         "involved_classes": e["involved_classes"], "ground_truth": gts[e["id"]],
                         "functions": funcs, "missed_function": missed, "long_context": cat == "long_context"})
    return recs


def _build(out: Path, args=None) -> None:
    recs = build_records(bfcl_data_dir(), int(getattr(args, "bfcl_mt_per_category", 50) or 50))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "bfcl_mt.jsonl").open("w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[capeval-data] bfcl_mt.jsonl: {len(recs)} records ({dict(Counter(r['category'] for r in recs))})")


DATA_BUILDERS = {"bfcl_mt": _build}
