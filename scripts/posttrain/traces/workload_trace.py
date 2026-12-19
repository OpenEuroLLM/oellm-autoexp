#!/usr/bin/env python3
"""The REAL generation workload of the cool2t fleet, from probe records: profile + replay trace.

    # per task group: prompt / output token distributions, turns, prefix sharing (within a session, across items of a
    # task, across tasks) and the prefill a prefix cache could save under DP8 routing (least-loaded vs session affinity)
    python scripts/posttrain/traces/workload_trace.py profile --tokenizer DIR --out report.json
    # the replay trace for bench_client.py --replay (one line per session; requests cut from the conversation)
    python scripts/posttrain/traces/workload_trace.py export --tokenizer DIR --out replay_v1.jsonl

Sources (``SOURCES``) are the probe outputs under ``output/`` (cool2t_spec_probe, sessfam_probe, bridge_lang_probe,
synthgen_behaviour_probe): DeepSeek-V4.1-Flash records of the wave-1 tasks (synthgen_mn5.md §8.2). A record becomes
one *session* = the ordered teacher requests of one item:

* ``assistant`` turns: request k = the conversation before assistant message k (OpenAI form, tool calls with
  ``call_<turn>_<i>`` ids as ``agentic.to_openai_messages`` sends them), ``max_tokens`` = the tokens of the recorded
  reply (reasoning + content + calls);
* ``user_sim`` turns (chat, sess_api, sess_recovery): the simulator's system prompt + its flipped view of the
  conversation (``user_sim.user_view``) before each user turn;
* ``prompt_writer`` (spec tasks): ``spec.writer_prompt(item)`` when the item file is local, else a filler;
* other roles (judge, designer, aux): token-count-matched fillers, unique per session (no sharing assumed:
  conservative);
* calibration: when the record's usage says a role generated more than the reconstruction (pushback samples,
  rechecks, retries), the first request of that role is repeated until the completion tokens match
  (same prompt -> its prefix is shared, as with real resamples).

Rendering for the profile uses the fork's own encoder (``submodules/vllm/vllm/tokenizers/deepseek_v41_encoding.py``,
stdlib only) and the checkpoint's ``tokenizer.json``, so prefix lengths are exact up to the template's tool-section
rendering; prefix-cache hits are simulated with chained block hashes of ``--block`` tokens (an infinite cache per DP
rank: an upper bound for what LRU eviction keeps).
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "output"

# (task, group, record file, item file or None); groups = cool2t_genfleet_wave1_mn5.yaml
SOURCES: list[tuple[str, str, str, str | None]] = [
    ("chat", "g1", "cool2t_spec_probe/chat/chat.jsonl", None),
    ("nothink_spec", "g1", "cool2t_spec_probe/nothink_spec/spec_nothink.jsonl", "cool2t_spec_probe/items/nothink_spec.jsonl"),
    ("bridge_spec", "g1", "cool2t_spec_probe/bridge_spec/spec_bridge.jsonl", "cool2t_spec_probe/items/bridge_spec.jsonl"),
    ("bridge_spec", "g1", "bridge_lang_probe/bridge_spec/spec_bridge.jsonl", "bridge_lang_probe/items/bridge_spec.jsonl"),
    ("if_spec", "g1", "cool2t_spec_probe/if_spec/spec_if.jsonl", "cool2t_spec_probe/items/if_spec.jsonl"),
    ("safety_edgy", "g1", "cool2t_spec_probe/safety_edgy/spec_safety.jsonl", "cool2t_spec_probe/items/safety_edgy_spec.jsonl"),
    ("premise", "g1", "synthgen_behaviour_probe/premise_probe/premise.jsonl", None),
    ("pushback", "g1", "synthgen_behaviour_probe/pushback_probe/pushback.jsonl", None),
    ("mtif_spec", "g2", "cool2t_spec_probe/mtif_spec/spec_mtif.jsonl", "cool2t_spec_probe/items/mtif_spec.jsonl"),
    ("safety_unsafe", "g2", "cool2t_spec_probe/safety_unsafe/spec_safety.jsonl", "cool2t_spec_probe/items/safety_unsafe_spec.jsonl"),
    ("sess_data", "g2", "sessfam_probe/sess_data/sess_data.jsonl", None),
    ("sess_api", "g2", "sessfam_probe/sess_api/sess_api.jsonl", None),
    ("sess_repo", "g2", "sessfam_probe/sess_repo/sess_repo.jsonl", None),
    ("sess_web", "g2", "sessfam_probe/sess_web/sess_web.jsonl", None),
    ("sess_recovery", "g2", "sessfam_probe/sess_recovery/sess_recovery.jsonl", None),
]

# fleet concurrency weights (cool2t_genfleet_wave1_mn5.yaml aux.weights) of the tasks with probe records; the tasks
# without records (levels 2.2, longctx 1.5, identity 0.3, if_human / bridge / prob_if 0.5 each in g1; tool_env 4,
# tool_fc_design 4.3, tool_pi 1.5, tool_fc_mock 0.4 in g2) are not replayed (g1: 5.5 of 77.6, g2: 10.2 of 89.9)
FLEET_WEIGHTS = {
    "chat": 16.5, "nothink_spec": 9.4, "bridge_spec": 31.9, "if_spec": 6.0, "safety_edgy": 7.8, "premise": 0.5,
    "pushback": 0.5,
    "mtif_spec": 19.9, "safety_unsafe": 4.1, "sess_data": 19, "sess_repo": 15, "sess_web": 2.3, "sess_api": 7.8,
    "sess_recovery": 12.6,
}

# what the synth teachers send (config/posttrain/traces/synth_v0.yaml ds41flash / _nothink)
DS_THINK = {"chat_template_kwargs": {"thinking_mode": "thinking", "reasoning_effort": 60}}
DS_NOTHINK = {"chat_template_kwargs": {"thinking": False}}


# ------------------------------------------------------------------------------------------------ records -> sessions

def _jsonl(path: Path) -> Iterable[dict]:
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _usage(rec: Mapping) -> dict[str, dict[str, float]]:
    """{role: {prompt, completion, requests?}} from either usage layout (synth: prompt/completion/cached;
    tool / sessfam: prompt_tokens/completion_tokens/requests)."""
    out: dict[str, dict[str, float]] = {}
    for role, u in (rec.get("usage") or {}).items():
        if not isinstance(u, Mapping):
            continue
        out[role] = {"prompt": float(u.get("prompt", u.get("prompt_tokens", 0)) or 0),
                     "completion": float(u.get("completion", u.get("completion_tokens", 0)) or 0),
                     "requests": float(u.get("requests", 0) or 0)}
    return out


def _openai_from_rows(msgs: Sequence[Mapping]) -> list[dict]:
    """synth row messages (role / content / reasoning_content / tool_calls) -> OpenAI request messages."""
    out = []
    for m in msgs:
        d = {"role": m["role"], "content": m.get("content") or ""}
        if m.get("reasoning_content"):
            d["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            d["tool_calls"] = m["tool_calls"]
        out.append(d)
    return out


def _assistant_text(m: Mapping) -> str:
    calls = "".join(json.dumps(c.get("function") or c, ensure_ascii=False) for c in m.get("tool_calls") or [])
    return (m.get("reasoning_content") or "") + (m.get("content") or "") + calls


class Tok:
    """tokenizer.json of the checkpoint (``tokenizers`` only, no transformers)."""

    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        p = Path(path)
        self.tok = Tokenizer.from_file(str(p / "tokenizer.json" if p.is_dir() else p))

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def n(self, text: str) -> int:
        return len(self.ids(text)) if text else 0


def _sim_system(persona: str) -> str:
    from oellm_autoexp.traces.user_sim import DONE, SYSTEM

    return SYSTEM.format(persona=persona or "a user", goal="(the scenario's goal)", follow_ups="", known="", done=DONE)


def _user_view(conv: Sequence[Mapping]) -> list[dict]:
    from oellm_autoexp.traces.user_sim import user_view

    return user_view([{"role": m["role"], "content": m.get("content") or ""} for m in conv])


def record_session(task: str, group: str, rec: Mapping, items: Mapping[str, Mapping], tok: Tok) -> dict | None:
    """One probe record -> a session (see the module doc)."""
    usage = _usage(rec)
    sid = f"{task}:{rec.get('id') or rec.get('item_id')}"
    reqs: list[dict] = []
    tools = None
    think = False
    if rec.get("conversation") is not None:          # tool / sessfam layout: our-format conversation + tools
        from oellm_autoexp.traces.agentic import to_openai_messages

        conv = list(rec["conversation"])
        msgs = to_openai_messages(conv, send_reasoning=True)
        tools = rec.get("tools") or None
        think = any(m.get("reasoning_content") for m in msgs)
        persona = ((rec.get("meta") or {}).get("facets") or {}).get("persona") or ""
    else:
        rows = rec.get("rows") or []
        if rows:
            msgs = _openai_from_rows(rows[0].get("messages") or [])
            lvl = (rows[0].get("meta") or {}).get("thinking_level")
            think = bool((rec.get("meta") or {}).get("think")) or (lvl not in (None, "no_think", "none")) \
                or any(m.get("reasoning_content") for m in msgs)
            persona = (rows[0].get("meta") or {}).get("persona") or ""
        else:
            wp = (rec.get("meta") or {}).get("written_prompt")
            msgs = [{"role": "user", "content": wp}] if wp else []
            think = bool((rec.get("meta") or {}).get("think"))
            persona = ""
    # aux requests before the conversation: the prompt writer (spec tasks) and the scenario designer (sessions)
    if "prompt_writer" in usage:
        it = items.get(str(rec.get("id"))) or items.get(str(rec.get("item_id")))
        u = usage["prompt_writer"]
        if it is not None:
            try:
                from oellm_autoexp.synthgen.generators.spec import writer_prompt

                reqs.append({"role": "prompt_writer", "messages": [{"role": "user", "content": writer_prompt(it)}],
                             "think": False, "max_tokens": max(16, int(u["completion"]))})
            except Exception:  # noqa: BLE001 - item without a spec: filler
                it = None
        if it is None:
            reqs.append({"role": "prompt_writer", "filler_tokens": int(u["prompt"]), "think": False,
                         "max_tokens": max(16, int(u["completion"]))})
    if "designer" in usage:
        u = usage["designer"]
        reqs.append({"role": "designer", "filler_tokens": int(u["prompt"] / max(1, u["requests"] or 1)),
                     "think": False, "max_tokens": max(16, int(u["completion"] / max(1, u["requests"] or 1)))})
    # the conversation: user-simulator turns (when the record used one) and assistant turns
    has_sim = "user_sim" in usage
    for k, m in enumerate(msgs):
        if m["role"] == "user" and has_sim:
            view = _user_view([x for x in msgs[:k] if x["role"] in ("user", "assistant")])
            n_sim = max(1, int(usage["user_sim"]["requests"] or sum(1 for x in msgs if x["role"] == "user")))
            reqs.append({"role": "user_sim", "messages": [{"role": "system", "content": _sim_system(persona)}, *view]
                         if view else [{"role": "system", "content": _sim_system(persona)},
                                       {"role": "user", "content": "(The conversation starts now. Write your first "
                                                                   "message to the assistant.)"}],
                         "think": False, "max_tokens": max(8, int(usage["user_sim"]["completion"] / n_sim))})
        if m["role"] == "assistant":
            reqs.append({"role": "assistant", "cut": k, "think": think,
                         "max_tokens": max(16, tok.n(_assistant_text(m)))})
    if not msgs and "assistant" in usage:
        u = usage["assistant"]
        reqs.append({"role": "assistant", "filler_tokens": int(u["prompt"]), "think": think,
                     "max_tokens": max(16, int(u["completion"]))})
    # judges / aux: fillers (one request each, unique text)
    for role, u in usage.items():
        if role in ("assistant", "prompt_writer", "designer", "user_sim") or u["completion"] <= 0:
            continue
        n = max(1, int(u["requests"] or 1))
        for _ in range(n):
            reqs.append({"role": role, "filler_tokens": int(u["prompt"] / n), "think": False,
                         "max_tokens": max(8, int(u["completion"] / n))})
    # calibration: repeat the first assistant request until the recorded completion tokens are reached
    if "assistant" in usage and msgs:
        have = sum(r["max_tokens"] for r in reqs if r["role"] == "assistant")
        gap = usage["assistant"]["completion"] - have
        first = next((r for r in reqs if r["role"] == "assistant"), None)
        if first is not None and gap > 0.25 * first["max_tokens"]:
            n_extra = int(round(gap / first["max_tokens"]))
            reqs += [dict(first, resample=i + 1) for i in range(min(n_extra, 64))]
    if not reqs:
        return None
    return {"task": task, "group": group, "sid": sid, "think": think, "messages": msgs, "tools": tools,
            "requests": reqs, "usage": usage, "keep": bool(rec.get("keep"))}


def load_sessions(tok: Tok, root: Path = OUT, sources=SOURCES) -> list[dict]:
    out = []
    for task, group, rel, item_rel in sources:
        p = root / rel
        if not p.exists():
            print(f"[workload] missing {p}", file=sys.stderr)
            continue
        items = {str(it.get("id")): it for it in _jsonl(root / item_rel)} if item_rel and (root / item_rel).exists() \
            else {}
        for rec in _jsonl(p):
            s = record_session(task, group, rec, items, tok)
            if s is not None:
                out.append(s)
    return out


# ------------------------------------------------------------------------------------------------ rendering

_ENC = None


def encoder():
    """The fork's DeepSeek-V4.1 prompt encoder, loaded by file path (stdlib only, no vLLM import)."""
    global _ENC
    if _ENC is None:
        p = ROOT / "submodules/vllm/vllm/tokenizers/deepseek_v41_encoding.py"
        spec = importlib.util.spec_from_file_location("ds41_encoding", p)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ENC = mod
    return _ENC


def _filler(sid: str, role: str, n: int) -> str:
    rng = random.Random(f"{sid}:{role}:{n}")
    words = ("data", "model", "river", "table", "open", "light", "green", "value", "system", "paper", "north",
             "small", "change", "result", "people", "number", "water", "simple", "order", "field")
    return f"[{sid} {role}] " + " ".join(rng.choice(words) for _ in range(max(0, n)))


def request_messages(sess: Mapping, req: Mapping) -> tuple[list[dict], list | None]:
    """(messages, tools) of one request of a session."""
    if "cut" in req:
        return list(sess["messages"][: req["cut"]]), sess.get("tools")
    if "messages" in req:
        return list(req["messages"]), None
    return [{"role": "user", "content": _filler(sess["sid"], req["role"], int(req.get("filler_tokens", 0)))}], None


def render(messages: Sequence[Mapping], tools, think: bool) -> str:
    """The prompt text as the fork renders it (tools go into the system message, as the tokenizer wrapper does)."""
    enc = encoder()
    conv = [dict(m) for m in messages]
    for m in conv:   # the encoder wants dict arguments
        for c in m.get("tool_calls") or []:
            f = c.get("function") or {}
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    pass
    if tools:
        sys_m = next((m for m in conv if m["role"] == "system"), None)
        if sys_m is None:
            sys_m = {"role": "system", "content": ""}
            conv.insert(0, sys_m)
        sys_m["tools"] = tools
    try:
        return enc.encode_messages(conv, thinking_mode="thinking" if think else "chat", drop_thinking=True,
                                   reasoning_effort=60 if think else "high")
    except Exception:  # noqa: BLE001 - odd message layouts: a plain join keeps the prefix structure
        return "".join(f"<|{m['role']}|>{m.get('reasoning_content') or ''}{m.get('content') or ''}" for m in conv)


# ------------------------------------------------------------------------------------------------ prefix simulation

def block_hashes(ids: Sequence[int], block: int, salt: str = "") -> list[bytes]:
    """Chained hashes of the FULL blocks of ``ids`` (vLLM's prefix-cache keys: a block hit needs its whole prefix)."""
    out, h = [], hashlib.blake2b(salt.encode(), digest_size=16).digest()
    for i in range(0, len(ids) - block + 1, block):
        h = hashlib.blake2b(h + b"".join(int(t).to_bytes(4, "little") for t in ids[i:i + block]),
                            digest_size=16).digest()
        out.append(h)
    return out


def _pct(xs: Sequence[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return float(s[min(len(s) - 1, int(q * len(s)))])


def dist(xs: Sequence[float]) -> dict:
    return {"n": len(xs), "mean": round(statistics.fmean(xs), 1) if xs else 0, "p50": _pct(xs, 0.5),
            "p90": _pct(xs, 0.9), "max": max(xs) if xs else 0}


def profile(sessions: Sequence[Mapping], tok: Tok, block: int = 64, dp: int = 8, seed: int = 0) -> dict:
    """Token distributions and the prefix-cache simulation per group / task / role.

    Requests are interleaved as the fleet runs them: sessions of all tasks of a group start round-robin, each
    session's requests are in order (one at a time). Hits are attributed to where the block was first written:
    the same session (multi-turn / tool-loop history, resamples), another session of the same task (system prompts,
    tool schemas, writer templates), another task. Three routings over ``dp`` engines: ``single`` (one cache = the
    upper bound = perfect affinity with no load imbalance), ``least_loaded`` (vLLM's DP balancer: load only, modelled
    as a uniformly random engine per request), ``affinity`` (engine = hash(session) % dp).
    """
    rng = random.Random(seed)
    by_group: dict[str, list[Mapping]] = collections.defaultdict(list)
    for s in sessions:
        by_group[s["group"]].append(s)
    report: dict = {"block": block, "dp": dp, "groups": {}}
    for group, ss in sorted(by_group.items()):
        # round-robin interleave of sessions, requests in order within a session
        queues = [list(enumerate(s["requests"])) for s in ss]
        order = []
        while any(queues):
            for qi, q in enumerate(queues):
                if q:
                    order.append((qi, *q.pop(0)))
        caches = {"single": [dict()], "least_loaded": [dict() for _ in range(dp)], "affinity": [dict() for _ in range(dp)]}
        stats = {r: collections.Counter() for r in caches}
        per_task = collections.defaultdict(lambda: {"prompt": [], "output": [], "requests": 0, "sessions": set(),
                                                     "turns": collections.Counter(),
                                                     "hits": {r: collections.Counter() for r in caches}})
        per_role = collections.defaultdict(lambda: {"prompt": [], "output": []})
        for qi, _ri, req in order:
            s = ss[qi]
            msgs, tools = request_messages(s, req)
            ids = tok.ids(render(msgs, tools, bool(req.get("think"))))
            out_n = int(req["max_tokens"])
            pt = per_task[s["task"]]
            pt["prompt"].append(len(ids))
            pt["output"].append(out_n)
            pt["requests"] += 1
            pt["sessions"].add(s["sid"])
            pt["turns"][s["sid"]] += req["role"] == "assistant"
            per_role[f"{s['task']}/{req['role']}"]["prompt"].append(len(ids))
            per_role[f"{s['task']}/{req['role']}"]["output"].append(out_n)
            hs = block_hashes(ids, block)
            # what the engine holds after the request: prompt + the generated reply (the next turn's history)
            if "cut" in req:
                full = tok.ids(render(s["messages"][: req["cut"] + 1], tools, bool(req.get("think"))))
                hs_after = block_hashes(full, block)
            else:
                hs_after = hs
            eng = {"single": 0, "least_loaded": rng.randrange(dp),
                   "affinity": int.from_bytes(hashlib.blake2b(s["sid"].encode(), digest_size=8).digest(), "little") % dp}
            for routing, cs in caches.items():
                c = cs[eng[routing]]
                hit = {"session": 0, "task": 0, "cross_task": 0}
                for h in hs:
                    owner = c.get(h)
                    if owner is None:
                        break
                    if owner[1] == s["sid"]:
                        hit["session"] += block
                    elif owner[0] == s["task"]:
                        hit["task"] += block
                    else:
                        hit["cross_task"] += block
                for h in hs_after:
                    c.setdefault(h, (s["task"], s["sid"]))
                st = stats[routing]
                st["prompt"] += len(ids)
                st["output"] += out_n
                for k, v in hit.items():
                    st[f"hit_{k}"] += v
                    pt["hits"][routing][k] += v
        g = {"sessions": len(ss), "requests": len(order), "routing": {}, "tasks": {}, "roles": {}}
        for routing, st in stats.items():
            hits = st["hit_session"] + st["hit_task"] + st["hit_cross_task"]
            g["routing"][routing] = {
                "prompt_tokens": st["prompt"], "output_tokens": st["output"],
                "prompt_per_output": round(st["prompt"] / max(1, st["output"]), 2),
                "hit_tokens": hits, "hit_frac": round(hits / max(1, st["prompt"]), 3),
                "hit_frac_session": round(st["hit_session"] / max(1, st["prompt"]), 3),
                "hit_frac_task": round(st["hit_task"] / max(1, st["prompt"]), 3),
                "hit_frac_cross_task": round(st["hit_cross_task"] / max(1, st["prompt"]), 3),
                "computed_prefill_per_output": round((st["prompt"] - hits) / max(1, st["output"]), 2)}
        for task, pt in sorted(per_task.items()):
            P = sum(pt["prompt"])
            g["tasks"][task] = {
                "sessions": len(pt["sessions"]), "requests": pt["requests"],
                "requests_per_session": round(pt["requests"] / max(1, len(pt["sessions"])), 2),
                "assistant_turns_per_session": dist(list(pt["turns"].values())),
                "prompt": dist(pt["prompt"]), "output": dist(pt["output"]),
                "prompt_tokens": P, "output_tokens": sum(pt["output"]),
                "prompt_per_output": round(P / max(1, sum(pt["output"])), 2),
                "hit_frac": {r: {k: round(v / max(1, P), 3) for k, v in h.items()} for r, h in pt["hits"].items()},
                "fleet_weight": FLEET_WEIGHTS.get(task)}
        for role, d in sorted(per_role.items()):
            g["roles"][role] = {"prompt": dist(d["prompt"]), "output": dist(d["output"])}
        report["groups"][group] = g
    return report


def usage_check(sessions: Sequence[Mapping]) -> dict:
    """Reconstructed completion tokens vs the records' usage (per task and role): how faithful the trace is."""
    rec = collections.defaultdict(lambda: collections.Counter())
    for s in sessions:
        for role, u in s["usage"].items():
            rec[(s["task"], role)]["usage_completion"] += u["completion"]
            rec[(s["task"], role)]["usage_prompt"] += u["prompt"]
        for r in s["requests"]:
            rec[(s["task"], r["role"])]["trace_completion"] += r["max_tokens"]
    return {f"{t}/{r}": {"usage_completion": int(c["usage_completion"]), "trace_completion": int(c["trace_completion"]),
                         "ratio": round(c["trace_completion"] / c["usage_completion"], 2) if c["usage_completion"] else None,
                         "usage_prompt": int(c["usage_prompt"])}
            for (t, r), c in sorted(rec.items())}


# ------------------------------------------------------------------------------------------------ export

def export(sessions: Sequence[Mapping], out: Path) -> dict:
    """The replay trace: a header line, then one session per line. Request bodies are built by the replay client
    (bench_client.py --replay), which adds the teacher's kwargs (--format ds | inkling)."""
    n = 0
    with open(out, "w") as f:
        f.write(json.dumps({"_header": True, "version": 1, "fleet_weights": FLEET_WEIGHTS,
                            "source": "scripts/posttrain/traces/workload_trace.py export",
                            "sessions": len(sessions)}) + "\n")
        for s in sessions:
            f.write(json.dumps({k: s[k] for k in ("task", "group", "sid", "think", "messages", "tools", "requests")},
                               ensure_ascii=False) + "\n")
            n += 1
    return {"sessions": n, "bytes": out.stat().st_size}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=("profile", "export"))
    ap.add_argument("--tokenizer", required=True, help="the checkpoint's tokenizer.json (file or directory)")
    ap.add_argument("--root", default=str(OUT), help="where the probe outputs are (default output/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=64, help="prefix-cache block size in tokens")
    ap.add_argument("--dp", type=int, default=8)
    a = ap.parse_args(argv)
    tok = Tok(a.tokenizer)
    sessions = load_sessions(tok, Path(a.root))
    if a.mode == "export":
        print(json.dumps(export(sessions, Path(a.out))))
        return 0
    rep = profile(sessions, tok, block=a.block, dp=a.dp)
    rep["usage_check"] = usage_check(sessions)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for g, d in rep["groups"].items():
        print(g, json.dumps(d["routing"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
