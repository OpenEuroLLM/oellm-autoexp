#!/usr/bin/env python3
"""Workload-replay benchmark: replay the recorded generation sessions of the fleet against a running teacher server.

    python scripts/posttrain/infer/bench_client.py --url http://HEAD:8200 --tokenizer X \
        --replay replay_v1.jsonl --arms g2:lb,g2:aff,g2:off,g1:lb,g1:aff --out bench.json

The trace comes from ``scripts/posttrain/traces/workload_trace.py export`` (probe records of the wave-1 tasks): one
line per session (task, group, OpenAI messages, tools, the ordered requests). An ARM replays one group's sessions as
the fleet runs them -- a closed loop of ``concurrency`` slots split over the tasks by the fleet weights
(``synthgen_run.split_concurrency``), each slot replaying one session after another, the requests of a session one at
a time, every request with ``max_tokens`` = the recorded reply length and ``ignore_eos`` (identical work in every arm)
-- for ``warmup_s + duration_s`` and measures the window after the warm-up.

Arm syntax ``GROUP:MODE[@CONCURRENCY]`` (GROUP g1 | g2 | all):
  * ``lb``  : no routing header (vLLM's DP balancer: least loaded) = the wave-1 fleet;
  * ``aff`` : ``X-data-parallel-rank`` = hash(session) % dp_ranks, least-loaded fallback when the preferred rank has
              more than ``affinity_slack`` more in-flight requests of this task (megatron/rl/inference/vllm_remote.py);
  * ``off`` : a unique ``cache_salt`` per request = no prefix reuse at all (the prefix-caching-off reference without
              a server restart).
Each arm and each replay cycle of a session gets its own ``cache_salt`` namespace, so a session replayed again or an
arm run after another never hits blocks of an earlier replay; sessions of one cycle share a namespace, so system
prompts / tool schemas shared across items still hit.

Measured per arm over the window (server counters of /metrics, summed over the DP engines; the requests still in
flight at the window end are aborted, their tokens up to then count): output tok/s (``generation_tokens``), prompt
tok/s (``prompt_tokens``), computed-prefill tok/s (prefix-cache queries minus hits), prefix hit rate, DSpark
acceptance (mean + per position), KV-cache usage, running / waiting requests, preemptions; client side: TTFT and
output tok/s per task (streamed tokens binned per second: ``token_ids`` per chunk when the server returns them, else
one per chunk).
"""

from __future__ import annotations

import collections
import hashlib
import http.client
import json
import random
import re
import socket
import threading
import time
import urllib.parse
import uuid
from typing import Any, Mapping, Sequence

DS_THINK = {"chat_template_kwargs": {"thinking_mode": "thinking", "reasoning_effort": 60}}
DS_NOTHINK = {"chat_template_kwargs": {"thinking": False}}
MODES = ("lb", "aff", "off")


# ------------------------------------------------------------------------------------------------ trace

def load_trace(path: str) -> tuple[dict, list[dict]]:
    header, sessions = {}, []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("_header"):
                header = d
            else:
                sessions.append(d)
    return header, sessions


def parse_arms(text: str, default_conc: int) -> list[dict]:
    arms = []
    for tok in [x.strip() for x in (text or "").split(",") if x.strip()]:
        head, _, conc = tok.partition("@")
        group, sep, mode = head.partition(":")
        if not sep or mode not in MODES:
            raise SystemExit(f"--arms: {tok!r} is not GROUP:MODE[@C] with MODE in {MODES}")
        arms.append({"name": tok, "group": group, "mode": mode, "concurrency": int(conc) if conc else default_conc})
    if not arms:
        raise SystemExit("--arms: empty")
    return arms


def split_slots(tasks: Mapping[str, float], total: int) -> dict[str, int]:
    """Concurrency per task as the fleet driver splits it (synthgen_run.split_concurrency: max(4, C * w / W))."""
    w = sum(tasks.values()) or 1.0
    return {t: max(4, int(total * float(v) / w)) for t, v in tasks.items()}


def filler(sid: str, role: str, n: int) -> str:
    """Same text as workload_trace._filler (unique per session and role)."""
    rng = random.Random(f"{sid}:{role}:{n}")
    words = ("data", "model", "river", "table", "open", "light", "green", "value", "system", "paper", "north",
             "small", "change", "result", "people", "number", "water", "simple", "order", "field")
    return f"[{sid} {role}] " + " ".join(rng.choice(words) for _ in range(max(0, n)))


def request_body(sess: Mapping, req: Mapping, fmt: str, model: str, max_model_len: int = 65536,
                 max_tokens_cap: int = 32768) -> dict:
    """The /v1/chat/completions body of one recorded request (``fmt`` ds | inkling)."""
    if "cut" in req:
        msgs, tools = [dict(m) for m in sess["messages"][: req["cut"]]], sess.get("tools")
    elif "messages" in req:
        msgs, tools = [dict(m) for m in req["messages"]], None
    else:
        msgs, tools = [{"role": "user", "content": filler(sess["sid"], req["role"], int(req.get("filler_tokens", 0)))}], None
    think = bool(req.get("think"))
    if fmt == "inkling":
        for m in msgs:
            if "reasoning_content" in m:
                m["reasoning"] = m.pop("reasoning_content")
        kw = {"reasoning_effort": "medium" if think else "none"}
    else:
        kw = json.loads(json.dumps(DS_THINK if think else DS_NOTHINK))
    approx_prompt = sum(len(m.get("content") or "") + len(m.get("reasoning_content") or m.get("reasoning") or "")
                        for m in msgs) // 3 + (len(json.dumps(tools)) // 3 if tools else 0)
    mt = max(1, min(int(req["max_tokens"]), max_tokens_cap, max_model_len - approx_prompt - 256))
    body = {"model": model, "messages": msgs, "max_tokens": mt, "temperature": 1.0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True, **kw}
    if tools:
        body["tools"] = tools
    return body


def affinity_rank(key: str, dp: int) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode(), digest_size=8).digest(), "little") % dp


# ------------------------------------------------------------------------------------------------ metrics

_METRIC = re.compile(r"^(vllm:[a-z_]+?)(?:_total)?(\{[^}]*\})? (\S+)$")
COUNTERS = ("vllm:prefix_cache_queries", "vllm:prefix_cache_hits", "vllm:num_preemptions",
            "vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens",
            "vllm:prompt_tokens", "vllm:generation_tokens")
GAUGES = ("vllm:kv_cache_usage_perc", "vllm:num_requests_running", "vllm:num_requests_waiting")


def scrape(url: str) -> dict:
    """Counters summed over engines, gauges as (sum, n) per name, accepted tokens per position."""
    u = urllib.parse.urlparse(url)
    try:
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
        conn.request("GET", "/metrics")
        text = conn.getresponse().read().decode()
        conn.close()
    except (OSError, http.client.HTTPException):
        return {}
    out: dict[str, Any] = {"per_pos": {}}
    for line in text.splitlines():
        m = _METRIC.match(line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        try:
            v = float(val)
        except ValueError:
            continue
        if name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            pos = re.search(r'position="(\d+)"', labels)
            if pos:
                out["per_pos"][int(pos.group(1))] = out["per_pos"].get(int(pos.group(1)), 0.0) + v
        elif name in COUNTERS:
            out[name] = out.get(name, 0.0) + v
        elif name in GAUGES:
            s, n = out.get(name, (0.0, 0))
            out[name] = (s + v, n + 1)
    return out


def cache_info(url: str) -> dict:
    """KV room from ``vllm:cache_config_info`` (labels num_gpu_blocks, block_size, cache_dtype ... per engine):
    the KV capacity in tokens per engine and in total."""
    u = urllib.parse.urlparse(url)
    try:
        conn = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
        conn.request("GET", "/metrics")
        text = conn.getresponse().read().decode()
        conn.close()
    except (OSError, http.client.HTTPException):
        return {}
    engines = []
    for line in text.splitlines():
        if line.startswith("vllm:cache_config_info{"):
            labels = dict(re.findall(r'(\w+)="([^"]*)"', line))
            try:
                labels["kv_tokens"] = int(labels.get("num_gpu_blocks") or 0) * int(labels.get("block_size") or 0)
            except ValueError:
                pass
            engines.append(labels)
    return {"engines": engines, "kv_tokens_total": sum(int(e.get("kv_tokens") or 0) for e in engines)}


class Sampler(threading.Thread):
    """Polls /metrics every ``every_s``: gauge time series (KV usage mean over engines, running / waiting sums)."""

    def __init__(self, url: str, every_s: float = 10.0):
        super().__init__(daemon=True)
        self.url, self.every_s = url, every_s
        self.samples: list[tuple[float, dict]] = []
        self.halt = threading.Event()

    def run(self):
        while not self.halt.is_set():
            self.samples.append((time.time(), scrape(self.url)))
            self.halt.wait(self.every_s)


# ------------------------------------------------------------------------------------------------ replay

class Slot(threading.Thread):
    """One concurrency slot of one task: replays that task's sessions one after another."""

    def __init__(self, arm: "Arm", task: str):
        super().__init__(daemon=True)
        self.arm, self.task = arm, task
        self.conn: http.client.HTTPConnection | None = None

    def run(self):
        a = self.arm
        while not a.stop.is_set():
            sess, cycle = a.next_session(self.task)
            key = f"{sess['sid']}#{cycle}"
            for req in sess["requests"]:
                if a.stop.is_set():
                    return
                self.one(sess, req, key, cycle)

    def one(self, sess, req, key: str, cycle: int):
        a = self.arm
        body = request_body(sess, req, a.fmt, a.model)
        body["cache_salt"] = uuid.uuid4().hex if a.mode == "off" else f"{a.salt}:{cycle}"
        headers = {"Content-Type": "application/json"}
        rank = None
        if a.mode == "aff" and a.dp > 1:
            rank = a.pick_rank(self.task, key)
            headers["X-data-parallel-rank"] = str(rank)
        rec = {"task": self.task, "role": req["role"], "t0": time.time(), "first": None, "end": None,
               "prompt": 0, "cached": None, "completion": 0, "err": None}
        u = urllib.parse.urlparse(a.url)
        try:
            self.conn = http.client.HTTPConnection(u.hostname, u.port, timeout=7200)
            self.conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            resp = self.conn.getresponse()
            if resp.status != 200:
                rec["err"] = f"HTTP {resp.status}: {resp.read()[:300]!r}"
            else:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:") or line == "data: [DONE]":
                        continue
                    ch = json.loads(line[5:])
                    if ch.get("choices"):
                        now = time.time()
                        if rec["first"] is None:
                            rec["first"] = now
                        c0 = ch["choices"][0]
                        n = len(c0.get("token_ids") or [])
                        if not n:
                            dl = c0.get("delta") or {}
                            n = int(bool(dl.get("content") or dl.get("reasoning") or dl.get("reasoning_content")
                                         or dl.get("tool_calls")))
                        if n:
                            a.add_tokens(self.task, now, n)
                    us = ch.get("usage")
                    if us:
                        rec["prompt"] = int(us.get("prompt_tokens") or 0)
                        rec["completion"] = int(us.get("completion_tokens") or 0)
                        det = us.get("prompt_tokens_details") or {}
                        if det.get("cached_tokens") is not None:
                            rec["cached"] = int(det["cached_tokens"])
        except (OSError, http.client.HTTPException, ValueError) as e:
            rec["err"] = f"{type(e).__name__}: {e}"[:300]
        finally:
            rec["end"] = time.time()
            if self.conn is not None:
                self.conn.close()
            self.conn = None
            if rank is not None:
                a.release_rank(self.task, rank)
            a.record(rec)

    def abort(self):
        c = self.conn
        if c is not None and c.sock is not None:
            try:
                c.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class Arm:
    def __init__(self, url: str, model: str, sessions: Sequence[Mapping], weights: Mapping[str, float], arm: Mapping,
                 fmt: str = "ds", dp: int = 8, slack: int = 16, run_id: str = "", seed: int = 0):
        self.url, self.model, self.fmt, self.dp, self.slack = url, model, fmt, dp, slack
        self.mode, self.name = arm["mode"], arm["name"]
        self.salt = f"{run_id}:{arm['name']}"
        by_task: dict[str, list] = {}
        for s in sessions:
            if arm["group"] in ("all", s["group"]):
                by_task.setdefault(s["task"], []).append(s)
        self.tasks = {t: float(weights.get(t, 1.0)) for t in by_task}
        self.slots_per_task = split_slots(self.tasks, int(arm["concurrency"]))
        rng = random.Random(seed)
        self.queues = {t: rng.sample(v, len(v)) for t, v in by_task.items()}
        self.pos = {t: 0 for t in by_task}
        self.inflight = {t: [0] * max(1, dp) for t in by_task}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.records: list[dict] = []
        self.bins: dict[tuple[str, int], float] = collections.defaultdict(float)   # (task, second) -> tokens

    def next_session(self, task: str) -> tuple[Mapping, int]:
        with self.lock:
            i = self.pos[task]
            self.pos[task] += 1
            q = self.queues[task]
            return q[i % len(q)], i // len(q)

    def pick_rank(self, task: str, key: str) -> int:
        with self.lock:
            loads = self.inflight[task]
            pref = affinity_rank(key, self.dp)
            least = min(range(self.dp), key=lambda j: loads[j])
            r = pref if loads[pref] <= loads[least] + self.slack else least
            loads[r] += 1
            return r

    def release_rank(self, task: str, rank: int) -> None:
        with self.lock:
            self.inflight[task][rank] -= 1

    def add_tokens(self, task: str, t: float, n: int) -> None:
        with self.lock:
            self.bins[(task, int(t))] += n

    def record(self, rec: dict) -> None:
        with self.lock:
            self.records.append(rec)


def summarize(arm: Arm, w0: float, w1: float, m0: dict, m1: dict, gauges: list[tuple[float, dict]]) -> dict:
    win = max(1e-9, w1 - w0)
    per_task: dict[str, float] = collections.defaultdict(float)
    client_out = 0.0
    for (task, sec), n in arm.bins.items():
        if int(w0) < sec < int(w1):          # whole seconds inside the window
            per_task[task] += n
            client_out += n
    bins_s = max(1, int(w1) - int(w0) - 1)
    ttft, n_done, errors, prompt_c, cached_c = [], 0, [], 0, 0
    for r in arm.records:
        if r["err"] and not (r["end"] >= w1 and arm.stop.is_set()):
            errors.append(r["err"])
        if r["first"] and w0 <= r["first"] <= w1:
            ttft.append(r["first"] - r["t0"])
        if not r["err"] and w0 <= r["end"] <= w1:
            n_done += 1
            prompt_c += r["prompt"]
            cached_c += r["cached"] or 0
    d = {k: m1.get(k, 0.0) - m0.get(k, 0.0) for k in COUNTERS}
    q, h = d["vllm:prefix_cache_queries"], d["vllm:prefix_cache_hits"]
    drafts = d["vllm:spec_decode_num_drafts"]
    per_pos = {p: (m1.get("per_pos", {}).get(p, 0.0) - m0.get("per_pos", {}).get(p, 0.0)) / drafts
               for p in sorted(m1.get("per_pos", {}))} if drafts else {}
    g = [s for t, s in gauges if w0 <= t <= w1]

    def gmean(name: str, per_engine: bool) -> float | None:
        xs = [s[name][0] / s[name][1] if per_engine else s[name][0] for s in g if name in s and s[name][1]]
        return round(sum(xs) / len(xs), 4) if xs else None

    ttft.sort()
    return {
        "arm": arm.name, "mode": arm.mode, "concurrency": sum(arm.slots_per_task.values()),
        "slots_per_task": arm.slots_per_task, "window_s": round(win, 1),
        "output_tps": round(d["vllm:generation_tokens"] / win, 1) if d["vllm:generation_tokens"] else None,
        "prompt_tps": round(d["vllm:prompt_tokens"] / win, 1) if d["vllm:prompt_tokens"] else None,
        "computed_prefill_tps": round((q - h) / win, 1) if q else None,
        "prefix_hit_rate": round(h / q, 4) if q else None,
        "client_output_tps": round(client_out / bins_s, 1),
        "client_prompt_tokens_done": prompt_c, "client_cached_tokens_done": cached_c,
        "mean_accepted_len": round(1 + d["vllm:spec_decode_num_accepted_tokens"] / drafts, 3) if drafts else None,
        "accept_per_pos": {k: round(v, 3) for k, v in per_pos.items()},
        "preemptions": d["vllm:num_preemptions"],
        "kv_usage_mean": gmean("vllm:kv_cache_usage_perc", True),
        "running_mean": gmean("vllm:num_requests_running", False),
        "waiting_mean": gmean("vllm:num_requests_waiting", False),
        "requests_done": n_done, "errors": len(errors), "error_examples": errors[:3],
        "ttft_p50": round(ttft[len(ttft) // 2], 2) if ttft else None,
        "ttft_p90": round(ttft[int(0.9 * len(ttft))], 2) if ttft else None,
        "output_tps_per_task": {t: round(v / bins_s, 1) for t, v in sorted(per_task.items())},
    }


def run_arm(url: str, model: str, sessions, weights, arm: Mapping, fmt: str, dp: int, slack: int,
            warmup_s: float, duration_s: float, run_id: str, log=print, drain_s: float = 10.0) -> dict:
    a = Arm(url, model, sessions, weights, arm, fmt=fmt, dp=dp, slack=slack, run_id=run_id)
    sampler = Sampler(url)
    sampler.start()
    slots = [Slot(a, t) for t, n in a.slots_per_task.items() for _ in range(n)]
    log(f"[replay] arm {a.name}: {len(slots)} slots {a.slots_per_task}")
    t_start = time.time()
    for s in slots:
        s.start()
    time.sleep(warmup_s)
    w0, m0 = time.time(), scrape(url)
    time.sleep(duration_s)
    w1, m1 = time.time(), scrape(url)
    a.stop.set()
    for s in slots:          # end the in-flight requests (the server aborts a request whose client disconnected)
        s.abort()
    for s in slots:
        s.join(timeout=30)
    sampler.halt.set()
    res = summarize(a, w0, w1, m0, m1, sampler.samples)
    res["wall_s"] = round(time.time() - t_start, 1)
    log(f"[replay] {a.name}: output {res['output_tps']} tok/s, prompt {res['prompt_tps']} tok/s, computed prefill "
        f"{res['computed_prefill_tps']} tok/s, hit {res['prefix_hit_rate']}, acc {res['mean_accepted_len']}, "
        f"kv {res['kv_usage_mean']}, waiting {res['waiting_mean']}, preempt {res['preemptions']}, err {res['errors']}")
    time.sleep(drain_s)      # let the aborted requests drain before the next arm
    return res


def replay(url: str, model: str, trace: str, arms_text: str, out: str = "", fmt: str = "ds", dp: int = 8,
           slack: int = 16, concurrency: int = 384, warmup_s: float = 90, duration_s: float = 330,
           weights_text: str = "", drain_s: float = 10.0) -> dict:
    header, sessions = load_trace(trace)
    weights = dict(header.get("fleet_weights") or {})
    for kv in [x for x in (weights_text or "").split(",") if x.strip()]:
        k, _, v = kv.partition("=")
        weights[k.strip()] = float(v)
    arms = parse_arms(arms_text, concurrency)
    run_id = uuid.uuid4().hex[:8]
    res = {"trace": trace, "format": fmt, "dp": dp, "slack": slack, "warmup_s": warmup_s, "duration_s": duration_s,
           "weights": weights, "cache_info": cache_info(url), "arms": []}
    for arm in arms:
        res["arms"].append(run_arm(url, model, sessions, weights, arm, fmt, dp, slack, warmup_s, duration_s, run_id,
                                   drain_s=drain_s))
        if out:   # partial results survive a killed run
            with open(out, "w") as f:
                json.dump(res, f, indent=1)
    return res
