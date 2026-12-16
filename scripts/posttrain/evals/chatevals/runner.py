"""Generation (resumable, threaded), grading and metrics for one model over a suite profile.

Layout of ``<out>``::

    run_config.json                       model, server, profile, sampling, git commit
    <task>/samples.jsonl                  one line per item: prompt tokens, n samples (text, finish)
    <task>/graded.jsonl                   per item: per-sample grades, c / n, pass@k
    <task>/metrics.json                   task metrics (+ breakdown, think / length statistics)
    summary.json, summary.md              all tasks of the run
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import os
import statistics
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import graders as G
from .parsers import split_reasoning
from .tasks import Task, get_task

log = logging.getLogger("chatevals")


@dataclasses.dataclass
class TaskRun:
    task: str
    style: str = "chat"
    n: int = 1
    max_tokens: int = 32768
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int | None = None
    min_p: float | None = None
    ks: tuple[int, ...] = (1,)
    limit: int | None = None
    thinking: bool | None = True
    presence_penalty: float | None = None
    # generate each sample in segments of <= chunk_tokens (continued from the generated token ids;
    # a fresh random continuation is a sample from the same distribution): a killed server loses
    # one segment, not the sample (login-node GPUs, Slurm time limits); None = one request per item
    chunk_tokens: int | None = None
    # renderer-level settings of the profile (one value per run): text appended after the generation
    # prompt (e.g. "<think>\n"), the /think | /no_think system line, the thinking level, and extra
    # chat-template kwargs; prefill text is prepended to each sample before parsing
    prefill: str | None = None
    mode_flag: bool = False
    thinking_level: str | None = None
    template_kwargs: dict | None = None
    # episodes (multi-turn tasks): turn / tool-call limits passed to Task.episode
    max_turns: int | None = None
    # the first N items of every breakdown group (e.g. MGSM: N per language) instead of the first N overall
    per_group: int | None = None


RENDER_KEYS = ("prefill", "mode_flag", "thinking_level", "template_kwargs")


def load_profile(suite: Mapping[str, Any], profile: str, tasks: Sequence[str] | None = None,
                 limit: int | None = None, max_tokens_cap: int | None = None,
                 n_override: int | None = None, chunk_tokens: int | None = None) -> list[TaskRun]:
    """Suite YAML (config/eval_tasks/chat_suite_v1.yaml) -> TaskRuns of one profile."""
    try:
        prof = suite["profiles"][profile]
    except KeyError:
        raise KeyError(f"profile {profile!r} not in suite; have {sorted(suite['profiles'])}") from None
    base = {"thinking": prof.get("thinking", True), **prof.get("sampling", {}),
            **{k: prof[k] for k in RENDER_KEYS if k in prof}}
    runs = []
    for name, cfg in prof["tasks"].items():
        if tasks and name not in tasks:
            continue
        spec = {**base, **(cfg or {})}
        spec.setdefault("ks", [1])
        tr = TaskRun(task=name, **{k: (tuple(v) if k == "ks" else v) for k, v in spec.items()})
        if limit:
            tr.limit = min(tr.limit or limit, limit)
        if max_tokens_cap:
            tr.max_tokens = min(tr.max_tokens, max_tokens_cap)
        if n_override:
            tr.n = n_override
        if chunk_tokens:
            tr.chunk_tokens = chunk_tokens
        tr.ks = tuple(k for k in tr.ks if k <= tr.n) or (1,)
        if tr.style not in get_task(name).styles:
            raise ValueError(f"{name}: style {tr.style!r} not in {get_task(name).styles}")
        runs.append(tr)
    if tasks:
        missing = set(tasks) - {r.task for r in runs}
        if missing:
            raise KeyError(f"tasks {sorted(missing)} not in profile {profile!r}")
    return runs


def _seed(task: str, item_id: str, base: int) -> int:
    h = hashlib.sha256(f"{task}/{item_id}".encode()).digest()
    return (int.from_bytes(h[:4], "little") + base) % (2 ** 31 - 1)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.open(encoding="utf-8"):
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # a torn last line after a kill
                continue
    return out


# --------------------------------------------------------------------------- generation


def build_prompt(task: Task, rec: Mapping[str, Any], tr: TaskRun, renderer) -> tuple[list[int], Any]:
    req = task.build(rec, tr.style)
    if req.messages is not None:
        return renderer.chat(req.messages, req.tools), req
    return renderer.text(req.text), req


class ServerLost(RuntimeError):
    """The inference server stopped answering; the run stops (rerun to resume)."""


def _extra(tr: TaskRun) -> dict | None:
    return {"presence_penalty": tr.presence_penalty} if tr.presence_penalty else None


# Few-shot / raw-text prompts: no end-of-sequence in the first tokens. amb_115000 ended 797 / 1319 GSM8K 8-shot
# completions with an immediate EOS (empty text; 83 % correct on the rest), 2026-12-16; stop strings still apply.
TEXT_MIN_TOKENS = 4


def _text_extra(tr: TaskRun, req) -> dict | None:
    extra = dict(_extra(tr) or {})
    if getattr(req, "text", None) is not None:
        extra["min_tokens"] = TEXT_MIN_TOKENS
    return extra or None


def generate(task: Task, recs: list[dict], tr: TaskRun, client, renderer, out_dir: Path,
             concurrency: int = 64, seed: int = 0) -> list[dict]:
    """Samples for every record not yet in ``samples.jsonl`` (resumable)."""
    if getattr(task, "multi_turn", False):
        return generate_episodes(task, recs, tr, client, renderer, out_dir, concurrency=concurrency,
                                 seed=seed)
    if tr.chunk_tokens:
        return generate_chunked(task, recs, tr, client, renderer, out_dir,
                                concurrency=concurrency * max(1, tr.n), seed=seed)
    path = out_dir / "samples.jsonl"
    done = {r["id"]: r for r in _read_jsonl(path) if len(r.get("samples", [])) >= tr.n
            or r.get("error")}
    todo = [r for r in recs if r["id"] not in done]
    log.info("%s: %d items, %d done, %d to generate (n=%d, max_tokens=%d)", tr.task, len(recs),
             len(done), len(todo), tr.n, tr.max_tokens)
    lock = threading.Lock()
    t0 = time.time()
    counter = {"done": 0, "tokens": 0}

    def one(rec: dict) -> dict:
        ids, req = build_prompt(task, rec, tr, renderer)
        budget = tr.max_tokens
        if client.max_model_len:
            budget = min(budget, client.max_model_len - len(ids))
        row: dict[str, Any] = {"id": rec["id"], "prompt_tokens": len(ids), "max_tokens": budget}
        if budget < 16:
            row["error"] = f"prompt too long ({len(ids)} tokens, max_model_len {client.max_model_len})"
            return row
        out = client.complete(ids, n=tr.n, max_tokens=budget, temperature=tr.temperature,
                              top_p=tr.top_p, top_k=tr.top_k, min_p=tr.min_p,
                              seed=_seed(tr.task, str(rec["id"]), seed), stop=req.stop,
                              extra=_text_extra(tr, req))
        for s in out["samples"]:
            s.pop("token_ids", None)
            s["completion_tokens"] = renderer.count(s["text"])
        row["samples"] = out["samples"]
        return row

    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max(1, concurrency)) as ex:
        futs = {ex.submit(one, r): r for r in todo}
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001 - keep going, record the failure
                log.error("%s/%s: %s", tr.task, futs[fut]["id"], e)
                continue
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done[row["id"]] = row
                counter["done"] += 1
                counter["tokens"] += sum(s.get("completion_tokens", 0) for s in row.get("samples", []))
                if counter["done"] % 20 == 0 or counter["done"] == len(todo):
                    dt = time.time() - t0
                    log.info("%s: %d/%d items, %.0f tok/s", tr.task, counter["done"], len(todo),
                             counter["tokens"] / max(dt, 1e-6))
    return [done[r["id"]] for r in recs if r["id"] in done]


def generate_chunked(task: Task, recs: list[dict], tr: TaskRun, client, renderer, out_dir: Path,
                     concurrency: int = 256, seed: int = 0) -> list[dict]:
    """Like :func:`generate`, one request per sample and segment of <= ``tr.chunk_tokens``.

    Segment state goes to ``partial.jsonl`` ({id, si, ids, text, finish_reason, done}; the last
    line of an (id, si) wins); an item moves to ``samples.jsonl`` once its n samples are done.
    Needs a server that returns generated token ids (vLLM ``return_token_ids``); without them
    the text is re-tokenized. Stops with :class:`ServerLost` when the server goes away.
    """
    path, ppath = out_dir / "samples.jsonl", out_dir / "partial.jsonl"
    done = {r["id"]: r for r in _read_jsonl(path) if len(r.get("samples", [])) >= tr.n
            or r.get("error")}
    state: dict[tuple[str, int], dict] = {}
    for r in _read_jsonl(ppath):
        if r.get("id") not in done:
            state[(r["id"], int(r["si"]))] = r
    todo = [r for r in recs if r["id"] not in done]
    log.info("%s: %d items, %d done, %d to generate (n=%d, max_tokens=%d, segments of %d, "
             "%d samples resumed)", tr.task, len(recs), len(done), len(todo), tr.n, tr.max_tokens,
             tr.chunk_tokens, len(state))
    lock = threading.Lock()
    lost = threading.Event()
    t0 = time.time()
    counter = {"done": 0, "tokens": 0, "fails": 0}
    prompts: dict[str, tuple[list[int], Any]] = {}

    def prompt_of(rec: dict) -> tuple[list[int], Any]:
        with lock:
            hit = prompts.get(rec["id"])
        if hit is None:
            hit = build_prompt(task, rec, tr, renderer)
            with lock:
                prompts[rec["id"]] = hit
        return hit

    def finish_item(rec: dict, ids: list[int], fh) -> None:
        samples = []
        for si in range(tr.n):
            st = state[(rec["id"], si)]
            samples.append({"text": st["text"], "finish_reason": st["finish_reason"],
                            "completion_tokens": len(st["ids"]), "segments": st.get("seg", 1)})
        row = {"id": rec["id"], "prompt_tokens": len(ids), "max_tokens": tr.max_tokens,
               "samples": samples}
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()
        done[rec["id"]] = row
        counter["done"] += 1

    def one(rec: dict, si: int, fh, pfh) -> None:
        ids, req = prompt_of(rec)
        key = (rec["id"], si)
        while not lost.is_set():
            with lock:
                st = dict(state.get(key) or {"id": rec["id"], "si": si, "ids": [], "text": "",
                                             "finish_reason": None, "done": False, "seg": 0})
            if st["done"]:
                break
            budget = tr.max_tokens - len(st["ids"])
            if client.max_model_len:
                budget = min(budget, client.max_model_len - len(ids) - len(st["ids"]))
            if budget < 1:
                st.update(done=True, finish_reason="length")
            else:
                if len(ids) + 16 > (client.max_model_len or 1 << 30):
                    with lock:
                        row = {"id": rec["id"], "prompt_tokens": len(ids),
                               "error": f"prompt too long ({len(ids)} tokens)"}
                        fh.write(json.dumps(row) + "\n")
                        fh.flush()
                        done[rec["id"]] = row
                    return
                try:
                    out = client.complete(ids + st["ids"], n=1, max_tokens=min(budget, tr.chunk_tokens),
                                          temperature=tr.temperature, top_p=tr.top_p, top_k=tr.top_k,
                                          min_p=tr.min_p, stop=req.stop,
                                          seed=_seed(tr.task, f"{rec['id']}/{si}/{st['seg']}", seed),
                                          extra={**(_extra(tr) or {}), "return_token_ids": True})
                except Exception as e:  # noqa: BLE001
                    with lock:
                        counter["fails"] += 1
                    if not client.healthy():
                        lost.set()
                        log.error("%s: server lost (%s)", tr.task, e)
                        return
                    log.error("%s/%s/%d: %s", tr.task, rec["id"], si, e)
                    return
                smp = out["samples"][0]
                new = smp.get("token_ids")
                if new is None:
                    new = renderer.tok.encode(smp["text"], add_special_tokens=False)
                fin = smp.get("finish_reason")
                st["ids"] = st["ids"] + list(new)
                st["text"] = st["text"] + smp["text"]
                st["seg"] += 1
                st["finish_reason"] = fin
                if fin != "length" or len(st["ids"]) >= tr.max_tokens:
                    st["done"] = True
            with lock:
                state[key] = st
                pfh.write(json.dumps(st, ensure_ascii=False) + "\n")
                pfh.flush()
                counter["tokens"] += len(st["ids"]) if st["done"] else 0
                if st["done"] and all(state.get((rec["id"], j), {}).get("done") for j in range(tr.n)) \
                        and rec["id"] not in done:
                    finish_item(rec, ids, fh)
                    if counter["done"] % 20 == 0 or counter["done"] == len(todo):
                        dt = time.time() - t0
                        log.info("%s: %d/%d items, %.0f tok/s (finished samples)", tr.task,
                                 counter["done"], len(todo), counter["tokens"] / max(dt, 1e-6))

    with path.open("a", encoding="utf-8") as fh, ppath.open("a", encoding="utf-8") as pfh, \
            ThreadPoolExecutor(max(1, concurrency)) as ex:
        futs = [ex.submit(one, r, si, fh, pfh) for r in todo for si in range(tr.n)]
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as e:  # noqa: BLE001
                log.error("%s: %s", tr.task, e)
    if lost.is_set():
        raise ServerLost(f"{tr.task}: server lost after {counter['done']} items "
                         f"({counter['fails']} failed requests); rerun to resume")
    if len(done) == len(recs) and ppath.exists():
        ppath.unlink()  # every item is in samples.jsonl
    return [done[r["id"]] for r in recs if r["id"] in done]


# --------------------------------------------------------------------------- multi-turn episodes


class TurnGen:
    """What a multi-turn task's ``episode`` calls per model turn: renders the conversation with the run's
    renderer (template, prefill, mode flag), generates one completion within the remaining budget and
    returns {"text", "finish_reason", "completion_tokens", "prompt_tokens"}. ``text`` starts with the
    prefill, so the caller can append it to the history as the assistant turn as is."""

    def __init__(self, client, renderer, tr: TaskRun, seed: int):
        self.client, self.renderer, self.tr, self.seed = client, renderer, tr, seed
        self.prefill = tr.prefill or ""

    def __call__(self, messages: list[dict], tools: list[dict] | None = None, *, key: str,
                 max_tokens: int | None = None, stop: list[str] | None = None) -> dict:
        ids = self.renderer.chat(messages, tools)
        budget = min(max_tokens or self.tr.max_tokens, self.tr.max_tokens)
        if self.client.max_model_len:
            budget = min(budget, self.client.max_model_len - len(ids))
        if budget < 16:
            return {"text": "", "finish_reason": "context", "completion_tokens": 0, "prompt_tokens": len(ids)}
        out = self.client.complete(ids, n=1, max_tokens=budget, temperature=self.tr.temperature,
                                   top_p=self.tr.top_p, top_k=self.tr.top_k, min_p=self.tr.min_p,
                                   seed=_seed(self.tr.task, key, self.seed), stop=stop, extra=_extra(self.tr))
        smp = out["samples"][0]
        text = smp["text"]
        return {"text": self.prefill + text, "finish_reason": smp.get("finish_reason"),
                "completion_tokens": self.renderer.count(text), "prompt_tokens": len(ids)}


def generate_episodes(task: Task, recs: list[dict], tr: TaskRun, client, renderer, out_dir: Path,
                      concurrency: int = 64, seed: int = 0) -> list[dict]:
    """Multi-turn tasks (Multi-IF, BFCL multi-turn, tool environments, planning): ``task.episode(rec, gen,
    tr, si)`` drives the conversation and returns one sample dict ({"text": last model turn, "finish_reason",
    "completion_tokens", "turns": [...], ...task fields}). One line per item in samples.jsonl (resumable)."""
    path = out_dir / "samples.jsonl"
    done = {r["id"]: r for r in _read_jsonl(path) if len(r.get("samples", [])) >= tr.n or r.get("error")}
    todo = [r for r in recs if r["id"] not in done]
    log.info("%s: %d items, %d done, %d episodes to run (n=%d)", tr.task, len(recs), len(done), len(todo), tr.n)
    gen = TurnGen(client, renderer, tr, seed)
    lock = threading.Lock()

    def one(rec: dict) -> dict:
        samples = [task.episode(rec, gen, tr, si) for si in range(tr.n)]
        return {"id": rec["id"], "samples": samples}

    with path.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max(1, concurrency)) as ex:
        futs = {ex.submit(one, r): r for r in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001
                log.error("%s/%s: %s", tr.task, futs[fut]["id"], e)
                if not client.healthy():
                    raise ServerLost(f"{tr.task}: server lost; rerun to resume") from e
                continue
            with lock:
                fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                fh.flush()
                done[row["id"]] = row
            if i % 20 == 0:
                log.info("%s: %d/%d episodes", tr.task, i, len(todo))
    return [done[r["id"]] for r in recs if r["id"] in done]


# --------------------------------------------------------------------------- judged tasks


@dataclasses.dataclass
class JudgeSpec:
    """LLM judge for ``JudgedTask``s: an ``oellm_autoexp.judges.JudgeClient`` + pairwise template."""
    client: Any
    template: Any
    baseline_field: str = "baseline"
    mode: str = "average"  # or "consistent" (inconsistent order pairs count as ties)

    def header(self) -> dict[str, Any]:
        return {"judge_model": self.client.model, "judge_template": self.template.version,
                "judge_mode": self.mode, "judge_baseline_field": self.baseline_field}


def judge_items(task: Task, recs_by_id: Mapping[str, dict], graded: list[dict], rows: list[dict],
                tr: TaskRun, judge: JudgeSpec) -> None:
    """Judge every pending sample (visible answer = a, baseline = b, both orders) in place."""
    from oellm_autoexp.judges.pairwise import judge_pairs

    texts = {r["id"]: r.get("samples", []) for r in rows}
    pairs, where = [], []
    for item in graded:
        rec = recs_by_id[item["id"]]
        base = rec.get(judge.baseline_field)
        for si, g in enumerate(item["grades"]):
            if not g.get("pending_judge"):
                continue
            if not base:
                g.update(pending_judge=False, grade_error=f"no {judge.baseline_field!r} answer")
                continue
            parsed = split_reasoning(texts[item["id"]][si]["text"],
                                     texts[item["id"]][si].get("finish_reason"), thinking=bool(tr.thinking))
            prompt = rec.get("prompt") or "\n\n".join(m["content"] for m in rec.get("messages", [])
                                                      if m.get("role") == "user")
            pairs.append({"id": f"{item['id']}#{si}", "prompt": prompt, "a": parsed.answer, "b": base})
            where.append((g, parsed.answer, base))
    if not pairs:
        return
    log.info("%s: judging %d samples with %s (%s)", tr.task, len(pairs), judge.client.model,
             judge.template.version)
    for (g, ans, base), res in zip(where, judge_pairs(judge.client, judge.template, pairs, mode=judge.mode)):
        if res.score_a is None:
            g.update(grade_error="judge verdict unparsable", judge_raw=[t[-300:] for t in res.raw])
            continue
        g.update(correct=res.score_a, pending_judge=False, verdicts=[res.verdict_ab, res.verdict_ba],
                 battles=res.battles, consistent=res.consistent, len_model=len(ans.split()),
                 len_base=len(base.split()), style_model=_style(ans), style_base=_style(base))


def _style(text: str) -> dict[str, float]:
    from oellm_autoexp.judges.stats import style_counts

    return style_counts(text)


def judged_metrics(items: list[dict]) -> dict[str, Any]:
    """Win rate (ties .5, both orders averaged), Arena-Hard battle win rate, AlpacaEval-LC-style and
    style-controlled win rates, with bootstrap CIs over prompts."""
    from oellm_autoexp.judges import stats as S

    grades = [s for g in items for s in g["grades"]]
    m: dict[str, Any] = {"judge_pending": sum(1 for s in grades if s.get("pending_judge"))}
    done = [s for s in grades if "verdicts" in s or not s.get("pending_judge")]
    if m["judge_pending"]:
        m["score"] = None
        return m
    per_item = [S.mean([float(s.get("correct", 0.0)) for s in g["grades"]]) for g in items]
    m["win_rate_ci"] = S.bootstrap_ci(per_item, S.mean)
    m["battle_win_rate"] = S.battle_win_rate([b for s in done for b in s.get("battles", [])])
    judged = [s for s in done if "verdicts" in s]
    m["unscorable_losses"] = len(done) - len(judged)
    if len(judged) >= 10:
        prefs = [float(s["correct"]) for s in judged]
        m["lc_win_rate"], m["lc_length_coef"] = S.lc_win_rate(
            prefs, [s["len_model"] for s in judged], [s["len_base"] for s in judged])
        keys = ("length", "header", "list", "bold")
        feats = [S.style_features(s["style_model"], s["style_base"], keys) for s in judged]
        m["style_controlled_win_rate"], coefs = S.controlled_win_rate(prefs, feats)
        m["style_coefs"] = dict(zip(keys, coefs))
    cons = [float(s["consistent"]) for s in judged if s.get("consistent") is not None]
    m["swap_consistency"] = S.mean(cons)
    m["len_model_mean"] = S.mean([s["len_model"] for s in judged])
    m["len_base_mean"] = S.mean([s["len_base"] for s in judged])
    return m


# --------------------------------------------------------------------------- grading


def grade(task: Task, recs: list[dict], rows: list[dict], tr: TaskRun, out_dir: Path,
          sandbox_require: Sequence[str] | None = None, workspace_root: str | None = None,
          sandbox_concurrency: int | None = None, judge: JudgeSpec | None = None) -> list[dict]:
    by_id = {r["id"]: r for r in recs}
    graded: list[dict] = []
    jobs: list[tuple[dict, int, Any, dict]] = []
    for row in rows:
        rec = by_id[row["id"]]
        item = {"id": row["id"], "group": task.group(rec), "grades": [], "error": row.get("error")}
        for si, s in enumerate(row.get("samples", [])):
            text = s["text"]
            if tr.prefill and not getattr(task, "multi_turn", False) and not text.startswith(tr.prefill):
                text = tr.prefill + text  # the prompt opened the block: an unclosed one is visible as such
            parsed = split_reasoning(text, s.get("finish_reason"), thinking=bool(tr.thinking))
            meta = {"finish_reason": s.get("finish_reason"), "think_closed": parsed.think_closed,
                    "completion_tokens": s.get("completion_tokens"),
                    "reasoning_chars": len(parsed.reasoning or ""), "answer_chars": len(parsed.answer),
                    **hygiene(parsed, rec)}
            if getattr(task, "multi_turn", False):
                try:
                    g = task.grade_episode(rec, s, tr)
                except Exception as e:  # noqa: BLE001
                    g = {"correct": False, "grade_error": repr(e)[:300]}
                item["grades"].append({**meta, **g})
            elif task.is_async:
                item["grades"].append(meta)
                jobs.append((item, si, parsed, rec))
            else:
                try:
                    g = task.grade(rec, parsed, tr.style)
                except Exception as e:  # noqa: BLE001
                    g = {"correct": False, "grade_error": repr(e)[:300]}
                item["grades"].append({**meta, **g})
        graded.append(item)
    if jobs:
        sandbox = G.make_sandbox(sandbox_require, workspace_root, sandbox_concurrency)

        async def run_all():
            async def one(item, si, parsed, rec):
                try:
                    g = await task.grade_async(rec, parsed, tr.style, sandbox,
                                               workspace_root=workspace_root)
                except Exception as e:  # noqa: BLE001
                    g = {"correct": False, "grade_error": repr(e)[:300]}
                item["grades"][si].update(g)
            await asyncio.gather(*(one(*j) for j in jobs))

        asyncio.run(run_all())
    if task.judged and judge is not None:
        judge_items(task, by_id, graded, rows, tr, judge)
    for item in graded:
        scores = [float(g.get("correct", 0.0)) for g in item["grades"]]
        item["n"], item["c"] = len(scores), sum(scores)
        item["pass_at_k"] = {}
        if scores and all(s in (0.0, 1.0) for s in scores):
            for k in tr.ks:
                if k <= len(scores):
                    item["pass_at_k"][str(k)] = G.pass_at_k(len(scores), int(item["c"]), k)
        if task.name in ("aime24", "aime25", "math500", "mgsm") and len(scores) > 1:
            item["maj"] = G.majority_correct([g.get("pred") for g in item["grades"]],
                                             [bool(g.get("correct")) for g in item["grades"]])
    with (out_dir / "graded.jsonl").open("w", encoding="utf-8") as fh:
        for item in graded:
            fh.write(json.dumps(item, ensure_ascii=False, default=str) + "\n")
    return graded


LOOP_N, LOOP_MAX = 24, 2


def hygiene(parsed, rec: Mapping[str, Any]) -> dict[str, Any]:
    """Per-sample chat hygiene: Rep24 loop (some 24-word sequence > 2 times, in reasoning or answer), the
    language of the visible answer and of the reasoning (fastText LID if $OELLM_LID_MODEL is set, else the
    stopword heuristic) and whether the answer is in the expected language (records with ``reply_lang`` /
    ``lang``)."""
    from oellm_autoexp.traces.synth.common import ngram_loop

    out: dict[str, Any] = {"loop": bool(ngram_loop(parsed.reasoning or "", LOOP_N, LOOP_MAX)
                                        or ngram_loop(parsed.answer, LOOP_N, LOOP_MAX))}
    want = rec.get("reply_lang") or rec.get("lang")
    if want:
        out["want_lang"] = norm_lang(str(want))
        out["answer_lang"] = lid(parsed.answer)
        out["reasoning_lang"] = lid(parsed.reasoning or "")
        out["lang_ok"] = out["answer_lang"] is None or out["answer_lang"] == out["want_lang"]
    return out


_LANG_ALIASES = {"zh": "zh", "zho": "zh", "chinese": "zh", "en": "en", "eng": "en", "english": "en",
                 "es": "es", "spa": "es", "spanish": "es", "fr": "fr", "french": "fr", "de": "de", "german": "de",
                 "ru": "ru", "russian": "ru", "ja": "ja", "japanese": "ja", "th": "th", "thai": "th",
                 "sw": "sw", "swahili": "sw", "bn": "bn", "bengali": "bn", "te": "te", "telugu": "te",
                 "it": "it", "italian": "it", "pt": "pt", "portuguese": "pt", "hi": "hi", "hindi": "hi"}


def norm_lang(code: str) -> str:
    c = code.strip().lower().replace("-", "_")
    return _LANG_ALIASES.get(c, c.split("_")[0][:3] if len(c.split("_")[0]) == 3 else c.split("_")[0])


def lid(text: str) -> str | None:
    """Language of a text (None for < 20 letters, e.g. a bare number)."""
    if sum(ch.isalpha() for ch in text) < 20:
        return None
    try:
        from oellm_autoexp.traces.lid import detect

        return norm_lang(detect(text[:3000])[0])
    except Exception:  # noqa: BLE001
        return None


def _mean(xs: Sequence[float]) -> float | None:
    return statistics.fmean(xs) if xs else None


def task_metrics(task: Task, graded: list[dict], tr: TaskRun, n_total: int) -> dict[str, Any]:
    items = [g for g in graded if g["n"] > 0]
    m: dict[str, Any] = {"task": tr.task, "style": tr.style, "thinking": tr.thinking, "n": tr.n,
                         "items": len(items), "items_expected": n_total,
                         "items_failed": sum(1 for g in graded if g.get("error"))}
    m["score"] = _mean([g["c"] / g["n"] for g in items])  # = pass@1 (mean over samples)
    for k in tr.ks:
        vals = [g["pass_at_k"][str(k)] for g in items if str(k) in g.get("pass_at_k", {})]
        if vals:
            m[f"pass@{k}"] = _mean(vals)
    majs = [float(g["maj"]) for g in items if g.get("maj") is not None]
    if majs:
        m[f"maj@{tr.n}"] = _mean(majs)
    grades = [s for g in items for s in g["grades"]]
    m["completion_tokens_mean"] = _mean([s["completion_tokens"] for s in grades
                                         if s.get("completion_tokens") is not None])
    m["truncated_frac"] = _mean([float(s.get("finish_reason") == "length") for s in grades])
    m["think_unclosed_frac"] = _mean([float(not s.get("think_closed", True)) for s in grades])
    m["grade_errors"] = sum(1 for s in grades if s.get("grade_error"))
    m["loop_frac"] = _mean([float(bool(s.get("loop"))) for s in grades])
    rc = sorted(s.get("reasoning_chars", 0) for s in grades if s.get("reasoning_chars"))
    if rc:
        m["reasoning_chars_p50"] = rc[len(rc) // 2]
        m["reasoning_chars_p90"] = rc[int(len(rc) * 0.9)]
    m["think_rate"] = _mean([float(bool(s.get("reasoning_chars"))) for s in grades])
    lang = [s for s in grades if "lang_ok" in s]
    if lang:
        m["lang_ok_frac"] = _mean([float(s["lang_ok"]) for s in lang])
        per: dict[str, list[float]] = defaultdict(list)
        for s in lang:
            per[s["want_lang"]].append(float(s["lang_ok"]))
        m["lang_ok_by_lang"] = {k: _mean(v) for k, v in sorted(per.items())}
        rl = [s for s in lang if s.get("reasoning_lang")]
        if rl:
            m["reasoning_in_reply_lang_frac"] = _mean([float(s["reasoning_lang"] == s["want_lang"]) for s in rl])
    extra = getattr(task, "extra_metrics", None)
    if extra is not None:
        m.update(extra(items))
    if task.name == "ifeval":
        for key in ("prompt_level_strict_acc", "prompt_level_loose_acc"):
            m[key] = _mean([float(s.get(key, False)) for s in grades])
        for key in ("inst_level_strict_acc", "inst_level_loose_acc"):
            flat = [float(x) for s in grades for x in (s.get(key) or [])]
            m[key] = _mean(flat)
        m["score"] = m["prompt_level_strict_acc"]
    if task.judged:
        m.update(judged_metrics(items))
    if task.breakdown:
        groups: dict[str, list[float]] = defaultdict(list)
        for g in items:
            groups[g["group"]].append(g["c"] / g["n"])
        m["breakdown"] = {k: {"score": _mean(v), "items": len(v)} for k, v in sorted(groups.items())}
        if task.name == "bfcl":  # BFCL reports the unweighted mean over categories
            m["score_items"] = m["score"]
            m["score"] = _mean([v["score"] for v in m["breakdown"].values()])
    return m


# --------------------------------------------------------------------------- driver


def _git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[4]
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def write_summary(out: Path, metrics: list[dict], header: Mapping[str, Any]) -> None:
    (out / "summary.json").write_text(json.dumps({"run": dict(header), "tasks": metrics},
                                                 indent=1, default=str))
    lines = [f"# {header.get('label') or header.get('model')} ({header.get('profile')})", "",
             "| task | style | n | items | score | pass@k | maj | tokens | trunc | think-unclosed |",
             "|---|---|---|---|---|---|---|---|---|---|"]

    def f(x, pct=True):
        if x is None:
            return "-"
        return f"{100 * x:.1f}" if pct else f"{x:.0f}"

    for m in metrics:
        pk = ", ".join(f"@{k.split('@')[1]} {f(v)}" for k, v in m.items()
                       if k.startswith("pass@") and k != "pass@1")
        maj = next((f"{k} {f(v)}" for k, v in m.items() if k.startswith("maj@")), "-")
        mode = {True: "", False: " (no think)", None: " (default)"}.get(m["thinking"], "")
        lines.append(f"| {m['task']} | {m['style']}{mode} | "
                     f"{m['n']} | {m['items']}/{m['items_expected']} | {f(m['score'])} | "
                     f"{pk or '-'} | {maj} | {f(m['completion_tokens_mean'], False)} | "
                     f"{f(m['truncated_frac'])} | {f(m['think_unclosed_frac'])} |")
    for m in metrics:
        if "judge_pending" in m:
            if m["judge_pending"]:
                lines.append(f"\n{m['task']}: {m['judge_pending']} samples not judged yet "
                             "(--grade-only --judge-url ...)")
            else:
                lines.append(f"\n{m['task']} (judge {header.get('judge_model')}, {header.get('judge_template')}): "
                             f"win rate {f(m['score'])} CI {[f(x) for x in m.get('win_rate_ci') or ()]}, "
                             f"battle {f(m.get('battle_win_rate'))}, LC {f(m.get('lc_win_rate'))}, "
                             f"style-controlled {f(m.get('style_controlled_win_rate'))}, swap-consistent "
                             f"{f(m.get('swap_consistency'))}, words {f(m.get('len_model_mean'), False)} vs "
                             f"baseline {f(m.get('len_base_mean'), False)}")
    for m in metrics:
        if m.get("breakdown"):
            parts = ", ".join(f"{k} {f(v['score'])}" for k, v in m["breakdown"].items())
            lines.append(f"\n{m['task']} breakdown: {parts}")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def run_suite(runs: list[TaskRun], data_dir: str, out: Path, client, renderer, *,
              concurrency_seqs: int = 256, seed: int = 0, sandbox_require=None,
              workspace_root: str | None = None, header: Mapping[str, Any] | None = None,
              grade_only: bool = False, judge: JudgeSpec | None = None) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    header = {**(header or {}), "git_commit": _git_commit(), "seed": seed,
              "runs": [dataclasses.asdict(r) for r in runs],
              "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if client is not None:
        header.update(served_model=client.model, max_model_len=client.max_model_len)
    if judge is not None:
        header.update(judge.header())
    (out / "run_config.json").write_text(json.dumps(header, indent=1, default=str))
    metrics = []
    for tr in runs:
        task = get_task(tr.task)
        recs = task.load(data_dir, None if tr.per_group else tr.limit)
        if tr.per_group:
            seen: dict = defaultdict(int)
            keep = []
            for r in recs:
                g = task.group(r)
                if seen[g] < tr.per_group:
                    seen[g] += 1
                    keep.append(r)
            recs = keep[:tr.limit] if tr.limit else keep
        tdir = out / tr.task
        tdir.mkdir(exist_ok=True)
        if grade_only:
            ids = {r["id"] for r in recs}
            rows = [r for r in _read_jsonl(tdir / "samples.jsonl") if r["id"] in ids]
        else:
            conc = max(1, concurrency_seqs // max(1, tr.n))
            rows = generate(task, recs, tr, client, renderer, tdir, concurrency=conc, seed=seed)
            if len(rows) < len(recs):
                log.warning("%s: %d/%d items generated (failed requests); rerun to resume",
                            tr.task, len(rows), len(recs))
        graded = grade(task, recs, rows, tr, tdir, sandbox_require, workspace_root, judge=judge)
        m = task_metrics(task, graded, tr, len(recs))
        (tdir / "metrics.json").write_text(json.dumps(m, indent=1, default=str))
        log.info("%s: score %s", tr.task, m["score"])
        metrics.append(m)
        write_summary(out, metrics, header)
    return metrics


def setup_logging() -> None:
    logging.basicConfig(level=os.environ.get("CHATEVALS_LOG", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


__all__ = ["TaskRun", "load_profile", "run_suite", "generate", "grade", "task_metrics",
           "write_summary", "setup_logging"]
