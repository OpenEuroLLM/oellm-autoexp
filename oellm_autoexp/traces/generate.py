"""Queue-based, resumable, adaptive generation (teachers, and the student for pass@k).

Work directory layout::

    <work>/shards/<shard>.jsonl          pool items (schema.PoolItem), written by `shard_pool`
    <work>/queue_<run>/...               workqueue.ShardQueue (one queue per generation run;
                                         a run = one set of teacher endpoints)
    <work>/records/<teacher>/<shard>.jsonl   one line per sample (append-only)

A worker claims a shard, reads the records every teacher already wrote for its items (so
teachers served one after another -- the normal case on a cluster, where one teacher holds
the nodes at a time -- continue where the previous one stopped), and samples each item
adaptively:

* budget and target by difficulty label (``meta.difficulty.label`` from difficulty.py:
  easy / medium / hard / unsolved / none): rounds of ``first_round`` then ``step`` samples
  (one request with ``n``) until ``target_correct`` verified-correct samples exist for the
  item across ALL teachers (early stop: hard problems get more samples, solved ones stop),
  or the budget is spent. Unverifiable items (chat) take ``unverifiable_samples``.
* the teacher of a round: Thompson sampling on the per-(teacher, domain) verified success
  rate divided by the teacher's relative ``cost`` (GPU-s per sample); for hard items a teacher
  that already produced a correct trace is skipped while others are available (diverse
  traces, plan "keep up to 2 diverse traces for hard problems").
* agentic items (``task`` with tools) run one rl.EpisodeRunner episode per sample
  (agentic.py).

Record fields: id, item_id, teacher, repo, revision, engine, endpoint, round, sample_idx,
seed, sampling, messages (the prompt), content, reasoning, tool_calls | conversation + tools
(agentic), finish_reason, usage, timing {latency_s, t}, verify {reward, correct,
acceptable, info}, domain, source, difficulty, agentic.
"""

from __future__ import annotations

import asyncio
import dataclasses
import glob
import logging
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .client import OpenAIClient
from .schema import PoolItem, append_jsonl, read_jsonl, shard, stable_hash, write_pool
from .verify import verify_sample
from .workqueue import ShardQueue

logger = logging.getLogger(__name__)

LABELS = ("easy", "medium", "hard", "unsolved", "none")


@dataclasses.dataclass
class TeacherConfig:
    name: str
    model: str
    base_urls: list[str]
    repo: str | None = None
    revision: str | None = None
    engine: str | None = None
    sampling: dict = dataclasses.field(default_factory=lambda: {"temperature": 1.0, "top_p": 0.95,
                                                                 "max_tokens": 32768})
    extra_body: dict = dataclasses.field(default_factory=dict)  # chat_template_kwargs, ...
    system: str | None = None
    system_role: str = "system"  # MiniMax M3: "root" (else its template injects an identity line)
    send_reasoning: bool = True  # interleaved thinking in multi-turn (Kimi / GLM / MiniMax want it)
    max_concurrency: int = 256
    cost: float = 1.0
    domains: list[str] | None = None
    agentic: bool = True
    timeout_s: float = 7200.0

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TeacherConfig":
        d = dict(d)
        if isinstance(d.get("base_urls"), str):
            d["base_urls"] = [u for u in d["base_urls"].split(",") if u]
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown teacher keys {sorted(unknown)}")
        return cls(**d)


@dataclasses.dataclass
class SamplingPolicy:
    first_round: int = 2
    step: int = 2
    budget: dict = dataclasses.field(default_factory=lambda: {
        "easy": 2, "medium": 4, "hard": 8, "unsolved": 12, "none": 4})
    target_correct: dict = dataclasses.field(default_factory=lambda: {
        "easy": 1, "medium": 1, "hard": 2, "unsolved": 2, "none": 1})
    unverifiable_samples: int = 1
    diversify_hard: bool = True
    count_other_teachers: bool = True  # early stop counts every teacher's correct samples

    def __post_init__(self):  # partial budget / target dicts keep the defaults of the other labels
        defaults = {"budget": {"easy": 2, "medium": 4, "hard": 8, "unsolved": 12, "none": 4},
                    "target_correct": {"easy": 1, "medium": 1, "hard": 2, "unsolved": 2, "none": 1}}
        for k, dflt in defaults.items():
            setattr(self, k, {**dflt, **getattr(self, k)})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any] | None) -> "SamplingPolicy":
        return cls(**dict(d or {}))

    @classmethod
    def fixed(cls, k: int) -> "SamplingPolicy":
        """Exactly k samples per item, no early stop (pass@k of the student)."""
        return cls(first_round=k, step=k, budget={lb: k for lb in LABELS},
                   target_correct={lb: 10 ** 9 for lb in LABELS}, unverifiable_samples=k,
                   diversify_hard=False, count_other_teachers=False)


def difficulty_label(item: PoolItem) -> str:
    lab = (item.meta.get("difficulty") or {}).get("label")
    return lab if lab in LABELS else "none"


@dataclasses.dataclass
class ItemState:
    total: int = 0
    correct: int = 0
    by_teacher: dict = dataclasses.field(default_factory=lambda: defaultdict(int))
    correct_teachers: set = dataclasses.field(default_factory=set)


def plan_round(item: PoolItem, st: ItemState, policy: SamplingPolicy) -> int:
    """Samples for the next round (0 = item finished)."""
    label = difficulty_label(item)
    if not item.verifier:
        return max(0, policy.unverifiable_samples - st.total)
    budget = int(policy.budget.get(label, policy.budget["none"]))
    target = int(policy.target_correct.get(label, policy.target_correct["none"]))
    if st.correct >= target or st.total >= budget:
        return 0
    k = policy.first_round if st.total == 0 else policy.step
    return max(0, min(k, budget - st.total))


class TeacherPicker:
    """Thompson sampling on Beta(1 + correct, 1 + wrong) per (teacher, domain), / cost."""

    def __init__(self, teachers: Sequence[TeacherConfig], seed: int = 0):
        self.teachers = list(teachers)
        self.stats: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
        self.rng = random.Random(seed)

    def update(self, teacher: str, domain: str, correct: bool | None) -> None:
        if correct is None:
            return
        self.stats[(teacher, domain)][0 if correct else 1] += 1

    def pick(self, item: PoolItem, exclude: set[str] = frozenset()) -> TeacherConfig:
        cands = [t for t in self.teachers if (t.domains is None or item.domain in t.domains)
                 and (t.agentic or not item.task)]
        if not cands:
            raise ValueError(f"no teacher serves domain {item.domain} (agentic={bool(item.task)})")
        pool = [t for t in cands if t.name not in exclude] or cands
        if len(pool) == 1:
            return pool[0]

        def score(t):
            ok, bad = self.stats[(t.name, item.domain)]
            return self.rng.betavariate(1 + ok, 1 + bad) / max(t.cost, 1e-6)
        return max(pool, key=score)


# ---------------------------------------------------------------- work dir


def shard_pool(items: Sequence[PoolItem], work: str | os.PathLike, n_shards: int) -> list[str]:
    """Write <work>/shards/shard_XXXXX.jsonl (round-robin); returns the shard names."""
    names = []
    for i, part in enumerate(shard(list(items), n_shards)):
        if not part:
            continue
        name = f"shard_{i:05d}"
        write_pool(Path(work) / "shards" / f"{name}.jsonl", part)
        names.append(name)
    return names


def load_states(work: str | os.PathLike, shard_name: str, items: Sequence[PoolItem],
                records_subdir: str = "records") -> dict[str, ItemState]:
    states = {it.id: ItemState() for it in items}
    for f in glob.glob(str(Path(work) / records_subdir / "*" / f"{shard_name}.jsonl")):
        for rec in read_jsonl(f):
            st = states.get(rec["item_id"])
            if st is None:
                continue
            st.total += 1
            st.by_teacher[rec["teacher"]] += 1
            v = rec.get("verify") or {}
            if v.get("correct") or (v.get("correct") is None and v.get("acceptable")):
                st.correct += 1
                st.correct_teachers.add(rec["teacher"])
    return states


# ---------------------------------------------------------------- the runner


class Generator:
    def __init__(self, work: str | os.PathLike, teachers: Sequence[TeacherConfig], policy: SamplingPolicy,
                 clients: Mapping[str, Any] | None = None, sandbox_config: Mapping | None = None,
                 episode: Mapping | None = None, web=None, max_items_inflight: int = 512, seed: int = 0,
                 records_subdir: str = "records", noise: Mapping | None = None):
        self.work = Path(work)
        self.teachers = {t.name: t for t in teachers}
        self.policy = policy
        self.clients = dict(clients or {})
        for t in teachers:
            if t.name not in self.clients:
                self.clients[t.name] = OpenAIClient(t.base_urls, t.model, timeout_s=t.timeout_s,
                                                    max_concurrency=t.max_concurrency)
        self.sandbox_config = dict(sandbox_config or {})
        self.episode = dict(episode or {})
        self.web = web
        self.max_items_inflight = max_items_inflight
        self.picker = TeacherPicker(teachers, seed)
        self.seed = seed
        self.noise = dict(noise or {})
        self.records_subdir = records_subdir
        self.counters: dict[str, int] = defaultdict(int)
        self._shard_failures: dict[str, int] = {}

    def _messages(self, item: PoolItem, t: TeacherConfig) -> list[dict]:
        msgs = item.chat_messages(t.system)
        if t.system_role != "system" and msgs and msgs[0]["role"] == "system":
            msgs[0] = {**msgs[0], "role": t.system_role}
        return msgs

    async def _single_round(self, item: PoolItem, t: TeacherConfig, k: int, rnd: int, st: ItemState,
                            out_path: Path) -> list[dict]:
        msgs = self._messages(item, t)
        seed = stable_hash(self.seed, item.id, t.name, rnd) % (2 ** 31)
        noise_info = None
        if self.noise:
            from .noise import noise_conversation

            ncfg = {"seed": 0, **self.noise}  # content-hashed: the same prompt always gets the same noise
            msgs, noise_info = noise_conversation(msgs, **ncfg)
        sampling = {**t.sampling, "seed": seed}
        t0 = time.time()
        res = await self.clients[t.name].chat(msgs, n=k, sampling=sampling, extra_body=t.extra_body)
        recs = []
        for j, ch in enumerate(res.choices):
            ver = await verify_sample(item.verifier, ch.content, ch.reasoning, ch.finish_reason,
                                      self.sandbox_config)
            idx = st.by_teacher[t.name]
            st.by_teacher[t.name] += 1
            rec = {
                "id": f"{item.id}|{t.name}|{idx}", "item_id": item.id, "teacher": t.name, "repo": t.repo,
                "revision": t.revision, "engine": t.engine, "endpoint": res.endpoint, "round": rnd,
                "sample_idx": idx, "seed": seed, "sampling": sampling, "messages": msgs,
                "content": ch.content, "reasoning": ch.reasoning, "tool_calls": ch.tool_calls or None,
                "finish_reason": ch.finish_reason,
                "usage": {"prompt_tokens": res.usage.get("prompt_tokens"),
                          "completion_tokens_request": res.usage.get("completion_tokens"), "n": k},
                "timing": {"latency_s": round(res.latency_s, 3), "t": round(t0, 1)},
                "verify": ver, "noise": noise_info, "domain": item.domain, "source": item.source,
                "difficulty": item.meta.get("difficulty"), "agentic": False,
                "language": item.language, "licence": item.licence,
            }
            append_jsonl(out_path, rec)
            recs.append(rec)
        return recs

    async def _agentic_round(self, item: PoolItem, t: TeacherConfig, k: int, rnd: int, st: ItemState,
                             out_path: Path) -> list[dict]:
        from .agentic import run_agentic

        async def one(j):
            seed = stable_hash(self.seed, item.id, t.name, rnd, j) % (2 ** 31)
            sampling = {**t.sampling, "seed": seed}
            t0 = time.time()
            out = await run_agentic(item.task, self.clients[t.name], sampling, t.extra_body, self.episode,
                                    self.sandbox_config, self.web, t.system, t.send_reasoning)
            return seed, sampling, t0, out
        recs = []
        for seed, sampling, t0, out in await asyncio.gather(*(one(j) for j in range(k))):
            idx = st.by_teacher[t.name]
            st.by_teacher[t.name] += 1
            rec = {"id": f"{item.id}|{t.name}|{idx}", "item_id": item.id, "teacher": t.name, "repo": t.repo,
                   "revision": t.revision, "engine": t.engine, "round": rnd, "sample_idx": idx, "seed": seed,
                   "sampling": sampling, "messages": [m for m in out["conversation"] if m["role"] in ("system", "user")][:2],
                   **out, "timing": {"latency_s": out["episode"]["wall_s"], "t": round(t0, 1)},
                   "domain": item.domain, "source": item.source, "difficulty": item.meta.get("difficulty"),
                   "agentic": True, "language": item.language, "licence": item.licence}
            append_jsonl(out_path, rec)
            recs.append(rec)
        return recs

    async def run_item(self, item: PoolItem, st: ItemState, out_dir: Path, shard_name: str) -> None:
        rnd = 0
        while True:
            k = plan_round(item, st, self.policy)
            if k <= 0:
                return
            exclude = set(st.correct_teachers) if (self.policy.diversify_hard and
                                                    difficulty_label(item) in ("hard", "unsolved")) else set()
            try:
                t = self.picker.pick(item, exclude)
            except ValueError:  # no teacher of this run serves the item (domain / agentic): leave it
                self.counters["no_teacher"] += 1
                return
            path = out_dir / t.name / f"{shard_name}.jsonl"
            try:
                if item.task:
                    recs = await self._agentic_round(item, t, k, rnd, st, path)
                else:
                    recs = await self._single_round(item, t, k, rnd, st, path)
            except Exception as exc:  # one bad item must not kill the shard
                logger.warning("item %s round %d on %s failed: %r", item.id, rnd, t.name, exc)
                self.counters["failed_requests"] += 1
                self._shard_failures[shard_name] = self._shard_failures.get(shard_name, 0) + 1
                return
            for r in recs:
                v = r["verify"]
                good = bool(v.get("correct")) if v.get("correct") is not None else bool(v.get("acceptable"))
                st.total += 1
                if good:
                    st.correct += 1
                    st.correct_teachers.add(t.name)
                self.picker.update(t.name, item.domain, v.get("correct"))
                self.counters["samples"] += 1
                self.counters["correct"] += int(good)
                self.counters["completion_tokens"] += int((r.get("usage") or {}).get("completion_tokens_request") or 0) // max(1, k)
            rnd += 1

    async def run_shard(self, shard_name: str, heartbeat=None) -> dict:
        items = [PoolItem.from_dict(d) for d in read_jsonl(self.work / "shards" / f"{shard_name}.jsonl")]
        states = load_states(self.work, shard_name, items, self.records_subdir)
        if not self.policy.count_other_teachers:  # only this run's teachers count (student pass@k)
            for it in items:
                st = states[it.id]
                mine = sum(st.by_teacher[t] for t in self.teachers)
                st.total = mine
                st.correct = 0  # never early-stops anyway with the fixed policy
        out_dir = self.work / self.records_subdir
        sem = asyncio.Semaphore(self.max_items_inflight)
        t0 = time.time()

        async def guarded(it):
            async with sem:
                await self.run_item(it, states[it.id], out_dir, shard_name)
        hb_task = None
        if heartbeat is not None:
            async def beat():
                while True:
                    await asyncio.sleep(60)
                    heartbeat()
            hb_task = asyncio.create_task(beat())
        try:
            await asyncio.gather(*(guarded(it) for it in items))
        finally:
            if hb_task is not None:
                hb_task.cancel()
        return {"shard": shard_name, "items": len(items), "wall_s": round(time.time() - t0, 1),
                "failed_items": self._shard_failures.get(shard_name, 0)}

    async def run_queue(self, queue: ShardQueue, max_shards: int | None = None) -> list[dict]:
        done = []
        try:
            while max_shards is None or len(done) < max_shards:
                s = queue.claim()
                if s is None:
                    break
                try:
                    res = await self.run_shard(s, heartbeat=lambda s=s: queue.heartbeat(s))
                    done.append(res)
                    # items whose requests failed are retried when the queue is initialised again
                    queue.finish(s, ok=res["failed_items"] == 0)
                except Exception:
                    logger.exception("shard %s failed", s)
                    queue.release(s)
                    raise
        finally:
            for c in self.clients.values():
                if hasattr(c, "aclose"):
                    await c.aclose()
        return done


def collect_records(work: str | os.PathLike, teachers: Sequence[str] | None = None,
                    records_subdir: str = "records") -> list[dict]:
    out = []
    for f in sorted(glob.glob(str(Path(work) / records_subdir / "*" / "*.jsonl"))):
        if teachers and Path(f).parent.name not in teachers:
            continue
        out.extend(read_jsonl(f))
    return out
