"""Deterministic seeds for synthetic-data generation (synthgen_unification.md §4).

Three derived values, all from ``traces.schema.stable_hash`` (independent of ``PYTHONHASHSEED``):

* :func:`task_seed` -- the seed of one task, from the plan seed and the task name (or an explicit override);
* :func:`item_rank` -- the selection rank of an item, so the id set and its order do not depend on file order;
* :func:`request_seed` -- the sampling seed of one teacher request, so a retry differs and a resumption
  repeats the same request.

Today the teacher seed ignores the run seed (``Teacher.seed`` uses ``seed_salt``, which is never set), and item
selection shuffles with ``random.Random(seed)``, so both depend on file order. These functions replace that.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from oellm_autoexp.traces.schema import stable_hash

SEED_MAX = 2 ** 31 - 1
_U64 = 2 ** 64


def derive(seed: int, *parts: Any) -> int:
    """A stable seed in ``[0, SEED_MAX)`` from a base seed and any key parts."""
    return stable_hash(int(seed), *parts) % SEED_MAX


def task_seed(plan_seed: int, name: str, explicit: int | None = None) -> int:
    return int(explicit) if explicit is not None else derive(plan_seed, "task", name)


def item_rank(seed: int, source: str, item_id: str) -> int:
    """Selection rank (64 bit): the lowest ranks are selected first."""
    return stable_hash(int(seed), "item", source, str(item_id))


def item_shard(item_id: str, shards: int) -> int:
    """The shard of an item (fleet sharding): a hash of its id only, so the assignment does not depend on file
    order, selection order, the seed or the other tasks."""
    return stable_hash("shard", str(item_id)) % int(shards)


def unit(seed: int, source: str, item_id: str) -> float:
    """A deterministic uniform draw in ``[0, 1)`` for one item (weighted sampling)."""
    return item_rank(seed, source, item_id) / _U64


def request_seed(seed: int, item_id: str, role: str = "assistant", attempt: int = 0) -> int:
    """The sampling seed of one teacher request."""
    return derive(seed, "request", role, item_id, int(attempt))


def _weight_of(item: Mapping[str, Any], weights: Mapping[str, float] | None) -> float:
    if not weights:
        return 1.0
    for key in ("domain", "language", "source", "topic"):
        v = item.get(key)
        if v is not None and str(v) in weights:
            return float(weights[str(v)])
    return float(weights.get("*", 1.0))


def select_items(items: Sequence[Mapping[str, Any]], *, seed: int, source: str, n: int | None = None,
                 weights: Mapping[str, float] | None = None,
                 id_of=lambda it: str(it["id"])) -> list[Mapping[str, Any]]:
    """Deterministic selection: rank every item by hash, keep the head.

    Order-independent: the same (items, seed, source, n, weights) gives the same list in the same order,
    whatever the order of ``items`` was. Duplicate ids keep their first occurrence by rank.

    Uniform: rank = ``item_rank``. Weighted (``weights`` matched on ``domain`` / ``language`` / ``source`` /
    ``topic``, ``"*"`` = the default weight): weighted sampling without replacement (Efraimidis-Spirakis), key
    ``-log(u) / w`` with ``u`` the item's hash draw, ascending; weight 0 removes the item.
    """
    import math

    seen: set[str] = set()
    uniq = []
    for it in items:
        i = id_of(it)
        if i not in seen:
            seen.add(i)
            uniq.append(it)
    if not weights:
        ranked = sorted(uniq, key=lambda it: (item_rank(seed, source, id_of(it)), id_of(it)))
    else:
        def key(it):
            w = _weight_of(it, weights)
            u = (item_rank(seed, source, id_of(it)) + 0.5) / _U64          # (0, 1)
            return (-math.log(u) / w if w > 0 else math.inf, id_of(it))

        ranked = [it for it in sorted(uniq, key=key) if _weight_of(it, weights) > 0]
    return ranked[: int(n)] if n else ranked


def plan_seeds(plan_seed: int, tasks: Iterable[Any]) -> dict[str, int]:
    """``{task name: task seed}`` for a plan (``task.seed`` wins over the plan seed)."""
    return {t.name: task_seed(plan_seed, t.name, getattr(t, "seed", None)) for t in tasks}


def apportion(total: int, counts: Sequence[int]) -> list[int]:
    """Split ``total`` over buckets proportionally to ``counts`` (largest remainder, ties by index), never more than
    a bucket holds; ``total`` >= sum(counts) gives the counts themselves. Pure Python: the fleet driver and the
    clients run in the autoexp env, which has no numpy (``itempool`` re-exports it for the pool builder)."""
    counts = [int(c) for c in counts]
    s = sum(counts)
    if total >= s:
        return counts
    if total <= 0 or s == 0:
        return [0] * len(counts)
    raw = [total * c / s for c in counts]
    out = [int(r) for r in raw]
    rest = total - sum(out)
    for i in sorted(range(len(counts)), key=lambda i: (-(raw[i] - out[i]), i))[:rest]:
        out[i] += 1
    return out
