"""Item sources: deterministic selection, independent of file order (synthgen_unification.md §3.2, §4).

``selection: hash_rank`` (the default): the items are ranked by ``seeds.item_rank(seed, source, id)`` (or the
weighted key), the head of ``n`` is taken and written to ``<out_root>/_items/<task>.jsonl``, which the client reads
in order. ``selection: client``: the files go to the client unchanged and the client shuffles with
``random.Random(seed)`` (the pre-unification behaviour; the converted tranche-1 plan keeps it so its running output
stays consistent).
"""

from __future__ import annotations

import glob as _glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

from compoconf import ConfigInterface, register

from oellm_autoexp.traces.schema import read_jsonl

from . import seeds
from .interface import ItemSourceInterface

SELECTIONS = ("hash_rank", "client")


@dataclass(kw_only=True)
class JsonlSourceConfig(ConfigInterface):
    """Items from jsonl / jsonl.gz files (``id`` required)."""

    class_name: str = "JsonlSource"
    paths: list[str] = field(default_factory=list)
    glob: str | None = None
    n: int | None = None                                       # None = all
    selection: str = "hash_rank"                               # hash_rank | client
    weights: dict[str, float] = field(default_factory=dict)    # domain / language / source / topic -> weight, "*"
    require: dict[str, Any] = field(default_factory=dict)      # item fields that must equal these values


@dataclass(kw_only=True)
class CompositeSourceConfig(ConfigInterface):
    """A weighted mix of other sources of the plan (by name)."""

    class_name: str = "CompositeSource"
    parts: dict[str, float] = field(default_factory=dict)      # source name -> weight
    n: int | None = None


class BaseSource(ItemSourceInterface):
    config: Any

    def __init__(self, config, **kw) -> None:
        self.config = config

    def validate(self) -> None:
        pass

    @property
    def passthrough(self) -> list[str] | None:
        """Files handed to the client unchanged (``selection: client``), else None."""
        return None


@register
class JsonlSource(BaseSource):
    """Items from jsonl / jsonl.gz files, selected by hash rank (or passed through to the client)."""

    config: JsonlSourceConfig

    def validate(self) -> None:
        c = self.config
        if c.selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, got {c.selection!r}")
        if not c.paths and not c.glob:
            raise ValueError("JsonlSource needs `paths` or `glob`")
        if c.selection == "client" and (c.weights or c.require or c.n):
            raise ValueError("selection: client passes the files through; weights / require / n need hash_rank")
        if any(w < 0 for w in c.weights.values()):
            raise ValueError("weights must be >= 0")

    def files(self) -> list[str]:
        out: list[str] = []
        for p in [*(self.config.paths or []), *(sorted(_glob.glob(self.config.glob)) if self.config.glob else [])]:
            if str(p) not in out:
                out.append(str(p))
        return out

    @property
    def passthrough(self) -> list[str] | None:
        return self.files() if self.config.selection == "client" else None

    def items(self, *, seed: int = 0, name: str = "") -> list[dict]:
        rows: list[dict] = []
        for p in self.files():
            if Path(p).exists():
                rows.extend(read_jsonl(p))
        missing = sum(1 for r in rows if not r.get("id"))
        if missing:
            raise ValueError(f"source {name}: {missing} item(s) without an id")
        req: Mapping[str, Any] = self.config.require or {}
        if req:
            rows = [r for r in rows if all(r.get(k) == v for k, v in req.items())]
        return [dict(r) for r in seeds.select_items(rows, seed=seed, source=name or "JsonlSource", n=self.config.n,
                                                    weights=self.config.weights or None,
                                                    id_of=lambda it: str(it["id"]))]


@register
class CompositeSource(BaseSource):
    """A weighted mix: each part is selected with its own derived seed, then the parts are interleaved by the
    weighted key ``-log(u) / weight`` (u = the item's hash draw under the composite's name), so the mix is
    order-independent too. Duplicate ids across parts keep the first by key."""

    config: CompositeSourceConfig

    def __init__(self, config, resolve: Callable[[str], ItemSourceInterface] | None = None, **kw) -> None:
        super().__init__(config, **kw)
        self.resolve = resolve

    def validate(self) -> None:
        if not self.config.parts:
            raise ValueError("CompositeSource needs `parts` ({source name: weight})")
        if any(w <= 0 for w in self.config.parts.values()):
            raise ValueError("CompositeSource part weights must be > 0")
        if self.resolve is not None:
            for name in self.config.parts:
                self.resolve(name)

    def items(self, *, seed: int = 0, name: str = "") -> list[dict]:
        import math

        if self.resolve is None:
            raise ValueError("CompositeSource needs a resolver (plan.source() provides it)")
        keyed: list[tuple[float, str, dict]] = []
        for part, weight in sorted(self.config.parts.items()):
            for it in self.resolve(part).items(seed=seeds.derive(seed, "part", part), name=part):
                u = (seeds.item_rank(seed, f"composite:{name}", str(it["id"])) + 0.5) / 2 ** 64
                keyed.append((-math.log(u) / float(weight), str(it["id"]), it))
        keyed.sort(key=lambda t: (t[0], t[1]))
        out, seen = [], set()
        for _k, i, it in keyed:
            if i not in seen:
                seen.add(i)
                out.append(it)
        return out[: int(self.config.n)] if self.config.n else out
