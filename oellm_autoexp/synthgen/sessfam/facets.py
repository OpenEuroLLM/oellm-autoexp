"""``FacetSource``: items = facet combinations of a session family, generated on the fly (no pool files).

Item k of family F is a pure function of (taxonomy file, ``seed``, F, k): every facet is drawn with
``random.Random(stable_hash(seed, F, k, facet))``. The id is ``sessfam/<F>/<version>/<seed>/<k>``, so the id set is
fixed by the config and the selection / shard logic of the plan applies unchanged (hash rank with the task seed;
shard = ``seeds.item_shard(id, shards)``). Pre-sharded protocol (``shard_items`` / ``shard_targets``, as
``ShardedJsonlSource``): a fleet server only builds the items of its own shard (the ids of all n are hashed once,
~1 s per million).

Taxonomy: ``config/posttrain/synthgen/items/session_facets_v1.yaml`` (``base`` = spec_taxonomy_v1.yaml for roles /
traits / domains / topics). Distinct combinations per family are far above the targets (session_families.md §2);
the item count ``n`` caps the pool, not the facet space.
"""

from __future__ import annotations

import functools
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from compoconf import ConfigInterface, register

from oellm_autoexp.traces.schema import stable_hash

from .. import seeds
from ..interface import ItemSourceInterface

DEFAULT_TAXONOMY = "config/posttrain/synthgen/items/session_facets_v1.yaml"
FAMILIES = ("data_task", "synth_repo", "web_task", "api_domain", "recovery", "explore_code", "explore_docs")


@functools.lru_cache(maxsize=8)
def load_taxonomy(path: str = DEFAULT_TAXONOMY) -> dict:
    import yaml

    p = Path(path)
    if not p.exists():
        p = Path(__file__).resolve().parents[3] / path
    d = yaml.safe_load(p.read_text()) or {}
    base = d.get("base")
    if base:
        bp = Path(base) if Path(base).exists() else Path(__file__).resolve().parents[3] / base
        b = yaml.safe_load(bp.read_text()) or {}
        for k in ("roles", "traits", "ages", "domains"):
            d.setdefault(k, b.get(k))
    return d


def _pick(rng: random.Random, xs):
    return xs[rng.randrange(len(xs))]


def persona(tax: Mapping, rng: random.Random) -> str:
    return f"a {_pick(rng, tax['ages'])} {_pick(rng, tax['roles'])} who {_pick(rng, tax['traits'])}"


def topic(tax: Mapping, rng: random.Random, key: str = "domains") -> tuple[str, str]:
    doms = tax[key]
    d = _pick(rng, sorted(doms))
    return d, _pick(rng, doms[d])


def facet_item(tax: Mapping, family: str, seed: int, k: int, version: str = "v1",
               langs: Mapping[str, float] | None = None, scenario_set: str = "") -> dict:
    """Item k of ``family`` (pure function of the arguments). ``langs`` (language -> weight): add a ``lang`` facet,
    the language the USER writes in (rc_longctx_tools_wave2.md §4.2); ``scenario_set``: api_domain draws its
    scenario (and, if the section has ``<set>_sizes``, its size) from that list of the taxonomy instead of
    ``scenarios``. Both default off: items without them are unchanged (same draws, same facets)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown session family {family!r} (known: {FAMILIES})")
    f = tax[family]

    def rng(facet: str) -> random.Random:
        return random.Random(stable_hash(seed, family, k, facet))

    fac: dict[str, Any] = {"persona": persona(tax, rng("persona"))}
    if family == "data_task":
        dom, top = topic(tax, rng("topic"))
        fac.update(domain=dom, topic=top, shape=_pick(rng("shape"), f["shapes"]), fmt=_pick(rng("fmt"), f["formats"]),
                   mess=sorted(rng("mess").sample(f["mess"], rng("nmess").choice([1, 2, 2, 3]))),
                   questions=sorted(rng("q").sample(f["question_kinds"], 4)),
                   n_questions=_pick(rng("nq"), f["n_questions"]), rows=_pick(rng("rows"), f["rows"]))
    elif family == "synth_repo":
        dom, top = topic(tax, rng("topic"), "software_domains" if rng("sw").random() < 0.5 else "domains")
        fac.update(domain=dom, topic=top, architecture=_pick(rng("arch"), f["architectures"]),
                   size=_pick(rng("size"), f["sizes"]), feature=_pick(rng("feat"), f["features"]),
                   bug=_pick(rng("bug"), f["bug_kinds"]), style=_pick(rng("style"), f["code_styles"]),
                   third=_pick(rng("third"), f["third_requests"]))
    elif family == "web_task":
        fac.update(kind=_pick(rng("kind"), f["kinds"]), mode=_pick(rng("mode"), f["modes"]),
                   page=rng("page").getrandbits(62), tone=_pick(rng("tone"), f["tones"]))
    elif family == "api_domain":
        dom = _pick(rng("dom"), f["service_domains"])
        scen_key = scenario_set or "scenarios"
        size_key = f"{scenario_set}_sizes" if scenario_set and f.get(f"{scenario_set}_sizes") else "sizes"
        fac.update(service=dom, policies=sorted(rng("pol").sample(f["policies"], 2)),
                   scenario=_pick(rng("scn"), f[scen_key]), size=_pick(rng("size"), f[size_key]),
                   locale=_pick(rng("loc"), f["locales"]))
    elif family == "recovery":
        fac.update(base=_pick(rng("base"), f["bases"]), faults=sorted(rng("faults").sample(f["faults"], 2)),
                   service=_pick(rng("dom"), tax["api_domain"]["service_domains"]),
                   policies=sorted(rng("pol").sample(tax["api_domain"]["policies"], 2)),
                   plan=_pick(rng("plan"), f["plan_kinds"]), locale=_pick(rng("loc"), tax["api_domain"]["locales"]))
    elif family in ("explore_code", "explore_docs"):
        code = family == "explore_code"
        dom, top = topic(tax, rng("topic"), "software_domains" if code and rng("sw").random() < 0.6 else "domains")
        size = dict(_pick(rng("size"), f["sizes"]))
        fac.update(domain=dom, topic=top, questions=sorted(rng("q").sample(f["question_kinds"], 4)),
                   n_questions=_pick(rng("nq"), f["n_questions"]), min_files=int(size["min_files"]),
                   target_files=str(size["target_files"]), reference_style=_pick(rng("ref"), f["reference_styles"]))
        if code:
            fac.update(project=_pick(rng("proj"), f["projects"]), stack=_pick(rng("stack"), f["stacks"]))
        else:
            fac.update(org=_pick(rng("org"), f["orgs"]), collection=_pick(rng("coll"), f["collections"]),
                       library_docs=int(_pick(rng("lib"), f["library_docs"])))
    if langs:
        keys = sorted(langs)
        x = rng("lang").random() * sum(float(langs[k2]) for k2 in keys)
        for k2 in keys:
            x -= float(langs[k2])
            if x < 0:
                break
        fac["lang"] = k2
    return {"id": f"sessfam/{family}/{version}/{seed}/{k}", "family": family, "facets": fac}


@dataclass(kw_only=True)
class FacetSourceConfig(ConfigInterface):
    """Facet items of one session family. ``n`` = pool size (ids 0..n-1); ``seed`` = the pool seed (facets), not
    the task seed (selection). ``shards`` must equal the plan's shard count for a sharded task."""

    class_name: str = "FacetSource"
    family: str = "data_task"
    taxonomy: str = DEFAULT_TAXONOMY
    n: int = 100000
    seed: int = 2026
    version: str = "v1"
    shards: int = 64
    part_format: str = "S{:02d}"
    weights: dict[str, float] = field(default_factory=dict)   # unused (facets are drawn uniformly); kept for symmetry
    # wave 2 (rc_longctx_tools_wave2.md §4): the user's language (language -> weight; empty = no lang facet) and the
    # api_domain scenario list of the taxonomy ("" = `scenarios`). Use a new `seed` / `version` with them, so the
    # items differ from the existing pools'.
    langs: dict[str, float] = field(default_factory=dict)
    scenario_set: str = ""


@register
class FacetSource(ItemSourceInterface):
    config: FacetSourceConfig

    def __init__(self, config, **kw) -> None:
        self.config = config
        self._counts: list[int] | None = None

    def validate(self) -> None:
        c = self.config
        if c.family not in FAMILIES:
            raise ValueError(f"FacetSource family must be one of {FAMILIES}, got {c.family!r}")
        if c.n <= 0 or c.shards <= 0:
            raise ValueError("FacetSource needs n > 0 and shards > 0")
        tax = load_taxonomy(c.taxonomy)
        if c.family not in tax:
            raise ValueError(f"taxonomy {c.taxonomy} has no section {c.family!r}")
        if c.scenario_set and (c.family != "api_domain" or not tax[c.family].get(c.scenario_set)):
            raise ValueError(f"scenario_set {c.scenario_set!r}: needs family api_domain and a taxonomy list of that name")
        if any(float(w) < 0 for w in c.langs.values()) or (c.langs and sum(map(float, c.langs.values())) <= 0):
            raise ValueError("langs weights must be >= 0 with a positive sum")

    @property
    def passthrough(self):
        return None

    def item_id(self, k: int) -> str:
        c = self.config
        return f"sessfam/{c.family}/{c.version}/{c.seed}/{k}"

    def build(self, k: int) -> dict:
        c = self.config
        return facet_item(load_taxonomy(c.taxonomy), c.family, c.seed, k, c.version, c.langs or None, c.scenario_set)

    def _select(self, ks: list[int], seed: int, name: str) -> list[dict]:
        ranked = sorted(ks, key=lambda k: (seeds.item_rank(seed, name or "FacetSource", self.item_id(k)), k))
        return [self.build(k) for k in ranked]

    def items(self, *, seed: int = 0, name: str = "") -> list[dict]:
        return self._select(list(range(int(self.config.n))), seed, name)

    def counts(self) -> list[int]:
        if self._counts is None:
            out = [0] * int(self.config.shards)
            for k in range(int(self.config.n)):
                out[seeds.item_shard(self.item_id(k), int(self.config.shards))] += 1
            self._counts = out
        return self._counts

    def shard_items(self, k: int, *, seed: int = 0, name: str = "", check: bool = True) -> list[dict]:
        sh = int(self.config.shards)
        ks = [i for i in range(int(self.config.n)) if seeds.item_shard(self.item_id(i), sh) == int(k)]
        return self._select(ks, seed, name)

    def shard_targets(self, target: int) -> list[int]:
        from ..seeds import apportion

        return apportion(int(target), self.counts())


__all__ = ["FacetSource", "FacetSourceConfig", "facet_item", "load_taxonomy", "FAMILIES"]
