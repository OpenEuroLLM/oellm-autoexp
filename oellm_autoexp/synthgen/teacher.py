"""Teachers and the in-process generation context (synthgen_unification.md §4).

The teacher comes from the client config's ``teachers:`` list (``synth_v0.yaml``; ``generate.TeacherConfig`` keys),
exactly as ``synth_data.py`` builds it, plus the determinism fix: ``seed_salt`` = the task seed, so the per-request
sampling seed ``stable_hash(seed_salt, role, *key)`` changes with the run seed (before, ``seed_salt`` was never set
and two runs with different ``--seed`` sent identical requests).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Callable, Mapping


def client_config(path: str | Path) -> dict:
    import yaml

    p = Path(path)
    return (yaml.safe_load(p.read_text()) or {}) if p.exists() else {}


def teacher_names(path: str | Path) -> list[str]:
    return [str(t.get("name")) for t in client_config(path).get("teachers") or []]


def make_teacher(cfg: Mapping[str, Any], name: str, url: str | None = None, seed_salt: int = 0,
                 client=None):
    """A ``synth.common.Teacher`` from the client config (``url``: comma-separated base URLs override;
    ``client``: an OpenAIClient-compatible object instead of the HTTP client, for tests)."""
    from oellm_autoexp.traces.generate import TeacherConfig
    from oellm_autoexp.traces.synth.common import Teacher

    for t in cfg.get("teachers") or []:
        if t["name"] != name:
            continue
        t = {k: v for k, v in t.items() if k != "serve"}
        if url:
            t["base_urls"] = [u for u in url.split(",") if u]
        g = cfg.get("generation") or {}
        kw = {k: g[k] for k in ("think_off", "effort_key") if k in g}
        tc = TeacherConfig.from_dict(t)
        teacher = Teacher.from_config(tc, seed_salt=int(seed_salt), **kw)
        if client is not None:
            teacher.client = client
        return teacher
    raise KeyError(f"teacher {name!r} not in the client config (known: {[t.get('name') for t in cfg.get('teachers') or []]})")


def stamp_teacher(rec: dict, teacher: str, aux: str | None = None, judge: str | None = None) -> dict:
    """Record the generating teacher (and the aux teacher) in ``rec["meta"]`` for per-teacher ablations; a value the
    generator set itself wins."""
    meta = rec.setdefault("meta", {})
    meta.setdefault("teacher", teacher)
    if aux and aux != teacher:
        meta.setdefault("aux_teacher", aux)
    if judge:
        meta.setdefault("judge", judge)
    return rec


def noise_config(cfg: Mapping[str, Any]) -> dict:
    """The client config's typo-noise block, empty when disabled (as ``synth_data._noise_cfg``)."""
    noise = dict(cfg.get("noise") or {})
    if not noise or noise.get("enabled") is False:
        return {}
    noise.pop("enabled", None)
    return noise


@dataclasses.dataclass
class GenContext:
    """What an in-process generator gets: teachers, the task seed, the resumption skip set, the sink."""

    teacher: Any
    aux: Any
    seed: int = 0
    task: str = ""
    source: str = ""
    concurrency: int = 8
    n: int | None = None
    skip: set = dataclasses.field(default_factory=set)
    on_record: Callable[[dict], None] | None = None
    noise: dict = dataclasses.field(default_factory=dict)
    max_completion_tokens: int = 0
    judge: Any = None                 # cross-family judge Teacher (GeneratorConfig.judge); None = the aux judges
    user_noise: Any = None            # TaskConfig.user_noise (usernoise.UserNoiseConfig); None / disabled = clean
