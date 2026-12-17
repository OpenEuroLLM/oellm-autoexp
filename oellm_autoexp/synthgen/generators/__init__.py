"""Generators (synthgen_unification.md §3.3).

* :mod:`.synth` -- typed adapters of the ten ``traces/synth`` generators (the implementation runs unchanged; the
  client is ``synth_data.py run``);
* :mod:`.tool` -- the ``tool_traces.py`` generators (fc / env / pi; sandbox plumbing untouched);
* :mod:`.behaviour` -- native generators of the new categories (§5.1: ``pushback``, ``premise``); their client is
  ``synthgen.py run-task``;
* :mod:`.spec` -- ``SpecGenerator``: a prompt writer for spec items in front of nothink / bridge / mtif / safety
  (cool2t item pools), native as well.

Adding a generator: a config dataclass + a class with ``config: <Config>`` and ``@register`` in one of these
modules (or a new one listed in :data:`MODULES`), one test with the fake teacher (§6).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

from compoconf import ConfigInterface

from ..interface import GeneratorInterface

MODULES = ("oellm_autoexp.synthgen.generators.synth", "oellm_autoexp.synthgen.generators.tool",
           "oellm_autoexp.synthgen.generators.behaviour", "oellm_autoexp.synthgen.generators.spec",
           "oellm_autoexp.synthgen.generators.sessfam")
RUNNERS = ("synth", "synth_container", "tool")
SYNTH_CLI = "scripts/posttrain/traces/synth_data.py"
TOOL_CLI = "scripts/posttrain/traces/tool_traces.py"
SYNTHGEN_CLI = "scripts/posttrain/traces/synthgen.py"


@dataclasses.dataclass
class ArgvContext:
    """Everything a generator needs to build its client command for one segment."""

    task: Any                       # TaskConfig
    plan: Any                       # PlanConfig
    out: str                        # the task's append-only record file
    url: str                        # the teacher server (no /v1)
    concurrency: int
    remaining: int
    seed: int                       # the task seed
    items: str | None = None        # the item file the client reads (materialized or passed through)
    shuffle: bool = True            # the client shuffles (items passed through, pre-unification selection)
    plan_path: str = ""             # for clients that re-load the plan (synthgen.py run-task)


@dataclass(kw_only=True)
class GeneratorConfig(ConfigInterface):
    """Fields every generator has. ``aux_teacher`` None = ``<teacher>_nothink``; ``client_config`` None = the
    plan's. ``runner``: how the pool driver wraps the client (synth | synth_container | tool)."""

    teacher: str = "ds41flash"
    aux_teacher: str | None = None
    runner: str = "synth"
    client_config: str | None = None


BASE_FIELDS = frozenset(f.name for f in dataclasses.fields(GeneratorConfig)) | {"class_name"}


class BaseGenerator(GeneratorInterface):
    """Common plumbing; ``config`` is the typed generator config."""

    config: Any
    stem_name: str = ""

    def __init__(self, config, **kw) -> None:
        self.config = config

    @property
    def runner(self) -> str:  # type: ignore[override]
        return self.config.runner

    @property
    def stem(self) -> str:
        return self.stem_name or type(self).__name__.removesuffix("Generator").lower()

    @property
    def aux_name(self) -> str:
        return self.config.aux_teacher or f"{self.config.teacher}_nothink"

    def options(self) -> dict:
        """The generator-specific options that are set (None = the client's default)."""
        return {f.name: getattr(self.config, f.name) for f in dataclasses.fields(self.config)
                if f.name not in BASE_FIELDS and getattr(self.config, f.name) is not None}

    def validate(self) -> None:
        if self.config.runner not in RUNNERS:
            raise ValueError(f"runner must be one of {RUNNERS}, got {self.config.runner!r}")

    def validate_teachers(self, client_config: str) -> None:
        from ..teacher import teacher_names

        names = teacher_names(client_config)
        if not names:
            return
        for role, name in (("teacher", self.config.teacher), ("aux_teacher", self.aux_name)):
            if name not in names:
                raise ValueError(f"{role} {name!r} is not in {client_config} (known: {', '.join(names)})")

    def client_argv(self, ctx: ArgvContext) -> list[str]:
        """Native generators: ``synthgen.py run-task`` re-loads the plan and runs :meth:`generate`."""
        if not ctx.plan_path:
            raise ValueError(f"{type(self).__name__}: the client re-loads the plan; plan_path is empty")
        return [SYNTHGEN_CLI, "run-task", "--plan", ctx.plan_path, "--task", ctx.task.name,
                "--url", f"{ctx.url}/v1", "--n", str(int(ctx.remaining)), "--concurrency", str(int(ctx.concurrency)),
                "--seed", str(int(ctx.seed)), "--out", ctx.out]


def ensure_registrations() -> None:
    import importlib

    for m in MODULES:
        importlib.import_module(m)
