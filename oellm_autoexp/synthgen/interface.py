"""Registrable interfaces of the synthetic-data pipeline (compoconf, as ``ADDING_A_BACKEND.md``).

* :class:`ItemSourceInterface` -- deterministic item selection (``items()``);
* :class:`GeneratorInterface` -- items -> records: the client command of one task (``client_argv()``, what the
  pool driver ``synthgen_run.py`` spawns) and the in-process implementation (``generate()``);
* :class:`StepInterface` -- one post-generation step (record filters, stats, export, mask build, shard check).

An implementation class carries its config class in the ``config`` annotation and is registered with
``@register``; the YAML ``class_name`` selects it; :func:`oellm_autoexp.synthgen.plan.load_plan` parses every nested
config strictly (unknown option / wrong type / unregistered ``class_name`` -> error before any generation).
"""

from __future__ import annotations

from typing import Any

from compoconf import RegistrableConfigInterface, register_interface


@register_interface
class ItemSourceInterface(RegistrableConfigInterface):
    """A deterministic item source: the id set and its order are a pure function of (config, seed)."""

    def validate(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def items(self, *, seed: int = 0, name: str = "") -> list[dict]:  # pragma: no cover - interface
        raise NotImplementedError


@register_interface
class GeneratorInterface(RegistrableConfigInterface):
    """A generator.

    ``runner`` says how the pool driver wraps the client: ``synth`` (the autoexp env), ``synth_container`` (the
    training image: sandbox, pandas) or ``tool`` (``tool_traces.py`` in the training image).
    ``stem``: the output file stem (``<out_root>/<task>/<stem>.jsonl``).
    """

    runner: str = "synth"

    def validate(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def stem(self) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def client_argv(self, ctx: Any) -> list[str]:  # pragma: no cover - interface
        """The client command of one task segment (``ctx``: :class:`oellm_autoexp.synthgen.plan.ArgvContext`)."""
        raise NotImplementedError

    async def generate(self, items: list[dict], ctx: Any) -> list[dict]:  # pragma: no cover - interface
        """Run in-process (``ctx``: :class:`oellm_autoexp.synthgen.teacher.GenContext`); returns record dicts."""
        raise NotImplementedError


@register_interface
class StepInterface(RegistrableConfigInterface):
    """A post-generation step.

    ``scope``: ``records`` (``apply(records, task=, plan=)`` -> records, in memory: filters, verifiers), ``task``
    (``run(ctx, task=)`` once per task with records), ``block`` (``run(ctx, block=)`` once per touched chat
    block) or ``plan`` (``run(ctx)`` once). The pipeline runs the steps in the declared order.
    """

    scope: str = "records"

    def validate(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def apply(self, records: list, *, task, plan) -> list:  # pragma: no cover - interface
        raise NotImplementedError

    def run(self, ctx: Any, **unit) -> None:  # pragma: no cover - interface
        raise NotImplementedError
