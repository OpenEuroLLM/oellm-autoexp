"""Typed plan configuration of the synthetic-data pipeline (synthgen_unification.md §3.6).

A plan = ``sources`` (item selection), ``categories`` (behaviour target -> block, share, evals), ``tasks`` (source +
generator + record steps) and the ``export`` pipeline (steps after generation). Source / generator / step configs
live next to their implementations (``sources.py``, ``generators/``, ``steps.py``) and are selected by
``class_name``. Parsing is strict (:func:`oellm_autoexp.synthgen.plan.load_plan`): an unknown option, a wrong type or
an unregistered ``class_name`` fails before any generation starts.

Plans: ``config/posttrain/synthgen/<plan>.yaml`` (plain YAML; ``${...}`` references to other keys, e.g. ``_vars``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from compoconf import ConfigInterface

from .interface import GeneratorInterface, ItemSourceInterface, StepInterface


@dataclass(kw_only=True)
class BudgetConfig(ConfigInterface):
    """Stop conditions of one task (0 = no limit). ``max_items`` caps attempted items on top of ``target``;
    ``max_completion_tokens`` stops a native generator once its records used that many completion tokens."""

    max_items: int = 0
    max_completion_tokens: int = 0
    max_wall_s: int = 0


@dataclass(kw_only=True)
class CategoryConfig(ConfigInterface):
    """A capability target: the anneal chat block it feeds, its share of the chat group CH and its gate evals.

    A plan's ``categories`` entry overrides / extends :data:`oellm_autoexp.synthgen.blocks.CATEGORIES`.
    """

    block: str = ""
    share_of_ch: float = 0.0
    target_tokens: int = 0
    evals: list[str] = field(default_factory=list)
    verifiers: list[dict[str, Any]] = field(default_factory=list)


@dataclass(kw_only=True)
class TaskConfig(ConfigInterface):
    """One generation task: a source, a generator, the record steps, and where its rows go.

    ``target`` = attempted items (records, kept or dropped) in ``<out_root>/<name>/<stem>.jsonl``; ``part`` = the
    pool run that serves it; ``seed`` overrides the derived task seed; ``block`` overrides the category's block;
    ``export: false`` = never tokenized (identity rows with placeholders).
    """

    name: str = ""
    category: str = ""
    generator: GeneratorInterface.cfgtype = field(default_factory=dict)
    source: str = ""
    target: int = 0
    weight: float = 1.0
    seed: int | None = None
    part: str = ""
    block: str | None = None
    export: bool = True
    steps: list[StepInterface.cfgtype] = field(default_factory=list)
    budget: BudgetConfig = field(default_factory=BudgetConfig)


@dataclass(kw_only=True)
class ExportConfig(ConfigInterface):
    """The post-generation pipeline of the plan (``synthgen_export.py``): steps in order, over the given parts.

    Empty ``steps`` = the default pipeline (``steps.default_export_steps``): record steps -> stats -> export ->
    mask build -> spot rows -> shard check -> node-hour metric.
    """

    name: str = "synth"
    steps: list[StepInterface.cfgtype] = field(default_factory=list)


@dataclass(kw_only=True)
class PlanConfig(ConfigInterface):
    """A generation plan.

    ``derive_task_seeds``: true = each task's seed is ``derive(seed, "task", name)`` (§4); false = every task uses
    ``seed`` itself (the pre-unification behaviour, kept by the converted tranche-1 plan for identical argv).
    """

    seed: int = 0
    derive_task_seeds: bool = True
    out_root: str = ""
    chat_root: str = "/gpfs/projects/ehpc533/users/korbip/data/anneal_sources/chat_sft_v1"
    client_config: str = "config/posttrain/traces/synth_v0.yaml"
    concurrency: int = 384
    sources: dict[str, ItemSourceInterface.cfgtype] = field(default_factory=dict)
    categories: dict[str, CategoryConfig] = field(default_factory=dict)
    tasks: list[TaskConfig] = field(default_factory=list)
    export: ExportConfig = field(default_factory=ExportConfig)
