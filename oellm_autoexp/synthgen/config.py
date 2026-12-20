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
from .usernoise import UserNoiseConfig


NO_NOISE_TAG = "no_noise"       # task tag: explicitly clean (identity, regeneration, problem seeds)


def uses_unified_noise(task: Any) -> bool:
    """Whether a task owns its typo noise through the unified plan layer (task ``user_noise`` or a ``NoiseStep`` /
    ``NoiseVerifyStep`` / ``no_noise`` tag). False for legacy-style tasks: they keep the ``synth_v0.yaml`` noise block
    and the old client argv."""
    if getattr(getattr(task, "user_noise", None), "enabled", False):
        return True
    steps = getattr(task, "steps", None) or []
    if any(getattr(s, "class_name", type(s).__name__) in ("NoiseStep", "NoiseVerifyStep") for s in steps):
        return True
    return NO_NOISE_TAG in (getattr(task, "tags", None) or [])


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
    pool run that serves it, or ``shards`` = split over the plan's shard parts (one per fleet server, see
    :class:`PlanConfig`); ``seed`` overrides the derived task seed; ``block`` overrides the category's block;
    ``export: false`` = never tokenized (identity rows with placeholders). ``user_noise``: generation-time typo noise
    on user turns (``synthgen.usernoise``, mt_noise_intent.md §2; off by default).
    ``shard_of`` / ``shard`` / ``shards`` are set by the shard expansion (:func:`plan.shard_task`), never in a plan.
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
    tags: list[str] = field(default_factory=list)          # e.g. seed_only: PlanConfig.exclude_tags drops the task
    # generation-time typo noise on the user turns a native generator writes / plays (usernoise.py; default off)
    user_noise: UserNoiseConfig = field(default_factory=UserNoiseConfig)
    shard_of: str = ""
    shard: int = -1
    shards: int = 0


@dataclass(kw_only=True)
class ExportConfig(ConfigInterface):
    """The post-generation pipeline of the plan (``synthgen_export.py``): steps in order, over the given parts.

    Empty ``steps`` = the default pipeline (``steps.default_export_steps``): record steps -> stats -> export ->
    mask build -> spot rows -> shard check -> node-hour metric.
    """

    name: str = "synth"
    steps: list[StepInterface.cfgtype] = field(default_factory=list)


@dataclass(kw_only=True)
class TeacherMixConfig(ConfigInterface):
    """Several generation teachers in one plan (teacher_mistral5flash.md §6). Empty ``fleet`` = no mix (every task
    uses its generator's ``teacher``, the behaviour before the mix existed).

    ``fleet``: teacher -> share of the plan's shard parts, i.e. of the fleet's servers: the parts S00..S(n-1) are
    split into contiguous blocks (largest remainder), so a pool run of part S07 serves exactly one teacher
    (``plan.part_teacher``) and ``synthgen_run.py`` picks that teacher's engine.

    Items of a SHARDED task go to a teacher by ``shares`` (teacher -> share of the task's items; ``tasks.<task>``
    overrides it per task, empty = the fleet shares), a hash of (task, item id), then to one of that teacher's parts.
    A task in ``both`` sends every item to every fleet teacher (one record per teacher; a later step selects or keeps
    both). The shard's generator runs with the part's teacher (``teacher`` and ``aux_teacher`` =
    ``<teacher>_nothink`` when the client config has it). Every record carries ``meta.teacher`` for ablations.
    Unsharded tasks keep their own ``generator.teacher``.

    ``dual_share`` (default 0 = off): the share of each sharded task's items that EVERY fleet teacher generates (a
    hash of (task, item id): the same items in every run), as for a ``both`` task; ``dual_tasks`` overrides it per
    task. Two answers per item give the ``teachers`` preference pairs (``synthgen.pairs``, revise_and_pairs.md §3).
    Only tasks with a source (the item id is shared); the task's records grow by ``dual_share`` x (teachers - 1).
    """

    fleet: dict[str, float] = field(default_factory=dict)
    shares: dict[str, float] = field(default_factory=dict)
    tasks: dict[str, dict[str, float]] = field(default_factory=dict)
    both: list[str] = field(default_factory=list)
    dual_share: float = 0.0
    dual_tasks: dict[str, float] = field(default_factory=dict)


@dataclass(kw_only=True)
class PlanConfig(ConfigInterface):
    """A generation plan.

    ``derive_task_seeds``: true = each task's seed is ``derive(seed, "task", name)`` (§4); false = every task uses
    ``seed`` itself (the pre-unification behaviour, kept by the converted tranche-1 plan for identical argv).

    ``shards`` > 0: tasks with ``part: shards`` are split into ``shards`` item shards, one per part
    ``shard_part.format(k)`` (S00..S63 for the 64-server fleet). An item belongs to shard
    ``seeds.item_shard(id, shards)`` (a hash of its id: independent of file order, selection order and the other
    tasks); a shard's target = the items of the task's first ``target`` selected items that fall into it, so the
    shards partition the task. A task without a source (the generator makes its items) gets ``target / shards``
    per shard and a per-shard seed. Outputs: ``<out_root>/<task>/shards/<part>/<stem>.jsonl`` (+ provenance);
    ``plan.merge_shards`` / ``synthgen.py merge`` concatenate them into ``<out_root>/<task>/<stem>.jsonl``.

    ``exclude_tags``: tasks carrying one of these ``tags`` are removed when the plan is parsed (a licence-scope
    switch, e.g. ``exclude_tags=[seed_only]`` as a dotlist override).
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
    shards: int = 0
    shard_part: str = "S{:02d}"
    exclude_tags: list[str] = field(default_factory=list)  # tasks with any of these tags are dropped at load
    teacher_mix: TeacherMixConfig = field(default_factory=TeacherMixConfig)
