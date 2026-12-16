"""Synthetic-data generation as typed, registrable pieces (docs/nucleus_hybrid_posttraining/synthgen_unification.md).

* :mod:`.config` -- ``PlanConfig`` (sources, categories, tasks, export pipeline), parsed strictly by compoconf;
* :mod:`.sources` -- deterministic item selection (``JsonlSource``, ``CompositeSource``);
* :mod:`.generators` -- typed adapters of the ``traces/synth`` and tool-trace generators, and native generators of
  the new categories (``PushbackGenerator``, ``PremiseGenerator``);
* :mod:`.steps` -- record filters / verifiers and the export pipeline (stats, export, mask build, spot rows,
  shard check, node-hour metric);
* :mod:`.record` -- ``Record`` schema v1 + ``DropReason`` (v0 records are read and converted);
* :mod:`.seeds` -- task / item / request seeds (§4);
* :mod:`.blocks` -- the one block / category registry, cross-checked with ``anneal_groups_v1.yaml``;
* :mod:`.plan` -- loading (typed or pre-unification plan files), validation, client commands, in-process runs.

CLI: ``scripts/posttrain/traces/synthgen.py {validate,plan,run-task,steps,coverage,replay}``; pool driver:
``scripts/posttrain/traces/synthgen_run.py`` (placement guard, yield, segments).
"""


def ensure_registrations() -> None:
    """Import every module that registers sources, generators or steps."""
    from .plan import ensure_registrations as _ensure

    _ensure()
