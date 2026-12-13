"""Synthetic data.

* :mod:`.problems` (was ``traces/synth.py``): teacher-written math / science problems with self-consistency
  checks (:func:`generate_problems`) and programmatic IF augmentation (:func:`augment_if`).
* Generators that compensate the chat pool's deficiencies (docs/nucleus_hybrid_posttraining/synthetic_data.md),
  CLI ``scripts/posttrain/traces/synth_data.py run --gen <name>``: ``levels`` (thinking levels), ``nothink``,
  ``bridge`` (EU prompt -> English reasoning -> EU answer), ``mtif`` (multi-turn instruction following),
  ``safety``, ``identity``, ``longctx``, ``chat`` (multi-turn chat with personas), ``regen`` (licence-blocked
  datasets as seeds only: rewritten prompts + fresh responses), ``problems`` (new math / code / IF / tool
  problems with verified answers -> RL tasks + chat rows). Each takes
  ``(teacher, aux_teacher, items, n=, seed=, skip=, concurrency=, on_record=, **config)`` and returns records
  (:func:`.common.record`).
"""

from .problems import CONSTRAINT_MAKERS, augment_if, generate_problems, parse_proposal  # noqa: F401


def _lazy(mod: str, fn: str = "run"):
    async def call(*a, **kw):
        import importlib

        return await getattr(importlib.import_module(f"{__name__}.{mod}"), fn)(*a, **kw)

    call.__name__ = f"{mod}.{fn}"
    return call


GENERATORS = {name: _lazy(mod) for name, mod in [
    ("levels", "levels"), ("nothink", "nothink"), ("bridge", "bridge"), ("mtif", "mtif"), ("safety", "safety"),
    ("identity", "identity"), ("longctx", "longctx"), ("chat", "chat"), ("regen", "regen"),
    ("problems", "problemgen")]}
