"""The official instruction-following checkers, vendored (Apache-2.0; LICENSE / NOTICE here).

Suites (instruction id -> checker class, the ids the datasets use):

* ``ifevalg`` -- open-instruct ``open_instruct/IFEvalG`` @2fb477bc: the 25 Google IFEval ids
  (Zhou et al. 2023, arXiv:2311.07911) plus the IFTrain ids of Pyatkin et al. 2025 ("Generalizing
  Verifiable Instruction Following", arXiv:2507.02833: ``copy:*``, ``first_word:*``, ``last_word:*``,
  ``count:*``, ``letters:*``, ``paragraphs:*``, ``new:*``, ...). Ground truth of
  allenai/IF_multi_constraints_upto5, Tulu-3 / OLMo RLVR-IF and nvidia/Nemotron-RL-instruction_following.
* ``ifbench`` -- allenai/IFBench @36e538d6 ``ifbench/instructions.py``: the 58 out-of-distribution
  IFBench constraints (same paper). IFBench is an evaluation: training RL on these constraint types
  makes IFBench in-distribution (docs/nucleus_hybrid_posttraining/datasets.md).
* ``rlvr`` -- open-instruct ``if_functions.py``: the ``func_name`` ground truth of allenai/RLVR-IFeval.

:func:`check` follows the official graders exactly: open-instruct ``IFEvalVerifier`` /
IFBench ``evaluation_lib.test_instruction_following_strict`` (instantiate the class with the id, drop
None kwargs, ``build_description(**kwargs)``, re-build with ``prompt=`` when the instruction takes the
prompt, then ``check_following`` on a non-empty response).
"""

from __future__ import annotations

import hashlib
import json
import random
from functools import lru_cache
from typing import Any, Mapping

SUITES = ("ifevalg", "ifbench", "rlvr")


@lru_cache(maxsize=None)
def registry(suite: str) -> Mapping[str, Any]:
    if suite == "ifevalg":
        from .ifevalg_registry import INSTRUCTION_DICT
    elif suite == "ifbench":
        from .ifbench_registry import INSTRUCTION_DICT
    elif suite == "rlvr":
        from .if_functions import IF_FUNCTIONS_MAP as INSTRUCTION_DICT
    else:
        raise ValueError(f"unknown instruction suite {suite!r}; known: {SUITES}")
    return INSTRUCTION_DICT


def suite_of(instruction_id: str) -> str | None:
    """The suite that defines ``instruction_id`` (IFEvalG first, then IFBench, then RLVR func_name)."""
    for suite in SUITES:
        if instruction_id in registry(suite):
            return suite
    return None


def check(text: str, instruction_id: str, kwargs: Mapping[str, Any] | None = None,
          suite: str | None = None, prompt: str | None = None) -> bool:
    suite = suite or suite_of(instruction_id)
    if suite is None:
        raise ValueError(f"unknown instruction id {instruction_id!r}")
    kw = {k: v for k, v in (kwargs or {}).items() if v is not None}
    if not text or not text.strip():
        return False
    if suite == "rlvr":
        return bool(registry("rlvr")[instruction_id](text, **kw))
    cls = registry(suite)[instruction_id]
    # build_description draws random values for missing kwargs; seed from the spec so a task with
    # incomplete kwargs is at least checked the same way on every call (and restore the state).
    state = random.getstate()
    random.seed(hashlib.sha256(json.dumps([instruction_id, kw], sort_keys=True, default=str)
                               .encode()).digest()[:8])
    try:
        inst = cls(instruction_id)
        inst.build_description(**kw)
        args = inst.get_instruction_args()
        if args and "prompt" in args and prompt is not None:
            inst.build_description(prompt=prompt)
    finally:
        random.setstate(state)
    return bool(inst.check_following(text))
