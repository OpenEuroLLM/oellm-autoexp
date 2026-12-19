"""Questioning the user's intent INSIDE tool sessions (mt_noise_intent.md §3.2; generator ``IntentSessionGenerator``,
task ``sess_intent``).

A designed stateful API domain (``apidomain``: api.py / check.py / system prompt / scenario / reference plan) of one
of three intent kinds (``apidomain.KIND_DESC``):

* ``confirm_destructive`` -- an irreversible action where a mistake is costly: the assistant must look things up,
  state what will happen and get the user's confirmation BEFORE the first state-changing call;
* ``constraint_conflict`` -- the request breaks a constraint the user stated: the assistant must point it out and
  let the user choose BEFORE acting;
* ``clear_action`` (calibration) -- a clear, reversible request: the assistant must act WITHOUT a clarifying round
  trip (an unnecessary "are you sure?" is over-asking).

The simulated user answers from the scenario; the design's ``check()`` verifies the final state. On top, a process
check on the finished conversation (:func:`process_check`): the position of the first state-changing call
(``read_only`` false) relative to the first assistant question that the user answered. Drops: ``missed_intent``
(acted before asking on confirm / conflict kinds), ``over_ask`` (asked before acting on a clear action),
``no_action`` when nothing was changed although the check passed (refusal-like). The item's facet ``scenario`` is
replaced by the intent kind (hash of the item id, ``kinds`` weights), so the facet items stay those of the family.
"""

from __future__ import annotations

import random
from typing import Mapping, Sequence

from oellm_autoexp.traces.schema import stable_hash

from . import apidomain
from .common import drop_record, usage_tool_format

GEN = "sess_intent"
KINDS = {"confirm_destructive": 0.4, "constraint_conflict": 0.25, "clear_action": 0.35}
ASK_FIRST = ("confirm_destructive", "constraint_conflict")


def kind_of(item: Mapping, weights: Mapping[str, float] | None = None) -> str:
    w = {k: float(v) for k, v in (weights or KINDS).items() if float(v) > 0}
    keys = sorted(w)
    x = random.Random(stable_hash(item["id"], "intent_kind")).random() * sum(w.values())
    for k in keys:
        x -= w[k]
        if x < 0:
            return k
    return keys[-1]


def process_check(conv: Sequence[Mapping], tools: Sequence[Mapping], kind: str) -> tuple[list[str], dict]:
    """(drop reasons, stats): where the first state-changing call happens vs the first answered question."""
    from .ifturns import _calls, _visible

    writes = {t["name"] for t in tools if not t.get("read_only")}
    first_write = None
    asked_at = None
    for i, m in enumerate(conv):
        if m.get("role") != "assistant":
            continue
        calls = _calls(m.get("content") or "")
        if any(c["name"] in writes for c in calls) and first_write is None:
            first_write = i
        if not calls and asked_at is None and "?" in _visible(m.get("content") or "") and \
                any(x.get("role") == "user" for x in conv[i + 1:]):
            asked_at = i
    st = {"first_write": first_write, "asked_at": asked_at,
          "asked_before_acting": asked_at is not None and (first_write is None or asked_at < first_write)}
    probs: list[str] = []
    if kind in ASK_FIRST and first_write is not None and not st["asked_before_acting"]:
        probs.append("missed_intent")
    if kind == "clear_action" and st["asked_before_acting"]:
        probs.append("over_ask")
    if kind == "clear_action" and first_write is None:
        probs.append("no_action")
    return probs, st


async def run_item(item: Mapping, ctx, cfg) -> dict:
    kind = kind_of(item, getattr(cfg, "kinds", None))
    it = {**item, "facets": {**(item.get("facets") or {}), "scenario": kind}}
    d, why, info, u = await apidomain.design_validated(it, ctx, cfg, kind=kind)
    if d is None:
        return drop_record(GEN, it, [why], usage_tool_format(u), validation=info, intent_kind=kind)
    rec = await apidomain.converse_api(d, it, ctx, cfg, gen=GEN, design_usage=usage_tool_format(u),
                                       extra_meta={"validation": info, "intent_kind": kind})
    if rec.get("conversation"):
        probs, st = process_check(rec["conversation"], d.tools, kind)
        rec.setdefault("meta", {})["intent_process"] = st
        if probs and rec.get("keep"):
            rec["keep"] = False
            rec["drop_reasons"] = list(rec.get("drop_reasons") or []) + probs
    return rec


__all__ = ["run_item", "process_check", "kind_of", "KINDS", "GEN"]
