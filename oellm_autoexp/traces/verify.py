"""Verification of teacher / student samples with the RL verifiers (oellm_autoexp/rl/rewards):
math answers, sandboxed unit tests, IF constraints, QA / answer checks. Agentic samples are
verified inside the episode (agentic.py) because their verifier needs the live workspace.

``correct`` is ``reward >= threshold`` (1.0 for all-or-nothing verifiers; IF ``mode: mean``
tasks and partial code credit can lower it per item: ``verifier.correct_threshold``).
Unverifiable items (``verifier`` null: chat) get ``correct = None``; the selection stage
treats a finished, closed-reasoning sample of such an item as acceptable.
"""

from __future__ import annotations

import asyncio
from typing import Any, Mapping

from oellm_autoexp.rl.rewards import compute_reward

from .convert import split_inline_reasoning

_SANDBOX_SEM: asyncio.Semaphore | None = None


def _needs_sandbox(spec: Mapping) -> bool:
    if spec.get("type") == "composite":
        return any(_needs_sandbox(p) for p in spec["parts"])
    return spec.get("type") in ("code", "command")


async def verify_sample(verifier: Mapping[str, Any] | None, content: str, reasoning: str | None,
                        finish_reason: str, sandbox_config: Mapping | None = None,
                        max_parallel_sandbox: int = 16) -> dict:
    """{"reward", "correct", "info"} for one single-turn sample."""
    if not verifier:
        _r, visible, closed = (reasoning or "", content, True) if reasoning is not None else \
            split_inline_reasoning(content)
        ok = finish_reason == "stop" and closed and bool(visible.strip())
        return {"reward": None, "correct": None, "acceptable": ok, "info": {}}
    if reasoning is not None:
        visible, closed = split_inline_reasoning(content)[1], True
    else:
        _r, visible, closed = split_inline_reasoning(content)
    sandbox = None
    global _SANDBOX_SEM
    if _needs_sandbox(verifier):
        from oellm_autoexp.rl.sandbox import shared_sandbox

        sandbox = shared_sandbox(dict(sandbox_config or {}))
        if _SANDBOX_SEM is None:
            _SANDBOX_SEM = asyncio.Semaphore(max_parallel_sandbox)
    try:
        if sandbox is not None:
            async with _SANDBOX_SEM:
                reward, info = await compute_reward(verifier, visible=visible, finish_reason=finish_reason,
                                                    think_closed=closed, sandbox=sandbox)
        else:
            reward, info = await compute_reward(verifier, visible=visible, finish_reason=finish_reason,
                                                think_closed=closed)
    except Exception as exc:  # a broken verifier / sandbox must not stop generation
        return {"reward": 0.0, "correct": False, "acceptable": False,
                "info": {"verifier_error": repr(exc)[:500]}}
    thr = float(verifier.get("correct_threshold", 1.0))
    reward = float(reward)
    info = {k: v for k, v in (info or {}).items() if k != "stderr"}
    return {"reward": reward, "correct": reward >= thr - 1e-9, "acceptable": reward >= thr - 1e-9,
            "info": info}
