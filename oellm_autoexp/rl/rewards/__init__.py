"""Reward dispatch: ``await compute_reward(verifier_spec, ...) -> (reward, info)``.

Verifier types: math, code, ifeval, qa, answer, fs_state, command, calls, composite, and the
test-only ``hash_coin``. See the submodules for each spec. Rewards are in [0, 1] before agent-level
penalties.
"""

from __future__ import annotations

import hashlib
import inspect
from typing import Any, Mapping

from .code_tests import code_reward
from .instruction import if_reward
from .math_verifier import answers_equivalent, extract_answer, math_reward
from .qa import exact_match, qa_reward, token_f1
from .tooluse import calls_reward, command_reward, fs_state_reward


def answer_reward(visible: str, spec: Mapping[str, Any]) -> float:
    """Final-answer check for tool tasks: {"exact": [...]} | {"f1": [...]} | {"math": "..."}
    | {"contains": [...]}; ``extract`` picks <answer>/boxed/last line first."""
    from .qa import extract_short_answer

    if "math" in spec:
        pred = extract_answer(visible)
        return float(pred is not None and answers_equivalent(pred, str(spec["math"])))
    pred = extract_short_answer(visible) if spec.get("extract", True) else visible
    if "exact" in spec:
        return exact_match(pred, spec["exact"])
    if "f1" in spec:
        return token_f1(pred, spec["f1"])
    if "contains" in spec:
        low = visible.lower()
        return float(all(s.lower() in low for s in spec["contains"]))
    raise ValueError(f"answer verifier needs exact/f1/math/contains: {dict(spec)}")


def hash_coin_reward(visible: str, rate: float) -> float:
    """TEST ONLY (never train on it): a deterministic pseudo-random 0/1 reward with success rate
    ``rate``, from a hash of the response. It gives an untrained model mixed, all-failed and
    all-solved groups, so the GPU smoke test exercises dynamic sampling / NGU resampling /
    variable group sizes (scripts/posttrain/gpu_tests/run_gpu_tests.sh, RL mode ngu)."""
    h = int.from_bytes(hashlib.sha256(visible.encode("utf-8", "replace")).digest()[:8], "big")
    return float(h / 2**64 < rate)


def verifier_feedback(spec: Mapping[str, Any], reward: float, info: Mapping[str, Any], *,
                      visible: str, finish_reason: str, think_closed: bool) -> str:
    """A short, ground-truth-free description of why a check failed (RLTL;DR insight input):
    the verifier's own error output where it has one, otherwise what the response lacked."""
    if reward >= 1.0:
        return ""
    if info.get("infra_error"):
        return ""
    if finish_reason == "length":
        return "The response was cut off (length limit) before giving a final answer."
    if not think_closed:
        return "The reasoning (<think>) was never closed, so no final answer was given."
    kind = spec.get("type")
    if kind == "math" or (kind == "answer" and "math" in spec):
        pred = extract_answer(visible)
        if pred is None:
            return "No final answer was given in \\boxed{}."
        return f"The final answer {pred[:200]} is wrong."
    if kind == "code":
        if info.get("error"):
            return f"Code check failed: {info['error']}."
        if info.get("timed_out"):
            return "The program timed out."
        if "passed" in info and "total" in info:
            return f"The program passed {info['passed']} of {info['total']} test cases."
        err = (info.get("stderr") or "").strip()
        return ("The tests failed with:\n" + err[-1500:]) if err else "The tests failed."
    if kind == "command":
        out = ((info.get("stderr") or "") + "\n" + (info.get("stdout") or "")).strip()
        return ("The check command failed:\n" + out[-1500:]) if out else "The check command failed."
    if kind == "fs_state":
        failed = [k for k, v in info.items() if v is False]
        return ("These workspace checks failed: " + ", ".join(failed[:20])) if failed else \
            "The workspace is not in the required end state."
    if kind == "composite":
        parts = [v.get("feedback") for v in info.values() if isinstance(v, Mapping) and v.get("feedback")]
        return " ".join(parts) if parts else "Some checks failed."
    if kind in ("qa", "answer"):
        return "The final answer is wrong."
    if kind == "ifeval":
        return "The response does not satisfy all instructions."
    if kind == "calls":
        return "The tool calls or the final answer do not match what the task required."
    return "The check failed."


async def compute_reward(
    spec: Mapping[str, Any],
    *,
    visible: str,
    finish_reason: str = "stop",
    think_closed: bool = True,
    workspace=None,
    sandbox=None,
    call_log=None,
    mock_state=None,
) -> tuple[float, dict]:
    reward, info = await _compute_reward(
        spec, visible=visible, finish_reason=finish_reason, think_closed=think_closed,
        workspace=workspace, sandbox=sandbox, call_log=call_log, mock_state=mock_state)
    if reward < 1.0 and "feedback" not in info:
        info = {**info, "feedback": verifier_feedback(spec, reward, info, visible=visible,
                                                      finish_reason=finish_reason,
                                                      think_closed=think_closed)}
    return reward, info


async def _compute_reward(
    spec: Mapping[str, Any],
    *,
    visible: str,
    finish_reason: str = "stop",
    think_closed: bool = True,
    workspace=None,
    sandbox=None,
    call_log=None,
    mock_state=None,
) -> tuple[float, dict]:
    kind = spec["type"]
    if kind == "composite":
        total, weight_sum, info = 0.0, 0.0, {}
        for i, part in enumerate(spec["parts"]):
            w = float(part.get("weight", 1.0))
            r, sub = await compute_reward(
                part, visible=visible, finish_reason=finish_reason, think_closed=think_closed,
                workspace=workspace, sandbox=sandbox, call_log=call_log, mock_state=mock_state)
            info[f"{i}:{part['type']}"] = {"reward": r, **sub}
            if spec.get("require_all") and r < 1.0:
                return 0.0, info
            total += w * r
            weight_sum += w
        return (total / weight_sum if weight_sum else 0.0), info
    if kind == "math":
        return math_reward(visible, str(spec["answer"]), finish_reason, think_closed,
                           spec.get("format_reward", 0.0)), {}
    if kind == "ifeval":
        if finish_reason == "length" or not think_closed:
            return 0.0, {"truncated": True}
        return if_reward(visible, spec["constraints"], spec.get("mode", "all")), {}
    if kind == "qa":
        if finish_reason == "length" or not think_closed:
            return 0.0, {"truncated": True}
        return qa_reward(visible, spec.get("answers"), metric=spec.get("metric", "f1"),
                         abstain_correct=spec.get("abstain_correct", 1.0),
                         false_abstain=spec.get("false_abstain", 0.0),
                         hallucination=spec.get("hallucination", 0.0)), {}
    if kind == "answer":
        if finish_reason == "length" or not think_closed:
            return 0.0, {"truncated": True}
        return answer_reward(visible, spec), {}
    if kind == "code":
        if sandbox is None:
            raise ValueError("code verifier needs a sandbox")
        if finish_reason == "length" or not think_closed:
            return 0.0, {"truncated": True}
        return await code_reward(visible, spec, sandbox)
    if kind == "fs_state":
        if workspace is None:
            raise ValueError("fs_state verifier needs the episode workspace")
        return fs_state_reward(workspace, spec)
    if kind == "command":
        if workspace is None or sandbox is None:
            raise ValueError("command verifier needs workspace and sandbox")
        return await command_reward(workspace, sandbox, spec)
    if kind == "calls":
        return calls_reward(call_log or [], spec, mock_state)
    if kind == "hash_coin":
        return hash_coin_reward(visible, float(spec.get("rate", 0.5))), {"test_only": True}
    if kind in VERIFIERS:
        if finish_reason == "length" or not think_closed:
            return 0.0, {"truncated": True}
        res = VERIFIERS[kind](visible, spec)
        return (await res) if inspect.isawaitable(res) else res  # async verifiers (rubric_judge)
    raise ValueError(f"unknown verifier type {kind!r}")


# Final-answer verifiers registered by environment modules: ``fn(visible, spec) -> (reward,
# info)``; truncated / unclosed-think responses score 0 before the call. A verifier may put
# its own ground-truth-free ``feedback`` into ``info``.
VERIFIERS: dict = {}


def register_verifier(name: str, fn) -> None:
    VERIFIERS[name] = fn


from . import env_answers as _env_answers  # noqa: E402  (short_answer, numeric)

_env_answers.register(register_verifier)

from oellm_autoexp.judges import reward as _judge_reward  # noqa: E402  (rubric_judge, remote LLM judge)

_judge_reward.register(register_verifier)

__all__ = ["register_verifier", "VERIFIERS", "compute_reward", "math_reward", "if_reward",
           "qa_reward", "code_reward", "fs_state_reward", "command_reward", "calls_reward", "answer_reward"]
