"""Tool-call parsing and the multi-turn episode runner.

Loop: generate -> parse ``<tool_call>`` JSON from the visible part (after ``</think>``) ->
execute tools -> append one ``tool`` turn per result, wrapped in ``<tool_response>`` (our
template, see chat.py; ``tool_role="user"`` merges them into one user turn, Qwen layout)
-> generate ... until
the model answers without a tool call, ``max_turns``, the context/generation budget, a
truncated generation (``finish_reason == "length"``) or a fatal tool error.

Collection deadline (Megatron-RL async-lite, ``--rl-collection-deadline-frac``): a generation cut
by the deadline returns ``finish_reason == "deadline"``; a deadline reached between turns stops the
episode before the next turn (``interface.deadline_passed()``). Either way the runner returns at
once with ``stop_reason == "deadline"`` and an :class:`EpisodeResumeState` (conversation so far,
completed turns with their token ids / logprobs / policy epochs, the cut turn's partial response,
the turn index and the token budgets); ``run(..., resume=state)`` continues the episode in a later
collection exactly where it stopped. ``ignore_deadline=True`` marks every request as exempt instead.

Malformed calls are not fatal: each becomes an error inside ``<tool_response>`` so the model
can recover (and the reward can penalise it).

Token trajectories (how Megatron-RL consumes multi-turn rollouts, ``rl_utils``):
every turn is its own training row. ``TokenRollout.trajectory[k]`` is the full token list
the engine saw for turn k (prompt incl. history + that turn's generation),
``generation_mask[k][i] = i >= prompt_length_k`` and ``logprobs[k]`` holds one logprob per
generated token of turn k (aligned to the first generated position). Each row gets the
episode's reward; ``policy_epoch[k]`` / ``kv_cache_epoch[k]`` / ``num_evictions[k]`` are per
turn. Tool responses and chat templates are never in the mask because they are part of the
next turn's prompt. :func:`rollout_fields` builds exactly this (``mode="per_turn"``).

``mode="merged"`` instead emits ONE row (the final turn's tokens) with the mask True on
every turn's generated span and logprobs covering the positions from the first generated
token to the end (0.0 at masked positions, which the loss ignores). It trains each token
once instead of re-encoding the history every turn, but requires (a) the backend to render
history append-only (turn k+1's prompt starts with turn k's tokens; checked, else falls
back to per_turn) and (b) ``tokenizer.eod`` not to be the turn-end token, since Megatron
asserts at most one eod among generated tokens per row (pass ``eod_token_id`` to check).
"""

from __future__ import annotations

import ast
import dataclasses
import json
import logging
import math
import re
import uuid
from typing import Any, Callable, Sequence

from .chat import render_tool_responses, split_thinking, wrap_tool_response
from .tools import ToolContext, ToolResult, ToolSet

logger = logging.getLogger(__name__)

_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


# --------------------------------------------------------------------------- parsing


@dataclasses.dataclass
class ToolCall:
    name: str | None
    arguments: dict | None
    raw: str
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


def _loads_lenient(s: str) -> Any:
    s = s.strip()
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1)
    try:
        return json.loads(s)
    except json.JSONDecodeError as first:
        fixed = re.sub(r",\s*([}\]])", r"\1", s)  # trailing commas
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            pass
        if len(s) <= 20000:  # python-literal style dicts: single quotes, True/None
            try:
                value = ast.literal_eval(s)
                if isinstance(value, dict):
                    return value
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                pass
        raise ValueError(f"invalid JSON in tool call: {first.msg} at position {first.pos}")


def parse_one_call(raw: str) -> ToolCall:
    try:
        obj = _loads_lenient(raw)
    except ValueError as exc:
        return ToolCall(None, None, raw, str(exc))
    if not isinstance(obj, dict):
        return ToolCall(None, None, raw, 'tool call must be a JSON object {"name": ..., "arguments": {...}}')
    name = obj.get("name")
    if not isinstance(name, str) or not name.strip():
        return ToolCall(None, None, raw, 'tool call is missing "name"')
    args = obj.get("arguments", {})
    if isinstance(args, str):
        try:
            args = _loads_lenient(args) if args.strip() else {}
        except ValueError as exc:
            return ToolCall(name, None, raw, f'"arguments" is not valid JSON: {exc}')
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return ToolCall(name, None, raw, '"arguments" must be a JSON object')
    return ToolCall(name.strip(), args, raw)


def parse_tool_calls(text: str, max_calls: int = 8) -> tuple[list[ToolCall], str, bool]:
    """Return (calls, visible_text, think_closed). Calls inside <think> are ignored."""
    _thinking, visible, closed = split_thinking(text)
    calls = [parse_one_call(m.group(1)) for m in _CALL_RE.finditer(visible)]
    tail = _CALL_RE.sub("", visible)
    if "<tool_call>" in tail:
        calls.append(ToolCall(None, None, tail[tail.index("<tool_call>"):],
                              "unterminated <tool_call> (missing </tool_call>)"))
    if len(calls) > max_calls:
        extra = calls[max_calls:]
        calls = calls[:max_calls]
        for c in extra:
            calls.append(ToolCall(c.name, None, c.raw,
                                  f"too many tool calls in one turn (max {max_calls})"))
    return calls, visible, closed


def final_answer_text(visible: str) -> str:
    """Visible text with tool-call blocks removed."""
    return _CALL_RE.sub("", visible).strip()


# --------------------------------------------------------------------------- runner


@dataclasses.dataclass
class EpisodeConfig:
    max_turns: int = 16
    max_context_tokens: int = 32768  # must be <= trainer seq_length
    max_tokens_per_turn: int = 8192
    max_episode_gen_tokens: int | None = None
    min_turn_tokens: int = 64
    max_calls_per_turn: int = 8
    max_tool_output_chars: int = 8000
    chars_per_token_estimate: float = 2.5  # conservative when no tokenizer is given
    template_overhead_tokens: int = 16
    tool_role: str = "tool"  # our template: one "tool" turn per result; "user" = one merged turn
    rollout_mode: str = "per_turn"  # per_turn | merged
    eod_token_id: int | None = None

    @classmethod
    def from_dict(cls, data: dict | None) -> "EpisodeConfig":
        data = dict(data or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown episode config keys: {sorted(unknown)}")
        return cls(**data)


@dataclasses.dataclass
class TurnRecord:
    text: str
    calls: list[ToolCall]
    results: list[ToolResult]
    finish_reason: str


@dataclasses.dataclass
class EpisodeResumeState:
    """Where a deadline-cut episode stopped (picklable: it goes into the RL checkpoint state).

    ``conversation`` is the prompt of turn ``turn_idx``; ``partial`` that turn's cut response
    (continued with ``resume_from``) or None when the cut came between turns."""

    conversation: list[Any]
    responses: list[Any]
    turns: list[TurnRecord]
    turn_idx: int
    partial: Any
    used_tokens: int | None
    pending_tokens: int
    gen_total: int
    episode_key: str
    visible: str = ""
    think_closed: bool = True
    appended: bool = False


@dataclasses.dataclass
class EpisodeTrace:
    responses: list[Any]
    conversation: list[Any]
    turns: list[TurnRecord]
    stop_reason: str
    final_text: str  # visible text of the last generation (tool calls removed)
    think_closed: bool = True
    resume_state: EpisodeResumeState | None = None  # set when stop_reason == "deadline"

    @property
    def n_tool_calls(self) -> int:
        return sum(len(t.calls) for t in self.turns)

    @property
    def n_invalid_calls(self) -> int:
        n = 0
        for t in self.turns:
            for i, c in enumerate(t.calls):
                unknown = i < len(t.results) and t.results[i].content.startswith(
                    "Error: unknown tool")
                n += int(not c.ok or unknown)
        return n

    @property
    def n_tool_errors(self) -> int:
        return sum(1 for t in self.turns for r in t.results if r.is_error)


def _with_max_tokens(gen_args: Any, n: int) -> Any:
    if gen_args is None:
        return {"max_tokens": n}
    if isinstance(gen_args, dict):
        cur = gen_args.get("max_tokens")
        return {**gen_args, "max_tokens": n if cur is None else min(cur, n)}
    cur = getattr(gen_args, "max_tokens", None)
    n = n if cur is None else min(cur, n)
    if hasattr(gen_args, "model_copy"):
        return gen_args.model_copy(update={"max_tokens": n})
    return dataclasses.replace(gen_args, max_tokens=n)


def _message(proto: Any, role: str, content: str) -> Any:
    """New message of the same type as the interface uses (LLMChatMessage or dict)."""
    if isinstance(proto, dict):
        return {"role": role, "content": content}
    return type(proto)(role=role, content=content)


class EpisodeRunner:
    def __init__(self, config: EpisodeConfig | dict | None = None,
                 count_tokens: Callable[[str], int] | None = None):
        self.config = config if isinstance(config, EpisodeConfig) else EpisodeConfig.from_dict(config)
        self.count_tokens = count_tokens

    def _estimate(self, text: str) -> int:
        if self.count_tokens is not None:
            return self.count_tokens(text) + self.config.template_overhead_tokens
        return math.ceil(len(text) / self.config.chars_per_token_estimate) + \
            self.config.template_overhead_tokens

    async def execute_calls(self, calls: Sequence[ToolCall], toolset: ToolSet,
                            ctx: ToolContext) -> list[ToolResult]:
        results = []
        for call in calls:
            if ctx.fatal:
                results.append(ToolResult(f"Error: episode terminated: {ctx.fatal}", True))
            elif not call.ok:
                ctx.call_log.append({"name": call.name, "arguments": None, "error": call.error})
                results.append(ToolResult(f"Error: {call.error}", True))
            else:
                results.append(await toolset.call(call.name, call.arguments, ctx))
        return results

    async def run(
        self,
        interface: Any,
        messages: Sequence[Any] | str,
        toolset: ToolSet,
        ctx: ToolContext,
        generation_args: Any = None,
        *,
        resume: EpisodeResumeState | None = None,
        ignore_deadline: bool = False,
    ) -> EpisodeTrace:
        """Run (or, with ``resume``, continue) one episode. See the module docstring."""
        cfg = self.config
        ctx.max_output_chars = cfg.max_tool_output_chars
        if resume is None:
            conversation: list[Any] = list(messages) if not isinstance(messages, str) else messages
            responses: list[Any] = []
            turns: list[TurnRecord] = []
            used_tokens = None  # exact length of the last engine sequence
            pending_tokens = 0  # estimate of what we appended since
            gen_total = 0
            visible, closed = "", True
            appended = False  # last response already in `conversation` (followed by tool turn)
            episode_key = uuid.uuid4().hex
            start, partial = 0, None
        else:
            conversation = list(resume.conversation)
            responses, turns = list(resume.responses), list(resume.turns)
            used_tokens, pending_tokens = resume.used_tokens, resume.pending_tokens
            gen_total = resume.gen_total
            visible, closed, appended = resume.visible, resume.think_closed, resume.appended
            episode_key = resume.episode_key
            start, partial = resume.turn_idx, resume.partial
        stop = "max_turns"
        deadline_passed = None if ignore_deadline else getattr(interface, "deadline_passed", None)

        def cut(turn_idx: int, cut_response: Any = None) -> EpisodeTrace:
            state = EpisodeResumeState(
                conversation=list(conversation), responses=list(responses), turns=list(turns),
                turn_idx=turn_idx, partial=cut_response, used_tokens=used_tokens,
                pending_tokens=pending_tokens, gen_total=gen_total, episode_key=episode_key,
                visible=visible, think_closed=closed, appended=appended)
            shown = responses + ([cut_response] if cut_response is not None else [])
            return EpisodeTrace(responses=shown, conversation=list(conversation), turns=list(turns),
                                stop_reason="deadline", final_text="", think_closed=closed,
                                resume_state=state)

        for turn_idx in range(start, cfg.max_turns):
            if (partial is None and responses and callable(deadline_passed)
                    and deadline_passed()):
                return cut(turn_idx)  # deadline between turns: stop before the next one
            if used_tokens is None:
                text = conversation if isinstance(conversation, str) else "".join(
                    (m["content"] if isinstance(m, dict) else m.content) for m in conversation)
                context = self._estimate(text)
            else:
                context = used_tokens + pending_tokens
            budget = min(cfg.max_tokens_per_turn, cfg.max_context_tokens - context)
            if cfg.max_episode_gen_tokens is not None:
                budget = min(budget, cfg.max_episode_gen_tokens - gen_total)
            if budget < cfg.min_turn_tokens:
                if responses:
                    stop = "context"
                    break
                # First turn: the estimate is conservative and Megatron needs >= 1 turn;
                # the engine enforces the real context limit.
                budget = cfg.min_turn_tokens

            request = interface.prepare_request(conversation, _with_max_tokens(generation_args, budget))
            if hasattr(request, "affinity_key"):
                # all turns on one engine: each turn re-sends the history, its prefix cache hits
                request.affinity_key = episode_key
            if ignore_deadline and hasattr(request, "ignore_deadline"):
                request.ignore_deadline = True
            if partial is not None:  # continue the turn the deadline cut
                request.resume_from = partial
                partial = None
            conversation = list(request.prompt)
            response = await interface.agenerate(request)
            if getattr(response, "finish_reason", None) == "deadline":
                return cut(turn_idx, response)
            responses.append(response)
            appended = False
            text = response.response.content if hasattr(response, "response") else response["text"]
            if getattr(response, "token_ids", None) is not None:
                used_tokens = len(response.token_ids)
                gen_total += len(response.token_ids) - (response.prompt_length or 0)
            else:
                used_tokens = context + self._estimate(text)
                gen_total += self._estimate(text)
            pending_tokens = 0

            calls, visible, closed = parse_tool_calls(text, cfg.max_calls_per_turn)
            finish = getattr(response, "finish_reason", "stop")
            if finish == "length":
                turns.append(TurnRecord(text, calls, [], finish))
                stop = "length"
                break
            if not calls:
                turns.append(TurnRecord(text, [], [], finish))
                stop = "answer"
                break
            if turn_idx + 1 >= cfg.max_turns:
                turns.append(TurnRecord(text, calls, [], finish))
                stop = "max_turns"
                break

            results = await self.execute_calls(calls, toolset, ctx)
            turns.append(TurnRecord(text, calls, results, finish))
            if cfg.tool_role == "tool":
                observations = [wrap_tool_response(r.content) for r in results]
            else:
                observations = [render_tool_responses([r.content for r in results])]
            conversation = conversation + [response.response] + [
                _message(response.response, cfg.tool_role, obs) for obs in observations
            ]
            appended = True
            pending_tokens = sum(self._estimate(obs) for obs in observations)
            if ctx.fatal:
                stop = "fatal"
                break

        final_conv = conversation + ([responses[-1].response] if responses and not appended
                                     else [])
        return EpisodeTrace(
            responses=responses,
            conversation=final_conv,
            turns=turns,
            stop_reason=stop,
            final_text=final_answer_text(visible),
            think_closed=closed,
        )


# --------------------------------------------------------------------------- rollouts


class PrefixMismatch(ValueError):
    pass


def _gen_logprobs(resp: Any) -> list[float] | None:
    lp = resp.logprobs
    if lp is None:
        return None
    n_gen = len(resp.token_ids) - resp.prompt_length
    if len(lp) == n_gen:
        return list(lp)
    if len(lp) == len(resp.token_ids):  # backend returned prompt logprobs too
        return list(lp[resp.prompt_length:])
    raise ValueError(f"logprobs length {len(lp)} != generated tokens {n_gen}")


def rollout_fields(responses: Sequence[Any], mode: str = "per_turn",
                   eod_token_id: int | None = None) -> dict:
    """TokenRollout fields (trajectory, generation_mask, logprobs, policy_epoch,
    kv_cache_epoch, num_evictions) for one episode. See module docstring."""
    for r in responses:
        if r.token_ids is None or r.prompt_length is None:
            raise ValueError("inference interface must return token_ids and prompt_length")
        if not 0 <= r.prompt_length <= len(r.token_ids):
            raise ValueError("prompt_length out of range")
    if mode == "merged" and len(responses) > 1:
        try:
            return _merged_fields(responses, eod_token_id)
        except PrefixMismatch as exc:
            logger.warning("merged rollout not possible (%s); using per_turn rows", exc)
    elif mode not in ("per_turn", "merged"):
        raise ValueError(f"unknown rollout mode {mode!r}")
    logprobs = [_gen_logprobs(r) for r in responses]
    return dict(
        trajectory=[list(r.token_ids) for r in responses],
        generation_mask=[[i >= r.prompt_length for i in range(len(r.token_ids))]
                         for r in responses],
        logprobs=None if any(lp is None for lp in logprobs) else logprobs,
        policy_epoch=[list(r.policy_epoch) for r in responses],
        kv_cache_epoch=[list(r.kv_cache_epoch) for r in responses],
        num_evictions=[r.num_evictions for r in responses],
        # routing replay rows per turn (positions index that turn's token_ids)
        routed_experts=_routed_experts(responses),
    )


def _routed_experts(responses: Sequence[Any]) -> list | None:
    rows = [getattr(r, "routed_experts", None) for r in responses]
    return rows if any(x is not None for x in rows) else None


def _merged_fields(responses: Sequence[Any], eod_token_id: int | None) -> dict:
    final = list(responses[-1].token_ids)
    for prev, cur in zip(responses, responses[1:]):
        n = len(prev.token_ids)
        if cur.prompt_length < n or list(cur.token_ids[:n]) != list(prev.token_ids):
            raise PrefixMismatch("turn prompt does not extend the previous turn's tokens")
    mask = [False] * len(final)
    first = responses[0].prompt_length
    lps: list[float] | None = [0.0] * (len(final) - first)
    for r in responses:
        lp = _gen_logprobs(r)
        for j, pos in enumerate(range(r.prompt_length, len(r.token_ids))):
            mask[pos] = True
            if lp is None:
                lps = None
            elif lps is not None:
                lps[pos - first] = lp[j]
    if eod_token_id is not None and sum(
        1 for t, m in zip(final, mask) if m and t == eod_token_id
    ) > 1:
        raise PrefixMismatch("more than one eod among generated tokens")
    return dict(
        trajectory=[final],
        generation_mask=[mask],
        logprobs=None if lps is None else [lps],
        policy_epoch=[[e for r in responses for e in r.policy_epoch]],
        kv_cache_epoch=[[e for r in responses for e in r.kv_cache_epoch]],
        num_evictions=[sum(r.num_evictions for r in responses)],
    )
