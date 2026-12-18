"""Student rollouts with a teacher takeover at the first error (docs/nucleus_hybrid_posttraining/student_takeover.md).

Offline teacher traces only cover states the teacher reaches. Here our latest checkpoint (the *student*) drives a
tool session or a multi-turn chat; at its first program-detected error the teacher continues from that exact
state, with the student's turns (up to and including the wrong one) in the context. Text level, so it works across
tokenizers. The generators (configs, ``@register``) are in :mod:`oellm_autoexp.synthgen.generators.takeover`; this
module holds the plumbing:

* :class:`StudentClient` -- ``chat()`` for our model behind our vLLM fork without tool / reasoning parsers: the
  request carries our format (the <tools> block inline in the system turn, earlier student turns as the exact text
  the student wrote), the reply's tool calls stay inline in the content (invalid ones too), so the episode runner
  executes / rejects them exactly as the student wrote them.
* :class:`RoutingClient` -- the ``client`` a session family sees (``ctx.teacher.client``). Pass 1: every assistant
  request goes to the student (recorded). Pass 2: the first ``n_prefix`` requests are replayed from pass 1, the rest
  go to the teacher with a hidden note (not in the row) and the student's invalid calls shown as calls.
* :class:`CachingClient` / :class:`TeacherView` -- design / user-simulator requests are memoized per item, so pass 2
  rebuilds the same task and the same user turns without new requests or cost.
* :func:`session_errors` -- the detectors of a pass-1 tool record (per assistant step).
* :func:`row_messages` -- the final conversation as anneal row messages; student turns get ``"train": false``.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import random
import re
from typing import Any, Mapping, Sequence

from oellm_autoexp.traces.client import ChatResult, Choice
from oellm_autoexp.traces.schema import stable_hash

# ------------------------------------------------------------------------------------------------ teacher note

# appended to the teacher's system turn after the takeover (never in the row); the teacher must notice and fix the
# student's mistake as if it were its own
SESSION_NOTE = (
    "(Note for you only, not part of the conversation: the earlier assistant turns above can contain mistakes -- "
    "invalid or wrong tool calls, wrong assumptions, wrong intermediate results, a wrong final answer. Continue as "
    "the assistant from exactly this point. Read the latest tool output and check the earlier work before you rely "
    "on it; fix what is wrong and finish the user's request. Write as if all earlier assistant turns were your own: "
    "never mention another assistant, a takeover or this note.)")
CHAT_NOTE = (
    "(Note for you only, not part of the conversation: an earlier assistant reply in this conversation did not follow "
    "all of the user's instructions. From now on follow every instruction the user has given so far; if the user "
    "asks for a revision, fix everything that was wrong. Write as if the earlier replies were your own: never "
    "mention another assistant or this note.)")
# bridge: the next user turn of a conversation, in its language (aux teacher, no-think)
FOLLOWUP_PROMPT = (
    "Here is a conversation between a user and an AI assistant:\n\n{conversation}\n\nWrite the user's next "
    "message: one natural follow-up (a question about the answer, a request for more detail, an example or a "
    "related case). Language: {lang} (write ONLY in {lang}). Output only the message, without quotes or "
    "explanations.")
# [optional] the cross-family judge locates the first bad assistant turn of a rollout the programs found clean
JUDGE_PROMPT = (
    "You check an AI assistant's replies in a conversation. The messages are numbered.\n\n{conversation}\n\n"
    "Find the FIRST assistant message that is clearly wrong: a factual or logical error, an ignored or broken "
    "instruction of the user, an answer in the wrong language, or a reply that does not address the request. "
    "Minor style issues do not count. Answer with JSON only: {{\"first_bad\": <message number or null>, "
    "\"why\": \"<short reason>\"}}")
_LEAK = re.compile(r"\b(?:weaker|another|other|previous|earlier|junior|different|first) (?:assistant|model|agent)\b|"
                   r"\bthe note\b|\bthis note\b|not part of the conversation|\btakeover\b|\btook over\b", re.I)


def leak_problems(text: str) -> list[str]:
    """The hidden note leaked into a teacher turn (reasoning or answer)."""
    return ["note_leak"] if _LEAK.search(text or "") else []


# ------------------------------------------------------------------------------------------------ clients


def _copy_result(res: ChatResult, zero_usage: bool = True) -> ChatResult:
    out = copy.deepcopy(res)
    if zero_usage:
        out.usage = {}
    return out


class CachingClient:
    """Memoizes ``chat()`` by the full request (messages, sampling incl. seed, tools, extra body). A hit returns a
    copy with zero usage (the cost was counted at the first request)."""

    def __init__(self, base, cache: dict | None = None):
        self.base = base
        self.cache = cache if cache is not None else {}
        self.model = getattr(base, "model", "teacher")
        self.message_format = getattr(base, "message_format", "openai")
        self.hits = 0

    @staticmethod
    def key(messages, n, sampling, tools, extra_body) -> str:
        blob = json.dumps([list(messages), n, dict(sampling or {}), list(tools or []), dict(extra_body or {})],
                          sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()

    async def chat(self, messages, n: int = 1, sampling=None, tools=None, extra_body=None) -> ChatResult:
        k = self.key(messages, n, sampling, tools, extra_body)
        if k in self.cache:
            self.hits += 1
            return _copy_result(self.cache[k])
        res = await self.base.chat(messages, n=n, sampling=sampling, tools=tools, extra_body=extra_body)
        self.cache[k] = _copy_result(res, zero_usage=False)
        return res

    def __getattr__(self, k):
        return getattr(self.base, k)


class TeacherView:
    """``ctx.teacher`` for a wrapped session family: ``ask`` / ``ask_json`` (design) go to a copy of the teacher
    whose client memoizes; ``client`` is the :class:`RoutingClient`; everything else is the teacher's."""

    def __init__(self, base, client, cache: dict):
        self._base = base
        self._design = copy.copy(base)
        self._design.client = CachingClient(base.client, cache)
        self.client = client

    def __getattr__(self, k):
        return getattr(self._base, k)

    async def ask(self, *a, **kw):
        return await self._design.ask(*a, **kw)

    async def ask_json(self, *a, **kw):
        return await self._design.ask_json(*a, **kw)


def aux_view(aux, cache: dict):
    """A copy of the aux teacher (user simulator, judges) whose client memoizes."""
    v = copy.copy(aux)
    v.client = CachingClient(aux.client, cache)
    return v


_CALL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)


def _visible_and_calls(text: str) -> tuple[str, str, list[str]]:
    """(reasoning, visible without call blocks, raw call blocks) of an our-format assistant text."""
    from oellm_autoexp.traces.convert import split_inline_reasoning

    reasoning, visible, _closed = split_inline_reasoning(text or "")
    raws = [m.group(1) for m in _CALL_BLOCK.finditer(visible)]
    return reasoning, _CALL_BLOCK.sub("", visible).strip(), raws


def ours_from_openai(messages: Sequence[Mapping], tools: Sequence[Mapping] | None,
                     raw_texts: Sequence[str | None] = ()) -> list[dict]:
    """OpenAI request messages -> our format for the student: the <tools> block inline in the system turn, the j-th
    assistant turn = ``raw_texts[j]`` (the exact text the student wrote) when given, else rendered from the
    structured message; tool turns keep their raw content (the template wraps them in <tool_response>)."""
    from oellm_autoexp.rl.chat import system_with_tools
    from oellm_autoexp.traces.agentic import render_assistant

    out: list[dict] = []
    j = 0
    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        if role == "system":
            out.append({"role": "system", "content": system_with_tools(content, list(tools or []))})
        elif role == "assistant":
            raw = raw_texts[j] if j < len(raw_texts) else None
            if raw is None:
                calls = [{"name": (c.get("function") or {}).get("name"),
                          "arguments": (c.get("function") or {}).get("arguments")} for c in m.get("tool_calls") or []]
                raw = render_assistant(content, m.get("reasoning_content"), calls)
            out.append({"role": "assistant", "content": raw})
            j += 1
        elif role == "tool":
            c = content.strip()
            if c.startswith("<tool_response>") and c.endswith("</tool_response>"):
                c = c[len("<tool_response>"):-len("</tool_response>")].strip("\n")
            out.append({"role": "tool", "content": c})
        else:
            out.append({"role": role, "content": content})
    if tools and not (out and out[0]["role"] == "system"):
        out.insert(0, {"role": "system", "content": system_with_tools("", list(tools))})
    return out


@dataclasses.dataclass
class StudentTurn:
    """One student generation: the exact text (our format), the parts, the finish reason."""

    raw: str
    reasoning: str
    content: str
    finish_reason: str
    think_closed: bool
    usage: dict


class StudentClient:
    """Our model as an OpenAI-compatible ``chat()`` (see the module doc). ``teacher`` is a ``synth.common.Teacher``
    of the student endpoint (client, sampling, extra body, think-off body); ``think`` None = the template decides
    (our capeval "chat" condition), False = the think-off body (our template prefills the empty think block)."""

    def __init__(self, teacher, think: bool | None = None, max_tokens: int | None = None, native_tools: bool = False):
        self.t = teacher
        self.think = think
        self.max_tokens = max_tokens
        self.native_tools = native_tools      # stand-in students (Qwen3): tools= in the request, the server's template
        self.model = getattr(teacher.client, "model", "student")

    def body(self, think: bool | None) -> dict:
        body = copy.deepcopy(self.t.extra_body)
        if think is False:
            for k, v in self.t.think_off.items():
                body[k] = {**body.get(k, {}), **v} if isinstance(v, dict) else v
        return body

    def sampling(self, request_sampling: Mapping | None) -> dict:
        s = dict(self.t.sampling)
        req = dict(request_sampling or {})
        if "seed" in req:
            s["seed"] = req["seed"]
        caps = [x for x in (s.get("max_tokens"), req.get("max_tokens"), self.max_tokens) if x]
        if caps:
            s["max_tokens"] = int(min(caps))
        return s

    async def generate(self, messages: Sequence[Mapping], sampling: Mapping | None = None,
                       think: bool | None = None, tools: Sequence[Mapping] | None = None) -> StudentTurn:
        """One completion for our-format ``messages``; the reply's inline / parsed parts -> :class:`StudentTurn`."""
        from oellm_autoexp.traces.convert import split_inline_reasoning

        res = await self.t.client.chat(list(messages), n=1, sampling=self.sampling(sampling), tools=tools or None,
                                       extra_body=self.body(self.think if think is None else think))
        ch = res.choices[0]
        content, reasoning = ch.content or "", ch.reasoning or ""
        closed = True
        if not reasoning and ("<think>" in content or "</think>" in content):
            reasoning, content, closed = split_inline_reasoning(content)
        for c in ch.tool_calls or []:          # a server WITH a tool parser: back to inline blocks
            args = c.get("arguments")
            args_json = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
            content = (content.rstrip() + "\n" if content.strip() else "") + \
                '<tool_call>\n{"name": ' + json.dumps(c.get("name")) + ', "arguments": ' + args_json + '}\n</tool_call>'
        raw = f"<think>\n{reasoning.strip()}\n</think>\n\n{content.strip()}"
        return StudentTurn(raw, reasoning.strip(), content.strip(), ch.finish_reason or "stop", closed,
                           dict(res.usage or {}))

    async def chat(self, messages, n: int = 1, sampling=None, tools=None, extra_body=None,
                   raw_texts: Sequence[str | None] = ()) -> tuple[ChatResult, StudentTurn]:
        if self.native_tools:          # OpenAI messages with structured calls (rebuilt from the raw text) + tools=
            turn = await self.generate(teacher_messages(messages, raw_texts, None), sampling, tools=tools)
        else:
            turn = await self.generate(ours_from_openai(messages, tools, raw_texts), sampling)
        # tool calls stay inline in the content: the runner parses them (invalid ones -> an error result)
        return ChatResult([Choice(turn.content, turn.reasoning or None, [], turn.finish_reason)], turn.usage, 0.0,
                          "student"), turn


_PATHS = re.compile(r"(?:/[\w.-]+)*/ep_[A-Za-z0-9_]{6,}|ep_[A-Za-z0-9_]{6,}|\b\d{1,2}:\d{2}(?::\d{2})?\b|"
                    r"\b\d+(?:\.\d+)?\s*(?:s|ms|sec|seconds)\b")


def request_signature(messages: Sequence[Mapping]) -> str:
    """A replay check: the request without tool-call ids, workspace paths and clock / timing values."""
    norm = []
    for m in messages:
        d = {"role": m.get("role"), "content": _PATHS.sub("X", str(m.get("content") or ""))}
        if m.get("tool_calls"):
            d["calls"] = [[(c.get("function") or {}).get("name"), _PATHS.sub("X", str((c.get("function") or {})
                                                                                     .get("arguments")))]
                          for c in m["tool_calls"]]
        norm.append(d)
    return hashlib.sha256(json.dumps(norm, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _guess_name(raw: str) -> str:
    m = re.search(r'"name"\s*:\s*"([^"]+)"', raw or "")
    return m.group(1) if m else "invalid_tool_call"


def teacher_messages(messages: Sequence[Mapping], raw_texts: Sequence[str | None], note: str | None
                     ) -> list[dict]:
    """The teacher's request after the takeover: the student's assistant turns rebuilt from their raw text (every
    <tool_call> block becomes a call, an invalid one with its raw text as the arguments, so each tool result answers
    a call), tool-call ids reassigned in order, and the hidden note at the end of the system turn."""
    from oellm_autoexp.rl.episode import parse_one_call

    out: list[dict] = []
    j = 0
    pending: list[str] = []
    for orig in messages:
        m = dict(orig)
        role = m.get("role")
        if role == "assistant":
            raw = raw_texts[j] if j < len(raw_texts) else None
            if raw is not None:
                reasoning, visible, blocks = _visible_and_calls(raw)
                calls = []
                for i, b in enumerate(blocks):
                    c = parse_one_call(b)
                    tid = f"call_{j}_{i}"
                    if c.ok:
                        args = json.dumps(c.arguments, ensure_ascii=False)
                        name = c.name
                    else:
                        args, name = b.strip(), c.name or _guess_name(b)
                    calls.append({"id": tid, "type": "function", "function": {"name": name, "arguments": args}})
                m = {"role": "assistant", "content": visible}
                if "reasoning_content" in orig and reasoning:     # only when the teacher gets reasoning back
                    m["reasoning_content"] = reasoning
                if calls:
                    m["tool_calls"] = calls
                pending = [c["id"] for c in calls]
            else:
                pending = [c.get("id") for c in m.get("tool_calls") or []]
            j += 1
        elif role == "tool" and pending:
            m["tool_call_id"] = pending.pop(0)
        out.append(m)
    if note:
        if out and out[0].get("role") == "system":
            out[0] = {**out[0], "content": (str(out[0].get("content") or "").rstrip() + "\n\n" + note).strip()}
        else:
            out.insert(0, {"role": "system", "content": note})
    return out


class RoutingClient:
    """The assistant client of a wrapped session family (module doc). ``n_prefix`` None = pass 1 (all requests to
    the student, recorded in ``calls``); else pass 2: requests ``< n_prefix`` are replayed from ``replay`` (pass 1's
    ``calls``), later ones go to ``teacher`` with ``note``."""

    def __init__(self, teacher, student: StudentClient | None = None, replay: Sequence[dict] = (),
                 n_prefix: int | None = None, note: str | None = SESSION_NOTE):
        self.teacher = teacher
        self.student = student
        self.replay = list(replay)
        self.n_prefix = n_prefix
        self.note = note
        self.calls: list[dict] = []
        self.model = getattr(teacher, "model", "teacher")
        self.message_format = getattr(teacher, "message_format", "openai")
        self.diverged_at: int | None = None

    def raw_texts(self) -> list[str | None]:
        return [c.get("raw") for c in self.calls]

    async def chat(self, messages, n: int = 1, sampling=None, tools=None, extra_body=None) -> ChatResult:
        i = len(self.calls)
        sig = request_signature(messages)
        if self.n_prefix is None:
            if self.student is None:
                raise RuntimeError("RoutingClient pass 1 needs a student")
            res, turn = await self.student.chat(messages, sampling=sampling, tools=tools,
                                                raw_texts=self.raw_texts())
            self.calls.append({"who": "student", "sig": sig, "raw": turn.raw, "result": _copy_result(res, False),
                               "finish": turn.finish_reason, "closed": turn.think_closed, "usage": turn.usage})
            return res
        if i < self.n_prefix:
            rec = self.replay[i]
            if rec.get("sig") != sig and self.diverged_at is None:
                self.diverged_at = i
            self.calls.append({**rec, "who": "replay", "usage": {}})
            return _copy_result(rec["result"])
        msgs = teacher_messages(messages, self.raw_texts(), self.note)
        res = await self.teacher.chat(msgs, n=n, sampling=sampling, tools=tools, extra_body=extra_body)
        ch = res.choices[0] if res.choices else None
        self.calls.append({"who": "teacher", "sig": sig, "raw": None, "finish": ch.finish_reason if ch else "error",
                           "usage": dict(res.usage or {}),
                           "text": ((ch.reasoning or "") + "\n" + (ch.content or "")) if ch else ""})
        return res

    def usage(self, who: str) -> dict:
        tot = {"prompt": 0, "completion": 0, "requests": 0}
        for c in self.calls:
            if c["who"] == who:
                tot["prompt"] += int((c.get("usage") or {}).get("prompt_tokens") or 0)
                tot["completion"] += int((c.get("usage") or {}).get("completion_tokens") or 0)
                tot["requests"] += 1
        return tot


# ------------------------------------------------------------------------------------------------ detectors


@dataclasses.dataclass
class StepError:
    """The first wrong student step. ``mode``: ``keep`` = the wrong step (and its tool output) stays in the context,
    the teacher continues after it; ``replace`` = the teacher writes that step instead."""

    step: int
    kind: str
    mode: str
    detail: str = ""

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# drop reasons of a tool record that the student's prefix can cause; recomputed on the teacher's steps in pass 2
STUDENT_FILTER_REASONS = frozenset({
    "invalid_calls", "invalid_call_json", "hallucinated_tool", "hallucinated_arg", "schema_violation", "tool_errors",
    "repeated_call", "call_loop", "repeated_text", "repetition", "unclosed_think", "empty_answer"})
# drop reasons of a pass-1 record that are not the student's doing (no takeover; the item is not evaluable)
NOT_STUDENT = ("host_leak", "user_role_flip", "user_turns", "no_task", "design_invalid", "hidden_", "trivial_",
               "exception")
ERROR_KINDS = ("invalid_call", "tool_error", "repeated_call", "format", "length", "no_answer", "verify_failed",
               "failed")


def _schemas(tools) -> dict:
    out = {}
    for s in tools or []:
        fn = s.get("function", s)
        out[fn.get("name")] = fn.get("parameters") or {}
    return out


def assistant_steps(conv: Sequence[Mapping]) -> list[dict]:
    """Per assistant message (in order): message index, the tool results that follow it, the index of the user turn
    it answers (``turn``)."""
    steps: list[dict] = []
    turn = -1
    for i, m in enumerate(conv):
        role = m.get("role")
        if role == "user":
            turn += 1
        elif role == "assistant":
            steps.append({"msg": i, "results": [], "turn": max(turn, 0), "text": m.get("content") or ""})
        elif role == "tool" and steps:
            c = str(m.get("content") or "").strip()
            if c.startswith("<tool_response>"):
                c = c[len("<tool_response>"):].rsplit("</tool_response>", 1)[0].strip()
            steps[-1]["results"].append(c)
    return steps


def step_problems(step: Mapping, schemas: Mapping, seen: dict, *, tool_error: bool = True,
                  repeat_limit: int = 3) -> list[tuple[str, str, str]]:
    """[(kind, mode, detail)] of one assistant step (our-format text + its tool results). ``seen``: call key ->
    count over the session so far (updated)."""
    from oellm_autoexp.rl.episode import parse_tool_calls
    from oellm_autoexp.rl.tools import validate_arguments

    text = step["text"]
    calls, visible, closed = parse_tool_calls(text, max_calls=64)
    out: list[tuple[str, str, str]] = []
    executed = bool(step["results"])
    keep = "keep" if executed else "replace"
    if not closed:
        out.append(("format", "replace", "unclosed_think"))
    if not calls and not re.sub(r"<tool_call>.*", "", visible, flags=re.S).strip():
        out.append(("format", "replace", "empty_answer"))
    for i, c in enumerate(calls):
        res = step["results"][i] if i < len(step["results"]) else ""
        if not c.ok:
            out.append(("invalid_call", keep, f"json: {c.error}"[:200]))
            continue
        if c.name not in schemas:
            out.append(("invalid_call", keep, f"unknown_tool: {c.name}"[:200]))
            continue
        err = validate_arguments(schemas[c.name], c.arguments or {})
        if err:
            out.append(("invalid_call", keep, f"schema: {err}"[:200]))
            continue
        key = c.name + json.dumps(c.arguments, sort_keys=True, ensure_ascii=False)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == repeat_limit:
            out.append(("repeated_call", keep, f"{c.name} x{repeat_limit}"))
        if tool_error and (res.startswith("Error:") or res.startswith('{"error"')):
            out.append(("tool_error", keep, res[:200]))
    return out


def session_errors(rec: Mapping, calls: Sequence[Mapping] = (), *, kinds: Sequence[str] = ERROR_KINDS,
                   tool_error: bool = True, repeat_limit: int = 3) -> list[StepError]:
    """Every detected error of a pass-1 tool record, sorted by step (the first is the takeover point).

    Per step: invalid calls (JSON / unknown tool / schema; ``keep`` if executed), tool errors (``tool_error``, off
    for families that inject faults), the ``repeat_limit``-th identical call, an unclosed think / empty answer, a
    reply cut at the token limit (``calls[i]["finish"] == "length"``). Per segment / record: a segment that ended
    without an answer (``no_answer``), a failed segment verifier (``verify_failed`` at the segment's last step), else
    a failed record without a localized error (``failed``: the last step)."""
    conv = rec.get("conversation") or []
    steps = assistant_steps(conv)
    schemas = _schemas(rec.get("tools"))
    seen: dict = {}
    errs: list[StepError] = []
    for k, st in enumerate(steps):
        for kind, mode, detail in step_problems(st, schemas, seen, tool_error=tool_error, repeat_limit=repeat_limit):
            errs.append(StepError(k, kind, mode, detail))
        if k < len(calls) and calls[k].get("finish") == "length":
            errs.append(StepError(k, "length", "replace", "max_tokens"))
        elif k < len(calls) and calls[k].get("closed") is False:
            errs.append(StepError(k, "format", "replace", "unclosed_think"))
    last_of_turn: dict[int, int] = {}
    for k, st in enumerate(steps):
        last_of_turn[st["turn"]] = k
    segs = (rec.get("verify") or {}).get("segments") or []
    if isinstance(segs, list):
        for t, s in enumerate(segs):
            if not isinstance(s, Mapping) or t not in last_of_turn:
                continue
            if s.get("stop_reason") not in (None, "answer"):
                errs.append(StepError(last_of_turn[t], "no_answer", "replace", str(s.get("stop_reason"))))
            elif s.get("reward") is not None and float(s["reward"]) < 1.0 - 1e-9:
                info = s.get("info") or {}
                errs.append(StepError(last_of_turn[t], "verify_failed", "replace", json.dumps(info)[:200]))
    failed = not rec.get("keep") and steps and not any(
        str(r).startswith(NOT_STUDENT) for r in rec.get("drop_reasons") or [])
    if failed and not errs:
        errs.append(StepError(len(steps) - 1, "verify_failed" if not (rec.get("verify") or {}).get("ok", True)
                              else "failed", "replace", ",".join(map(str, rec.get("drop_reasons") or []))[:200]))
    errs = [e for e in errs if e.kind in kinds]
    return sorted(errs, key=lambda e: (e.step, e.mode != "replace"))


def turn_start(conv: Sequence[Mapping], step: int) -> int:
    """The first assistant step of the user turn that ``step`` answers (a fallback takeover point)."""
    steps = assistant_steps(conv)
    if not steps:
        return 0
    t = steps[min(step, len(steps) - 1)]["turn"]
    return next(k for k, s in enumerate(steps) if s["turn"] == t)


def teacher_side_reasons(rec: Mapping, n_prefix: int, *, max_tool_errors: int = 8, max_same_call: int = 4,
                         repeat_limit: int = 3) -> list[str]:
    """Pass 2: the record's drop reasons without the ones the student prefix causes, plus the teacher's own step
    problems (invalid calls, format, loops on the teacher steps only)."""
    reasons = [str(r) for r in rec.get("drop_reasons") or [] if str(r) not in STUDENT_FILTER_REASONS]
    conv = rec.get("conversation") or []
    steps = assistant_steps(conv)
    schemas = _schemas(rec.get("tools"))
    seen: dict = {}
    n_err = 0
    for k, st in enumerate(steps):
        probs = step_problems(st, schemas, seen, tool_error=True, repeat_limit=10 ** 6)
        if k < n_prefix:
            continue
        for kind, _mode, detail in probs:
            if kind in ("invalid_call", "format"):
                reasons.append(f"teacher_{kind}")
            elif kind == "tool_error":
                n_err += 1
    teacher_seen: dict = {}
    for st in steps[n_prefix:]:
        step_problems(st, schemas, teacher_seen, tool_error=False, repeat_limit=10 ** 6)
    if n_err > max_tool_errors:
        reasons.append("teacher_tool_errors")
    if teacher_seen and max(teacher_seen.values()) > max_same_call:
        reasons.append("teacher_repeated_call")
    seen_r: set = set()
    return [r for r in reasons if not (r in seen_r or seen_r.add(r))]


def pick_takeover(errors: Sequence[StepError], n_steps: int, mode: str, item_id: str, seed: int
                  ) -> StepError | None:
    """``first_error``: the first error; ``random_step``: a seeded random step before the first error (or any step
    of a clean rollout), replace mode; ``never``: None."""
    if mode == "never" or n_steps <= 0:
        return None
    if mode == "first_error":
        return errors[0] if errors else None
    if mode == "random_step":
        hi = errors[0].step if errors else n_steps - 1
        k = random.Random(stable_hash(seed, item_id, "takeover_step")).randint(0, max(0, hi))
        if errors and k == errors[0].step:
            return errors[0]
        return StepError(k, "random", "replace", "")
    raise ValueError(f"takeover mode {mode!r}")


def n_prefix_of(err: StepError) -> int:
    """Replayed student requests: the wrong step stays (keep) or is the first teacher step (replace)."""
    return err.step + 1 if err.mode == "keep" else err.step


# ------------------------------------------------------------------------------------------------ rows


def row_messages(conv: Sequence[Mapping], n_student: int, *, prompt_text: str = "") -> list[dict]:
    """An our-format tool conversation -> anneal row messages (build_chat_mask_data input). The first ``n_student``
    assistant turns get ``"train": false`` and are converted leniently (an invalid tool call stays as text in the
    content, an unclosed think stays inline); the teacher's turns go through ``convert.normalize_assistant``
    (raises ``convert.Rejected``). The <tools> block stays inline in the system turn (as export_row writes it)."""
    from oellm_autoexp.rl.episode import parse_one_call
    from oellm_autoexp.traces.convert import normalize_assistant

    out: list[dict] = []
    j = 0
    for m in conv:
        role, content = m["role"], m.get("content") or ""
        if role == "assistant":
            reasoning, visible, blocks = _visible_and_calls(content)
            calls, bad = [], []
            for b in blocks:
                c = parse_one_call(b)
                (calls.append({"name": c.name, "arguments": c.arguments}) if c.ok else bad.append(b))
            if j < n_student:
                text = visible
                if bad:
                    text = (text + "\n" if text else "") + "\n".join(f"<tool_call>{b}</tool_call>" for b in bad)
                msg = {"role": "assistant", "content": text, "reasoning_content": reasoning or None,
                       "tool_calls": [{"type": "function", "function": {
                           "name": c["name"], "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                           for c in calls] or None, "tools": None, "train": False}
            else:
                if bad:
                    from oellm_autoexp.traces.convert import Rejected

                    raise Rejected("malformed tool call in a teacher turn")
                msg = normalize_assistant(visible, reasoning or None, calls, prompt_text, "think", "drop")
            out.append(msg)
            j += 1
        elif role == "tool":
            c = content.strip()
            if c.startswith("<tool_response>") and c.endswith("</tool_response>"):
                c = c[len("<tool_response>"):-len("</tool_response>")].strip("\n")
            out.append({"role": "tool", "content": c, "reasoning_content": None, "tool_calls": None, "tools": None})
        else:
            if role == "user":
                prompt_text += "\n" + content
            out.append({"role": role, "content": content, "reasoning_content": None, "tool_calls": None,
                        "tools": None})
    while out and out[-1]["role"] != "assistant":
        out.pop()
    return out


def usage_synth(tool_usage: Mapping | None) -> dict:
    """Tool-record usage (role -> prompt_tokens / completion_tokens / requests) -> synth record usage (role ->
    prompt / completion)."""
    out: dict = {}
    for role, d in (tool_usage or {}).items():
        if not isinstance(d, Mapping):
            continue
        out[role] = {"prompt": int(d.get("prompt_tokens", d.get("prompt", 0)) or 0),
                     "completion": int(d.get("completion_tokens", d.get("completion", 0)) or 0)}
    return out


def add_usage(dst: dict, role: str, d: Mapping) -> dict:
    acc = dst.setdefault(role, {"prompt": 0, "completion": 0})
    acc["prompt"] += int(d.get("prompt", d.get("prompt_tokens", 0)) or 0)
    acc["completion"] += int(d.get("completion", d.get("completion_tokens", 0)) or 0)
    return dst


__all__ = ["StudentClient", "StudentTurn", "RoutingClient", "CachingClient", "TeacherView", "aux_view",
           "StepError", "session_errors", "pick_takeover", "n_prefix_of", "turn_start", "teacher_side_reasons",
           "row_messages", "ours_from_openai", "teacher_messages", "request_signature", "leak_problems",
           "SESSION_NOTE", "CHAT_NOTE", "FOLLOWUP_PROMPT", "JUDGE_PROMPT", "ERROR_KINDS", "usage_synth",
           "add_usage"]
