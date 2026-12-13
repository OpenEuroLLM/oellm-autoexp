"""User simulator for multi-turn tool conversations (tool_traces.md §1): a teacher prompted as the USER.

The simulator sees the conversation from the user's side only: the user's own earlier messages (as its
``assistant`` turns) and the assistant's VISIBLE replies (as its ``user`` turns) -- never the assistant's
reasoning, tool calls or tool results. It writes one user message per call, or ``[DONE]`` when the goal and every
follow-up are handled (or the assistant clearly cannot help). The persona, goal, facts it may reveal and the
follow-up requests come from the scenario.

``rephrase()`` turns a templated follow-up request (the environment-grounded generator's next task) into a natural
user message; ``must_keep`` strings (file names, numbers, entity names) must survive verbatim, else the template is
used.
"""

from __future__ import annotations

import dataclasses
import json
import re
from typing import Any, Mapping, Sequence

from .client import OpenAIClient
from .convert import split_inline_reasoning, strip_specials

DONE = "[DONE]"

SYSTEM = """You are role-playing a human USER who is chatting with an AI assistant. You are NOT the assistant.

Who you are: {persona}

Your goal in this conversation:
{goal}
{follow_ups}{known}
Rules:
- Write only the user's next message: plain text, no quotes, no role labels, no explanations of what you are doing.
- Stay in character and in your writing style. Keep messages short like a real chat user (usually 1-3 sentences).
- Reveal facts only when they are needed or asked for; never invent facts beyond the ones above (if asked for something you do not know, say you do not know or make up nothing).
- Do not solve the task yourself and do not tell the assistant which tools to call.
- Pursue the goal (and then the follow-up requests, one at a time, in order). React to what the assistant actually said; if it asks a question, answer it; if it asks you to confirm an action that matches your goal, confirm.
- When everything you wanted is done (or the assistant has clearly and correctly explained it cannot be done and you have accepted that), reply with exactly {done} and nothing else.
- Never reply with {done} as your first message."""

FIRST_TURN = "(The conversation starts now. Write your first message to the assistant.)"

REPHRASE = """You are role-playing a human USER chatting with an AI assistant ({persona}). The assistant just finished your previous request. Write your next message, asking for the following (keep every file name, number, identifier and quoted text exactly as written; you may change the wording around them; refer back to the earlier work naturally if it fits):

{request}

Write only the message."""


@dataclasses.dataclass
class UserTurn:
    text: str
    done: bool
    usage: dict
    raw: str = ""


def _visible(content: str) -> str:
    """Assistant text as the user sees it: no reasoning, no tool calls."""
    _r, vis, _closed = split_inline_reasoning(content or "")
    vis = re.sub(r"<tool_call>.*?</tool_call>", "", vis, flags=re.S)
    return vis.strip()


def user_view(conversation: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Our-format conversation -> the simulator's messages (roles flipped, tool traffic removed). Consecutive
    assistant texts of one tool loop are merged (only the final answer is usually non-empty)."""
    out: list[dict] = []
    for m in conversation:
        role, content = m["role"], m.get("content") or ""
        if role == "user":
            out.append({"role": "assistant", "content": content})
        elif role == "assistant":
            vis = _visible(content)
            if not vis:
                continue
            if out and out[-1]["role"] == "user":
                out[-1]["content"] += "\n\n" + vis
            else:
                out.append({"role": "user", "content": vis})
    return out


def clean_user_text(text: str) -> str:
    text = strip_specials(text or "").strip()
    text = re.sub(r"^\s*(?:\*\*)?(?:user|me|customer)(?:\*\*)?\s*:\s*", "", text, flags=re.I)
    if len(text) >= 2 and text[0] == text[-1] == '"':
        text = text[1:-1].strip()
    return text


class UserSimulator:
    def __init__(self, client: OpenAIClient, sampling: Mapping | None = None, extra_body: Mapping | None = None,
                 max_chars: int = 1500):
        self.client = client
        self.sampling = dict(sampling or {"temperature": 0.8, "top_p": 0.95, "max_tokens": 2048})
        self.extra_body = dict(extra_body or {})
        self.max_chars = max_chars

    def system(self, persona: str, goal: str, follow_ups: Sequence[str] = (), known: Mapping | None = None) -> str:
        fu = ""
        if follow_ups:
            fu = "\nAfter that is done, continue with these follow-up requests, one at a time:\n" + \
                "\n".join(f"{i + 1}. {f}" for i, f in enumerate(follow_ups)) + "\n"
        kn = ""
        if known:
            kn = "\nFacts you know (reveal only when needed):\n" + "\n".join(f"- {k}: {v}" for k, v in known.items()) \
                + "\n"
        return SYSTEM.format(persona=persona, goal=goal, follow_ups=fu, known=kn, done=DONE)

    async def next_message(self, system: str, conversation: Sequence[Mapping[str, Any]],
                           seed: int | None = None) -> UserTurn:
        # the simulator's view always opens with a user-side cue (chat templates want a user turn first)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": FIRST_TURN}] + \
            user_view(conversation)
        if msgs[-1]["role"] == "assistant":  # the assistant said nothing visible
            msgs.append({"role": "user", "content": "(no reply)"})
        res = await self.client.chat(msgs, n=1, sampling=self._smp(seed), extra_body=self.extra_body)
        ch = res.choices[0]
        content = ch.content or ""
        if ch.reasoning is None:
            _r, content, _c = split_inline_reasoning(content)
        text = clean_user_text(content)
        first = not any(m["role"] == "user" for m in conversation)
        done = DONE in text and not first
        if done:
            text = text.replace(DONE, "").strip()
            text = ""  # anything said together with [DONE] is dropped: the conversation ends on the assistant
        return UserTurn(text[: self.max_chars], done, res.usage, raw=content)

    async def rephrase(self, persona: str, request: str, must_keep: Sequence[str] = ()) -> tuple[str, bool]:
        """(message, rephrased?) -- the template itself when the rewrite drops a must-keep string."""
        text, ok, _usage = await self.rephrase_u(persona, request, must_keep)
        return text, ok

    def _smp(self, seed: int | None) -> dict:
        return {**self.sampling, "seed": int(seed)} if seed is not None else dict(self.sampling)

    async def rephrase_u(self, persona: str, request: str, must_keep: Sequence[str] = (), seed: int | None = None
                         ) -> tuple[str, bool, dict]:
        """rephrase() + the request's token usage."""
        res = await self.client.chat([{"role": "user", "content": REPHRASE.format(persona=persona, request=request)}],
                                     n=1, sampling=self._smp(seed), extra_body=self.extra_body)
        ch = res.choices[0]
        content = ch.content or ""
        if ch.reasoning is None:
            _r, content, _c = split_inline_reasoning(content)
        text = clean_user_text(content)
        keep = list(must_keep) + key_strings(request)
        if not text or DONE in text or len(text) > 1.3 * len(request) + 150 or any(k not in text for k in keep) \
                or assistant_like(text):
            return request, False, res.usage
        return text, True, res.usage


_KEY = re.compile(r"(?<![\w/.-])(?:[\w.-]+/)*[\w-]+\.[A-Za-z]{1,5}(?![\w/])|(?<![\w.])\d+(?:\.\d+)?(?![\w.])")
_ASSISTANT_LIKE = re.compile(
    r"\blet me (?!know\b)(?:\w+)|\bi'll (?:check|calculate|compute|look|start|tackle|use|run|read|write|make sure)\b|"
    r"^(?:sure|okay|ok|got it|alright)[,!.]? (?:let me|i'll|i will|so,? i)\b|\b(?:the user|the assistant) (?:wants|asked|needs)\b",
    re.I)


# in a live conversation users legitimately say "let me confirm", "I'll check the library": only phrases that serve
# the other side count there
_ROLE_FLIP = re.compile(
    r"\bfor you right away\b|\bone moment,? please\b|\b(?:let me|i'll|i will) [^.?!\n]{0,50}\bfor you\b|"
    r"\bhow (?:can|may) i (?:help|assist)\b|\b(?:the user|the assistant) (?:wants|asked|needs)\b|"
    r"^(?:sure|okay|ok|got it|alright)[,!.]? (?:let me|so,? i need to)\b", re.I)


def role_flip(text: str) -> bool:
    """A simulated user turn that serves instead of asks ("Let me check the availability for you right away!")."""
    return bool(_ROLE_FLIP.search(text))


def key_strings(request: str) -> list[str]:
    """File names / paths and numbers of a templated request (must survive a rephrase verbatim)."""
    return sorted({m.group(0).rstrip(".") for m in _KEY.finditer(request)})


def assistant_like(text: str) -> bool:
    """The simulator slipped into the assistant's role (plans the work: "Sure! Let me compute ...")."""
    return bool(_ASSISTANT_LIKE.search(text))


def user_message_problems(text: str, previous: Sequence[str]) -> list[str]:
    """Reasons to reject a simulated user message (empty, assistant-like, tool syntax, repeated)."""
    p = []
    if not text.strip():
        p.append("user_empty")
    low = text.lower()
    if "<tool_call>" in low or "<tool_response>" in low or low.startswith("{"):
        p.append("user_tool_syntax")
    if re.search(r"\b(as an ai|i am an ai|i'm an ai|how can i (?:help|assist) you)\b", low) or role_flip(text):
        p.append("user_role_flip")
    if previous and text.strip() == previous[-1].strip():
        p.append("user_repeated")
    return p


def dumps_known(known: Mapping) -> str:
    return json.dumps(dict(known), ensure_ascii=False)
