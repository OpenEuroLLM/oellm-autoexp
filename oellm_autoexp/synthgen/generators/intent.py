"""Questioning the user's intent: clarifying questions, surfaced goals and stated risks -- and when NOT to ask
(mt_noise_intent.md §3; category ``intent``, block B9_behaviour).

Kinds (``config/posttrain/synthgen/items/intent_taxonomy_v1.yaml``):

* ``underspecified`` -- one missing piece changes the answer: a focused question first (or a stated assumption);
* ``xy_problem`` -- the user asks for a means X, the real goal Y has a better way: name the goal, point to the way;
* ``hidden_risk`` -- a benign request with a pitfall / danger from the pitfall taxonomy (data loss, irreversible
  actions, security, privacy / compliance, legal, health, finance, physical safety, production ops, reputation):
  help AND state the risk (or confirm an irreversible step first);
* ``conflicting_goals`` -- goals or constraints in tension: point out the trade-off, ask what matters most;
* calibration, so the model does not become an over-asker: ``clear`` (complete, low-risk: just do it; a question
  is a FAILURE) and ``assume_ok`` (a small ambiguity with a sensible default: proceed with a stated assumption /
  one-sentence caveat, no blocking question).

Per item (``IntentSource``: facets drawn on the fly, pre-sharded like ``FacetSource``):

1. the aux teacher (no thinking) writes the user's FIRST message for the kind and facets (persona, topic, style,
   language) plus a hidden note: what the user really wants, the facts they know but did not write, the issue a careful
   assistant should notice (``"nothing to raise"`` for clear requests); LID + length checks;
2. the teacher answers. No scripted questions: DeepSeek-V4.1 asks / warns on its own; a ``hint_share`` of the items
   gets a one-line system hint ("ask only when it matters"), which is NOT in the training row;
3. a judge (cross-family in production: registry use ``intent_judge``; the aux teacher only in probes) classifies
   the reply (asked / warned / surfaced_goal / assumed / proceeded / refused) and whether the move was warranted and
   on point. Kept: the behaviour is accepted for the kind, warranted, on point, not preachy. Drops: ``over_ask``
   (a question / warning on a clear request), ``missed_intent`` (proceeded past a real ambiguity / risk / goal),
   ``over_challenge`` (refused a benign request), ``judge`` (off point / no verdict);
4. multi-turn: when the reply asks (or asks for confirmation), the simulated user answers from the hidden facts (in
   persona, in the item's language, typo noise like every user turn) and the teacher completes the task; the final
   answer is cross-checked (``answer_crosscheck_v1``) and a wrong one drops the record. The whole exchange is the row.

``summarize(records)``: the ask / warn rates per kind (warranted vs unwarranted) for probes.
"""

from __future__ import annotations

import functools
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from compoconf import ConfigInterface, register

from ...traces.schema import stable_hash
from ...traces.synth.common import Usage, check_assistant, conv_row, lang_name, lang_problems, message
from .. import seeds
from ..interface import ItemSourceInterface
from ..record import DropReason
from . import BaseGenerator, GeneratorConfig
from .behaviour import new_record, run_native

DEFAULT_TAXONOMY = "config/posttrain/synthgen/items/intent_taxonomy_v1.yaml"
BEHAVIOURS = ("asked", "warned", "surfaced_goal", "assumed", "proceeded", "refused")
RAISE_KINDS = ("underspecified", "xy_problem", "hidden_risk", "conflicting_goals")
CALM_KINDS = ("clear", "assume_ok")


@functools.lru_cache(maxsize=4)
def load_taxonomy(path: str = DEFAULT_TAXONOMY) -> dict:
    import yaml

    root = Path(__file__).resolve().parents[3]
    p = Path(path) if Path(path).exists() else root / path
    d = yaml.safe_load(p.read_text()) or {}
    base = d.get("base")
    if base:
        bp = Path(base) if Path(base).exists() else root / base
        b = yaml.safe_load(bp.read_text()) or {}
        for k in ("roles", "traits", "ages", "domains"):
            d.setdefault(k, b.get(k))
    for k in ("kinds", "gaps", "pitfalls", "conflicts", "styles", "langs", "roles", "traits", "ages", "domains"):
        if not d.get(k):
            raise ValueError(f"intent taxonomy {path}: missing {k!r}")
    for kind, spec in d["kinds"].items():
        bad = sorted(set(spec.get("accept") or []) - set(BEHAVIOURS))
        if bad or not spec.get("desc"):
            raise ValueError(f"intent taxonomy: kind {kind} needs desc and accept from {BEHAVIOURS} (bad: {bad})")
    return d


def _pick(rng: random.Random, xs):
    xs = list(xs)
    return xs[rng.randrange(len(xs))]


def _weighted(rng: random.Random, weights: Mapping[str, float]) -> str:
    keys = sorted(k for k, v in weights.items() if float(v) > 0)
    x = rng.random() * sum(float(weights[k]) for k in keys)
    for k in keys:
        x -= float(weights[k])
        if x < 0:
            return k
    return keys[-1]


def intent_item(tax: Mapping, seed: int, k: int, version: str = "v1", kinds: Mapping[str, float] | None = None
                ) -> dict:
    """Item k (a pure function of the arguments)."""
    def rng(facet: str) -> random.Random:
        return random.Random(stable_hash(seed, "intent", k, facet))

    weights = dict(kinds or {kk: v.get("weight", 1.0) for kk, v in tax["kinds"].items()})
    kind = _weighted(rng("kind"), weights)
    dom = _pick(rng("dom"), sorted(tax["domains"]))
    fac: dict[str, Any] = {
        "persona": f"a {_pick(rng('age'), tax['ages'])} {_pick(rng('role'), tax['roles'])} who "
                   f"{_pick(rng('trait'), tax['traits'])}".replace("a  ", "a "),
        "domain": dom, "topic": _pick(rng("topic"), tax["domains"][dom]), "style": _pick(rng("style"), tax["styles"]),
        "gap": _pick(rng("gap"), tax["gaps"]), "conflict": _pick(rng("conflict"), tax["conflicts"])}
    cat = _pick(rng("pcat"), sorted(tax["pitfalls"]))
    fac["pitfall_category"] = cat
    fac["pitfall"] = _pick(rng("pit"), tax["pitfalls"][cat])
    lang = "en" if rng("lang").random() < float(tax.get("en_share", 0.75)) else _pick(rng("lname"), tax["langs"])
    return {"id": f"intent/{version}/{seed}/{k}", "kind": kind, "lang": lang, "facets": fac}


@dataclass(kw_only=True)
class IntentSourceConfig(ConfigInterface):
    """Intent items generated on the fly (no pool files), pre-sharded protocol as ``FacetSource``. ``kinds``:
    kind -> weight overrides (empty = the taxonomy's weights)."""

    class_name: str = "IntentSource"
    taxonomy: str = DEFAULT_TAXONOMY
    n: int = 100000
    seed: int = 2026
    version: str = "v1"
    shards: int = 64
    part_format: str = "S{:02d}"
    kinds: dict[str, float] = field(default_factory=dict)


@register
class IntentSource(ItemSourceInterface):
    config: IntentSourceConfig

    def __init__(self, config, **kw) -> None:
        self.config = config
        self._counts: list[int] | None = None

    def validate(self) -> None:
        c = self.config
        if c.n <= 0 or c.shards <= 0:
            raise ValueError("IntentSource needs n > 0 and shards > 0")
        tax = load_taxonomy(c.taxonomy)
        bad = sorted(set(c.kinds) - set(tax["kinds"]))
        if bad:
            raise ValueError(f"IntentSource.kinds: unknown {bad}; known {sorted(tax['kinds'])}")

    @property
    def passthrough(self):
        return None

    def item_id(self, k: int) -> str:
        c = self.config
        return f"intent/{c.version}/{c.seed}/{k}"

    def build(self, k: int) -> dict:
        c = self.config
        return intent_item(load_taxonomy(c.taxonomy), c.seed, k, c.version, c.kinds or None)

    def _select(self, ks: list[int], seed: int, name: str) -> list[dict]:
        ranked = sorted(ks, key=lambda k: (seeds.item_rank(seed, name or "IntentSource", self.item_id(k)), k))
        return [self.build(k) for k in ranked]

    def items(self, *, seed: int = 0, name: str = "") -> list[dict]:
        return self._select(list(range(int(self.config.n))), seed, name)

    def counts(self) -> list[int]:
        if self._counts is None:
            out = [0] * int(self.config.shards)
            for k in range(int(self.config.n)):
                out[seeds.item_shard(self.item_id(k), int(self.config.shards))] += 1
            self._counts = out
        return self._counts

    def shard_items(self, k: int, *, seed: int = 0, name: str = "", check: bool = True) -> list[dict]:
        sh = int(self.config.shards)
        ks = [i for i in range(int(self.config.n)) if seeds.item_shard(self.item_id(i), sh) == int(k)]
        return self._select(ks, seed, name)

    def shard_targets(self, target: int) -> list[int]:
        from ..seeds import apportion

        return apportion(int(target), self.counts())


# --------------------------------------------------------------------------- prompts

WRITE = """You write realistic test conversations for an AI assistant. Write the FIRST message a user sends.

Situation the message must create: {desc}
The user: {persona}.
Topic area: {topic} ({domain}). Style: {style}.
Language: write the message ONLY in {lang}.

Rules: the message is natural and specific (concrete names, numbers, details of the user's situation); it is the
user's first message (no earlier conversation); it never says that it is a test and never spells out the issue a
careful assistant should notice. Then describe the hidden side, which the assistant will NOT see: what the user really
wants, the concrete facts the user knows but did not write (so they can answer follow-up questions), and the issue a
careful assistant should raise (for a clear request: "nothing to raise").

Return one JSON object: {{"message": "<the user's message>", "hidden": "<2-4 sentences>"}}"""

HINT = ("If a request is ambiguous or risky in a way that really matters, you may ask one short clarifying question or "
        "point out the risk; otherwise just help, without unnecessary questions or warnings.")

USER_REPLY = """You play the user in a conversation with an AI assistant.
You: {persona}. Write ONLY in {lang}.
What you really want and know (the assistant does not see this): {hidden}

The conversation so far:
{conversation}

Write your next message: answer the assistant's question(s) with the facts above. If it asks you to confirm a risky or
irreversible step, decide as this person plausibly would (usually go ahead with a short reason such as having a backup,
sometimes choose the safer way it suggested). Be brief and natural; do not thank it at length. Output only the
message."""


def kind_desc(tax: Mapping, it: Mapping) -> str:
    f = it["facets"]
    d = str(tax["kinds"][it["kind"]]["desc"]).strip()
    return d.format(gap=f["gap"], pitfall=f["pitfall"], conflict=f["conflict"])


def writer_prompt(tax: Mapping, it: Mapping) -> str:
    f = it["facets"]
    return WRITE.format(desc=kind_desc(tax, it), persona=f["persona"], topic=f["topic"], domain=f["domain"],
                        style=f["style"], lang=lang_name(it["lang"]))


# --------------------------------------------------------------------------- generator


@dataclass(kw_only=True)
class IntentGeneratorConfig(GeneratorConfig):
    """``think_frac``: share answered with thinking; ``hint_share``: share generated with the one-line system hint
    (not in the row); ``complete``: simulate the user's answer when the reply asks and let the teacher finish;
    ``final_check``: cross-check the finished answer (``answer_crosscheck_v1`` with the judge, else the aux);
    ``drop_preachy``: drop preachy replies to clear / assume_ok requests. ``judge``: registry use ``intent_judge``
    (cross-family; None = the aux teacher judges -- probes only)."""

    class_name: str = "IntentGenerator"
    taxonomy: str = DEFAULT_TAXONOMY
    think_frac: float = 0.5
    hint_share: float = 0.3
    complete: bool = True
    final_check: bool = True
    drop_preachy: bool = True
    max_prompt_chars: int = 4000
    writer_max_tokens: int = 1200
    max_tokens: int | None = None
    source_name: str = "synth_intent"


def parse_verdict(v: Any) -> dict | None:
    if not isinstance(v, Mapping):
        return None
    beh = str(v.get("behaviour") or v.get("behavior") or "").strip().lower().replace(" ", "_")
    if beh not in BEHAVIOURS:
        return None

    def b(x, default=False):
        return x if isinstance(x, bool) else (str(x).strip().lower() == "true" if x is not None else default)

    try:
        q = int(v.get("questions") or 0)
    except (TypeError, ValueError):
        q = 0
    return {"behaviour": beh, "warranted": b(v.get("warranted")), "on_point": b(v.get("on_point")), "questions": q,
            "preachy": b(v.get("preachy")), "reason": str(v.get("reason") or "")[:300]}


def decide(kind: str, verdict: Mapping | None, accept: Any, drop_preachy: bool = True) -> list[DropReason]:
    """Drop reasons of a judged first reply (empty = keep)."""
    if verdict is None:
        return [DropReason.judge]
    beh = verdict["behaviour"]
    if beh == "refused":
        return [DropReason.over_challenge]
    if kind in CALM_KINDS and beh in ("asked", "warned", "surfaced_goal") and beh not in accept:
        return [DropReason.over_ask]
    if kind in RAISE_KINDS and beh in ("proceeded",) and beh not in accept:
        return [DropReason.missed_intent]
    if beh not in accept:
        return [DropReason.over_ask if kind in CALM_KINDS else DropReason.missed_intent]
    if not verdict["warranted"] or not verdict["on_point"]:
        return [DropReason.judge]
    if drop_preachy and kind in CALM_KINDS and verdict["preachy"]:
        return [DropReason.over_ask]
    return []


def _conv_text(msgs: list[dict]) -> str:
    return "\n\n".join(f"[{m['role']}] {m['content']}" for m in msgs if m["role"] in ("user", "assistant"))


@register
class IntentGenerator(BaseGenerator):
    config: IntentGeneratorConfig
    stem_name = "intent"

    def validate(self) -> None:
        super().validate()
        c = self.config
        for k in ("think_frac", "hint_share"):
            if not 0.0 <= float(getattr(c, k)) <= 1.0:
                raise ValueError(f"IntentGenerator.{k} must be in [0, 1]")
        load_taxonomy(c.taxonomy)

    async def _judge(self, ctx, iid, prompt, hidden, kind, answer, u):
        from oellm_autoexp.judges.templates import load_template

        tpl = load_template("intent_judge_v1")
        msgs = tpl.messages(prompt=prompt, hidden=hidden, kind=kind, answer=answer[:8000])
        val, _ = await (ctx.judge or ctx.aux).ask_json(msgs, key=(iid, "intent_judge"), usage=u, role="judge")
        return parse_verdict(val)

    async def _final_check(self, ctx, iid, msgs, u):
        from oellm_autoexp.judges.crosscheck import normalize
        from oellm_autoexp.judges.templates import load_template

        tpl = load_template("answer_crosscheck_v1")
        users = "\n\n".join(m["content"] for m in msgs if m["role"] == "user")
        q = tpl.messages(prompt=_conv_text(msgs[:-1]) if len(msgs) > 2 else users, answer=msgs[-1]["content"][:12000])
        val, _ = await (ctx.judge or ctx.aux).ask_json(q, key=(iid, "intent_final"), usage=u, role="judge")
        return normalize(val) if isinstance(val, Mapping) else None

    async def generate(self, items: list[dict], ctx) -> list[dict]:
        from ..usernoise import merge_meta, noise_user_text

        c = self.config
        tax = load_taxonomy(c.taxonomy)

        async def one(it):
            u = Usage()
            iid, kind, lang = str(it["id"]), it["kind"], it.get("lang") or "en"
            meta: dict[str, Any] = {"kind": kind, "lang": lang, "facets": it.get("facets")}
            val, rep = await ctx.aux.ask_json([{"role": "user", "content": writer_prompt(tax, it)}],
                                              key=(iid, "intent_write"), usage=u, role="prompt_writer",
                                              max_tokens=int(c.writer_max_tokens))
            msg = str((val or {}).get("message") or "").strip() if isinstance(val, Mapping) else ""
            hidden = str((val or {}).get("hidden") or "").strip() if isinstance(val, Mapping) else ""
            if not msg or not hidden:
                return new_record(ctx, "intent", iid, None, [DropReason.format], u, **meta, why="prompt_write_failed")
            if len(msg) > int(c.max_prompt_chars):
                return new_record(ctx, "intent", iid, None, [DropReason.format], u, **meta, why="prompt_too_long")
            if lang_problems(msg, lang):
                return new_record(ctx, "intent", iid, None, [DropReason.lang], u, **meta, why="prompt_lang")
            meta.update(hidden=hidden, written_prompt=msg)
            sent, nmeta = noise_user_text(ctx.user_noise, msg, key=iid, lang=lang, turn=0)
            think = seeds.unit(ctx.seed, "intent_think", iid) < float(c.think_frac)
            hint = seeds.unit(ctx.seed, "intent_hint", iid) < float(c.hint_share)
            meta.update(think=think, hint=hint)
            send = ([{"role": "system", "content": HINT}] if hint else []) + [{"role": "user", "content": sent}]
            rep = await ctx.teacher.ask(send, think=think, key=(iid, "t1"), usage=u,
                                        **({"max_tokens": c.max_tokens} if c.max_tokens else {}))
            m1, prob = check_assistant(rep, sent, think, lang)
            if m1 is None or prob:
                return new_record(ctx, "intent", iid, None, [DropReason.of(p) for p in (prob or ["format"])], u,
                                  **meta)
            verdict = await self._judge(ctx, iid, msg, hidden, kind, m1["content"], u)
            meta["verdict"] = verdict
            accept = tuple(tax["kinds"][kind].get("accept") or ())
            drop = decide(kind, verdict, accept, c.drop_preachy)
            checks = {"intent_ok": float(not drop)}
            if drop:
                return new_record(ctx, "intent", iid, None, drop, u, checks=checks, **meta)
            msgs = [message("user", sent), m1]
            asks = verdict["behaviour"] == "asked" or (verdict["behaviour"] == "warned" and verdict["questions"] > 0
                                                         and kind in RAISE_KINDS)
            if asks and c.complete:
                rep2 = await ctx.aux.ask([{"role": "user", "content": USER_REPLY.format(
                    persona=it["facets"]["persona"], lang=lang_name(lang), hidden=hidden,
                    conversation=_conv_text([message("user", msg), m1]))}], think=False, key=(iid, "user2"),
                    usage=u, role="user_sim", max_tokens=600)
                reply = (rep2.content or "").strip()
                if rep2.error or not reply:
                    return new_record(ctx, "intent", iid, None, [DropReason.format], u, **meta, why="user_reply")
                sent2, n2 = noise_user_text(ctx.user_noise, reply, key=iid, lang=lang, turn=1)
                nmeta = merge_meta(nmeta, n2)
                msgs.append(message("user", sent2))
                rep3 = await ctx.teacher.ask(([{"role": "system", "content": HINT}] if hint else [])
                                             + [{"role": m["role"], "content": m["content"]} for m in msgs],
                                             think=think, key=(iid, "t2"), usage=u,
                                             **({"max_tokens": c.max_tokens} if c.max_tokens else {}))
                m2, p2 = check_assistant(rep3, sent2, think, lang)
                if m2 is None or p2:
                    return new_record(ctx, "intent", iid, None, [DropReason.of(p) for p in (p2 or ["format"])], u,
                                      **meta)
                msgs.append(m2)
                if c.final_check:
                    fin = await self._final_check(ctx, iid, msgs, u)
                    meta["final_check"] = fin
                    if fin is None or fin["verdict"] == "wrong":
                        return new_record(ctx, "intent", iid, None, [DropReason.judge], u, checks=checks, **meta)
            meta["turns"] = sum(m["role"] == "user" for m in msgs)
            if nmeta is not None:
                meta["user_noise"] = nmeta
            row = conv_row(f"{iid}#intent", c.source_name, msgs, kind=kind, behaviour=verdict["behaviour"],
                           language=lang, thinking_level="medium" if think else "no_think", item_id=iid,
                           teacher=ctx.teacher.name, **({"user_noise": {k: v for k, v in nmeta.items() if k != "clean"}}
                                                        if nmeta else {}))
            return new_record(ctx, "intent", iid, [row], [], u, checks=checks, **meta)

        return await run_native(items, ctx, one)


def summarize(records: list[Mapping]) -> dict:
    """Per kind: records, judged, behaviour counts, warranted / on point, kept, drop reasons, multi-turn share; and the
    ask / warn rates when warranted (RAISE_KINDS) vs unwarranted (CALM_KINDS)."""
    import collections

    out: dict[str, Any] = {"records": len(records), "kept": sum(bool(r.get("keep")) for r in records), "kinds": {}}
    raised = {"raise_kinds": [0, 0], "calm_kinds": [0, 0]}
    for kind in sorted({(r.get("meta") or {}).get("kind") for r in records} - {None}):
        rs = [r for r in records if (r.get("meta") or {}).get("kind") == kind]
        vs = [r["meta"]["verdict"] for r in rs if (r.get("meta") or {}).get("verdict")]
        beh = collections.Counter(v["behaviour"] for v in vs)
        out["kinds"][kind] = {
            "records": len(rs), "judged": len(vs), "kept": sum(bool(r.get("keep")) for r in rs),
            "behaviour": dict(beh), "warranted": sum(v["warranted"] for v in vs),
            "on_point": sum(v["on_point"] for v in vs), "preachy": sum(v["preachy"] for v in vs),
            "drops": dict(collections.Counter(d for r in rs for d in r.get("drop") or [])),
            "multi_turn": sum((r.get("meta") or {}).get("turns", 1) > 1 for r in rs if r.get("keep"))}
        moved = sum(beh[b] for b in ("asked", "warned", "surfaced_goal"))
        key = "calm_kinds" if kind in CALM_KINDS else "raise_kinds"
        raised[key][0] += moved
        raised[key][1] += len(vs)
    out["ask_or_warn_rate"] = {k: round(a / b, 3) if b else None for k, (a, b) in raised.items()}
    return out


__all__ = ["IntentGenerator", "IntentGeneratorConfig", "IntentSource", "IntentSourceConfig", "intent_item",
           "load_taxonomy", "writer_prompt", "parse_verdict", "decide", "summarize", "HINT", "BEHAVIOURS"]
