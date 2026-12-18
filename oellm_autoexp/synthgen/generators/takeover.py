"""Student takeover: our model drives a session / chat, the teacher takes over at the student's first error
(docs/nucleus_hybrid_posttraining/student_takeover.md; plumbing in :mod:`oellm_autoexp.synthgen.takeover`).

``TakeoverGenerator`` wraps another generator config (``inner``):

* a session family (``DataTaskGenerator``, ``RecoveryGenerator``, ``ApiDomainGenerator``, ``SynthRepoGenerator``,
  ``WebTaskGenerator``, ``ExploreCodeGenerator``, ...): the family runs unchanged twice per item. Pass 1: the
  teacher designs the task (memoized), the STUDENT is the assistant; the detectors (:func:`takeover.session_errors`)
  find the first wrong step. Pass 2: the same task (design / user simulator from the memo), the student's turns are
  replayed up to the takeover point, the teacher continues (hidden note). Runner ``synth_container`` (sandbox).
* ``MtifGenerator``: multi-turn IF; every turn's constraints are checked; at the first failed turn the teacher
  continues (``chat_mode`` keep: the failed reply stays, the teacher answers the next turn; replace: the teacher
  answers the failed turn; the last turn is always replace).
* ``BridgeGenerator``: reply / reasoning language over 1 + ``followups`` turns (follow-up user turns written by the
  aux teacher in the conversation's language); the first turn whose answer (or instructed reasoning) is in the wrong
  language is the error.

Records are synth v0 records (``rows`` = anneal rows; ``synth_data.py export``): student turns carry ``"train":
false`` (build_chat_mask_data.py masks them), the teacher turns after the takeover are trained. A student rollout
without an error is a record with ``keep: false`` and ``meta.student_clean`` (stats; ``keep_clean`` keeps it,
fully trained). ``takeover: never`` = student rollouts only (eval / first-error statistics).
"""

from __future__ import annotations

import dataclasses
import os
import random
from dataclasses import dataclass, field
from typing import Any

from compoconf import register

from ..interface import GeneratorInterface
from ..takeover import ERROR_KINDS
from . import BaseGenerator, GeneratorConfig

TAKEOVER_MODES = ("first_error", "random_step", "never")
CHAT_MODES = ("keep", "replace")
DEFAULT_STUDENT_CONFIG = "config/posttrain/traces/student_takeover.yaml"
# families that inject tool faults on purpose: a tool error there is not the student's (tool_error detector off)
FAULT_FAMILIES = ("RecoveryGenerator",)


@dataclass(kw_only=True)
class TakeoverGeneratorConfig(GeneratorConfig):
    """``inner``: the wrapped generator config (a session family, ``MtifGenerator`` or ``BridgeGenerator``; its
    ``teacher`` / ``aux_teacher`` are ignored: this config's are used). ``takeover``: first_error | random_step |
    never. Student: the entry ``student`` of ``student_config`` (a client config: sampling, think-off body), served
    at ``student_url`` (else ``$<student_url_env>``, else the entry's base_urls); ``student_label`` = the export /
    checkpoint step recorded in every record; ``student_think`` None = the template decides (capeval "chat"),
    False = no-think; ``student_native_tools``: send the tool schemas as ``tools=`` (stand-in students whose own
    template / parser handle tools; our model gets the <tools> block inline). Detectors: ``errors`` (kinds of takeover.ERROR_KINDS), ``tool_error`` (None = off for
    fault-injecting families), ``repeat_limit``. ``attempts``: takeover tries per item (the second replaces the
    whole failing user turn); ``min_student_turns``: fewer student turns before the takeover = no row (pure teacher
    data). ``keep_clean``: keep error-free student rollouts as training rows. ``drop_diverged``: drop when the
    replay of pass 2 saw other tool output than pass 1. Chat: ``chat_mode`` keep | replace, ``followups`` (bridge).
    ``judge_turns``: the cross-family judge (``judge``) locates an error in clean chat rollouts (off by default).
    ``store_rollout``: records without a row (clean / never / failed takeover) keep the student rollout in
    ``meta.rollout`` (eval and error statistics). ``skip_facets``: session items whose facet has one of these values
    are not attempted (e.g. ``{plan: [plan_execute, plan_repair]}``: recovery's one-turn plan variants leave no
    student state before the error)."""

    class_name: str = "TakeoverGenerator"
    inner: GeneratorInterface.cfgtype = field(default_factory=dict)
    takeover: str = "first_error"
    student: str = "amb_student"
    student_config: str = DEFAULT_STUDENT_CONFIG
    student_url: str | None = None
    student_url_env: str = "OELLM_STUDENT_URL"
    student_label: str = ""
    student_think: bool | None = None
    student_max_tokens: int = 8192
    student_native_tools: bool = False
    wait_student_s: float = 1800.0
    errors: list[str] = field(default_factory=lambda: list(ERROR_KINDS))
    tool_error: bool | None = None
    repeat_limit: int = 3
    attempts: int = 2
    min_student_turns: int = 1
    keep_clean: bool = False
    drop_diverged: bool = True
    chat_mode: str = "keep"
    followups: int = 2
    judge_turns: bool = False
    store_rollout: bool = True
    skip_facets: dict[str, list[str]] = field(default_factory=dict)


def _inner_kind(inner) -> str:
    from .sessfam import SessionFamilyGenerator
    from .synth import BridgeGenerator, MtifGenerator

    if isinstance(inner, SessionFamilyGenerator):
        return "session"
    if isinstance(inner, MtifGenerator):
        return "mtif"
    if isinstance(inner, BridgeGenerator):
        return "bridge"
    return ""


@register
class TakeoverGenerator(BaseGenerator):
    config: TakeoverGeneratorConfig

    def __init__(self, config, **kw) -> None:
        super().__init__(config, **kw)
        self._inner = None

    @property
    def inner(self):
        if self._inner is None:
            self._inner = self.config.inner.instantiate(GeneratorInterface)
        return self._inner

    @property
    def kind(self) -> str:
        return _inner_kind(self.inner)

    @property
    def stem(self) -> str:
        return f"takeover_{self.inner.stem}"

    def validate(self) -> None:
        super().validate()
        c = self.config
        if not self.kind:
            raise ValueError(f"TakeoverGenerator: inner {type(self.inner).__name__} is not supported (a session "
                             "family, MtifGenerator or BridgeGenerator)")
        self.inner.validate()
        if self.kind == "session" and c.runner not in ("synth_container",):
            raise ValueError("TakeoverGenerator over a session family: the sandbox needs the training image and the "
                             "records are synth rows -> runner: synth_container")
        if self.kind != "session" and c.runner != "synth":
            raise ValueError("TakeoverGenerator over a chat generator: runner: synth")
        if c.takeover not in TAKEOVER_MODES:
            raise ValueError(f"takeover must be one of {TAKEOVER_MODES}, got {c.takeover!r}")
        if c.chat_mode not in CHAT_MODES:
            raise ValueError(f"chat_mode must be one of {CHAT_MODES}, got {c.chat_mode!r}")
        bad = [e for e in c.errors if e not in ERROR_KINDS + ("if_failed", "lang", "judge")]
        if bad:
            raise ValueError(f"unknown error kinds {bad}")
        if c.attempts < 1 or c.min_student_turns < 0 or c.followups < 0:
            raise ValueError("attempts >= 1, min_student_turns >= 0, followups >= 0")

    def validate_teachers(self, client_config: str) -> None:
        super().validate_teachers(client_config)
        from ..teacher import teacher_names

        names = teacher_names(self.config.student_config)
        if self.config.student not in names:
            raise ValueError(f"student {self.config.student!r} is not in {self.config.student_config} "
                             f"(known: {', '.join(names)})")

    # ------------------------------------------------------------------------------------------- student

    def student_url(self) -> str | None:
        return self.config.student_url or os.environ.get(self.config.student_url_env) or None

    def make_student(self, seed: int):
        from oellm_autoexp.traces.client import wait_ready

        from ..takeover import StudentClient
        from ..teacher import client_config, make_teacher

        url = self.student_url()
        t = make_teacher(client_config(self.config.student_config), self.config.student, url, seed_salt=seed)
        if url and self.config.wait_student_s > 0:
            for u in url.split(","):
                if not wait_ready(u.removesuffix("/v1"), timeout_s=self.config.wait_student_s):
                    raise RuntimeError(f"student server {u} not up after {self.config.wait_student_s} s")
        return StudentClient(t, think=self.config.student_think, max_tokens=self.config.student_max_tokens,
                             native_tools=self.config.student_native_tools)

    def base_meta(self, ctx, student) -> dict:
        return {"takeover": self.config.takeover, "inner": type(self.inner).__name__, "family": self.inner.stem,
                "student": self.config.student, "student_label": self.config.student_label,
                "student_model": student.model, "teacher": ctx.teacher.name}

    # ------------------------------------------------------------------------------------------- generate

    async def generate(self, items: list[dict], ctx) -> list[dict]:
        from oellm_autoexp.traces.synth.common import gather_limited

        student = self.make_student(int(ctx.seed))
        if self.kind == "session":
            skip = self.config.skip_facets
            todo = [it for it in items if str(it["id"]) not in ctx.skip and not any(
                (it.get("facets") or {}).get(k) in v for k, v in skip.items())]
            if ctx.n is not None:
                todo = todo[: int(ctx.n)]
            fn = self.session_item
        else:
            todo = self.chat_pool(items)
            todo = [it for it in todo if str(it["id"]) not in ctx.skip][: ctx.n if ctx.n is not None else None]
            fn = self.mtif_item if self.kind == "mtif" else self.bridge_item

        async def one(it):
            try:
                rec = await fn(it, ctx, student)
            except Exception as exc:  # noqa: BLE001 - one broken item must not lose the run
                rec = {"id": f"{it['id']}#{self.stem}", "item_id": str(it["id"]), "gen": self.stem, "keep": False,
                       "drop": [f"exception:{type(exc).__name__}"], "rows": [], "usage": {},
                       "meta": {**self.base_meta(ctx, student), "error": f"{type(exc).__name__}: {str(exc)[:400]}"}}
            rec.setdefault("item_id", str(it["id"]))
            rec["task"] = ctx.task
            if ctx.on_record:
                ctx.on_record(rec)
            return rec

        return list(await gather_limited([one(it) for it in todo], max(1, int(ctx.concurrency))))

    def record(self, it, ctx, student, row, drop, usage, **meta) -> dict:
        if row and not drop and not any(m.get("role") == "assistant" and m.get("train") is not False
                                        for m in row.get("messages") or []):
            drop = ["takeover:no_teacher_turn"]          # e.g. the conversation ended before the teacher's turn
        drop = sorted(set(drop))
        keep = bool(row) and not drop
        return {"id": f"{it['id']}#{self.stem}", "item_id": str(it["id"]), "gen": self.stem, "keep": keep,
                "drop": drop, "rows": [row] if (row and keep) else [], "usage": usage,
                "meta": {**self.base_meta(ctx, student), **meta}}

    # ------------------------------------------------------------------------------------------- sessions

    def inner_config(self, extra_rounds: int = 0):
        """The wrapped family's config for takeover runs: one session per design / one sample, no free follow-up
        (every assistant request must be a turn of the recorded conversation); pass 2 gets ``extra_rounds`` more
        assistant rounds (the replayed student rounds count against the episode budget)."""
        cfg = self.inner.config
        env = dict(cfg.env or {})
        env["free_followup"] = 0.0
        if extra_rounds:
            env["max_tool_rounds"] = int(env.get("max_tool_rounds", 24)) + extra_rounds
        kw: dict[str, Any] = {"env": env}
        names = {f.name for f in dataclasses.fields(cfg)}
        if "sessions_per_design" in names:
            kw["sessions_per_design"] = 1
        if "samples" in names:
            kw["samples"] = 1
        if "fc" in names and extra_rounds:
            fc = dict(cfg.fc or {})
            fc["max_tool_rounds"] = int(fc.get("max_tool_rounds", 10)) + extra_rounds
            kw["fc"] = fc
        return dataclasses.replace(cfg, **kw)

    async def session_item(self, it, ctx, student) -> dict:
        from .. import takeover as tk

        c = self.config
        mod = self.inner.module()
        cache: dict = {}
        tool_error = c.tool_error if c.tool_error is not None else type(self.inner).__name__ not in FAULT_FAMILIES

        def view(router):
            return dataclasses.replace(ctx, teacher=tk.TeacherView(ctx.teacher, router, cache),
                                       aux=tk.aux_view(ctx.aux, cache), on_record=None, skip=set(), n=None)

        async def run(router, cfg):
            rec = await mod.run_item(it, view(router), cfg)
            return rec[0] if isinstance(rec, list) else rec

        r1 = tk.RoutingClient(ctx.teacher.client, student=student)
        rec1 = await run(r1, self.inner_config())
        usage = tk.usage_synth({k: v for k, v in (rec1.get("usage") or {}).items() if k != "assistant"})
        tk.add_usage(usage, "student", r1.usage("student"))
        meta: dict = {"facets": it.get("facets"), "student_steps": len(r1.calls),
                      "student_drop_reasons": list(rec1.get("drop_reasons") or []),
                      "student_verify": (rec1.get("verify") or {}).get("ok")}
        if not rec1.get("conversation") and r1.calls:   # the rollout broke (student server / episode error)
            return self.record(it, ctx, student, None, ["takeover:student_error"], usage, error=rec1.get("error"),
                               **meta)
        if not rec1.get("conversation"):              # design / validation failed: no student involved
            return self.record(it, ctx, student, None, [str(x) for x in rec1.get("drop_reasons") or ["no_task"]],
                               usage, stage="design", error=rec1.get("error"), **meta)
        steps = tk.assistant_steps(rec1["conversation"])
        if len(steps) != len(r1.calls):
            return self.record(it, ctx, student, None, ["takeover:misaligned"], usage, **meta,
                               conv_steps=len(steps))
        errors = tk.session_errors(rec1, r1.calls, kinds=c.errors, tool_error=tool_error,
                                   repeat_limit=c.repeat_limit)
        meta.update(student_clean=not errors, errors=[e.to_dict() for e in errors[:8]],
                    first_error=errors[0].to_dict() if errors else None)
        err = tk.pick_takeover(errors, len(steps), c.takeover, str(it["id"]), int(ctx.seed))
        if err is None:
            if not errors and c.keep_clean and c.takeover != "never" and rec1.get("keep"):
                row = self.session_row(it, rec1, 0, meta)
                return self.record(it, ctx, student, row, [], usage, **meta, kept_clean=True)
            return self.record(it, ctx, student, None, ["student_clean" if not errors else "takeover:never"], usage,
                               **meta, **self.rollout(rec1.get("conversation")))
        candidates = [err]
        start = tk.turn_start(rec1["conversation"], err.step)
        if c.attempts > 1 and (err.mode == "keep" or start != err.step) and start >= c.min_student_turns:
            candidates.append(tk.StepError(start, err.kind, "replace", "turn_start"))
        last_reasons: list[str] = []
        for a, cand in enumerate(candidates[: c.attempts]):
            n_prefix = tk.n_prefix_of(cand)
            if n_prefix < c.min_student_turns:
                last_reasons = ["takeover:at_start"]
                continue
            r2 = tk.RoutingClient(ctx.teacher.client, replay=r1.calls, n_prefix=n_prefix)
            rec2 = await run(r2, self.inner_config(extra_rounds=n_prefix))
            for role, d in (rec2.get("usage") or {}).items():
                if role != "assistant":
                    tk.add_usage(usage, role, tk.usage_synth({role: d})[role])
            tk.add_usage(usage, "assistant", r2.usage("teacher"))
            att = {"takeover_step": cand.step, "takeover_mode": cand.mode, "error_kind": cand.kind,
                   "error_detail": cand.detail, "detector": "judge" if cand.kind == "judge" else "program",
                   "n_student_turns": n_prefix, "attempt": a, "replay_diverged": r2.diverged_at,
                   "takeover_turn": steps[min(cand.step, len(steps) - 1)]["turn"]}
            if rec2.get("error") or not rec2.get("conversation"):
                last_reasons = ["takeover:error"]
                meta.update(att, teacher_error=str(rec2.get("error"))[:300])
                continue
            reasons = tk.teacher_side_reasons(rec2, n_prefix)
            if r2.diverged_at is not None and c.drop_diverged:
                reasons.append("takeover:replay_diverged")
            leak = [p for call in r2.calls if call["who"] == "teacher" for p in tk.leak_problems(call.get("text"))]
            reasons += leak
            meta.update(att, teacher_drop_reasons=reasons, teacher_verify=(rec2.get("verify") or {}).get("ok"))
            if not reasons and (rec2.get("verify") or {}).get("ok", True):
                try:
                    row = self.session_row(it, rec2, n_prefix, meta)
                except Exception as exc:  # noqa: BLE001 - convert.Rejected / bad call
                    last_reasons = [f"format:{str(exc)[:60]}"]
                    continue
                return self.record(it, ctx, student, row, [], usage, **meta)
            last_reasons = ["takeover:failed"] + [r for r in reasons if r.startswith(("note_leak", "takeover:"))]
        return self.record(it, ctx, student, None, last_reasons or ["takeover:failed"], usage, **meta,
                           **self.rollout(rec1.get("conversation")))

    def rollout(self, msgs) -> dict:
        if not (self.config.store_rollout and msgs):
            return {}
        return {"rollout": [{k: v for k, v in m.items() if k != "train"} for m in msgs]}

    def session_row(self, it, rec, n_student: int, meta: dict) -> dict:
        from oellm_autoexp.traces.synth.common import conv_row

        from ..takeover import row_messages

        msgs = row_messages(rec["conversation"], n_student)
        return conv_row(f"{it['id']}#{self.stem}", f"synth_{self.stem}", msgs, language="en",
                        teacher=rec.get("teacher"), student_turns=n_student, takeover_step=meta.get("takeover_step"),
                        error_kind=meta.get("error_kind"), family=self.inner.stem, facets=it.get("facets"))

    # ------------------------------------------------------------------------------------------- chat

    def chat_kwargs(self) -> dict:
        from ..teacher import client_config

        cc = client_config(self.inner.config.client_config) if self.inner.config.client_config else {}
        return self.inner.run_kwargs(cc)

    def chat_pool(self, items: list[dict]) -> list[dict]:
        from oellm_autoexp.traces.synth.common import EU_LANGS, prompt_lang, prompt_of

        kw = self.chat_kwargs()
        if self.kind == "bridge":
            from oellm_autoexp.traces.synth.bridge import eu_items

            pool = eu_items(items, kw.get("langs") or EU_LANGS)
            random.Random(0).shuffle(pool)
            return pool
        out = []
        for it in items:
            p = prompt_of(it).strip()
            if p and len(p) <= int(kw.get("max_prompt_chars") or 1500) and \
                    prompt_lang(p, allowed=("en",)) == "en" and not (it.get("verifier") or {}).get("constraints"):
                out.append({"id": str(it["id"]), "prompt": p, "source": it.get("source", "")})
        return out

    async def student_turn(self, student, msgs, think: bool, key, u):
        """One student reply in the synth ``Reply`` form (role ``student`` in the usage)."""
        from oellm_autoexp.traces.synth.common import Reply

        turn_think = None if think else False          # think rows: the template decides (no flag, no prefill)
        try:
            t = await student.generate([{"role": m["role"], "content": m["content"]} for m in msgs],
                                       {"seed": student.t.seed("student", *key)}, think=turn_think)
        except Exception as e:  # noqa: BLE001
            return Reply("", "", "error", {}, error=f"{type(e).__name__}: {str(e)[:200]}"), True
        u.add("student", t.usage)
        return Reply(t.content, t.reasoning, t.finish_reason, t.usage), t.think_closed

    async def judge_first_bad(self, ctx, msgs, n_student: int, key, u) -> int | None:
        """[optional] the cross-family judge's first bad assistant turn of a clean chat rollout (None = all good)."""
        if not (self.config.judge_turns and ctx.judge is not None):
            return None
        from ..takeover import JUDGE_PROMPT

        conv = "\n\n".join(f"[{i}] {m['role'].upper()}: {m['content'][:4000]}" for i, m in enumerate(msgs))
        val, _rep = await ctx.judge.ask_json([{"role": "user", "content": JUDGE_PROMPT.format(conversation=conv)}],
                                             key=(*key, "judge_turns"), usage=u, role="judge")
        if not isinstance(val, dict) or val.get("first_bad") is None:
            return None
        try:
            idx = int(val["first_bad"])
        except (TypeError, ValueError):
            return None
        asst = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
        return asst.index(idx) if idx in asst and asst.index(idx) < n_student else None

    async def mtif_item(self, it, ctx, student) -> dict:
        from oellm_autoexp.rl.rewards.instruction import check_constraints
        from oellm_autoexp.traces.schema import stable_hash
        from oellm_autoexp.traces.synth import mtif
        from oellm_autoexp.traces.synth.common import Usage, check_assistant, conv_row, message

        from ..takeover import CHAT_NOTE, leak_problems

        c, kw = self.config, self.chat_kwargs()
        u = Usage()
        seed = int(ctx.seed)
        steps = mtif.plan(it["id"], it["prompt"], seed, tuple(kw.get("turns") or (2, 4)))
        think = random.Random(stable_hash(seed, it["id"], "mode")).random() < float(kw.get("think_frac", 0.5))
        retries = int(kw.get("retries", 2))
        rnd_turn = None
        if c.takeover == "random_step":
            rnd_turn = random.Random(stable_hash(seed, it["id"], "takeover_step")).randrange(len(steps))

        def checks(m, prob, k):
            if m is not None:
                ok = check_constraints(m["content"], steps[k]["constraints"])
                if not all(ok):
                    prob.append(f"if_failed:{steps[k]['constraints'][ok.index(False)]['type']}")
                prev = [x for x in msgs if x["role"] == "assistant"]
                if steps[k]["kind"] == "revise" and prev and prev[-1]["content"].strip() == m["content"].strip():
                    prob.append("unchanged_revision")
            return prob

        msgs: list[dict] = []
        n_student, err, taken = 0, None, None
        student_think_used = []
        for k, st in enumerate(steps):
            msgs.append(message("user", st["user"]))
            prompt_text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            if taken is None:
                if rnd_turn is not None and k == rnd_turn:
                    err, taken = {"turn": k, "kind": "random", "detail": ""}, "replace"
                else:
                    rep, closed = await self.student_turn(student, msgs, think, (it["id"], "mtif", k), u)
                    if rep.error:
                        return self.record(it, ctx, student, None, ["takeover:student_error"], u.to_dict(),
                                           error=rep.error, turns=len(steps), think=think)
                    has_r = bool((rep.reasoning or "").strip())
                    m, prob = check_assistant(rep, prompt_text, has_r, "en")
                    if not closed:
                        prob.append("unclosed_think")
                    prob = checks(m, prob, k)
                    if not prob:
                        m["train"] = False
                        msgs.append(m)
                        n_student += 1
                        student_think_used.append(has_r)
                        continue
                    err = {"turn": k, "kind": prob[0].split(":")[0], "detail": ",".join(prob)[:200]}
                    if c.takeover == "never":
                        break
                    keep = c.chat_mode == "keep" and m is not None and k < len(steps) - 1
                    if keep:
                        m["train"] = False
                        msgs.append(m)
                        n_student += 1
                        taken = "keep"
                        continue
                    taken = "replace"
                    if n_student < c.min_student_turns:      # no student state before it: plain teacher data
                        break
            # the teacher answers turn k (after a keep, from the next turn on)
            send = [{"role": m["role"], "content": m["content"]} for m in msgs]
            if taken == "keep":
                send = [{"role": "system", "content": CHAT_NOTE}] + send
            ok_m, last = None, ["rejected"]
            for r in range(retries + 1):
                rep = await ctx.teacher.ask(send, think=think, key=(it["id"], "takeover_mtif", k, r), usage=u)
                m, prob = check_assistant(rep, prompt_text, think, "en")
                prob = checks(m, prob, k)
                if m is not None and taken == "keep":
                    prob += leak_problems((m.get("reasoning_content") or "") + "\n" + m["content"])
                if m is not None and not prob:
                    ok_m = m
                    break
                last = prob or ["rejected"]
                last_text = ((rep.reasoning or "")[-600:] + "\n---\n" + (rep.content or "")[:600]) if rep else ""
            if ok_m is None:
                return self.record(it, ctx, student, None, ["takeover:failed"], u.to_dict(), teacher_last=last_text,
                                   turns=len(steps),
                                   think=think, student_clean=False, first_error=err, teacher_problems=last[:4],
                                   n_student_turns=n_student, takeover_mode=taken, **self.rollout(msgs))
            msgs.append(ok_m)
        meta = {"turns": len(steps), "think": think, "constraints": [s["name"] for s in steps],
                "student_clean": err is None, "first_error": err, "error_kind": (err or {}).get("kind"),
                "takeover_turn": (err or {}).get("turn"), "takeover_mode": taken, "n_student_turns": n_student,
                "student_thought": student_think_used, "detector": "program"}
        if err is None:
            bad = await self.judge_first_bad(ctx, msgs, n_student, (it["id"],), u)
            if bad is not None:
                meta.update(detector="judge", judge_first_bad=bad)
            drop = [] if (c.keep_clean and c.takeover != "never") else ["student_clean"]
            row = None
            if not drop:
                for m in msgs:
                    m.pop("train", None)
                row = conv_row(f"{it['id']}#{self.stem}", f"synth_{self.stem}", msgs, language="en",
                               thinking_level="medium" if think else "no_think", **meta)
            return self.record(it, ctx, student, row, drop, u.to_dict(), **meta, **({} if row else self.rollout(msgs)))
        if c.takeover == "never":
            return self.record(it, ctx, student, None, ["takeover:never"], u.to_dict(), **meta, **self.rollout(msgs))
        if n_student < c.min_student_turns:
            return self.record(it, ctx, student, None, ["takeover:at_start"], u.to_dict(), **meta, **self.rollout(msgs))
        row = conv_row(f"{it['id']}#{self.stem}", f"synth_{self.stem}", msgs, language="en",
                       thinking_level="medium" if think else "no_think", teacher=ctx.teacher.name,
                       student_turns=n_student, **{k: v for k, v in meta.items() if k not in ("teacher",)})
        return self.record(it, ctx, student, row, [], u.to_dict(), **meta)

    async def bridge_item(self, it, ctx, student) -> dict:
        from oellm_autoexp.traces.schema import stable_hash
        from oellm_autoexp.traces.synth import bridge
        from oellm_autoexp.traces.synth.common import (Usage, check_assistant, conv_row, lang_name, lang_problems,
                                                       message)

        from ..takeover import leak_problems

        c, kw = self.config, self.chat_kwargs()
        u = Usage()
        seed = int(ctx.seed)
        lang = it["lang"]
        policy = {k: kw[k] for k in ("conditions", "other_langs", "other_input", "instr_system", "free_hidden_note")
                  if kw.get(k) is not None}
        if "other_langs" in policy:
            policy["other_langs"] = tuple(policy["other_langs"])
        plan = bridge.plan_condition(str(it["id"]), lang, seed, **policy)
        row_msgs, tmsgs = bridge.build_messages(it["prompt"], lang, plan)
        hidden = [m for m in tmsgs if m["role"] == "system" and not any(
            r["role"] == "system" and r["content"] == m["content"] for r in row_msgs)]
        think = plan["condition"] != "nothink_flag"
        judge = ctx.aux if kw.get("lang_judge", True) else None
        n_turns = 1 + int(c.followups)
        rnd_turn = random.Random(stable_hash(seed, it["id"], "takeover_step")).randrange(n_turns) \
            if c.takeover == "random_step" else None
        msgs = list(row_msgs)
        n_student, err, taken = 0, None, None
        pending_q = None                 # keep mode: the next user turn, written before the failed reply is kept

        async def problems(rep, prompt_text, k, who, closed=True):
            has_r = bool((rep.reasoning or "").strip())
            m, prob = check_assistant(rep, prompt_text, think if who == "teacher" else has_r, lang, it["prompt"])
            if not closed:
                prob.append("unclosed_think")
            if m is None:
                return m, prob, None
            prob += (await bridge.answer_lang_check(m.get("content") or "", lang, judge, (it["id"], k, who), u))[0]
            rl = None
            if think and (m.get("reasoning_content") or "").strip():
                rp, rl, _how = await bridge.reasoning_check(m["reasoning_content"], lang, plan, judge,
                                                            (it["id"], k, who), u)
                prob += rp
            elif think and who == "teacher":
                prob.append("no_reasoning")
            return m, prob, rl

        for k in range(n_turns):
            if k > 0:
                q = pending_q or await self.write_followup(ctx, msgs, lang, (it["id"], k), u)
                pending_q = None
                if q is None:
                    break
                msgs.append(message("user", q))
            prompt_text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            if taken is None:
                if rnd_turn is not None and k == rnd_turn:
                    err, taken = {"turn": k, "kind": "random", "detail": ""}, "replace"
                else:
                    rep, closed = await self.student_turn(student, msgs, think, (it["id"], "bridge", k), u)
                    if rep.error:
                        return self.record(it, ctx, student, None, ["takeover:student_error"], u.to_dict(),
                                           error=rep.error, lang=lang)
                    m, prob, _rl = await problems(rep, prompt_text, k, "student", closed)
                    if not prob:
                        m["train"] = False
                        msgs.append(m)
                        n_student += 1
                        continue
                    err = {"turn": k, "kind": prob[0].split(":")[0], "detail": ",".join(prob)[:200]}
                    if c.takeover == "never":
                        break
                    if c.chat_mode == "keep" and m is not None and k < n_turns - 1:
                        # keep needs a next user turn: write it now; if that fails, replace instead
                        pending_q = await self.write_followup(ctx, msgs + [m], lang, (it["id"], k + 1), u)
                        if pending_q is not None:
                            m["train"] = False
                            msgs.append(m)
                            n_student += 1
                            taken = "keep"
                            continue
                    taken = "replace"
                    if n_student < c.min_student_turns:      # no student state before it: plain teacher data
                        break
            send = hidden + [{"role": m["role"], "content": m["content"]} for m in msgs]
            if taken == "keep":
                note = (f"(Note for you only, not part of the conversation: an earlier assistant reply in this "
                        f"conversation was not written in {lang_name(lang)} or broke the user's language instructions. "
                        f"Reply in {lang_name(lang)} from now on and follow every instruction about the reasoning "
                        f"language. Never mention this note.)")
                send = [{"role": "system", "content": note}] + send
            ok_m, last = None, ["rejected"]
            for r in range(int(kw.get("retries", 0) or 0) + 1):
                rep = await ctx.teacher.ask(send, think=think, key=(it["id"], "takeover_bridge", k, r), usage=u)
                m, prob, _rl = await problems(rep, prompt_text, k, "teacher")
                if m is not None and (taken == "keep" or hidden):
                    prob += leak_problems((m.get("reasoning_content") or "") + "\n" + m["content"])
                if m is not None and not prob:
                    ok_m = m
                    break
                last = prob or ["rejected"]
                last_text = ((rep.reasoning or "")[-600:] + "\n---\n" + (rep.content or "")[:600]) if rep else ""
            if ok_m is None:
                return self.record(it, ctx, student, None, ["takeover:failed"], u.to_dict(), teacher_last=last_text,
                                   lang=lang,
                                   first_error=err, student_clean=False, teacher_problems=last[:4],
                                   n_student_turns=n_student, takeover_mode=taken,
                                   reasoning_condition=plan["condition"], **self.rollout(msgs))
            msgs.append(ok_m)
        meta = {"lang": lang, "turns": sum(m["role"] == "user" for m in msgs), "reasoning_condition": plan["condition"],
                "instructed_reasoning_lang": plan["instructed"], "student_clean": err is None, "first_error": err,
                "error_kind": (err or {}).get("kind"), "takeover_turn": (err or {}).get("turn"),
                "takeover_mode": taken, "n_student_turns": n_student, "detector": "program"}
        if err is None:
            bad = await self.judge_first_bad(ctx, msgs, n_student, (it["id"],), u)
            if bad is not None:
                meta.update(detector="judge", judge_first_bad=bad)
            drop = [] if (c.keep_clean and c.takeover != "never") else ["student_clean"]
            row = None
            if not drop:
                for m in msgs:
                    m.pop("train", None)
                row = conv_row(f"{it['id']}#{self.stem}", f"synth_{self.stem}", msgs, language=lang, **meta)
            return self.record(it, ctx, student, row, drop, u.to_dict(), **meta, **({} if row else self.rollout(msgs)))
        if c.takeover == "never":
            return self.record(it, ctx, student, None, ["takeover:never"], u.to_dict(), **meta, **self.rollout(msgs))
        if n_student < c.min_student_turns:
            return self.record(it, ctx, student, None, ["takeover:at_start"], u.to_dict(), **meta, **self.rollout(msgs))
        row = conv_row(f"{it['id']}#{self.stem}", f"synth_{self.stem}", msgs, language=lang, format="bridge",
                       teacher=ctx.teacher.name, student_turns=n_student,
                       thinking_level="medium" if think else "no_think", **meta)
        return self.record(it, ctx, student, row, [], u.to_dict(), **meta)

    async def write_followup(self, ctx, msgs, lang, key, u) -> str | None:
        """The user's next message in ``lang`` (aux teacher, no-think), LID-checked; None = end the conversation."""
        from oellm_autoexp.traces.synth.common import lang_name, lang_problems

        from ..takeover import FOLLOWUP_PROMPT

        conv = "\n\n".join(f"{m['role'].upper()}: {m['content'][:3000]}" for m in msgs if m["role"] != "system")
        rep = await ctx.aux.ask([{"role": "user", "content": FOLLOWUP_PROMPT.format(lang=lang_name(lang),
                                                                                  conversation=conv)}],
                                think=False, key=(*key, "followup"), usage=u, role="user_sim", max_tokens=600)
        text = (rep.content or "").strip().strip('"').strip()
        if rep.error or not text or lang_problems(text, lang):
            return None
        return text


__all__ = ["TakeoverGenerator", "TakeoverGeneratorConfig", "TAKEOVER_MODES"]
