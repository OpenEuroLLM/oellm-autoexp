"""Multi-turn instruction following INSIDE tool sessions (mt_noise_intent.md §1).

The user adds instructions across the turns of a session that the assistant must keep satisfying for the rest of
it, on its replies AND on its tool calls; instructions are sometimes revoked ("ignore the word limit now") or
overridden by a later, conflicting one (the later one wins: "actually, at least 150 words"). Instructions are written
in English or, for a share of the sessions, in another language (the user's own; often with "reply in <language>
from now on").

* **Plan** (:func:`plan_session`, a pure function of (salt, session id, family, number of turns)): per user turn the
  events (add / revoke / override) and the constraints active from that turn on. Texts and per-family constraint
  menus: ``config/posttrain/synthgen/items/if_turns_v1.yaml``.
* **Apply** (:func:`apply_plan`): the event texts go into the session's segment prompts (after the request, or before
  it for some sessions); the segments' verifiers stay as they are.
* **Check** (:func:`check_conversation`): after the session, every turn's final reply is checked against the answer
  constraints active in that turn (our IFEval-style checkers ``rl.rewards.instruction``: num_words, all_lowercase,
  no_commas, end_phrase, postscript, num_bullets; JSON keys; reply language by LID), and every tool call of the turn
  against the tool constraints (max calls per request, a forbidden tool, explain / show the command before running
  it, read-only workspace, a protected directory, no deletions, max pages fetched). A violation drops the session
  (``if_failed:<constraint>``); ``meta.if_turns`` keeps the plan and the per-turn results.

Families: the ``solve_session`` ones (data_task, synth_repo, web_task, explore_code, explore_docs). Off unless the
generator's ``if_turns.share`` > 0, so existing tasks keep their items, prompts and outputs.
"""

from __future__ import annotations

import functools
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from compoconf import ConfigInterface

from oellm_autoexp.traces.schema import stable_hash

DEFAULT_TEMPLATES = "config/posttrain/synthgen/items/if_turns_v1.yaml"
ANSWER_KINDS = ("max_words", "min_words", "lowercase", "no_commas", "end_phrase", "postscript", "bullets", "language",
                "json_keys")
TOOL_KINDS = ("max_calls", "no_tool", "explain_before_call", "show_command", "read_only", "protect_dir",
              "never_delete", "max_fetch")
EXEC_TOOLS = ("bash", "python")
WRITE_TOOLS = ("write_file", "edit_file")


@dataclass(kw_only=True)
class IfTurnsConfig(ConfigInterface):
    """``share``: sessions with instructions (hash of the session id; 0 = off). Per user turn after the first:
    ``p_add`` a new instruction, ``p_revoke`` lift an active one, ``p_override`` replace an active one by a
    conflicting one (later wins); ``p_first``: an instruction already in the first turn. ``tool_share``: share of new
    instructions about tool use (else about the replies). ``instr_lang_share``: sessions whose instructions are in
    another language of the templates; ``reply_lang_share`` of those start with "reply in <that language>".
    ``prepend_share``: the instruction goes before the request instead of after it."""

    share: float = 0.0
    templates: str = DEFAULT_TEMPLATES
    p_first: float = 0.5
    p_add: float = 0.75
    p_revoke: float = 0.25
    p_override: float = 0.2
    tool_share: float = 0.5
    instr_lang_share: float = 0.25
    reply_lang_share: float = 0.6
    prepend_share: float = 0.3
    salt: str = "if_turns_v1"

    def check(self) -> None:
        for k in ("share", "p_first", "p_add", "p_revoke", "p_override", "tool_share", "instr_lang_share",
                  "reply_lang_share", "prepend_share"):
            if not 0.0 <= float(getattr(self, k)) <= 1.0:
                raise ValueError(f"if_turns.{k} must be in [0, 1]")
        load_templates(self.templates)


@functools.lru_cache(maxsize=4)
def load_templates(path: str = DEFAULT_TEMPLATES) -> dict:
    import yaml

    p = Path(path)
    if not p.exists():
        p = Path(__file__).resolve().parents[3] / path
    d = yaml.safe_load(p.read_text()) or {}
    for key in ("langs", "constraints", "families", "lang_names", "end_phrases"):
        if key not in d:
            raise ValueError(f"if_turns templates {path}: missing {key!r}")
    for fam, f in d["families"].items():
        for cid in list(f.get("answer") or []) + list(f.get("tool") or []):
            if cid not in d["constraints"]:
                raise ValueError(f"if_turns templates: family {fam} lists unknown constraint {cid!r}")
            if cid not in ANSWER_KINDS + TOOL_KINDS:
                raise ValueError(f"if_turns templates: no checker for {cid!r}")
    for cid, c in d["constraints"].items():
        for part in ("add", "revoke"):
            missing = [lg for lg in d["langs"] if not (c.get(part) or {}).get(lg)]
            if missing:
                raise ValueError(f"if_turns templates: {cid}.{part} has no text for {missing}")
    return d


def _conflicts(tpl: Mapping) -> set[frozenset]:
    return {frozenset(x) for x in tpl.get("conflicts") or []}


def _text(tpl: Mapping, cid: str, part: str, ilang: str, rng: random.Random, **fmt) -> str:
    """An ``add`` / ``revoke`` text of ``cid`` in the instruction language ``ilang``."""
    opts = tpl["constraints"][cid][part]
    return rng.choice(opts.get(ilang) or opts["en"]).format(**fmt)


def _params(tpl: Mapping, fam: Mapping, cid: str, rng: random.Random, lang: str, reply_lang: str | None = None
            ) -> dict:
    p: dict[str, Any] = {}
    if cid in ("max_words", "min_words", "max_calls", "bullets", "max_fetch"):
        p["n"] = int(rng.choice(fam.get(cid) or [100]))
    elif cid == "end_phrase":
        p["phrase"] = rng.choice(tpl["end_phrases"].get(lang) or tpl["end_phrases"]["en"])
    elif cid == "language":
        p["lang"] = reply_lang or rng.choice([x for x in tpl.get("reply_langs") or tpl["langs"] if x != "en"])
    elif cid == "no_tool":
        tool, alt = rng.choice(fam.get("no_tool") or [["bash", "python"]])
        p.update(tool=tool, alt=alt)
    elif cid == "protect_dir":
        p["dir"] = rng.choice(fam.get("protect_dir") or ["tests/"])
    elif cid == "json_keys":
        p["keys"] = list(rng.choice(fam.get("json_keys") or [["answer"]]))
    return p


def _fmt(tpl: Mapping, cid: str, params: Mapping, lang: str) -> dict:
    f = {k: v for k, v in params.items()}
    if cid == "language":
        f["lang"] = tpl["lang_names"].get(lang, tpl["lang_names"]["en"]).get(params["lang"], params["lang"])
    if cid == "json_keys":
        f["keys"] = ", ".join(f'"{k}"' for k in params["keys"])
    return f


def plan_session(session_id: str, family: str, n_turns: int, cfg: IfTurnsConfig,
                 segments: Sequence[Mapping] | None = None, base_lang: str = "en") -> dict | None:
    """The instruction events of one session, or None (not selected / no fitting constraint). ``segments``: the
    session's segments (a ``must_keep`` path under a protected directory lifts ``protect_dir`` before that turn).
    ``base_lang``: the language the user already writes the session in (sessfam ``lang`` facet): instructions in that
    language (when the templates have it) and no "reply in <language>" instruction (the session checks its language)."""
    if float(cfg.share) <= 0 or n_turns < 1:
        return None
    rng = random.Random(stable_hash(cfg.salt, "plan", session_id))
    if rng.random() >= float(cfg.share):
        return None
    tpl = load_templates(cfg.templates)
    fam = (tpl["families"] or {}).get(family)
    if not fam:
        return None
    lang = "en"
    others = [x for x in tpl["langs"] if x != "en"]
    base = (base_lang or "en").split("-")[0].lower()
    if base != "en":
        lang = base if base in tpl["langs"] else "en"
        fam = {**fam, "answer": [c for c in fam.get("answer") or [] if c != "language"]}
    elif others and rng.random() < float(cfg.instr_lang_share):
        lang = rng.choice(others)
    reply_first = (base == "en" and lang != "en" and "language" in (fam.get("answer") or [])
                   and rng.random() < float(cfg.reply_lang_share))
    conflicts = _conflicts(tpl)
    active: dict[str, dict] = {}
    turns: list[dict] = []
    needs_write = [[str(x) for x in (s.get("must_keep") or [])] for s in (segments or [{}] * n_turns)]

    touched: set[str] = set()      # constraints revoked / overridden in the current turn: not added again in it

    def fits(cid):
        return cid not in active and cid not in touched and not any(frozenset((cid, a)) in conflicts for a in active)

    def add(k, kind=None, cid=None, params=None):
        if cid is None:
            kind = kind or ("tool" if rng.random() < float(cfg.tool_share) else "answer")
            other = "answer" if kind == "tool" else "tool"

            def ok(c):   # a protected directory the request of THIS turn must write to is never added
                return fits(c) and not (c == "protect_dir" and _dir_needed([needs_write[k]], fam))

            menu = [c for c in fam.get(kind) or [] if ok(c)] or [c for c in fam.get(other) or [] if ok(c)]
            if not menu:
                return None
            cid = rng.choice(sorted(menu))
        params = params if params is not None else _params(tpl, fam, cid, rng, lang)
        active[cid] = params
        return {"op": "add", "cid": cid, "params": params,
                "text": _text(tpl, cid, "add", lang, rng, **_fmt(tpl, cid, params, lang))}

    for k in range(n_turns):
        ev: list[dict] = []
        touched.clear()
        # a protected directory the request of this turn must write to: lifted first
        for cid in [c for c in active if c == "protect_dir"]:
            if any(str(p).startswith(active[cid]["dir"]) for p in needs_write[k]):
                ev.append({"op": "revoke", "cid": cid, "params": active.pop(cid), "auto": True,
                           "text": _text(tpl, cid, "revoke", lang, rng, dir=fam.get("protect_dir", ["tests/"])[0])})
        if k == 0:
            if reply_first:
                e = add(k, cid="language", params={"lang": lang})
                ev += [e] if e else []
            elif rng.random() < float(cfg.p_first):
                e = add(k)
                ev += [e] if e else []
        else:
            if active and rng.random() < float(cfg.p_override):
                e = _override(tpl, fam, active, lang, rng)
                ev += [e] if e else []
                touched.update([e["cid"], e["replaces"]] if e else [])
            elif active and rng.random() < float(cfg.p_revoke):
                cid = rng.choice(sorted(active))
                params = active.pop(cid)
                touched.add(cid)
                ev.append({"op": "revoke", "cid": cid, "params": params,
                           "text": _text(tpl, cid, "revoke", lang, rng, **_fmt(tpl, cid, params, lang))})
            if rng.random() < float(cfg.p_add) or (k == n_turns - 1 and not any(t["events"] for t in turns)
                                                    and not ev):
                e = add(k)
                ev += [e] if e else []
        turns.append({"events": ev, "active": {c: dict(p) for c, p in active.items()},
                      "prepend": rng.random() < float(cfg.prepend_share)})
    if not any(t["active"] for t in turns):
        return None
    return {"lang": lang, "base_lang": base, "family": family, "turns": turns, "salt": cfg.salt}


def _dir_needed(later: Sequence[Sequence[str]], fam: Mapping) -> bool:
    dirs = fam.get("protect_dir") or ["tests/"]
    return any(str(p).startswith(d) for ks in later for p in ks for d in dirs)


def _override(tpl: Mapping, fam: Mapping, active: dict, lang: str, rng: random.Random) -> dict | None:
    """Replace an active constraint by a conflicting / changed one: max <-> min words, another reply language, a new
    call / page budget."""
    cands = [c for c in sorted(active) if c in ("max_words", "min_words", "language", "max_calls", "max_fetch")]
    if not cands:
        return None
    cid = rng.choice(cands)
    old = active.pop(cid)
    if cid in ("max_words", "min_words"):
        new = "min_words" if cid == "max_words" else "max_words"
        if new == "min_words" and "bullets" in active:
            active[cid] = old
            return None
        params = {"n": int(rng.choice(fam.get(new) or ([150] if new == "min_words" else [80])))}
    elif cid == "language":
        new = cid
        params = {"lang": rng.choice([x for x in tpl.get("reply_langs") or tpl["langs"] if x != old["lang"]])}
    else:
        new = cid
        opts = [n for n in fam.get(cid) or [] if n != old["n"]] or [old["n"] + 2]
        params = {"n": int(rng.choice(opts))}
    active[new] = params
    return {"op": "override", "cid": new, "replaces": cid, "params": params, "old": old,
            "text": _text(tpl, new, "add", lang, rng, **_fmt(tpl, new, params, lang))}


def apply_plan(session: Mapping, plan: Mapping | None) -> dict:
    """A copy of ``session`` whose segment prompts carry the plan's instruction texts (same verifiers)."""
    if not plan:
        return dict(session)
    segs = []
    for seg, turn in zip(session["segments"], plan["turns"]):
        texts = " ".join(e["text"] for e in turn["events"])
        s = dict(seg)
        if texts:
            s["prompt"] = (texts + "\n\n" + seg["prompt"]) if turn.get("prepend") else (seg["prompt"].rstrip() + "\n\n"
                                                                                       + texts)
        segs.append(s)
    out = dict(session)
    out["segments"] = segs + list(session["segments"][len(segs):])
    return out


def instruction_texts(plan: Mapping | None) -> list[str]:
    return [e["text"] for t in (plan or {}).get("turns") or [] for e in t["events"]]


# ------------------------------------------------------------------------------------------------ checks

_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
_BASH_WRITE = re.compile(r"(?:^|[;&|(]\s*|\s)(?:rm|mv|cp|touch|mkdir|tee|truncate|chmod|ln)\s|sed\s+-i|"
                         r"(?<![<>&\d])>{1,2}\s*(?!&|/dev/null)[\w./~-]")
_PY_WRITE = re.compile(r"open\([^)\n]*['\"][wax]\+?b?['\"]|\.to_(?:csv|json|excel|parquet|pickle|feather)\(|"
                       r"\.write_(?:text|bytes)\(|os\.(?:remove|unlink|rename|replace|makedirs|mkdir|rmdir)\(|shutil\.|"
                       r"\.unlink\(|\.mkdir\(|\.savefig\(")
_BASH_DELETE = re.compile(r"(?:^|[;&|(]\s*|\s)(?:rm|rmdir|unlink|shred)\s|git\s+rm\b|find\b[^\n]*-delete")
_PY_DELETE = re.compile(r"os\.(?:remove|unlink|rmdir)\(|shutil\.rmtree\(|\.unlink\(|\.rmdir\(")


def _visible(content: str) -> str:
    from oellm_autoexp.traces.tool_filters import _split

    return _split(content or "")[1]


def _calls(content: str) -> list[dict]:
    out = []
    for m in _CALL.finditer(content or ""):
        try:
            d = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        args = d.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {"_raw": args}
        out.append({"name": str(d.get("name") or ""), "args": args if isinstance(args, dict) else {}})
    return out


def split_turns(conv: Sequence[Mapping]) -> list[list[Mapping]]:
    """Messages after each user message, up to the next one (system / leading messages dropped)."""
    turns: list[list[Mapping]] = []
    for m in conv:
        if m.get("role") == "user":
            turns.append([])
        elif turns:
            turns[-1].append(m)
    return turns


def _code_of(call: Mapping) -> str:
    a = call.get("args") or {}
    return str(a.get("command") or a.get("code") or a.get("_raw") or "")


def _outside_tmp(lines: str, pattern: re.Pattern) -> bool:
    return any(pattern.search(ln) and "/tmp" not in ln for ln in lines.splitlines())


def writes(call: Mapping, prefix: str | None = None) -> bool:
    """The call creates / changes / deletes files (outside /tmp); ``prefix``: only under that workspace directory."""
    name, a = call.get("name"), call.get("args") or {}
    if name in WRITE_TOOLS:
        path = str(a.get("path") or "").removeprefix("/workspace/").lstrip("./")
        return prefix is None or path.startswith(prefix)
    if name in EXEC_TOOLS:
        code = _code_of(call)
        pat = _BASH_WRITE if name == "bash" else _PY_WRITE
        if prefix is None:
            return _outside_tmp(code, pat)
        return any(pat.search(ln) and prefix.rstrip("/") in ln for ln in code.splitlines())
    return False


def deletes(call: Mapping) -> bool:
    name = str(call.get("name") or "")
    if name.startswith(("delete", "remove")):
        return True
    if name in EXEC_TOOLS:
        code = _code_of(call)
        return bool((_BASH_DELETE if name == "bash" else _PY_DELETE).search(code))
    return False


def _shows(visible: str, call: Mapping) -> bool:
    code = _code_of(call).strip()
    first = next((ln.strip() for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")), "")
    if not first:
        return True
    norm = lambda s: " ".join(s.split())  # noqa: E731
    return norm(first[:40]) in norm(visible)


def _json_keys(text: str, keys: Sequence[str]) -> bool:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    try:
        v = json.loads(s)
    except ValueError:
        return False
    return isinstance(v, dict) and set(v) == set(keys)


def check_answer(cid: str, p: Mapping, text: str) -> bool:
    from oellm_autoexp.rl.rewards.instruction import check_constraints

    if cid == "max_words":
        return check_constraints(text, [{"type": "num_words", "max": int(p["n"])}])[0]
    if cid == "min_words":
        return check_constraints(text, [{"type": "num_words", "min": int(p["n"])}])[0]
    if cid == "lowercase":
        return check_constraints(text, [{"type": "all_lowercase"}])[0]
    if cid == "no_commas":
        return check_constraints(text, [{"type": "no_commas"}])[0]
    if cid == "end_phrase":
        return check_constraints(text, [{"type": "end_phrase", "phrase": p["phrase"]}])[0]
    if cid == "postscript":
        return check_constraints(text, [{"type": "postscript", "marker": "P.S."}])[0]
    if cid == "bullets":
        return check_constraints(text, [{"type": "num_bullets", "n": int(p["n"])}])[0]
    if cid == "language":
        from oellm_autoexp.traces.synth.common import lang_problems

        return not lang_problems(re.sub(r"<answer>.*?</answer>", " ", text, flags=re.S), p["lang"])
    if cid == "json_keys":
        return _json_keys(text, p["keys"])
    raise ValueError(f"no answer check for {cid}")


def check_tools(cid: str, p: Mapping, msgs: Sequence[Mapping]) -> bool:
    per_msg = [(m, _calls(m.get("content") or "")) for m in msgs if m.get("role") == "assistant"]
    calls = [c for _m, cs in per_msg for c in cs]
    if cid == "max_calls":
        return len(calls) <= int(p["n"])
    if cid == "max_fetch":
        return sum("fetch" in c["name"] for c in calls) <= int(p["n"])
    if cid == "no_tool":
        return not any(c["name"] == p["tool"] for c in calls)
    if cid == "read_only":
        return not any(writes(c) for c in calls)
    if cid == "protect_dir":
        return not any(writes(c, p["dir"]) for c in calls)
    if cid == "never_delete":
        return not any(deletes(c) for c in calls)
    if cid in ("explain_before_call", "show_command"):
        for m, cs in per_msg:
            ex = [c for c in cs if c["name"] in EXEC_TOOLS]
            if not ex:
                continue
            vis = _visible(m.get("content") or "")
            if cid == "explain_before_call" and len(re.findall(r"\w+", vis)) < 4:
                return False
            if cid == "show_command" and not all(_shows(vis, c) for c in ex):
                return False
        return True
    raise ValueError(f"no tool check for {cid}")


def check_conversation(conv: Sequence[Mapping], plan: Mapping) -> tuple[list[str], list[dict]]:
    """(drop reasons, per-turn results) of a finished session under ``plan``."""
    problems: list[str] = []
    results: list[dict] = []
    turns = split_turns(conv)
    for k, (msgs, turn) in enumerate(zip(turns, plan["turns"])):
        final = ""
        for m in reversed(msgs):
            if m.get("role") == "assistant" and not _calls(m.get("content") or ""):
                final = _visible(m.get("content") or "")
                break
        res = {}
        for cid, p in turn["active"].items():
            ok = check_answer(cid, p, final) if cid in ANSWER_KINDS else check_tools(cid, p, msgs)
            res[cid] = bool(ok)
            if not ok:
                problems.append(f"if_failed:{cid}")
        results.append(res)
    return sorted(set(problems)), results


def summary(plan: Mapping) -> dict:
    """The compact record of a plan for ``meta.if_turns``."""
    return {"lang": plan["lang"], "events": [{"turn": k, **{x: e[x] for x in ("op", "cid", "params") if x in e}}
                                             for k, t in enumerate(plan["turns"]) for e in t["events"]],
            "active": [sorted(t["active"]) for t in plan["turns"]]}


__all__ = ["IfTurnsConfig", "plan_session", "apply_plan", "check_conversation", "check_answer", "check_tools",
           "split_turns", "instruction_texts", "summary", "load_templates", "writes", "deletes"]
