#!/usr/bin/env python3
"""Semantic breadth of generated prompts (docs/nucleus_hybrid_posttraining/semantic_breadth.md).

    semantic_breadth.py snippets --config config/posttrain/synthgen/semantic_breadth_v1.yaml
    semantic_breadth.py probe    --config ...      # the prompt writer only, against the DS TEST endpoint
    semantic_breadth.py measure  --config ...      # embeddings + breadth metrics -> out_json / out_md

``snippets``  cuts licence-clean documents (FinePDFs-Edu, ODC-By) into ~``words``-word passages at paragraph
              starts (tables / reference lists skipped) -> ``snippets.out`` (``{"id", "text", "doc", "licence"}``),
              the corpus of ``SpecGenerator.doc_seed.snippets``.
``probe``     the nothink spec writer (``SpecGenerator.write``, the production code path) on a ``random`` set (the
              first ``n_random`` items of the local pool sample) and a ``combo`` set (``per_combo`` items for each of
              the fixed ``combos`` = (task, domain, topic): persona / style / length vary as in the pool), once per
              ``arm`` (``doc_seed`` options: base = off, doc = a passage per item, doc_persona = + persona from the
              passage). Writer only: no answers. Resumable (``<out>/probe/<arm>.jsonl``).
``measure``   every ``sets`` entry (written prompts of the probes, item-pool prompts, human references) and the probe
              arms: embeddings (``embedder``), :func:`semantic.matched_breadth` at each ``match_n`` (NN statistics
              grow with n, so sets are compared at equal n), per-combo collapse (within-combo pair similarity vs
              random pairs), the same spec written twice, and the extrapolation of redundancy to the planned pool
              sizes (``extrapolate``: an occupancy model, semantic_breadth.md §2.4).
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import glob
import gzip
import json
import math
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from compoconf import ConfigInterface, parse_config  # noqa: E402

from oellm_autoexp.synthgen.generators.spec import DocSeedConfig  # noqa: E402
from oellm_autoexp.synthgen.semdedup import EmbedderConfig  # noqa: E402


@dataclass(kw_only=True)
class SetConfig(ConfigInterface):
    """One set of prompts. ``files``: globs of records / items / chat rows (first user turn, ``meta.written_prompt``,
    ``prompt``, ``problem``, ``question``; ``text_field`` = an explicit top-level key). ``keep_only``: records with
    ``keep: true`` only. ``langs``: keep rows whose language (row ``language`` / ``lang`` / meta) is in the list.
    ``limit``: first n after a seeded shuffle. ``kind``: written | items | human (the report groups by it)."""

    name: str = ""
    files: list[str] = field(default_factory=list)
    text_field: str = ""
    keep_only: bool = False
    langs: list[str] = field(default_factory=list)
    limit: int = 0
    kind: str = "written"
    note: str = ""


@dataclass(kw_only=True)
class SnippetsConfig(ConfigInterface):
    docs: list[str] = field(default_factory=list)
    out: str = "output/semantic_breadth/snippets.jsonl.gz"
    words: int = 160
    min_words: int = 80
    per_doc: int = 4
    licence: str = "ODC-By 1.0 (FinePDFs-Edu), subject to CommonCrawl terms of use"


@dataclass(kw_only=True)
class ProbeConfig(ConfigInterface):
    items: str = ""
    taxonomy: str = "config/posttrain/synthgen/items/spec_taxonomy_v1.yaml"
    n_random: int = 100
    combos: list[list[str]] = field(default_factory=list)
    per_combo: int = 8
    # (task, one snippet) units for the doc arms: ``snippet_combos`` snippets (spread over the corpus), each written
    # ``per_combo`` times with the same task (cycling ``snippet_tasks``) and varying persona / style / length
    snippet_combos: int = 0
    snippet_tasks: list[str] = field(default_factory=lambda: ["explain", "howto", "advice"])
    arms: dict[str, DocSeedConfig] = field(default_factory=dict)
    client_config: str = "config/posttrain/traces/synth_v0.yaml"
    aux_teacher: str = "ds41flash_api_nothink"
    url: str = "http://10.6.0.30:8000/v1"
    served_model: bool = True
    concurrency: int = 16
    seed: int = 2026


@dataclass(kw_only=True)
class ExtrapolateConfig(ConfigInterface):
    """Planned spec pools: ``pools`` = name -> [items, facet combinations that fix the request's subject]."""

    pools: dict[str, list[float]] = field(default_factory=dict)
    arm: str = "base"
    # document-grounded arms: the subject unit is (task, snippet): combinations = tasks x planned snippets
    doc_arm: str = "doc"
    doc_snippets: float = 2_000_000
    doc_tasks: dict[str, float] = field(default_factory=dict)


@dataclass(kw_only=True)
class SemanticBreadthConfig(ConfigInterface):
    out: str = "output/semantic_breadth"
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    sets: list[SetConfig] = field(default_factory=list)
    match_n: list[int] = field(default_factory=lambda: [40, 100])
    reps: int = 30
    thresholds: list[float] = field(default_factory=lambda: [0.8, 0.85, 0.9, 0.95])
    snippets: SnippetsConfig = field(default_factory=SnippetsConfig)
    probe: ProbeConfig = field(default_factory=ProbeConfig)
    extrapolate: ExtrapolateConfig = field(default_factory=ExtrapolateConfig)
    twice: list[str] = field(default_factory=list)          # two record files of the SAME items (written twice)
    examples: int = 4


def load_config(path: str) -> SemanticBreadthConfig:
    import yaml

    return parse_config(SemanticBreadthConfig, yaml.safe_load(Path(path).read_text()) or {})


# --------------------------------------------------------------------------- io


def rows_of(path: str):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


# the fixed instruction appended to every math prompt of the RL / levels pools (not part of the problem)
BOXED_SUFFIX = re.compile(r"\s*Please reason step by step, and put your final answer within \\boxed\{\}\.?\s*$")


def prompt_of(d: dict, fld: str = "") -> str | None:
    if fld:
        v = d.get(fld)
        return str(v) if v else None
    for row in d.get("rows") or []:
        for m in row.get("messages") or []:
            if m.get("role") == "user":
                return m.get("content") or None
        break
    for m in d.get("conversation") or d.get("messages") or []:
        if m.get("role") == "user" and m.get("content"):
            return str(m["content"])
    meta = d.get("meta") or {}
    for k in ("written_prompt",):
        if meta.get(k):
            return str(meta[k])
    if d.get("turns"):
        return str(d["turns"][0])
    for k in ("prompt", "problem", "question", "instruction"):
        if d.get(k):
            return BOXED_SUFFIX.sub("", str(d[k]))
    return None


# Aya rows name the language in English (meta.language: "German")
LANG_NAMES = {"bulgarian": "bg", "czech": "cs", "danish": "da", "german": "de", "greek": "el", "spanish": "es",
              "estonian": "et", "finnish": "fi", "french": "fr", "irish": "ga", "croatian": "hr", "hungarian": "hu",
              "italian": "it", "lithuanian": "lt", "latvian": "lv", "maltese": "mt", "dutch": "nl", "norwegian": "no",
              "norwegian bokmal": "no", "polish": "pl", "portuguese": "pt", "romanian": "ro", "slovak": "sk",
              "slovenian": "sl", "swedish": "sv", "english": "en"}


def lang_of(d: dict) -> str | None:
    for row in d.get("rows") or []:
        if row.get("language"):
            return str(row["language"])
    meta = d.get("meta") or {}
    v = d.get("language") or d.get("lang") or meta.get("lang") or meta.get("language")
    return LANG_NAMES.get(str(v).lower(), v) if v else None


def set_texts(s: SetConfig, seed: int = 0) -> list[dict]:
    out = []
    for pat in s.files:
        for f in sorted(glob.glob(pat)):
            for d in rows_of(f):
                if s.keep_only and not d.get("keep"):
                    continue
                if s.langs and lang_of(d) not in s.langs:
                    continue
                t = prompt_of(d, s.text_field)
                if t and t.strip():
                    out.append({"id": str(d.get("item_id") or d.get("id")), "text": t.strip(),
                                "spec": (d.get("meta") or {}).get("spec") or d.get("spec")})
    seen, uniq = set(), []
    for r in out:                                   # exact repeats (resumed files, re-probes) count once
        if r["text"] not in seen:
            seen.add(r["text"])
            uniq.append(r)
    random.Random(seed).shuffle(uniq)
    return uniq[: s.limit] if s.limit else uniq


# --------------------------------------------------------------------------- snippets

TABLEISH = re.compile(r"(\|.*\|)|(\.{4,})|(^\s*\d+(\.\d+)*\s*$)", re.M)


def cut_snippets(doc_id: str, text: str, words: int, min_words: int, per_doc: int) -> list[dict]:
    """Up to ``per_doc`` passages of ~``words`` words, each starting at a paragraph, spread over the document."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    starts, acc = [], 0
    for i, p in enumerate(paras):
        starts.append((i, acc))
        acc += len(p.split())
    cands = []
    for i, _ in starts:
        ws: list[str] = []
        j = i
        while j < len(paras) and len(ws) < words:
            ws += paras[j].split()
            j += 1
        chunk = "\n\n".join(paras[i:j])
        if len(ws) < min_words or len(TABLEISH.findall(chunk)) > 2:
            continue
        alpha = sum(c.isalpha() for c in chunk) / max(1, len(chunk))
        if alpha < 0.7:
            continue
        cands.append(" ".join(ws[:words]))
    if not cands:
        return []
    step = max(1, len(cands) // per_doc)
    picked = cands[::step][:per_doc]
    return [{"id": f"{doc_id}#{k}", "doc": doc_id, "text": t} for k, t in enumerate(picked)]


def cmd_snippets(cfg: SemanticBreadthConfig) -> int:
    c = cfg.snippets
    out = Path(c.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_docs = n = 0
    seen = set()
    with gzip.open(out, "wt", encoding="utf-8") as fo:
        for pat in c.docs:
            for f in sorted(glob.glob(pat)):
                for d in rows_of(f):
                    did = str(d.get("id"))
                    if did in seen or not d.get("text"):
                        continue
                    seen.add(did)
                    n_docs += 1
                    for sn in cut_snippets(did, d["text"], c.words, c.min_words, c.per_doc):
                        sn["licence"] = d.get("licence") or c.licence
                        fo.write(json.dumps(sn, ensure_ascii=False) + "\n")
                        n += 1
    print(json.dumps({"docs": n_docs, "snippets": n, "out": str(out)}))
    return 0


# --------------------------------------------------------------------------- probe


def probe_items(cfg: SemanticBreadthConfig) -> list[dict]:
    """``random`` items (the first n of the local pool sample) + ``combo`` items (persona / style / length of later
    sample items, task / domain / topic fixed per combo)."""
    import yaml

    p = cfg.probe
    tx = yaml.safe_load((ROOT / p.taxonomy).read_text())
    pool = [d for d in rows_of(p.items) if (d.get("lang") or "en") == "en"]
    need = p.n_random + len(p.combos) * p.per_combo
    if len(pool) < need:
        raise ValueError(f"probe.items has {len(pool)} English items, need {need}")
    items = [dict(it, set="random", combo=None) for it in pool[: p.n_random]]
    k = p.n_random
    for ci, (task, dom, topic) in enumerate(p.combos):
        if task not in tx["tasks"] or dom not in tx["domains"] or topic not in tx["domains"][dom]:
            raise ValueError(f"probe combo {task} x {dom} / {topic} is not in the taxonomy")
        for _ in range(p.per_combo):
            it = json.loads(json.dumps(pool[k]))
            k += 1
            it["spec"].update(task=task, task_desc=tx["tasks"][task]["desc"], domain=dom, topic=topic)
            it["id"] = f"{it['id']}/combo{ci}"
            items.append(dict(it, set="combo", combo=f"{task} x {topic}"))
    if p.snippet_combos:
        arm_snips = next((a.snippets for a in p.arms.values() if a.snippets), "")
        from oellm_autoexp.synthgen.generators.spec import load_snippets

        snips = load_snippets(arm_snips)
        stride = max(1, len(snips) // p.snippet_combos)
        for si in range(p.snippet_combos):
            sid, text = snips[si * stride]
            task = p.snippet_tasks[si % len(p.snippet_tasks)]
            for _ in range(p.per_combo):
                it = json.loads(json.dumps(pool[k % len(pool)]))
                k += 1
                it["spec"].update(task=task, task_desc=tx["tasks"][task]["desc"], doc={"id": sid, "text": text})
                it["id"] = f"{it['id']}/snip{si}"
                items.append(dict(it, set="snip", combo=f"{task} x {sid}"))
    return items


def _served_model(url: str) -> str:
    import urllib.request

    with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=60) as r:
        return json.loads(r.read())["data"][0]["id"]


async def _probe_arm(cfg: SemanticBreadthConfig, arm: str, dcfg: DocSeedConfig, items: list[dict], aux) -> None:
    from oellm_autoexp.synthgen.generators.spec import SpecGenerator, SpecGeneratorConfig
    from oellm_autoexp.traces.synth.common import Usage, gather_limited

    out = Path(cfg.out) / "probe" / f"{arm}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {d["id"] for d in rows_of(str(out))} if out.exists() else set()
    gen = SpecGenerator(SpecGeneratorConfig(mode="nothink", doc_seed=dcfg))
    lock = asyncio.Lock()

    async def one(it):
        u = Usage()
        text, prob = await gen.write(aux, it, u)
        doc = gen.doc_of(it)
        row = {"id": it["id"], "arm": arm, "set": it["set"], "combo": it["combo"], "prompt": text, "drop": prob,
               "doc_id": (doc or {}).get("id"), "spec": it.get("spec"), "usage": u.to_dict()}
        async with lock:
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    # the (task, snippet) set only makes sense where the writer reads a passage
    todo = [it for it in items if it["id"] not in done and (it["set"] != "snip" or dcfg.snippets)]
    print(f"[probe] {arm}: {len(todo)} to write ({len(done)} done)", flush=True)
    await gather_limited([one(it) for it in todo], int(cfg.probe.concurrency))


def cmd_probe(cfg: SemanticBreadthConfig, arms: list[str]) -> int:
    from oellm_autoexp.synthgen.teacher import client_config, make_teacher

    p = cfg.probe
    ccfg = client_config(p.client_config)
    if p.served_model:
        model = _served_model(p.url)
        for t in ccfg.get("teachers") or []:
            if t.get("name") == p.aux_teacher:
                t["model"] = model
    items = probe_items(cfg)
    for arm in arms or list(p.arms):
        # one teacher per event loop: the HTTP client is bound to the loop that first used it
        aux = make_teacher(ccfg, p.aux_teacher, p.url, seed_salt=p.seed)
        asyncio.run(_probe_arm(cfg, arm, p.arms[arm], items, aux))
    return 0


# --------------------------------------------------------------------------- measure


def _pairs_within(emb, groups: list[str]):
    import numpy as np

    by = collections.defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    within, per = [], {}
    for g, idx in by.items():
        if len(idx) < 2:
            continue
        s = emb[idx] @ emb[idx].T
        iu = np.triu_indices(len(idx), 1)
        within.append(s[iu])
        per[g] = {"n": len(idx), "pair_mean": round(float(s[iu].mean()), 4), "pair_max": round(float(s[iu].max()), 4)}
    return (np.concatenate(within) if within else np.zeros(0)), per


INTRO = re.compile(r"\b(?:i'm|i am|as) (?:a|an) (?:\d+-year-old |(?:young|older|retired|new|first-time|busy|"
                   r"self-employed|part-time|freelance) )*([a-z][a-z-]+(?: [a-z][a-z-]+)?)", re.I)


def intro_role(text: str) -> str | None:
    """The role a prompt's author introduces ("I'm a 52-year-old occupational therapist" -> "occupational
    therapist"), lower-cased; None without a self-introduction."""
    m = INTRO.search(text or "")
    if not m:
        return None
    words = m.group(1).lower().split()
    stop = {"and", "who", "with", "at", "in", "for", "of", "on", "to", "that", "from", "working", "currently"}
    out = []
    for w in words:
        if w in stop:
            break
        out.append(w)
    return " ".join(out) or None


def copy_rate(rows: list[dict], snippets: str, many: int = 10) -> dict:
    """Share of grounded prompts that share >= 1 / >= ``many`` word 8-grams with their passage."""
    from oellm_autoexp.synthgen.generators.spec import copied_ngrams, load_snippets

    text = dict(load_snippets(snippets))
    k = [copied_ngrams(d["prompt"], text.get(d.get("doc_id"), "")) for d in rows if d.get("doc_id")]
    return {"n": len(k), "any": round(sum(x >= 1 for x in k) / max(1, len(k)), 3),
            f"ge_{many}": round(sum(x >= many for x in k) / max(1, len(k)), 3)}


def nearest_domains(emb_model, e, cfg: SemanticBreadthConfig) -> dict:
    """Each prompt -> the nearest of the taxonomy's 40 domains (embedding of "<domain>: <topics>"): the share of
    the top domains and the normalized entropy (1 = uniform over 40). A coarse topic-skew diagnostic."""
    import numpy as np
    import yaml

    tx = yaml.safe_load((ROOT / cfg.probe.taxonomy).read_text())
    names = sorted(tx["domains"])
    de = emb_model.encode([f"{d}: {', '.join(tx['domains'][d])}" for d in names])
    lab = (e @ de.T).argmax(1)
    c = collections.Counter(names[i] for i in lab)
    pr = np.array(list(c.values()), float) / len(lab)
    ent = float(-(pr * np.log(pr)).sum() / math.log(len(names)))
    return {"entropy": round(ent, 3), "distinct": len(c), "top": [[k, round(v / len(lab), 3)] for k, v in c.most_common(6)]}


def occupancy(n_items: float, combos: float, p_same: float) -> dict:
    """Occupancy model: inside one facet combination prompts fall into D = 1 / p_same equally likely semantic
    "types" (p_same = share of within-combination pairs above the threshold); m = n / combos items per combination
    fill E[distinct] = D (1 - exp(-m / D)) types. Returns items per combination, D, distinct and redundant shares."""
    m = n_items / max(1.0, combos)
    nb = max(0.0, m - 1) * p_same                     # expected neighbours above the threshold per item
    with_nb = 1 - (1 - p_same) ** max(0.0, m - 1)     # share of items with at least one such neighbour
    if p_same <= 0:
        return {"per_combo": round(m, 2), "types": None, "distinct_share": 1.0, "redundant_share": 0.0,
                "neighbours": 0.0, "with_neighbour": 0.0}
    d = 1.0 / p_same
    distinct = d * (1 - math.exp(-m / d))
    share = min(1.0, distinct / m) if m else 1.0
    return {"per_combo": round(m, 2), "types": round(d, 1), "distinct_share": round(share, 4),
            "redundant_share": round(1 - share, 4), "neighbours": round(nb, 3), "with_neighbour": round(with_nb, 4)}


def cmd_measure(cfg: SemanticBreadthConfig) -> int:
    import numpy as np

    from oellm_autoexp.synthgen.semantic import breadth, make_embedder, matched_breadth

    emb_model = make_embedder(cfg.embedder)
    th = [float(t) for t in cfg.thresholds]
    rep: dict[str, Any] = {"embedder": {"model": cfg.embedder.model, "kind": cfg.embedder.kind},
                           "thresholds": th, "match_n": cfg.match_n, "sets": {}, "probe": {}, "twice": None}
    cache: dict[str, Any] = {}

    def embed(name, texts):
        if name not in cache:
            cache[name] = emb_model.encode(texts)
        return cache[name]

    # 1. sets
    for s in cfg.sets:
        rows = set_texts(s)
        if len(rows) < 2:
            rep["sets"][s.name] = {"kind": s.kind, "n": len(rows), "note": s.note}
            continue
        e = embed(s.name, [r["text"] for r in rows])
        r = {"kind": s.kind, "n": len(rows), "note": s.note, "full": breadth(e, th)}
        for n in cfg.match_n:
            if len(rows) >= n:
                r[f"at_{n}"] = matched_breadth(e, n, cfg.reps, thresholds=th)
        sim = e @ e.T
        np.fill_diagonal(sim, -1)
        j = int(np.argmax(sim.max(1)))
        k = int(np.argmax(sim[j]))
        r["closest_pair"] = {"sim": round(float(sim[j, k]), 4), "a": rows[j]["text"][:300], "b": rows[k]["text"][:300]}
        rep["sets"][s.name] = r
        print(f"[measure] {s.name}: n={len(rows)} nn_mean={r['full'].get('nn_mean')}", flush=True)

    # 2. probe arms
    pdir = Path(cfg.out) / "probe"
    for arm in cfg.probe.arms:
        f = pdir / f"{arm}.jsonl"
        if not f.exists():
            continue
        rows = [d for d in rows_of(str(f)) if d.get("prompt")]
        drops = collections.Counter(x for d in rows_of(str(f)) for x in d.get("drop") or [])
        a: dict[str, Any] = {"written": len(rows), "drops": dict(drops)}
        rnd = [d for d in rows if d["set"] == "random"]
        com = [d for d in rows if d["set"] == "combo"]
        if len(rnd) >= 2:
            e = embed(f"probe:{arm}:random", [d["prompt"] for d in rnd])
            a["random"] = {"full": breadth(e, th)}
            for n in cfg.match_n:
                if len(rnd) >= n:
                    a["random"][f"at_{n}"] = matched_breadth(e, n, cfg.reps, thresholds=th)
            iu = np.triu_indices(len(e), 1)
            pr = (e @ e.T)[iu]
            a["random"]["p_pair_gt"] = {str(t): round(float((pr > t).mean()), 5) for t in th}
            a["random"]["words"] = round(float(np.mean([len(d["prompt"].split()) for d in rnd])), 1)
            a["random"]["self_intro"] = round(float(np.mean([bool(re.search(r"\b(i'm|i am) (a|an) ", d["prompt"],
                                                                             re.I)) for d in rnd])), 3)
            roles = [intro_role(d["prompt"]) for d in rnd]
            a["random"]["intro_roles"] = {"with_role": round(sum(r is not None for r in roles) / len(rnd), 3),
                                          "distinct": len({r for r in roles if r}),
                                          "top": collections.Counter(r for r in roles if r).most_common(5)}
        if len(com) >= 2:
            e = embed(f"probe:{arm}:combo", [d["prompt"] for d in com])
            within, per = _pairs_within(e, [d["combo"] for d in com])
            a["combo"] = {"pairs": int(len(within)), "pair_mean": round(float(within.mean()), 4),
                          "p_pair_gt": {str(t): round(float((within > t).mean()), 5) for t in th},
                          "per_combo": dict(sorted(per.items(), key=lambda kv: -kv[1]["pair_mean"]))}
            # examples of the densest combo
            top = next(iter(a["combo"]["per_combo"]), None)
            if top:
                a["combo"]["examples"] = [d["prompt"][:260] for d in com if d["combo"] == top][: cfg.examples]
        dcfg = cfg.probe.arms.get(arm)
        if dcfg is not None and dcfg.snippets and rnd:
            a["random"]["copy"] = copy_rate([d for d in rows if d["set"] != "snip"], dcfg.snippets)
        snip = [d for d in rows if d["set"] == "snip"]
        if len(snip) >= 2:
            e = embed(f"probe:{arm}:snip", [d["prompt"] for d in snip])
            within, per = _pairs_within(e, [d["combo"] for d in snip])
            a["snip"] = {"pairs": int(len(within)), "pair_mean": round(float(within.mean()), 4),
                         "p_pair_gt": {str(t): round(float((within > t).mean()), 5) for t in th},
                         "per_combo": dict(sorted(per.items(), key=lambda kv: -kv[1]["pair_mean"]))}
        if rnd:
            a["examples"] = [d["prompt"][:400] for d in rnd[: cfg.examples]]
            a["random"]["domains"] = nearest_domains(emb_model, embed(f"probe:{arm}:random", None), cfg)
        rep["probe"][arm] = a

    # 3. the same spec written twice (12-17 vs 12-18 nothink probe)
    if len(cfg.twice) == 2:
        a = {str(d.get("item_id") or d.get("id")): prompt_of(d) for d in rows_of(cfg.twice[0])}
        b = {str(d.get("item_id") or d.get("id")): prompt_of(d) for d in rows_of(cfg.twice[1])}
        ids = [i for i in a if i and a[i] and b.get(i)]
        if ids:
            ea = emb_model.encode([a[i] for i in ids])
            eb = emb_model.encode([b[i] for i in ids])
            same = (ea * eb).sum(1)
            rep["twice"] = {"n": len(ids), "mean": round(float(same.mean()), 4),
                            "p50": round(float(np.percentile(same, 50)), 4),
                            "gt": {str(t): round(float((same > t).mean()), 3) for t in th}}

    # 4. extrapolation to the planned pools (occupancy model, p_same from the combo probe of extrapolate.arm)
    arm = rep["probe"].get(cfg.extrapolate.arm) or {}
    if arm.get("combo"):
        ex = {}
        npairs = arm["combo"]["pairs"]
        for t in th:
            p_obs = arm["combo"]["p_pair_gt"][str(t)]
            p_hi = max(p_obs, 3.0 / max(1, npairs))          # rule of three when nothing was observed
            for name, (items, combos) in cfg.extrapolate.pools.items():
                ex.setdefault(name, {"items": items, "combos": combos})[str(t)] = {
                    "observed": occupancy(items, combos, p_obs), "upper": occupancy(items, combos, p_hi),
                    "p_same": p_obs, "p_same_upper": round(p_hi, 5)}
        rep["extrapolate"] = ex
    darm = rep["probe"].get(cfg.extrapolate.doc_arm) or {}
    if darm.get("snip") and cfg.extrapolate.doc_tasks:
        exd = {}
        npairs = darm["snip"]["pairs"]
        for t in th:
            p_obs = darm["snip"]["p_pair_gt"][str(t)]
            p_hi = max(p_obs, 3.0 / max(1, npairs))
            for name, items in cfg.extrapolate.doc_tasks.items():
                combos = float(cfg.extrapolate.pools.get(name, [0, 0])[1] or 0)
                # subject unit = (task, snippet); a pool's task count = its combinations / 480 topics
                units = max(1.0, combos / 480.0) * cfg.extrapolate.doc_snippets
                exd.setdefault(name, {"items": items, "units": units})[str(t)] = {
                    "observed": occupancy(items, units, p_obs), "upper": occupancy(items, units, p_hi),
                    "p_same": p_obs, "p_same_upper": round(p_hi, 5)}
        rep["extrapolate_doc"] = exd
    out = Path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    (out / "report.md").write_text(report_md(rep))
    print(f"[measure] -> {out / 'report.json'}", flush=True)
    return 0


def _f(x, nd=3):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def report_md(rep: dict) -> str:
    th = rep["thresholds"]
    L = [f"# Semantic breadth report ({rep['embedder']['model']})", ""]
    for n in rep["match_n"]:
        L += [f"## Sets at matched n = {n} (mean over subsamples)", "",
              "| set | kind | n total | pair mean | NN mean | NN p90 | " + " | ".join(f"NN > {t}" for t in th)
              + " | clusters @0.85 / n | Vendi / n |", "|---|---|---:|---:|---:|---:|" + "---:|" * len(th) + "---:|---:|"]
        for name, s in rep["sets"].items():
            m = s.get(f"at_{n}")
            if not m or m.get("too_small"):
                continue
            L.append(f"| {name} | {s['kind']} | {s['n']} | {_f(m['pair_mean'])} | {_f(m['nn_mean'])} | "
                     f"{_f(m['nn_p90'])} | " + " | ".join(_f(m.get(f'nn_gt_{t}'), 2) for t in th)
                     + f" | {_f(m.get('cluster_frac_0.85'), 2)} | {_f(m.get('vendi_frac'), 2)} |")
        for arm, a in rep["probe"].items():
            m = (a.get("random") or {}).get(f"at_{n}")
            if m and not m.get("too_small"):
                L.append(f"| probe:{arm} | written | {a['random']['full']['n']} | {_f(m['pair_mean'])} | "
                         f"{_f(m['nn_mean'])} | {_f(m['nn_p90'])} | " + " | ".join(_f(m.get(f'nn_gt_{t}'), 2) for t in th)
                         + f" | {_f(m.get('cluster_frac_0.85'), 2)} | {_f(m.get('vendi_frac'), 2)} |")
        L.append("")
    if rep["probe"]:
        L += ["## Probe: within-unit collapse (combo = same task x topic; snip = same task x passage)", "",
              "| arm | set | written | units | pairs | within pair mean | " +
              " | ".join(f"P(pair > {t})" for t in th) + " | random pair mean |",
              "|---|---|---:|---:|---:|---:|" + "---:|" * len(th) + "---:|"]
        for arm, a in rep["probe"].items():
            r = (a.get("random") or {}).get("full") or {}
            for key in ("combo", "snip"):
                c = a.get(key)
                if not c:
                    continue
                L.append(f"| {arm} | {key} | {a['written']} | {len(c.get('per_combo') or {})} | {c['pairs']} | "
                         f"{_f(c.get('pair_mean'))} | " + " | ".join(_f((c.get('p_pair_gt') or {}).get(str(t)), 4)
                                                             for t in th) + f" | {_f(r.get('pair_mean'))} |")
        L += ["", "Passage copying (prompts sharing word 8-grams with their passage):", ""]
        for arm, a in rep["probe"].items():
            c = (a.get("random") or {}).get("copy")
            if c:
                L.append(f"- {arm}: n {c['n']}, any shared 8-gram {c['any']:.0%}, >= 10 shared {c['ge_10']:.0%}; "
                         f"writer drops {a['drops'] or '-'}")
        L += ["", "Self-introduced roles in the random-set prompts (persona breadth):", ""]
        for arm, a in rep["probe"].items():
            ir = (a.get("random") or {}).get("intro_roles")
            if ir:
                L.append(f"- {arm}: {ir['with_role']:.0%} introduce a role, {ir['distinct']} distinct; top: "
                         + ", ".join(f"{k} {v}" for k, v in ir["top"]))
        L += ["", "Nearest taxonomy domain of the random-set prompts (entropy 1 = uniform over the 40 domains):", ""]
        for arm, a in rep["probe"].items():
            d = (a.get("random") or {}).get("domains")
            if d:
                L.append(f"- {arm}: entropy {d['entropy']}, {d['distinct']} domains; top: "
                         + ", ".join(f"{k} {v:.0%}" for k, v in d["top"]))
        L.append("")
    if rep.get("twice"):
        t = rep["twice"]
        L += [f"Same spec written twice (n = {t['n']}): cosine mean {t['mean']}, p50 {t['p50']}, share above "
              + ", ".join(f"{k}: {v}" for k, v in t["gt"].items()), ""]
    for key, title in (("extrapolate", "Extrapolation, current writer (unit = task x topic [x language])"),
                       ("extrapolate_doc", "Extrapolation, document-grounded writer (unit = task x passage)")):
        if not rep.get(key):
            continue
        L += [f"## {title}", "",
              "| pool | items | units | items / unit | threshold | P(same) obs / upper | neighbours per item | "
              "share with a neighbour | redundant share (occupancy) obs / upper |",
              "|---|---:|---:|---:|---:|---|---:|---:|---|"]
        for name, e in rep[key].items():
            for t in th:
                v = e.get(str(t))
                if not v:
                    continue
                o, u = v["observed"], v["upper"]
                L.append(f"| {name} | {e['items']:,.0f} | {e.get('combos', e.get('units')):,.0f} | {o['per_combo']} | "
                         f"{t} | {v['p_same']} / {v['p_same_upper']} | {o['neighbours']} | {o['with_neighbour']} | "
                         f"{o['redundant_share']} / {u['redundant_share']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["snippets", "probe", "measure"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--arms", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "snippets":
        return cmd_snippets(cfg)
    if a.cmd == "probe":
        return cmd_probe(cfg, a.arms)
    return cmd_measure(cfg)


if __name__ == "__main__":
    sys.exit(main())
