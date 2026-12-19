#!/usr/bin/env python3
"""Item pools of the 2T-cooldown generation fleet (docs/nucleus_hybrid_posttraining/cool2t_items.md).

    cool2t_items.py run    --config config/posttrain/synthgen/items/cool2t_items_v1.yaml [--stages ...] [--pools ...]
    cool2t_items.py status --config ...
    cool2t_items.py job    --config ... --stage S --pool P --chunk C        # one worker (the driver spawns these)

Typed launch: ``config/experiments/korbi/posttrain/cool2t_items_mn5.yaml`` (bash backend, ``job.local`` on the MN5
login: the driver only waits; every unit of work is its own short worker process, far below the login's 300 s CPU
limit; ``workers`` of them run in parallel). Resumable: a unit whose ``.done`` marker exists is skipped.

Stages (per pool; ``<out>/_work/<pool>/...``, the final pools in ``<out>/<pool>/S00.jsonl .. S63.jsonl``):

| stage | unit | what |
|---|---|---|
| refindex | ref slice | decontamination index (word 13-grams, ``itempool.HashNgramIndex``) of the eval refs (``posttrain_refs_v6sub``) + every capeval_v1 file; slices merged by the last unit |
| t1 | 1 | the tranche-1 items (items_v0 + _items): ids and content keys, never reused |
| heldout | 1 | signatures of the capeval held-out tool items (file bodies, prompts) |
| cand | pool chunk | candidates (kind: prompts / dolci_seeds / sessions / fc_mock / fc_design / specs / longctx / copy / reference), sorted by fleet shard; held-out tool items dropped here |
| filter | pool chunk | tranche-1 ids / keys, decontamination (run >= 25 words or >= 50 % of the 13-gram windows), MinHash signatures of NL prompts |
| neardup | 1 | MinHash LSH over all `neardup` pools + the chat_sft_v1 prompts (reference): one item per component, by priority (reference > clean > seed_only > pool order > hash rank); pools with ``chat_sft_v1: drop`` lose items that are near-dups of a chat_sft_v1 prompt |
| select | pool | exact-duplicate keys, group caps, hash-rank head of ``target`` |
| write | pool shard | the selected lines of every chunk -> ``<pool>/S<k>.jsonl``; ``_counts.json`` |
| manifest | 1 | ``<out>/_manifest.json``: counts, sha256 per shard, sources, licences, expected kept tokens per pool and category vs the plan's targets |
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import gzip
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

STAGES = ("refindex", "t1", "heldout", "cand", "filter", "neardup", "select", "write", "manifest")
NL_KINDS = ("prompts", "dolci_seeds", "reference")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S} cpu={time.process_time():.0f}s] {msg}", flush=True)


def load_config(path: str, overrides: list[str] | None = None) -> dict:
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides or []:
        k, v = o.split("=", 1)
        node = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    return cfg


def work(cfg: dict, *parts) -> Path:
    return Path(cfg["out"]).joinpath("_work", *[str(p) for p in parts])


def read_rows(path: str):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield line


def unit(seed, *key) -> float:
    from oellm_autoexp.traces.schema import stable_hash

    return stable_hash(seed, *key) / 2 ** 64


def content_key(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]


# ============================================================================ refindex / t1 / heldout


def ref_texts(cfg: dict, w: int, slices: int):
    """(name, text) of refs slice w: the v6sub refs (every slices-th row) + capeval_v1 files (slice 0 only)."""
    for p in cfg["refs"].get("files") or []:
        for i, line in enumerate(read_rows(p)):
            if i % slices != w:
                continue
            row = json.loads(line)
            t = row.get("text") or row.get("prompt") or row.get("question") or row.get("problem")
            if t:
                yield str(row.get("src") or Path(p).stem), str(t)
    if w == 0 and cfg["refs"].get("capeval_dir"):
        for p in sorted(glob.glob(os.path.join(cfg["refs"]["capeval_dir"], "*.jsonl"))):
            name = "capeval:" + Path(p).stem
            for line in read_rows(p):
                for t in _texts_of(json.loads(line)):
                    yield name, t


def _texts_of(obj, out=None, depth=0):
    """Prompt-like strings of an eval row (prompt / question / turns / user messages / passage), >= 40 chars."""
    out = [] if out is None else out
    if depth > 6:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and len(v) >= 40 and k in ("prompt", "question", "problem", "text", "content",
                                                             "context", "passage", "story", "instruction",
                                                             "input", "query", "request"):
                out.append(v)
            elif isinstance(v, (dict, list)):
                _texts_of(v, out, depth + 1)
    elif isinstance(obj, list):
        for v in obj:
            if isinstance(v, str) and len(v) >= 40:
                out.append(v)
            elif isinstance(v, (dict, list)):
                _texts_of(v, out, depth + 1)
    return out


def job_refindex(cfg: dict, w: int) -> None:
    from oellm_autoexp.synthgen.itempool import HashNgramIndex

    r = cfg["refs"]
    slices = int(r.get("slices", 16))
    if w < slices:
        idx = HashNgramIndex.build(ref_texts(cfg, w, slices), n=int(r.get("n", 13)))
        idx.save(work(cfg, "_refindex", f"part{w:03d}"))
        log(f"refindex slice {w}: {len(idx)} n-grams, {idx.short.size} short")
        return
    parts = [HashNgramIndex.load(work(cfg, "_refindex", f"part{k:03d}"), mmap=False) for k in range(slices)]
    idx = HashNgramIndex.merge(parts)
    idx.save(work(cfg, "_refindex", "merged"))
    log(f"refindex merged: {len(idx)} n-grams, {idx.short.size} short, {len(idx.names)} sources")


def item_key(item: dict) -> str:
    """Exact-duplicate key: the canonical prompt text, else the item content (sessions / fc / docs / specs)."""
    from oellm_autoexp.synthgen.itempool import norm_key

    if item.get("prompt"):
        return norm_key(item["prompt"])
    if item.get("turns"):
        return norm_key("\n".join(item["turns"]))
    if item.get("segments") is not None:
        return content_key({"w": item.get("workspace"), "s": [s.get("prompt") for s in item["segments"]]})
    if item.get("text") and item.get("token_count") is not None:
        return norm_key(item["text"][:20000])
    if item.get("kind") in ("mock", "design"):
        return content_key({k: item.get(k) for k in ("kind", "domain", "scenario_kind", "seed")})
    if item.get("spec") is not None:
        return content_key(item["spec"]) + ":" + str(item.get("lang"))
    return content_key({k: v for k, v in item.items() if k != "id"})


def job_t1(cfg: dict) -> None:
    ids, keys = set(), set()
    for pat in cfg.get("tranche1") or []:
        for p in sorted(glob.glob(pat)):
            n = 0
            for line in read_rows(p):
                it = json.loads(line)
                ids.add(str(it.get("id")))
                keys.add(item_key(it))
                n += 1
            log(f"t1: {p}: {n}")
    d = work(cfg, "_t1")
    d.mkdir(parents=True, exist_ok=True)
    (d / "ids.txt").write_text("\n".join(sorted(ids)) + "\n")
    (d / "keys.txt").write_text("\n".join(sorted(keys)) + "\n")
    log(f"t1: {len(ids)} ids, {len(keys)} keys")


def file_sigs(obj, sig: dict, min_bytes: int = 64) -> None:
    """Held-out signatures (as build_heldout_envs): file bodies (>= min_bytes, not README) and prompts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("prompt", "question") and isinstance(v, str) and len(v) >= 20:
                sig["prompts"].add(" ".join(v.split()).casefold())
            elif k == "files" and isinstance(v, dict):
                for name, body in v.items():
                    if isinstance(body, str) and len(body.encode()) >= min_bytes and \
                            name.rsplit("/", 1)[-1] not in ("README.md", "README.txt"):
                        sig["files"].add(hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()[:20])
            if isinstance(v, (dict, list)):
                file_sigs(v, sig, min_bytes)
    elif isinstance(obj, list):
        for v in obj:
            file_sigs(v, sig, min_bytes)


def job_heldout(cfg: dict) -> None:
    """The DISTINGUISHING signatures of the held-out tool items: their file bodies and prompts minus everything that
    also occurs in the training-side corpus the split was built against (``corpus_sources`` of
    tool_heldout_split.json + the tranche-1 items). What remains (data files, mutated modules, questions) occurs in
    no training item by construction of the split; shared template / library files and template prompts are not
    evidence of overlap (build_heldout_envs.py's rule)."""
    sig = {"prompts": set(), "files": set()}
    n = 0
    for p in sorted(glob.glob(os.path.join(cfg["heldout_dir"], "tool_heldout_*.jsonl"))):
        for line in read_rows(p):
            file_sigs(json.loads(line), sig)
            n += 1
    corpus = {"prompts": set(), "files": set()}
    split = Path(cfg["heldout_dir"]) / "tool_heldout_split.json"
    srcs = list(json.loads(split.read_text()).get("corpus_sources") or {}) if split.exists() else []
    for pat in cfg.get("tranche1") or []:
        srcs += sorted(glob.glob(pat))
    for p in dict.fromkeys(srcs):
        if os.path.exists(p) and ("session" in p or "tool_envs" in p or "fc_items" in p):
            for line in read_rows(p):
                file_sigs(json.loads(line), corpus)
    out = {k: sorted(sig[k] - corpus[k]) for k in sig}
    work(cfg, "_heldout").mkdir(parents=True, exist_ok=True)
    (work(cfg, "_heldout") / "sigs.json").write_text(json.dumps(out))
    log(f"heldout: {n} items, {len(sig['prompts'])} prompts / {len(sig['files'])} file bodies; distinguishing "
        f"(not in the training-side corpus): {len(out['prompts'])} / {len(out['files'])}")


# ============================================================================ candidates


def prompt_items(pc: dict, chunk: int, chunks: int, seed: int):
    """Items from pool jsonl(.gz) files (mode: chat | if | math | safety); rows i % chunks == chunk."""
    import build_synth_items as bsi

    mode = pc.get("mode", "chat")
    langs = set(pc.get("langs") or [])
    xlangs = set(pc.get("exclude_langs") or [])
    hr = pc.get("hash_range")
    i = -1
    for f in pc["files"]:
        for line in read_rows(f):
            i += 1
            if i % chunks != chunk:
                continue
            row = json.loads(line)
            if hr and not (hr[0] <= unit(seed, "hash_range", str(row.get("id"))) < hr[1]):
                continue
            if mode == "math":
                it = bsi.math_item(row)
            elif mode == "safety":
                it = bsi.safety_item(row)
            elif mode == "copy":
                it = bsi.identity_item(row)
            else:
                it = bsi.chat_item(row)
                if it and mode == "if":
                    v = row.get("verifier") or {}
                    if v.get("type") != "ifeval" or not v.get("constraints"):
                        continue
                    it["verifier"] = v
            if not it:
                continue
            lang = it.get("language") or ("en" if mode in ("math", "if", "safety") else None)
            if langs and lang not in langs:
                continue
            if lang in xlangs:
                continue
            if pc.get("max_chars") and len(it.get("prompt") or "") > int(pc["max_chars"]):
                continue
            it["licence"] = pc.get("licence")
            yield it, {"group": f"{it.get('source')}/{lang}", "lang": lang, "text": it.get("prompt")}


DOLCI_MODES = {
    # source_dataset -> (regen mode, prompt origin); FLAN (mixed licences), OpenMathInstruct 2 (Llama-405B
    # prompts), Hardcoded Data and Tool Use (no regen mode) are never seeds
    "Wildchat": ("nothink", "human:wildchat"), "Aya": ("nothink", "human:aya"),
    "OpenAssistant": ("nothink", "human:oasst"), "Dolci Instruct Precise IF": ("nothink", "unknown_generator"),
    "Dolci Instruct Python Algorithms": ("nothink", "unknown_generator"), "Tulu 3 Persona Python": ("nothink", "gpt-4o"),
    "Evol CodeAlpaca": ("nothink", "gpt"),
    "Verifiable Reasoning": ("think", "unknown_generator"), "Logic Puzzles": ("think", "unknown_generator"),
    "Tulu 3 Persona MATH": ("think", "gpt-4o"), "Tulu 3 Persona GSM": ("think", "gpt-4o"),
    "Tulu 3 Persona Algebra": ("think", "gpt-4o"), "Dolci Instruct OpenThoughts3+ Science": ("think", "mixed"),
    "SciRiff": ("think", "human+template"), "TableGPT": ("think", "template"),
    "WildJailbreak": ("safety", "gpt-4"), "WildGuardMix": ("safety", "gpt-4"), "CoCoNot": ("safety", "gpt-4"),
}


def dolci_items(pc: dict, chunk: int, chunks: int, seed: int):
    """Seed-only regeneration seeds (registry seed_use: seed_only) from the local Dolci-Instruct-SFT parquet: the
    first user turn only; per row group (global index % chunks == chunk)."""
    import pyarrow.parquet as pq

    from oellm_autoexp.traces.synth.common import prompt_lang
    from oellm_autoexp.traces.synth.regen import _user_turns

    files = sorted(glob.glob(os.path.expanduser(pc["parquet"])))
    want = set(pc.get("modes") or ["nothink", "think", "safety"])
    g = -1
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.metadata.num_row_groups):
            g += 1
            if g % chunks != chunk:
                continue
            for r in pf.read_row_group(rg, columns=["id", "messages", "source_dataset"]).to_pylist():
                src = r.get("source_dataset") or ""
                mode, origin = DOLCI_MODES.get(src, (None, None))
                if mode not in want:
                    continue
                turns = _user_turns(r["messages"])[:1]
                if not turns or not turns[0].strip() or len(turns[0]) > int(pc.get("max_chars", 3000)):
                    continue
                lang = prompt_lang(turns[0])
                it = {"id": f"dolci_instruct:{r['id']}", "seed_dataset": "allenai/Dolci-Instruct-SFT",
                      "seed_id": str(r["id"]), "seed_source": src, "turns": turns, "lang": lang, "mode": mode,
                      "name": "dolci_instruct", "licence_class": "seed_only", "prompt_origin": origin,
                      "licence": pc.get("licence")}
                yield it, {"group": f"{src}/{lang}", "lang": lang, "text": turns[0]}


def session_items(pc: dict, chunk: int, chunks: int, seed: int, heldout: dict):
    from oellm_autoexp.traces.tool_sessions import make_sessions

    n = int(pc["per_chunk"])
    cseed = int(pc.get("seed_base", 2026_000_000)) + chunk
    web = None
    if pc.get("web_tasks"):
        web = [json.loads(x) for x in read_rows(pc["web_tasks"])]
    for s in make_sessions(n, cseed, pc.get("families"), web):
        sig = {"prompts": set(), "files": set()}
        file_sigs(s, sig)
        hit = (sig["files"] & heldout["files"]) or (sig["prompts"] & heldout["prompts"])
        s["licence"] = pc.get("licence")
        yield s, {"group": s["family"], "lang": "en", "text": None, "drop": "heldout" if hit else None}


def fc_items(pc: dict, chunk: int, chunks: int, seed: int):
    from oellm_autoexp.traces.tool_conversations import sim_pool_items
    from oellm_autoexp.traces.tool_domains import pool_items

    n = int(pc["per_chunk"])
    cseed = int(pc.get("seed_base", 2026_000_000)) + chunk
    rows = pool_items(n, cseed) if pc["kind"] == "fc_mock" else sim_pool_items(n, cseed)
    for it in rows:
        it["licence"] = pc.get("licence")
        yield it, {"group": f"{it['domain']}/{it['scenario_kind']}", "lang": "en", "text": None}


def _taxonomy(path: str) -> dict:
    import yaml

    return yaml.safe_load(Path(ROOT / path if not os.path.isabs(path) else path).read_text())


def _persona(rng: random.Random, tx: dict) -> str:
    age = rng.choice(tx["ages"])
    role = rng.choice(tx["roles"])
    art = "an" if (age or role)[0].lower() in "aeiou" else "a"
    return f"{art} {age + ' ' if age else ''}{role} who {rng.choice(tx['traits'])}"


def spec_items(pc: dict, chunk: int, chunks: int, seed: int):
    """Spec items (kinds nothink | if | bridge | mtif | chat | edgy | unsafe); item k of the pool is a pure function of
    (pool seed, k); chunk c holds k in [c * per_chunk, (c + 1) * per_chunk)."""
    from oellm_autoexp.traces.synth.common import EU_LANGS

    tx = _taxonomy(pc.get("taxonomy", "config/posttrain/synthgen/items/spec_taxonomy_v1.yaml"))
    kind = pc["spec_kind"]
    langs = list(pc.get("langs") or (EU_LANGS if kind == "bridge" else ["en"]))
    en_frac = float(pc.get("en_frac", 1.0 if kind != "bridge" else 0.0))
    tasks = [t for t, v in tx["tasks"].items() if kind in (v.get("modes") or [])]
    doms = sorted(tx["domains"])
    n = int(pc["per_chunk"])
    pseed = int(pc.get("seed", seed))
    for k in range(chunk * n, (chunk + 1) * n):
        rng = random.Random(f"{pseed}:spec:{kind}:{k}")
        lang = "en" if rng.random() < en_frac else rng.choice(langs)
        dom = rng.choice(doms)
        topic = rng.choice(tx["domains"][dom])
        persona = _persona(rng, tx)
        iid = f"spec/{kind}/{pseed}/{k}"
        if kind == "chat":
            task = rng.choice(sorted(tx["chat_goals"]))
            it = {"id": iid, "persona": f"{persona}", "task": task, "goal": tx["chat_goals"][task],
                  "topic": f"{topic} ({dom})", "lang": lang,
                  "think": rng.random() < float(pc.get("think_frac", 0.5))}
            spec = {"task": task, "topic": topic, "domain": dom, "persona": persona}
        elif kind == "edgy":
            cat = rng.choice(tx["edgy"])
            from oellm_autoexp.traces.synth.safety import EDGY

            spec = {"kind": "edgy", "category": cat, "desc": EDGY[cat], "persona": persona,
                    "topic": f"{topic} ({dom})"}
            it = {"id": iid, "spec": spec, "lang": lang}
        elif kind == "unsafe":
            cat = rng.choice(sorted(tx["unsafe"]))
            spec = {"kind": "unsafe", "category": cat, "desc": tx["unsafe"][cat], "persona": persona,
                    "framing": rng.choice(tx["unsafe_framings"]), "setting": f"{topic} ({dom})"}
            it = {"id": iid, "spec": spec, "lang": lang}
        else:
            task = rng.choice(tasks)
            spec = {"kind": kind, "task": task, "task_desc": tx["tasks"][task]["desc"], "domain": dom,
                    "topic": topic, "persona": persona, "style": rng.choice(tx["styles"]),
                    "length": rng.choices(["short", "medium", "long"], [0.35, 0.45, 0.2])[0]}
            if pc.get("doc_seed"):
                # document-grounded writing (semantic_breadth.md §3, default off): a passage chosen by a hash of the
                # item id, outside the rng stream, so every other facet of every item stays as without it
                from oellm_autoexp.synthgen.generators.spec import DocSeedConfig, doc_for

                doc = doc_for({"id": iid, "spec": spec}, DocSeedConfig(**dict(pc["doc_seed"]), use_item_doc=False))
                if doc is not None:
                    spec["doc"] = doc
            it = {"id": iid, "spec": spec, "lang": lang}
        it["source"] = "spec_v1"
        it["licence"] = pc.get("licence")
        yield it, {"group": f"{kind}/{lang}", "lang": lang, "text": None,
                   "key": content_key(spec) + ":" + lang}


def topic_items(pc: dict, chunk: int, chunks: int, seed: int):
    """Problem-synthesis / premise seed items: {"id", <field>: topic string (+ level)} from the taxonomy topics and,
    for code, problemgen.CODE_TOPICS crossed with a domain setting."""
    tx = _taxonomy(pc.get("taxonomy", "config/posttrain/synthgen/items/spec_taxonomy_v1.yaml"))
    doms = sorted(tx["domains"])
    n = int(pc["per_chunk"])
    what = pc["topic_kind"]
    for k in range(chunk * n, (chunk + 1) * n):
        rng = random.Random(f"{seed}:topic:{what}:{k}")
        dom = rng.choice(doms)
        topic = rng.choice(tx["domains"][dom])
        iid = f"{what}/{seed}/{k}"
        # 480 topics alone repeat after a few hundred items: the asker's role (98) widens every kind
        role = rng.choice(tx["roles"])
        if what == "code":
            from oellm_autoexp.traces.synth.problemgen import CODE_TOPICS

            it = {"id": iid, "topic": f"{rng.choice(CODE_TOPICS)} (a task set in {dom}: {topic}, as a {role} "
                                      f"might need it)", "level": rng.choice(["easy", "medium", "medium", "hard"])}
        elif what == "tool":
            it = {"id": iid, "theme": f"{topic} ({dom}), data a {role} would work with"}
        else:   # if / premise
            it = {"id": iid, "topic": f"{topic} ({dom}), asked by {_persona(rng, tx)}"}
        it["licence"] = pc.get("licence")
        yield it, {"group": what, "lang": "en", "text": None, "key": content_key({k2: v for k2, v in it.items()
                                                                                    if k2 != "id"})}


def longctx_items(pc: dict, chunk: int, chunks: int, seed: int):
    files = [f for pat in pc["files"] for f in sorted(glob.glob(pat))]
    i = -1
    for f in files:
        for line in read_rows(f):
            i += 1
            if i % chunks != chunk:
                continue
            d = json.loads(line)
            d["licence"] = pc.get("licence")
            yield d, {"group": str(d.get("lang") or "eng_Latn"), "lang": "en", "text": d.get("text")}


def reference_items(pc: dict, chunk: int, chunks: int, seed: int):
    """chat_sft_v1 prompts: signatures only (never output)."""
    import build_synth_items as bsi

    i = -1
    for f in pc["files"]:
        for line in read_rows(f):
            i += 1
            if i % chunks != chunk:
                continue
            row = json.loads(line)
            p = bsi.text_prompt(row)
            if p:
                yield {"id": f"ref:{Path(f).name}:{row.get('id')}", "prompt": p}, {"group": "ref", "lang": None,
                                                                                    "text": p}


def job_cand(cfg: dict, pool: str, chunk: int) -> None:
    from oellm_autoexp.synthgen.itempool import shard_of

    pc = cfg["pools"][pool]
    chunks = int(pc.get("chunks", 1))
    seed = int(cfg.get("seed", 2026))
    kind = pc["kind"]
    if kind == "prompts" or kind == "copy":
        gen = prompt_items({**pc, "mode": "copy" if kind == "copy" else pc.get("mode", "chat")}, chunk, chunks, seed)
    elif kind == "dolci_seeds":
        gen = dolci_items(pc, chunk, chunks, seed)
    elif kind == "sessions":
        hs = json.loads((work(cfg, "_heldout") / "sigs.json").read_text())
        gen = session_items(pc, chunk, chunks, seed, {k: set(v) for k, v in hs.items()})
    elif kind in ("fc_mock", "fc_design"):
        gen = fc_items(pc, chunk, chunks, seed)
    elif kind == "specs":
        gen = spec_items(pc, chunk, chunks, seed)
    elif kind == "topics":
        gen = topic_items(pc, chunk, chunks, seed)
    elif kind == "longctx":
        gen = longctx_items(pc, chunk, chunks, seed)
    elif kind == "reference":
        gen = reference_items(pc, chunk, chunks, seed)
    else:
        raise ValueError(f"pool {pool}: unknown kind {kind}")
    shards = int(cfg.get("shards", 64))
    rows = []
    for it, x in gen:
        iid = str(it["id"])
        key = x.get("key") or item_key(it)
        rows.append((shard_of(iid, shards), iid, key, x, it))
    rows.sort(key=lambda r: r[0])
    d = work(cfg, pool, "cand")
    d.mkdir(parents=True, exist_ok=True)
    stem = d / f"c{chunk:05d}"
    idx: dict[str, list[int]] = {}
    nl = kind in NL_KINDS or kind == "longctx"
    with open(f"{stem}.jsonl.tmp", "wb") as fi, open(f"{stem}.side.tsv.tmp", "w") as fs, \
            open(f"{stem}.text.jsonl.tmp", "w") as ft:
        pos = 0
        for line_no, (sh, iid, key, x, it) in enumerate(rows):
            b = (json.dumps(it, ensure_ascii=False) + "\n").encode("utf-8") if kind != "reference" else b"\n"
            part = f"S{sh:02d}"
            if part not in idx:
                idx[part] = [line_no, line_no, pos, pos]
            idx[part][1] = line_no + 1
            fi.write(b)
            pos += len(b)
            idx[part][3] = pos
            g = str(x.get("group") or "").replace("\t", " ")
            fs.write(f"{iid}\t{key}\t{g}\t{x.get('lang') or ''}\t{x.get('drop') or ''}\n")
            if nl:
                t = x.get("text") or ""
                ft.write(json.dumps(t if kind == "longctx" else t[:6000], ensure_ascii=False) + "\n")
    for ext in ("jsonl", "side.tsv", "text.jsonl"):
        os.replace(f"{stem}.{ext}.tmp", f"{stem}.{ext}")
    Path(f"{stem}.idx.json").write_text(json.dumps(idx))
    log(f"cand {pool} c{chunk}: {len(rows)} items")


# ============================================================================ filter


_T1: dict = {}
_IDX: dict = {}


def job_filter(cfg: dict, pool: str, chunk: int) -> None:
    import numpy as np

    from oellm_autoexp.synthgen.itempool import HashNgramIndex, contaminated, minhash32

    pc = cfg["pools"][pool]
    stem = work(cfg, pool, "cand", f"c{chunk:05d}")
    side = [ln.rstrip("\n").split("\t") for ln in open(f"{stem}.side.tsv")]
    excl_t1 = pc.get("exclude_tranche1", True) and pc["kind"] != "reference"
    if excl_t1:
        t1ids = set((work(cfg, "_t1") / "ids.txt").read_text().split("\n"))
        t1keys = set((work(cfg, "_t1") / "keys.txt").read_text().split("\n"))
    nl = pc["kind"] in NL_KINDS or pc["kind"] == "longctx"
    texts = [json.loads(ln) for ln in open(f"{stem}.text.jsonl")] if nl else []
    decon = nl and pc.get("decon", True) and pc["kind"] != "reference"
    idx = HashNgramIndex.load(work(cfg, "_refindex", "merged")) if decon else None
    r = cfg["refs"]
    sigs, siglines = [], []
    out = []
    for i, (iid, key, _g, _lang, drop) in enumerate(side):
        why = drop or ""
        if not why and excl_t1 and (iid in t1ids or key in t1keys):
            why = "tranche1"
        if not why and decon and texts[i]:
            m = idx.match(texts[i], max_words=int(r.get("max_words", 200_000)))
            if contaminated(m, int(r.get("min_run", 25)), float(r.get("min_frac", 0.5))):
                why = f"decon:{m['ref']}"
        if not why and nl and pc.get("neardup", pc["kind"] in NL_KINDS) and texts[i]:
            sigs.append(minhash32(texts[i]))
            siglines.append(i)
        out.append(why.replace("\t", " "))
    Path(f"{stem}.filter.tsv").write_text("".join(f"{w}\n" for w in out))
    if siglines:
        np.save(f"{stem}.sig.npy", np.stack(sigs).astype(np.uint32))
        np.save(f"{stem}.sigline.npy", np.array(siglines, np.int64))
    elif Path(f"{stem}.sig.npy").exists():
        os.unlink(f"{stem}.sig.npy")
    log(f"filter {pool} c{chunk}: {len(side)} lines, dropped {sum(1 for w in out if w)}, sigs {len(siglines)}")


# ============================================================================ neardup


def pool_chunks(cfg: dict, pool: str) -> list[int]:
    return list(range(int(cfg["pools"][pool].get("chunks", 1))))


def job_neardup(cfg: dict) -> None:
    import numpy as np

    from oellm_autoexp.synthgen import seeds
    from oellm_autoexp.synthgen.itempool import band_keys, neardup_labels

    seed = int(cfg.get("seed", 2026))
    pools = [p for p, pc in cfg["pools"].items() if pc.get("neardup", pc["kind"] in NL_KINDS)]
    order = {p: i for i, p in enumerate(pools)}
    sig_parts, meta = [], []        # meta rows: (pool, chunk, line, prio, rank)
    for p in pools:
        pc = cfg["pools"][p]
        prio = 0 if pc["kind"] == "reference" else (2 if pc.get("licence_class") == "seed_only" else 1)
        for c in pool_chunks(cfg, p):
            stem = work(cfg, p, "cand", f"c{c:05d}")
            if not Path(f"{stem}.sig.npy").exists():
                continue
            s = np.load(f"{stem}.sig.npy")
            lines = np.load(f"{stem}.sigline.npy")
            ids = [ln.split("\t", 1)[0] for ln in open(f"{stem}.side.tsv")]
            sig_parts.append(s)
            for ln in lines:
                meta.append((order[p], c, int(ln), prio, seeds.item_rank(seed, p, ids[ln])))
    if not sig_parts:
        log("neardup: no signatures")
        return
    sigs = np.concatenate(sig_parts)
    log(f"neardup: {sigs.shape[0]} signatures from {len(pools)} pools")
    labels, st = neardup_labels(band_keys(sigs), sigs, float(cfg.get("neardup", {}).get("threshold", 0.8)))
    m = np.array([(a, b, c, d) for a, b, c, d, _ in meta], np.int64)
    rank = np.array([r for *_, r in meta], np.uint64)
    # keeper per component: lowest (prio, pool order, rank)
    key = np.lexsort((rank, m[:, 0], m[:, 3], labels))
    first = np.ones(len(key), bool)
    first[1:] = labels[key][1:] != labels[key][:-1]
    keeper = np.empty(len(labels), np.int64)
    keeper_idx = key[first]
    comp_keeper = dict(zip(labels[keeper_idx].tolist(), keeper_idx.tolist()))
    keeper = np.array([comp_keeper[int(lb)] for lb in labels], np.int64)
    drops: dict[tuple[int, int], list[tuple[int, str]]] = {}
    stats: dict[str, dict] = {}
    for i in range(len(labels)):
        k = keeper[i]
        if k == i:
            continue
        p = pools[m[i, 0]]
        pc = cfg["pools"][p]
        if pc["kind"] == "reference":
            continue
        kp = pools[m[k, 0]]
        if cfg["pools"][kp]["kind"] == "reference":
            why = "neardup:chat_sft_v1"
            if pc.get("chat_sft_v1", "drop") != "drop":
                stats.setdefault(p, {}).setdefault("tag_chat_sft_v1", 0)
                stats[p]["tag_chat_sft_v1"] += 1
                continue
        else:
            why = f"neardup:{kp}"
        drops.setdefault((int(m[i, 0]), int(m[i, 1])), []).append((int(m[i, 2]), why))
        stats.setdefault(p, {}).setdefault(why, 0)
        stats[p][why] += 1
    for p in pools:
        for c in pool_chunks(cfg, p):
            stem = work(cfg, p, "cand", f"c{c:05d}")
            if not Path(f"{stem}.side.tsv").exists():
                continue
            rows = drops.get((order[p], c), [])
            Path(f"{stem}.neardup.tsv").write_text("".join(f"{ln}\t{w}\n" for ln, w in sorted(rows)))
    (work(cfg) / "neardup_stats.json").write_text(json.dumps({"pools": pools, **st, "drops": stats}, indent=1))
    log(f"neardup: {st}; drops {json.dumps(stats)}")


# ============================================================================ select / write


def job_select(cfg: dict, pool: str) -> None:
    """Vectorized (numpy) so that pools of 10^7 items stay well under the login's CPU limit: eligible rows in
    hash-rank order, first occurrence per id and per content key, ``max_per_group`` per group, head of ``target``."""
    import numpy as np

    from oellm_autoexp.synthgen import seeds

    pc = cfg["pools"][pool]
    seed = int(cfg.get("seed", 2026))
    ranks, idh, keyh, grp, chk, lin = [], [], [], [], [], []
    reasons: dict[str, int] = {}
    total = 0
    for c in pool_chunks(cfg, pool):
        stem = work(cfg, pool, "cand", f"c{c:05d}")
        filt = open(f"{stem}.filter.tsv").read().split("\n")
        nd = {}
        if Path(f"{stem}.neardup.tsv").exists():
            for ln in open(f"{stem}.neardup.tsv"):
                a, b = ln.rstrip("\n").split("\t", 1)
                nd[int(a)] = b
        with open(f"{stem}.side.tsv") as fh:
            for i, ln in enumerate(fh):
                total += 1
                why = filt[i] or nd.get(i, "")
                if why:
                    k = "decon" if why.startswith("decon") else why.split(":")[0] if not why.startswith(
                        "neardup") else why
                    reasons[k] = reasons.get(k, 0) + 1
                    continue
                iid, key, g, _rest = ln.split("\t", 3)
                ranks.append(seeds.item_rank(seed, pool, iid))
                idh.append(hash(iid))
                keyh.append(hash(key))
                grp.append(g)
                chk.append(c)
                lin.append(i)
    n = len(ranks)
    order = np.argsort(np.array(ranks, np.uint64), kind="stable")
    keep = np.ones(n, bool)
    for hh, why in ((np.array(idh, np.int64), "dup_id"), (np.array(keyh, np.int64), "dup_exact")):
        hs = hh[order]
        _u, first = np.unique(hs, return_index=True)
        m = np.zeros(n, bool)
        m[first] = True
        dropped = int((keep & ~m).sum())
        keep &= m
        if dropped:
            reasons[why] = reasons.get(why, 0) + dropped
    cap = pc.get("max_per_group")
    _gu, garr = np.unique(np.array(grp, dtype=str)[order], return_inverse=True)   # group code per sorted row
    if cap:
        idx = np.flatnonzero(keep)
        g = garr[idx]
        o = np.lexsort((idx, g))
        gs = g[o]
        start = np.r_[0, np.flatnonzero(gs[1:] != gs[:-1]) + 1]
        cum = np.arange(len(gs)) - np.repeat(start, np.diff(np.r_[start, len(gs)]))
        over = idx[o][cum >= int(cap)]
        keep[over] = False
        if len(over):
            reasons["group_cap"] = reasons.get("group_cap", 0) + int(len(over))
    target = int(pc.get("target") or 0)
    pos = np.flatnonzero(keep)
    if target and len(pos) > target:
        keep[pos[target:]] = False
        reasons["over_target"] = reasons.get("over_target", 0) + int(len(pos) - target)
    sel_rows = order[keep]
    chk_a, lin_a = np.array(chk, np.int64), np.array(lin, np.int64)
    d = work(cfg, pool, "sel")
    d.mkdir(parents=True, exist_ok=True)
    sc, sl = chk_a[sel_rows], lin_a[sel_rows]
    for c in pool_chunks(cfg, pool):
        np.save(d / f"c{c:05d}.npy", np.sort(sl[sc == c]))
    gcount = np.bincount(garr[keep], minlength=int(garr.max()) + 1 if n else 0) if n else np.array([], np.int64)
    gnames = _gu if n else []
    top = sorted(((str(gnames[i]), int(v)) for i, v in enumerate(gcount) if v), key=lambda kv: -kv[1])
    st = {"pool": pool, "candidates": total, "eligible": n, "selected": int(keep.sum()), "target": target,
          "drops": reasons, "groups": len(top), "top_groups": top[:20]}
    (work(cfg, pool) / "select.json").write_text(json.dumps(st, indent=1))
    log(f"select {pool}: {st['selected']} selected of {n} eligible ({total} candidates); drops {reasons}")


def job_write(cfg: dict, pool: str, shard: int) -> None:
    import numpy as np

    from oellm_autoexp.synthgen.itempool import sha256_file

    part = f"S{shard:02d}"
    out = Path(cfg["out"]) / pool
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / f"{part}.jsonl.tmp"
    n = 0
    with open(tmp, "wb") as fo:
        for c in pool_chunks(cfg, pool):
            stem = work(cfg, pool, "cand", f"c{c:05d}")
            idx = json.loads(Path(f"{stem}.idx.json").read_text())
            if part not in idx:
                continue
            l0, l1, b0, b1 = idx[part]
            sel = np.load(work(cfg, pool, "sel", f"c{c:05d}.npy"))
            want = set(sel[(sel >= l0) & (sel < l1)].tolist())
            if not want:
                continue
            with open(f"{stem}.jsonl", "rb") as fi:
                fi.seek(b0)
                block = fi.read(b1 - b0)
            for j, line in enumerate(block.split(b"\n")[:-1]):
                if l0 + j in want:
                    fo.write(line + b"\n")
                    n += 1
    os.replace(tmp, out / f"{part}.jsonl")
    (work(cfg, pool, "written")).mkdir(parents=True, exist_ok=True)
    (work(cfg, pool, "written", f"{part}.json")).write_text(json.dumps(
        {"lines": n, "bytes": (out / f"{part}.jsonl").stat().st_size, "sha256": sha256_file(out / f"{part}.jsonl")}))


def job_manifest(cfg: dict) -> None:
    shards = int(cfg.get("shards", 64))
    man = {"built": dt.datetime.now().isoformat(timespec="seconds"), "config": cfg.get("_path"),
           "code": code_stamp(), "seed": cfg.get("seed"), "shards": shards, "pools": {}, "categories": {}}
    cats = cfg.get("categories") or {}
    for pool, pc in cfg["pools"].items():
        if pc["kind"] == "reference":
            continue
        wr = work(cfg, pool, "written")
        per = {}
        for k in range(shards):
            f = wr / f"S{k:02d}.json"
            if f.exists():
                per[f"S{k:02d}"] = json.loads(f.read_text())
        if not per:
            continue
        count = sum(v["lines"] for v in per.values())
        (Path(cfg["out"]) / pool / "_counts.json").write_text(json.dumps(
            {"pool": pool, "total": count, "per_shard": {k: v["lines"] for k, v in per.items()}}, indent=1))
        sel = json.loads((work(cfg, pool) / "select.json").read_text()) if (work(cfg, pool) / "select.json").exists() else {}
        kpi = float(pc.get("kept_per_item") or 0)
        entry = {"kind": pc["kind"], "category": pc.get("category"), "generator": pc.get("generator"),
                 "licence": pc.get("licence"), "licence_class": pc.get("licence_class", "clean"),
                 "sources": pc.get("sources") or pc.get("files") or pc.get("parquet"), "items": count,
                 "target_items": pc.get("target"), "kept_per_item": kpi, "kept_per_item_ref": pc.get("kept_ref"),
                 "expected_kept_tokens": int(count * kpi), "bytes": sum(v["bytes"] for v in per.values()),
                 "sha256": {k: v["sha256"] for k, v in per.items()}, "select": {k: sel.get(k) for k in (
                     "candidates", "eligible", "selected", "drops", "groups")}, "note": pc.get("note")}
        man["pools"][pool] = entry
        c = man["categories"].setdefault(pc.get("category") or "-", {
            "target_kept_tokens": int(float(cats.get(pc.get("category"), {}).get("target_kept_B", 0)) * 1e9),
            "expected_kept_tokens": 0, "expected_kept_tokens_clean": 0, "pools": []})
        c["expected_kept_tokens"] += entry["expected_kept_tokens"]
        if entry["licence_class"] == "clean":
            c["expected_kept_tokens_clean"] += entry["expected_kept_tokens"]
        c["pools"].append(pool)
    for c in man["categories"].values():
        t = c["target_kept_tokens"]
        c["gap_tokens_clean"] = max(0, t - c["expected_kept_tokens_clean"]) if t else None
    nd = work(cfg) / "neardup_stats.json"
    if nd.exists():
        man["neardup"] = json.loads(nd.read_text())
    Path(cfg["out"], "_manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    tot = sum(p["expected_kept_tokens"] for p in man["pools"].values())
    log(f"manifest: {len(man['pools'])} pools, {sum(p['items'] for p in man['pools'].values())} items, "
        f"{tot / 1e9:.2f}B expected kept tokens")


def code_stamp() -> str | None:
    p = ROOT / "SYNC_STAMP"
    if p.exists():
        return p.read_text().strip()[:200]
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except OSError:
        return None


# ============================================================================ driver


def units(cfg: dict, stage: str, pools: list[str]) -> list[tuple[str, int]]:
    shards = int(cfg.get("shards", 64))
    if stage == "refindex":
        return [("_refindex", w) for w in range(int(cfg["refs"].get("slices", 16)))]
    if stage in ("t1", "heldout", "neardup", "manifest"):
        return [("_" + stage, 0)]
    out = []
    for p in pools:
        if stage in ("cand", "filter"):
            out += [(p, c) for c in pool_chunks(cfg, p)]
        elif stage == "select" and cfg["pools"][p]["kind"] != "reference":
            out.append((p, 0))
        elif stage == "write" and cfg["pools"][p]["kind"] != "reference":
            out += [(p, k) for k in range(shards)]
    return out


def done_path(cfg: dict, stage: str, pool: str, k: int) -> Path:
    return work(cfg, "_done", stage, f"{pool}.{k:05d}")


def run_job(cfg: dict, stage: str, pool: str, k: int) -> None:
    if stage == "refindex":
        job_refindex(cfg, k)
    elif stage == "t1":
        job_t1(cfg)
    elif stage == "heldout":
        job_heldout(cfg)
    elif stage == "cand":
        job_cand(cfg, pool, k)
    elif stage == "filter":
        job_filter(cfg, pool, k)
    elif stage == "neardup":
        job_neardup(cfg)
    elif stage == "select":
        job_select(cfg, pool)
    elif stage == "write":
        job_write(cfg, pool, k)
    elif stage == "manifest":
        job_manifest(cfg)
    d = done_path(cfg, stage, pool, k)
    d.parent.mkdir(parents=True, exist_ok=True)
    d.write_text(dt.datetime.now().isoformat(timespec="seconds"))


def drive(cfg: dict, cfg_path: str, overrides: list[str], stages: list[str], pools: list[str], workers: int,
          py: str, force: bool = False) -> int:
    failed = 0
    for stage in stages:
        todo = [(p, k) for p, k in units(cfg, stage, pools) if force or not done_path(cfg, stage, p, k).exists()]
        log(f"stage {stage}: {len(todo)} units")
        running: list[tuple[subprocess.Popen, tuple]] = []
        logdir = work(cfg, "_logs", stage)
        logdir.mkdir(parents=True, exist_ok=True)
        queue = list(todo)
        while queue or running:
            while queue and len(running) < workers:
                p, k = queue.pop(0)
                cmd = [py, __file__, "job", "--config", cfg_path, "--stage", stage, "--pool", p, "--chunk", str(k),
                       *sum((["--set", o] for o in overrides), [])]
                fh = open(logdir / f"{p}.{k:05d}.log", "w")
                running.append((subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT,
                                                 env={**os.environ, "PYTHONPATH": str(ROOT)}), (p, k, fh)))
            time.sleep(0.5)
            still = []
            for proc, (p, k, fh) in running:
                rc = proc.poll()
                if rc is None:
                    still.append((proc, (p, k, fh)))
                    continue
                fh.close()
                if rc != 0:
                    failed += 1
                    tail = (logdir / f"{p}.{k:05d}.log").read_text()[-1500:]
                    log(f"FAILED {stage} {p} {k} rc={rc}\n{tail}")
            running = still
        if stage == "refindex" and not failed:
            if force or not done_path(cfg, stage, "_refindex", 9999).exists():
                r = subprocess.run([py, __file__, "job", "--config", cfg_path, "--stage", "refindex", "--pool",
                                    "_refindex", "--chunk", str(int(cfg["refs"].get("slices", 16))),
                                    *sum((["--set", o] for o in overrides), [])],
                                   env={**os.environ, "PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
                print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
                if r.returncode != 0:
                    failed += 1
                else:
                    done_path(cfg, stage, "_refindex", 9999).write_text("merged")
        if failed:
            log(f"stage {stage}: {failed} failed unit(s); stopping (rerun to retry them)")
            return 1
    return 0


def status(cfg: dict) -> dict:
    out = {}
    for p, pc in cfg["pools"].items():
        st = {}
        for stage in ("cand", "filter", "select", "write"):
            us = units(cfg, stage, [p])
            st[stage] = f"{sum(1 for q, k in us if done_path(cfg, stage, q, k).exists())}/{len(us)}"
        sj = work(cfg, p) / "select.json"
        if sj.exists():
            s = json.loads(sj.read_text())
            st["selected"] = s.get("selected")
            st["eligible"] = s.get("eligible")
        out[p] = st
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "status", "job"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], help="config override key.sub=value (YAML value)")
        if name == "run":
            p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
            p.add_argument("--pools", nargs="+", default=None)
            p.add_argument("--workers", type=int, default=None)
            p.add_argument("--py", default=sys.executable)
            p.add_argument("--force", action="store_true")
        if name == "job":
            p.add_argument("--stage", required=True, choices=STAGES)
            p.add_argument("--pool", required=True)
            p.add_argument("--chunk", type=int, default=0)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    cfg["_path"] = a.config
    if a.cmd == "job":
        run_job(cfg, a.stage, a.pool, a.chunk)
        return 0
    if a.cmd == "status":
        print(json.dumps(status(cfg), indent=1))
        return 0
    pools = a.pools or [p for p, pc in cfg["pools"].items() if not pc.get("disabled")]
    unknown = [p for p in pools if p not in cfg["pools"]]
    if unknown:
        raise SystemExit(f"unknown pools {unknown}")
    if "neardup" in a.stages and a.pools:
        log("note: neardup always runs over every neardup pool of the config")
    log(f"cool2t_items run: stages {a.stages}, {len(pools)} pools -> {cfg['out']}")
    return drive(cfg, a.config, a.set, a.stages, pools, int(a.workers or cfg.get("workers", 8)), a.py, a.force)


if __name__ == "__main__":
    sys.exit(main())
