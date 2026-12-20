#!/usr/bin/env python3
"""Passage corpus for document-grounded spec prompts (docs/nucleus_hybrid_posttraining/semantic_breadth.md §5).

    passage_corpus.py run    --config config/posttrain/synthgen/passages/passage_corpus_v1.yaml [--stages ...]
    passage_corpus.py status --config ...

Stages (resumable; everything under ``work``; the workstation, MN5 has no internet):

| stage | what |
|---|---|
| fetch | per source: random row groups of the pinned HF dataset (FineWeb sample-100BT, FineWeb-2 per language, FinePDFs / FinePDFs-Edu, Wikipedia 20231101 per language), ``docs_per_rg`` random documents each, ``per_doc`` passages per document (~``words`` words from a paragraph start; tables, menus, boilerplate and digit / link-heavy text skipped) -> ``cand/<source>.jsonl`` (append-only; finished row groups in ``cand/<source>.rg``) until ``candidates`` passages |
| decon | every candidate against the eval-reference 13-gram index of the item-pool build (``itempool.HashNgramIndex``, same rule: run >= 25 words or >= 50 % of the windows) -> ``decon/<source>.tsv`` (dropped ids) |
| classify | MiniLM embeddings (``semantic.make_embedder``) -> nearest of the 40 spec-taxonomy domains + cosine -> ``class/<source>.npz`` |
| select | per language group: exact text duplicates and semantic near-duplicates (cosine > ``dedup_threshold`` inside k-means clusters) out; hash-rank order; per-source quotas; at most ``max_domain_share`` of the group per domain; FinePDFs-Edu <= ``max_edu_share`` of the corpus -> ``corpus.jsonl.gz`` + ``manifest.json`` |
| push | rsync ``corpus.jsonl.gz`` + ``manifest.json`` to ``remote:remote_dir`` (MN5) |

Every passage: ``id`` (``<source>:<doc id>#<k>``), ``text``, ``lang`` (ISO 639-1), ``source``, ``dataset``,
``revision``, ``licence``, ``url``, ``title`` (Wikipedia), ``domain``, ``domain_sim``. The ``id`` / ``text`` / ``lang``
fields are what ``SpecGenerator.doc_seed`` / the ``cool2t_items.py`` ``doc_seed`` option read; the rest is the
attribution table (Wikipedia: CC BY-SA, so the released synthetic data is CC BY-SA, docs/aiact/copyright_policy.md).
Typed launch: ``config/experiments/korbi/posttrain/passage_corpus_local.yaml`` (run_autoexp, local).
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from compoconf import ConfigInterface, parse_config  # noqa: E402

STAGES = ("fetch", "decon", "classify", "select", "push")


@dataclass(kw_only=True)
class SourceConfig(ConfigInterface):
    """One fetch source. ``path``: the parquet directory inside the dataset repo; ``group``: the language group the
    passages count toward (ISO 639-1); ``candidates``: passages to fetch; ``share``: the source's share of its
    group's selection target; ``edu``: counts toward ``max_edu_share``."""

    name: str = ""
    dataset: str = ""
    revision: str = ""
    path: str = ""
    lang: str = "en"
    licence: str = ""
    candidates: int = 0
    share: float = 1.0
    docs_per_rg: int = 100
    per_doc: int = 1
    edu: bool = False
    title_field: str = ""


@dataclass(kw_only=True)
class PassageCorpusConfig(ConfigInterface):
    work: str = "output/passage_corpus"
    seed: int = 2026
    words: int = 160
    min_words: int = 80
    threads: int = 8
    sources: list[SourceConfig] = field(default_factory=list)
    targets: dict[str, int] = field(default_factory=dict)       # language group -> passages selected
    max_domain_share: float = 0.05
    max_edu_share: float = 0.2
    min_domain_sim: float = 0.1
    dedup_threshold: float = 0.95
    refindex: str = ""
    decon_min_run: int = 25
    decon_min_frac: float = 0.5
    taxonomy: str = "config/posttrain/synthgen/items/spec_taxonomy_v1.yaml"
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    remote: str = ""
    remote_dir: str = ""


def load_config(path: str) -> PassageCorpusConfig:
    import yaml

    return parse_config(PassageCorpusConfig, yaml.safe_load(Path(path).read_text()) or {})


def log(msg: str) -> None:
    print(f"[passages {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stable(*key) -> int:
    return int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "little")


# --------------------------------------------------------------------------- passage cutting

TABLEISH = re.compile(r"(\|.*\|)|(\.{4,})|(^\s*[\d.,%$€-]+\s*$)", re.M)
BOILER = re.compile(r"cookie|javascript|privacy policy|all rights reserved|click here|log ?in\b|sign ?up|subscribe|"
                    r"terms of (?:use|service)|add to (?:cart|basket)|copyright ©|\bhttps?://|www\.", re.I)


def passage_ok(text: str) -> bool:
    if not text:
        return False
    alpha = sum(c.isalpha() for c in text) / max(1, len(text))
    digits = sum(c.isdigit() for c in text) / max(1, len(text))
    lines = [ln for ln in text.split("\n") if ln.strip()]
    short_lines = sum(len(ln.split()) < 5 for ln in lines)
    return (alpha >= 0.7 and digits <= 0.12 and len(TABLEISH.findall(text)) <= 2 and len(BOILER.findall(text)) <= 1
            and (len(lines) <= 3 or short_lines / len(lines) <= 0.5))


def cut_passages(doc_id: str, text: str, words: int, min_words: int, per_doc: int, seed: int) -> list[str]:
    """Up to ``per_doc`` non-overlapping passages of ~``words`` words, each from a paragraph start (random among the
    valid starts, seeded by the document id)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    if len(paras) == 1:                     # one block (some web texts): split on single newlines
        paras = [p.strip() for p in paras[0].split("\n") if p.strip()]
    cands = []
    for i in range(len(paras)):
        ws: list[str] = []
        j = i
        while j < len(paras) and len(ws) < words:
            ws += paras[j].split()
            j += 1
        if len(ws) < min_words:
            continue
        chunk = "\n\n".join(paras[i:j])
        if passage_ok(chunk):
            cands.append((i, j, " ".join(ws[:words])))
    rng = random.Random(stable(seed, doc_id))
    rng.shuffle(cands)
    out, used = [], set()
    for i, j, t in cands:
        if any(k in used for k in range(i, j)):
            continue
        used.update(range(i, j))
        out.append(t)
        if len(out) >= per_doc:
            break
    return out


# --------------------------------------------------------------------------- fetch


def _files(fs, s: SourceConfig) -> list[str]:
    root = f"datasets/{s.dataset}{'@' + s.revision if s.revision else ''}/{s.path}"
    return sorted(p for p in fs.ls(root, detail=False) if p.endswith(".parquet"))


_FS = None
_FS_PID = None


def _fs(fresh: bool = False):
    """One HfFileSystem per process (forked pool workers must not share the parent's HTTP session)."""
    global _FS, _FS_PID
    from huggingface_hub import HfFileSystem

    if _FS is None or fresh or _FS_PID != os.getpid():
        _FS, _FS_PID = HfFileSystem(skip_instance_cache=True), os.getpid()
    return _FS


def _open_pf(path: str):
    import pyarrow.parquet as pq

    for attempt in range(6):
        try:
            return pq.ParquetFile(_fs(attempt > 0).open(path, block_size=8 << 20))
        except Exception:  # noqa: BLE001
            if attempt == 5:
                raise
            time.sleep(min(60, 5 * 2 ** attempt))


def _num_rgs(path: str) -> int:
    return _open_pf(path).metadata.num_row_groups


def _fetch_rg(job: tuple) -> list[dict]:
    """One row group of one source -> passages (a worker process: cutting is CPU-bound Python)."""
    s, f, g, seed, words, min_words = job
    cols = ["id", "text", "url"] + ([s["title_field"]] if s["title_field"] else [])
    rows = None
    for attempt in range(6):
        try:
            pf = _open_pf(f)
            names = pf.schema_arrow.names
            rows = pf.read_row_group(g, columns=[c for c in cols if c in names]).to_pylist()
            break
        except Exception:  # noqa: BLE001
            time.sleep(min(60, 5 * 2 ** attempt))
            _fs(True)
    if rows is None:
        return []
    r = random.Random(stable(seed, f, g))
    r.shuffle(rows)
    recs = []
    for row in rows[: s["docs_per_rg"]]:
        did = str(row.get("id"))
        for k, t in enumerate(cut_passages(did, row.get("text") or "", words, min_words, s["per_doc"], seed)):
            recs.append({"id": f"{s['name']}:{did}#{k}", "text": t, "lang": s["lang"], "source": s["name"],
                         "dataset": s["dataset"], "revision": s["revision"], "licence": s["licence"],
                         "url": row.get("url"), "title": row.get(s["title_field"]) if s["title_field"] else None,
                         "edu": s["edu"]})
    return recs


def fetch_source(cfg: PassageCorpusConfig, s: SourceConfig, pool=None) -> int:
    """Fetch ``s.candidates`` passages (resumable: finished row groups in ``cand/<source>.rg``). Returns the count."""
    d = Path(cfg.work) / "cand"
    d.mkdir(parents=True, exist_ok=True)
    out, rgf = d / f"{s.name}.jsonl", d / f"{s.name}.rg"
    have = sum(1 for _ in open(out)) if out.exists() else 0
    done = set(rgf.read_text().split("\n")) - {""} if rgf.exists() else set()
    if have >= s.candidates:
        return have
    root = f"datasets/{s.dataset}{'@' + s.revision if s.revision else ''}/{s.path}"
    files = sorted(p for p in _fs().ls(root, detail=False) if p.endswith(".parquet"))
    rng = random.Random(stable(cfg.seed, s.name, len(done)))
    own = pool is None
    pool = pool or cf.ProcessPoolExecutor(cfg.threads)
    # metadata of a random subset of files only (one ~1 s read per file); more files when the subset runs out
    files = sorted(rng.sample(files, min(len(files), max(8, cfg.threads))))
    nrg = dict(zip(files, pool.map(_num_rgs, files)))
    sd = {k: getattr(s, k) for k in ("name", "dataset", "revision", "lang", "licence", "docs_per_rg", "per_doc",
                                     "edu", "title_field")}

    def pick():
        for _ in range(50):
            f = rng.choice(files)
            if f not in nrg:
                nrg[f] = _num_rgs(f)
            g = rng.randrange(nrg[f])
            if f"{f}\t{g}" not in done:
                return f, g
        return None

    exhausted = False
    with open(out, "a", encoding="utf-8") as fo, open(rgf, "a") as fr:
        while have < s.candidates:
            batch = []
            # about as many row groups as the remaining passages need (half the documents give a passage)
            need = max(1, -(-(s.candidates - have) * 2 // max(1, s.docs_per_rg * s.per_doc)))
            for _ in range(min(cfg.threads * 2, need + 2)):
                p = pick()
                if p is None:
                    break
                done.add(f"{p[0]}\t{p[1]}")
                batch.append(p)
            if not batch:
                exhausted = True
                break
            jobs = [(sd, f, g, cfg.seed, cfg.words, cfg.min_words) for f, g in batch]
            for (f, g), recs in zip(batch, pool.map(_fetch_rg, jobs)):
                for r in recs:
                    fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                have += len(recs)
                fr.write(f"{f}\t{g}\n")
            fo.flush()
            fr.flush()
            log(f"fetch {s.name}: {have} / {s.candidates} ({len(done)} row groups)")
    if own:
        pool.shutdown()
    if exhausted:
        log(f"fetch {s.name}: source exhausted at {have} passages ({len(done)} row groups)")
    return have


def iter_cand(cfg: PassageCorpusConfig, s: SourceConfig):
    p = Path(cfg.work) / "cand" / f"{s.name}.jsonl"
    if not p.exists():
        return
    seen = set()
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            yield r


# --------------------------------------------------------------------------- decon / classify


def stage_decon(cfg: PassageCorpusConfig) -> None:
    from oellm_autoexp.synthgen.itempool import HashNgramIndex, contaminated

    idx = HashNgramIndex.load(cfg.refindex)
    d = Path(cfg.work) / "decon"
    d.mkdir(parents=True, exist_ok=True)
    for s in cfg.sources:
        out = d / f"{s.name}.tsv"
        if out.exists():
            continue
        bad, n = [], 0
        for r in iter_cand(cfg, s):
            n += 1
            m = idx.match(r["text"])
            if contaminated(m, cfg.decon_min_run, cfg.decon_min_frac):
                bad.append(f"{r['id']}\t{m['ref']}")
        out.write_text("".join(x + "\n" for x in bad))
        log(f"decon {s.name}: {len(bad)} / {n} contaminated")


def domain_vectors(cfg: PassageCorpusConfig, emb):
    import yaml

    tx = yaml.safe_load((ROOT / cfg.taxonomy).read_text())
    names = sorted(tx["domains"])
    return names, emb.encode([f"{d}: {', '.join(tx['domains'][d])}" for d in names])


def stage_classify(cfg: PassageCorpusConfig) -> None:
    import numpy as np

    from oellm_autoexp.synthgen.semantic import make_embedder
    from oellm_autoexp.synthgen.semdedup import EmbedderConfig

    emb = make_embedder(EmbedderConfig(model=cfg.embed_model, batch_size=256))
    names, dv = domain_vectors(cfg, emb)
    d = Path(cfg.work) / "class"
    d.mkdir(parents=True, exist_ok=True)
    for s in cfg.sources:
        out = d / f"{s.name}.npz"
        rows = list(iter_cand(cfg, s))
        if out.exists() and int(np.load(out)["n"]) == len(rows):
            continue
        e = emb.encode([r["text"] for r in rows]).astype(np.float16) if rows else np.zeros((0, dv.shape[1]), np.float16)
        sims = e.astype(np.float32) @ dv.T if len(rows) else np.zeros((0, len(names)))
        np.savez(out, n=len(rows), emb=e, domain=sims.argmax(1).astype(np.int16) if len(rows) else np.zeros(0, np.int16),
                 sim=sims.max(1).astype(np.float32) if len(rows) else np.zeros(0, np.float32), names=np.array(names))
        log(f"classify {s.name}: {len(rows)} passages")


# --------------------------------------------------------------------------- select


def stage_select(cfg: PassageCorpusConfig) -> dict:
    import numpy as np

    from oellm_autoexp.synthgen.semantic import semantic_dedup

    d = Path(cfg.work)
    groups: dict[str, list] = collections.defaultdict(list)          # lang -> [(source, row, emb, dom, sim)]
    names = None
    drops = collections.Counter()
    for s in cfg.sources:
        z = np.load(d / "class" / f"{s.name}.npz")
        names = [str(x) for x in z["names"]]
        bad = {ln.split("\t")[0] for ln in (d / "decon" / f"{s.name}.tsv").read_text().split("\n") if ln}
        for i, r in enumerate(iter_cand(cfg, s)):
            if r["id"] in bad:
                drops["decon"] += 1
                continue
            if float(z["sim"][i]) < cfg.min_domain_sim:
                drops["off_domain"] += 1
                continue
            groups[s.lang].append((s, r, z["emb"][i], int(z["domain"][i]), float(z["sim"][i])))
    total_target = sum(cfg.targets.values())
    edu_cap = int(cfg.max_edu_share * total_target)
    n_edu = 0
    out_rows, stats = [], {}
    for lang, cand in sorted(groups.items(), key=lambda kv: kv[0] != "en"):
        target = int(cfg.targets.get(lang, 0))
        if not target:
            continue
        seen_text, uniq = set(), []
        for c in cand:
            h = hashlib.sha1(" ".join(c[1]["text"].lower().split()).encode()).hexdigest()
            if h in seen_text:
                drops["dup_exact"] += 1
                continue
            seen_text.add(h)
            uniq.append(c)
        rank = np.array([stable(cfg.seed, "rank", c[1]["id"]) for c in uniq], np.uint64)
        e = np.stack([c[2] for c in uniq]).astype(np.float32)
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        of, _res = semantic_dedup(e, rank, k=max(1, len(uniq) // 1000), threshold=cfg.dedup_threshold)
        drops["semantic_dup"] += int((of >= 0).sum())
        order = [i for i in np.argsort(rank, kind="stable") if of[i] == -1]
        srcs = [s for s in cfg.sources if s.lang == lang]
        quota = {s.name: int(round(s.share * target)) for s in srcs}
        cap = max(1, int(cfg.max_domain_share * target))
        n_src, n_dom, chosen = collections.Counter(), collections.Counter(), []
        taken = np.zeros(len(uniq), bool)
        for strict in (True, False):                 # pass 1: source quotas; pass 2: fill, domain cap only
            for i in order:
                if len(chosen) >= target:
                    break
                if taken[i]:
                    continue
                s, r, _e, dom, sim = uniq[i]
                if n_dom[dom] >= cap or (strict and n_src[s.name] >= quota[s.name]):
                    continue
                if s.edu and n_edu >= edu_cap:
                    continue
                taken[i] = True
                n_src[s.name] += 1
                n_dom[dom] += 1
                n_edu += int(s.edu)
                chosen.append(dict(r, domain=names[dom], domain_sim=round(sim, 4)))
        out_rows += chosen
        stats[lang] = {"target": target, "candidates": len(cand), "selected": len(chosen), "sources": dict(n_src),
                       "domains": len(n_dom), "top_domain_share": round(max(n_dom.values()) / max(1, len(chosen)), 4)
                       if n_dom else 0.0}
        log(f"select {lang}: {len(chosen)} / {target} from {len(cand)} ({dict(n_src)})")
    corpus = d / "corpus.jsonl.gz"
    tmp = d / "corpus.jsonl.gz.tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as fo:
        for r in out_rows:
            r.pop("edu", None)
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, corpus)
    by_src = collections.Counter(r["source"] for r in out_rows)
    by_dom = collections.Counter(r["domain"] for r in out_rows)
    by_lic = collections.Counter(r["licence"] for r in out_rows)
    man = {"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "passages": len(out_rows),
           "sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(), "drops": dict(drops), "groups": stats,
           "sources": {s.name: {"dataset": s.dataset, "revision": s.revision, "path": s.path, "lang": s.lang,
                                "licence": s.licence, "selected": by_src.get(s.name, 0)} for s in cfg.sources},
           "licences": dict(by_lic), "domains": dict(by_dom.most_common()),
           "edu_share": round(sum(by_src[s.name] for s in cfg.sources if s.edu) / max(1, len(out_rows)), 4)}
    (d / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False))
    log(f"select: {len(out_rows)} passages -> {corpus}")
    return man


def stage_push(cfg: PassageCorpusConfig) -> None:
    if not cfg.remote:
        return
    d = Path(cfg.work)
    subprocess.run(["ssh", cfg.remote, f"mkdir -p {cfg.remote_dir}"], check=True)
    subprocess.run(["rsync", "-a", str(d / "corpus.jsonl.gz"), str(d / "manifest.json"),
                    f"{cfg.remote}:{cfg.remote_dir}/"], check=True)
    log(f"push -> {cfg.remote}:{cfg.remote_dir}")


def run(cfg: PassageCorpusConfig, stages) -> None:
    for st in stages:
        if st == "fetch":
            with cf.ProcessPoolExecutor(cfg.threads) as pool:
                for s in cfg.sources:
                    fetch_source(cfg, s, pool)
        elif st == "decon":
            stage_decon(cfg)
        elif st == "classify":
            stage_classify(cfg)
        elif st == "select":
            stage_select(cfg)
        elif st == "push":
            stage_push(cfg)


def status(cfg: PassageCorpusConfig) -> dict:
    d = Path(cfg.work) / "cand"
    out = {}
    for s in cfg.sources:
        p = d / f"{s.name}.jsonl"
        out[s.name] = {"have": sum(1 for _ in open(p)) if p.exists() else 0, "want": s.candidates}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--config", required=True)
    ap.add_argument("--stages", nargs="*", default=list(STAGES))
    ap.add_argument("--sources", nargs="*", default=[])
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.sources:
        cfg.sources = [s for s in cfg.sources if s.name in a.sources]
    if a.cmd == "status":
        print(json.dumps(status(cfg), indent=1))
        return 0
    run(cfg, a.stages)
    return 0


if __name__ == "__main__":
    sys.exit(main())
