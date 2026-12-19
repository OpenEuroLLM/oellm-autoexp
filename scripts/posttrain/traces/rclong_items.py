#!/usr/bin/env python3
"""Item pools of the wave-2 grounded reading-comprehension (B4), long-document (B7) and real-table (B5) tasks
(docs/nucleus_hybrid_posttraining/rc_longctx_tools_wave2.md).

    rclong_items.py run    --config config/posttrain/synthgen/items/rclong_items_v1.yaml [--stages ...] [--set k=v]
    rclong_items.py status --config ...

Stages (resumable; everything under ``work``; the WORKSTATION: MN5 has no internet, the build embeds on the local GPU):

| stage | what |
|---|---|
| fetch | per source: random row groups of the pinned HF dataset (Wikipedia 20231101 / FineWeb-Edu / FineWeb-2 / FinePDFs / FinePDFs-Edu per language), WHOLE documents (``rc`` length or ``long`` length, boilerplate-heavy ones skipped) -> ``docs/<source>.jsonl.gz`` (append-only gzip members; finished row groups in ``docs/<source>.rg``) until the source's quotas |
| decon | every document against the eval-reference 13-gram index of the item-pool build (``itempool.HashNgramIndex``; the rule of cool2t_items.py: a run >= 25 words or >= 50 % of the windows; the eval contexts of SQuAD v2, CoQA, Belebele are in it) -> ``decon/<source>.tsv`` (dropped ids) |
| build | per language: passages (paragraph-aligned windows), MiniLM embeddings + spherical k-means (``synthgen.semantic``), then the pools: ``rc_single`` (one passage), ``rc_multi`` (a seed passage + another part of its document and passages of RELATED documents of the same cluster, shuffled), ``rc_table`` (a markdown table / list with the paragraph before it), ``long_doc_w2`` (one long document), ``long_bundle`` (a seed document + related documents of its cluster up to the bundle length), ``data_tables`` (real tables as CSV for the data-task family). Every passage / document is used at most once -> ``build/<pool>.jsonl`` |
| shard | ``build/<pool>.jsonl`` -> ``out/<pool>/S00..S63.jsonl`` (shard = ``seeds.item_shard(id, 64)``) + ``_counts.json``; ``out/_manifest_rclong.json`` |
| push | rsync ``out/<pool>/`` + the manifest to ``remote:remote_dir`` (MN5 ``_items_cool2t``) |

Licences: Wikipedia CC BY-SA 4.0 (the released synthetic data is CC BY-SA), FineWeb / FineWeb-2 / FinePDFs ODC-By
1.0 (Common Crawl terms). Every item keeps id / url / title / source / licence per passage (attribution).
Typed launch: ``config/experiments/korbi/posttrain/rclong_items_local.yaml``.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import datetime as dt
import gzip
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from compoconf import ConfigInterface, parse_config  # noqa: E402

STAGES = ("fetch", "decon", "build", "shard", "push")
POOL_KINDS = ("rc_single", "rc_multi", "rc_table", "long_doc", "long_bundle", "data_tables")


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


def stable(*parts) -> int:
    return int.from_bytes(hashlib.blake2b("\x1f".join(map(str, parts)).encode(), digest_size=8).digest(), "little")


# ============================================================================ config


@dataclass(kw_only=True)
class SourceConfig(ConfigInterface):
    """One fetch source. ``kind``: wiki | web | pdf (text style, used by the pools' ``sources`` filters);
    ``rc_docs`` / ``long_docs``: documents to keep per length class (rc: ``rc_chars``, long: ``long_chars``);
    ``min_edu``: FinePDFs mean edu score (0 = no filter); ``max_rgs``: row groups to read at most."""

    name: str = ""
    dataset: str = ""
    revision: str = ""
    path: str = ""
    lang: str = "en"
    kind: str = "wiki"
    licence: str = ""
    rc_docs: int = 0
    long_docs: int = 0
    title_field: str = ""
    min_edu: float = 0.0
    max_rgs: int = 100000


@dataclass(kw_only=True)
class PoolConfig(ConfigInterface):
    """One output pool. ``target``: items; ``langs``: language -> share of the target (missing languages get
    nothing; "*" = the rest evenly); ``source_kinds``: which source kinds feed it; ``companions``: other passages
    of a multi item (min, max); ``chars``: bundle length (min, max characters)."""

    name: str = ""
    kind: str = "rc_single"
    target: int = 0
    langs: dict[str, float] = field(default_factory=dict)
    source_kinds: list[str] = field(default_factory=lambda: ["wiki", "web", "pdf"])
    companions: list[int] = field(default_factory=lambda: [2, 4])
    chars: list[int] = field(default_factory=lambda: [60000, 180000])
    licence: str = ""
    note: str = ""


@dataclass(kw_only=True)
class RcLongItemsConfig(ConfigInterface):
    work: str = "output/rclong_items"
    out: str = "output/rclong_items/out"
    seed: int = 2026
    threads: int = 8
    scale: float = 1.0                       # multiplies every document quota (probe builds: 0.004)
    pool_scale: float | None = None          # multiplies every pool target (None = scale; probe builds: 0.0002)
    refindex: str = "output/passage_corpus/refindex"
    decon_min_run: int = 25
    decon_min_frac: float = 0.5
    rc_chars: list[int] = field(default_factory=lambda: [1500, 40000])
    long_chars: list[int] = field(default_factory=lambda: [40000, 180000])
    passage_words: list[int] = field(default_factory=lambda: [110, 380])
    embedder: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cluster_size: int = 40
    shards: int = 64
    remote: str = "marenostrum_new"
    remote_dir: str = "/gpfs/projects/ehpc533/users/korbip/data/posttrain/synth/_items_cool2t"
    manifest_name: str = "_manifest_rclong.json"
    langs: list[str] = field(default_factory=list)
    source_templates: list[dict] = field(default_factory=list)   # expanded over `langs` ({lang} / {lang3} / {w})
    sources: list[SourceConfig] = field(default_factory=list)
    pools: list[PoolConfig] = field(default_factory=list)


LANG3 = {"en": "eng_Latn", "bg": "bul_Cyrl", "cs": "ces_Latn", "da": "dan_Latn", "de": "deu_Latn",
         "el": "ell_Grek", "es": "spa_Latn", "et": "ekk_Latn", "fi": "fin_Latn", "fr": "fra_Latn", "ga": "gle_Latn",
         "hr": "hrv_Latn", "hu": "hun_Latn", "it": "ita_Latn", "lt": "lit_Latn", "lv": "lvs_Latn", "mt": "mlt_Latn",
         "nl": "nld_Latn", "no": "nob_Latn", "pl": "pol_Latn", "pt": "por_Latn", "ro": "ron_Latn", "sk": "slk_Latn",
         "sl": "slv_Latn", "sv": "swe_Latn"}


def load_config(path: str, overrides: list[str] | None = None) -> RcLongItemsConfig:
    import yaml

    d = yaml.safe_load(Path(path).read_text()) or {}
    for o in overrides or []:
        k, v = o.split("=", 1)
        node = d
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(v)
    srcs = list(d.get("sources") or [])
    for t in d.pop("source_templates", None) or []:
        only = t.get("only")
        for lang in d.get("langs") or []:
            if only and lang not in only:
                continue
            if t.get("skip") and lang in t["skip"]:
                continue
            s = {"lang": lang, **{k: v for k, v in t.items() if k not in ("only", "skip", "per_lang")}}
            for k, v in list(s.items()):
                if isinstance(v, str):
                    s[k] = v.format(lang=lang, lang3=LANG3[lang], w=lang)
            for k, v in (t.get("per_lang") or {}).get(lang, {}).items():
                s[k] = v
            srcs.append(s)
    d["sources"] = srcs
    return parse_config(RcLongItemsConfig, d)


def q(cfg: RcLongItemsConfig, n: int) -> int:
    return int(round(n * cfg.scale)) if n else 0


def qp(cfg: RcLongItemsConfig, n: int) -> int:
    f = cfg.scale if cfg.pool_scale is None else cfg.pool_scale
    return int(round(n * f)) if n else 0


# ============================================================================ text helpers

_ALPHA = re.compile(r"[^\W\d_]", re.UNICODE)
_TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
_SEP_LINE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$")
_NUMCELL = re.compile(r"^[-+]?[\d\s.,%€$£]+$")


def good_text(text: str) -> bool:
    """Mostly prose: >= 60 % letters among non-space characters, few link / menu lines."""
    t = text or ""
    ns = len(t) - t.count(" ") - t.count("\n")
    if ns <= 0:
        return False
    if len(_ALPHA.findall(t)) / ns < 0.6:
        return False
    lines = [ln for ln in t.split("\n") if ln.strip()]
    short = sum(1 for ln in lines if len(ln.split()) <= 3)
    return not lines or short / len(lines) < 0.5


def paragraphs(text: str) -> list[str]:
    """Paragraph blocks; a markdown table stays one block."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text or "") if b.strip()]
    out = []
    for b in blocks:
        if len(b.split()) > 600 and not _TABLE_LINE.match(b.split("\n", 1)[0]):
            out += [x.strip() for x in b.split("\n") if x.strip()]
        else:
            out.append(b)
    return out


def is_table(block: str) -> bool:
    lines = [ln for ln in block.split("\n") if ln.strip()]
    return len(lines) >= 4 and sum(bool(_TABLE_LINE.match(ln)) for ln in lines) >= 0.8 * len(lines)


def cut_passages(text: str, lo: int, hi: int) -> list[dict]:
    """Paragraph-aligned windows of lo..hi words (a heading line starts a new window); tables become their own
    passage with the paragraph before them (kind ``table``)."""
    out, cur, prev = [], [], ""
    for b in paragraphs(text):
        if is_table(b):
            rows = [ln for ln in b.split("\n") if _TABLE_LINE.match(ln) and not _SEP_LINE.match(ln)]
            if 5 <= len(rows) <= 60 and len(b.split()) <= hi * 3:
                out.append({"kind": "table", "text": (prev + "\n\n" + b).strip() if prev else b})
            cur, prev = [], ""
            continue
        n = sum(len(x.split()) for x in cur)
        heading = len(b.split()) <= 12 and not b.rstrip().endswith((".", "!", "?", ":", ";"))
        if cur and (n + len(b.split()) > hi or (heading and n >= lo)):
            if n >= lo:
                out.append({"kind": "text", "text": "\n\n".join(cur)})
            cur = []
        cur.append(b)
        prev = b if not heading else prev
    n = sum(len(x.split()) for x in cur)
    if lo <= n <= hi * 1.3:
        out.append({"kind": "text", "text": "\n\n".join(cur)})
    return [p for p in out if p["kind"] == "table" or good_text(p["text"])]


def table_csv(block: str) -> tuple[list[str], list[list[str]]] | None:
    """A markdown table -> (header, rows) when it is rectangular with >= 3 columns and >= 1 numeric column."""
    lines = [ln.strip() for ln in block.split("\n") if _TABLE_LINE.match(ln)]
    rows = [[c.strip() for c in ln.strip("|").split("|")] for ln in lines if not _SEP_LINE.match(ln)]
    if len(rows) < 6:
        return None
    w = len(rows[0])
    if w < 3 or any(len(r) != w for r in rows):
        return None
    head, body = rows[0], rows[1:]
    numeric = [j for j in range(w) if sum(bool(_NUMCELL.match(r[j])) for r in body if r[j]) >= 0.7 * len(body)]
    if not numeric or not all(h for h in head):
        return None
    return head, body


# ============================================================================ fetch


def _files(fs, s: SourceConfig) -> list[str]:
    root = f"datasets/{s.dataset}@{s.revision}/{s.path}" if s.revision else f"datasets/{s.dataset}/{s.path}"
    return sorted(p for p in fs.ls(root, detail=False) if p.endswith(".parquet"))


def fetch_source(cfg: RcLongItemsConfig, s: SourceConfig) -> dict:
    """Whole documents of ``s`` until its (scaled) quotas; resumable by row group."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    d = Path(cfg.work) / "docs"
    d.mkdir(parents=True, exist_ok=True)
    out, rgf, cnt = d / f"{s.name}.jsonl.gz", d / f"{s.name}.rg", d / f"{s.name}.count.json"
    have = json.loads(cnt.read_text()) if cnt.exists() else {"rc": 0, "long": 0}
    want = {"rc": q(cfg, s.rc_docs), "long": q(cfg, s.long_docs)}
    done = set(rgf.read_text().split("\n")) - {""} if rgf.exists() else set()
    if all(have[k] >= want[k] for k in want):
        return have
    local = threading.local()

    def fs_():
        if not hasattr(local, "fs"):
            local.fs = HfFileSystem(skip_instance_cache=True)
        return local.fs

    files = _files(fs_(), s)
    rng = random.Random(stable(cfg.seed, s.name, len(done)))
    nrg: dict[str, int] = {}
    cols = ["id", "text", "url"] + ([s.title_field] if s.title_field else []) + \
        (["token_count", "is_truncated", "fw_edu_scores"] if s.kind == "pdf" else [])

    def open_pf(path):
        for attempt in range(6):
            try:
                return pq.ParquetFile(fs_().open(path, block_size=8 << 20))
            except Exception:  # noqa: BLE001
                if attempt == 5:
                    raise
                time.sleep(min(60, 5 * 2 ** attempt))
                local.fs = HfFileSystem(skip_instance_cache=True)

    def pick():
        for _ in range(50):
            f = rng.choice(files)
            if f not in nrg:
                nrg[f] = open_pf(f).metadata.num_row_groups
            g = rng.randrange(nrg[f])
            if f"{f}\t{g}" not in done:
                return f, g
        return None

    lo_rc, hi_rc = cfg.rc_chars
    lo_l, hi_l = cfg.long_chars

    def one(f, g):
        for attempt in range(6):
            try:
                pf = open_pf(f)
                names = pf.schema_arrow.names
                rows = pf.read_row_group(g, columns=[c for c in cols if c in names]).to_pylist()
                break
            except Exception:  # noqa: BLE001
                if attempt == 5:
                    return []
                time.sleep(min(60, 5 * 2 ** attempt))
                local.fs = HfFileSystem(skip_instance_cache=True)
        recs = []
        for row in rows:
            t = row.get("text") or ""
            n = len(t)
            cls = "long" if lo_l <= n <= hi_l else ("rc" if lo_rc <= n < lo_l else None)
            if cls is None or row.get("is_truncated"):
                continue
            if s.min_edu and row.get("fw_edu_scores"):
                e = row["fw_edu_scores"]
                if sum(e) / len(e) < s.min_edu:
                    continue
            if not good_text(t[:20000]):
                continue
            recs.append({"id": f"{s.name}:{row.get('id')}", "cls": cls, "text": t, "lang": s.lang, "source": s.name,
                         "kind": s.kind, "dataset": s.dataset, "revision": s.revision, "licence": s.licence,
                         "url": row.get("url"), "title": row.get(s.title_field) if s.title_field else None,
                         "token_count": row.get("token_count")})
        return recs

    rgs = len(done)
    with cf.ThreadPoolExecutor(cfg.threads) as ex, open(rgf, "a") as fr:
        while any(have[k] < want[k] for k in want) and rgs < s.max_rgs:
            batch = []
            for _ in range(cfg.threads):
                p = pick()
                if p is None:
                    break
                done.add(f"{p[0]}\t{p[1]}")
                batch.append(p)
            if not batch:
                break
            with gzip.open(out, "at", encoding="utf-8") as fo:
                for (f, g), recs in zip(batch, ex.map(lambda fg: one(*fg), batch)):
                    for r in recs:
                        if have[r["cls"]] >= want[r["cls"]]:
                            continue
                        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                        have[r["cls"]] += 1
                    fr.write(f"{f}\t{g}\n")
            rgs += len(batch)
            fr.flush()
            cnt.write_text(json.dumps(have))
            log(f"fetch {s.name}: rc {have['rc']}/{want['rc']} long {have['long']}/{want['long']} ({rgs} row groups)")
    cnt.write_text(json.dumps(have))
    return have


def iter_docs(cfg: RcLongItemsConfig, s: SourceConfig):
    p = Path(cfg.work) / "docs" / f"{s.name}.jsonl.gz"
    if not p.exists():
        return
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:            # a member cut by an interrupted append
                    continue
                d["lang"] = s.lang                       # the source's language is authoritative
                yield d


# ============================================================================ decon


def _decon_one(args):
    path, items, min_run, min_frac = args
    from oellm_autoexp.synthgen.itempool import HashNgramIndex, contaminated

    idx = _decon_one.idx if getattr(_decon_one, "path", None) == path else None
    if idx is None:
        idx = HashNgramIndex.load(path)
        _decon_one.idx, _decon_one.path = idx, path
    out = []
    for did, text in items:
        m = idx.match(text, max_words=200_000)
        if contaminated(m, min_run, min_frac):
            out.append((did, str(m.get("ref"))))
    return out


def decon_source(cfg: RcLongItemsConfig, s: SourceConfig) -> int:
    d = Path(cfg.work) / "decon"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{s.name}.tsv"
    marker = d / f"{s.name}.done"
    cntf = Path(cfg.work) / "docs" / f"{s.name}.count.json"
    if marker.exists() and cntf.exists() and marker.read_text() == cntf.read_text():
        return sum(1 for _ in open(out)) if out.exists() else 0
    batch, jobs = [], []
    for doc in iter_docs(cfg, s):
        batch.append((doc["id"], doc["text"]))
        if len(batch) == 200:
            jobs.append((cfg.refindex, batch, cfg.decon_min_run, cfg.decon_min_frac))
            batch = []
    if batch:
        jobs.append((cfg.refindex, batch, cfg.decon_min_run, cfg.decon_min_frac))
    dropped = []
    with cf.ProcessPoolExecutor(max(1, min(cfg.threads, os.cpu_count() or 1))) as ex:
        for res in ex.map(_decon_one, jobs):
            dropped += res
    out.write_text("".join(f"{a}\t{b}\n" for a, b in dropped))
    marker.write_text(cntf.read_text() if cntf.exists() else "")
    log(f"decon {s.name}: {len(dropped)} documents contaminated")
    return len(dropped)


# ============================================================================ build


def _lang_quota(pool: PoolConfig, langs: list[str], target: int) -> dict[str, int]:
    from oellm_autoexp.synthgen.seeds import apportion

    sh = {k: v for k, v in pool.langs.items() if k != "*"}
    rest = [l for l in langs if l not in sh]
    if "*" in pool.langs and rest:
        each = pool.langs["*"] / len(rest)
        sh.update({l: each for l in rest})
    keys = [l for l in langs if sh.get(l, 0) > 0]
    tot = sum(sh[k] for k in keys) or 1.0
    counts = apportion(target, [int(1e6 * sh[k] / tot) for k in keys])
    return dict(zip(keys, counts))


def _unit(d: dict, text: str, extra: dict | None = None) -> dict:
    return {"id": d["id"], "title": d.get("title"), "text": text, "url": d.get("url"), "source": d.get("source"),
            "licence": d.get("licence"), **(extra or {})}


def build(cfg: RcLongItemsConfig) -> dict:
    """All pools, language by language (module docstring)."""
    import numpy as np

    from oellm_autoexp.synthgen.semantic import kmeans, make_embedder
    from oellm_autoexp.synthgen.semdedup import EmbedderConfig

    bd = Path(cfg.work) / "build"
    bd.mkdir(parents=True, exist_ok=True)
    dropped = set()
    for s in cfg.sources:
        p = Path(cfg.work) / "decon" / f"{s.name}.tsv"
        if p.exists():
            dropped |= {ln.split("\t", 1)[0] for ln in p.read_text().split("\n") if ln}
    by_lang: dict[str, list[SourceConfig]] = collections.defaultdict(list)
    for s in cfg.sources:
        by_lang[s.lang].append(s)
    langs = [l for l in (cfg.langs or sorted(by_lang)) if l in by_lang]
    quotas = {p.name: _lang_quota(p, langs, qp(cfg, p.target)) for p in cfg.pools}
    emb = make_embedder(EmbedderConfig(kind="hf", model=cfg.embedder, max_length=256, batch_size=256))
    outs = {p.name: open(bd / f"{p.name}.jsonl.tmp", "w") for p in cfg.pools}
    stats: dict = {p.name: collections.Counter() for p in cfg.pools}
    lo_w, hi_w = cfg.passage_words
    for lang in langs:
        rng = random.Random(stable(cfg.seed, "build", lang))
        rc_docs, long_refs = [], []                       # long documents stay on disk: (rank, source, line)
        for s in by_lang[lang]:
            for ln, doc in enumerate(iter_docs(cfg, s)):
                if doc["id"] in dropped:
                    continue
                if doc["cls"] == "long":
                    long_refs.append((stable(cfg.seed, "long", doc["id"]), s.name, ln, doc["kind"]))
                else:
                    rc_docs.append(doc)
        long_refs.sort()
        # ---------------- passages of the rc-length documents
        passages = []                                     # (doc index, k, kind, text)
        for di, doc in enumerate(rc_docs):
            for k, p in enumerate(cut_passages(doc["text"], lo_w, hi_w)):
                passages.append((di, k, p["kind"], p["text"]))
        rng.shuffle(passages)
        used_p: set = set()
        used_doc_long: set = set()
        texts = [p[3][:1500] for p in passages]
        labels = np.zeros(len(passages), np.int64)
        if passages:
            e = emb.encode(texts)
            labels, _ = kmeans(e, max(1, len(passages) // cfg.cluster_size), seed=stable(cfg.seed, lang) % 2 ** 31)
        clusters: dict[int, list[int]] = collections.defaultdict(list)
        for i, lab in enumerate(labels.tolist()):
            clusters[lab].append(i)
        for pool in cfg.pools:
            want = quotas[pool.name].get(lang, 0)
            if not want:
                continue
            fo, st = outs[pool.name], stats[pool.name]
            got = 0
            if pool.kind in ("rc_single", "rc_table", "data_tables"):
                need_kind = "text" if pool.kind == "rc_single" else "table"
                for i, (di, k, kind, text) in enumerate(passages):
                    if got >= want:
                        break
                    doc = rc_docs[di]
                    if i in used_p or kind != need_kind or doc["kind"] not in pool.source_kinds:
                        continue
                    if pool.kind == "data_tables":
                        tab = table_csv(text.split("\n\n", 1)[-1] if not is_table(text) else text)
                        if tab is None:
                            continue
                        head, body = tab
                        item = {"id": f"{pool.name}/{doc['id']}#{k}", "lang": lang, "title": doc.get("title"),
                                "context": text.split("\n\n", 1)[0] if not is_table(text) else "",
                                "header": head, "rows": body, "url": doc.get("url"), "source": doc.get("source"),
                                "licence": doc.get("licence")}
                    else:
                        item = {"id": f"{pool.name}/{doc['id']}#{k}", "kind": "single" if need_kind == "text"
                                else "table", "lang": lang, "passages": [_unit(doc, text)]}
                    fo.write(json.dumps(item, ensure_ascii=False) + "\n")
                    used_p.add(i)
                    got += 1
                    st[doc["source"]] += 1
            elif pool.kind == "rc_multi":
                by_doc: dict[int, list[int]] = collections.defaultdict(list)
                for i, (di, _k, kind, _t) in enumerate(passages):
                    if kind == "text":
                        by_doc[di].append(i)
                for i, (di, k, kind, text) in enumerate(passages):
                    if got >= want:
                        break
                    doc = rc_docs[di]
                    if i in used_p or kind != "text" or doc["kind"] not in pool.source_kinds:
                        continue
                    r = random.Random(stable(cfg.seed, "multi", doc["id"], k))
                    members = [i]
                    same = [j for j in by_doc[di] if j != i and j not in used_p and abs(passages[j][1] - k) > 1]
                    if same and r.random() < 0.5:
                        members.append(r.choice(same))
                    n_comp = r.randint(*pool.companions)
                    rel = [j for j in clusters[int(labels[i])] if j not in used_p and j not in members
                           and passages[j][0] != di and passages[j][2] == "text"]
                    r.shuffle(rel)
                    members += rel[: max(1, n_comp - (len(members) - 1))]
                    if len(members) < 3 and r.random() < 0.7:
                        far = [j for j in r.sample(range(len(passages)), min(20, len(passages)))
                               if j not in used_p and j not in members and passages[j][2] == "text"]
                        members += far[:1]
                    if len(members) < 2:
                        continue
                    r.shuffle(members)
                    units = [_unit(rc_docs[passages[j][0]], passages[j][3]) for j in members]
                    item = {"id": f"{pool.name}/{doc['id']}#{k}", "kind": "multi", "lang": lang, "passages": units}
                    fo.write(json.dumps(item, ensure_ascii=False) + "\n")
                    used_p.update(members)
                    got += 1
                    st[doc["source"]] += 1
            elif pool.kind == "long_doc":
                pick_refs = [r for r in long_refs if r[3] in pool.source_kinds and (r[1], r[2]) not in used_doc_long]
                pick_refs = pick_refs[:want]
                want_lines = collections.defaultdict(set)
                for _rank, src, ln, _k in pick_refs:
                    want_lines[src].add(ln)
                for s in by_lang[lang]:
                    if not want_lines.get(s.name):
                        continue
                    for ln, doc in enumerate(iter_docs(cfg, s)):
                        if ln not in want_lines[s.name]:
                            continue
                        item = {"id": f"{pool.name}/{doc['id']}", "kind": "doc", "lang": lang,
                                "docs": [_unit(doc, doc["text"].strip(), {"token_count": doc.get("token_count")})]}
                        fo.write(json.dumps(item, ensure_ascii=False) + "\n")
                        used_doc_long.add((s.name, ln))
                        got += 1
                        st[doc["source"]] += 1
            elif pool.kind == "long_bundle":
                lo_c, hi_c = pool.chars
                # cluster the documents (first 1500 characters): related documents share a cluster
                cand = [di for di, doc in enumerate(rc_docs) if len(doc["text"]) >= 6000
                        and doc["kind"] in pool.source_kinds]
                if len(cand) < 3:
                    continue
                de = emb.encode([rc_docs[di]["text"][:1500] for di in cand])
                dl, _ = kmeans(de, max(1, len(cand) // 12), seed=stable(cfg.seed, lang, "docs") % 2 ** 31)
                groups: dict[int, list[int]] = collections.defaultdict(list)
                for di, lab in zip(cand, dl.tolist()):
                    groups[lab].append(di)
                used_d: set = set()
                for di in cand:
                    if got >= want:
                        break
                    if di in used_d:
                        continue
                    r = random.Random(stable(cfg.seed, "bundle", rc_docs[di]["id"]))
                    goal = r.randint(lo_c, hi_c)
                    members, tot = [di], len(rc_docs[di]["text"])
                    rel = [x for x in groups[int(dl[cand.index(di)])] if x not in used_d and x != di]
                    r.shuffle(rel)
                    for x in rel:
                        if tot >= goal or len(members) >= 6:
                            break
                        if tot + len(rc_docs[x]["text"]) > hi_c:
                            continue
                        members.append(x)
                        tot += len(rc_docs[x]["text"])
                    if tot < lo_c or len(members) < 2:
                        continue
                    units = [_unit(rc_docs[x], rc_docs[x]["text"].strip()) for x in members]
                    item = {"id": f"{pool.name}/{rc_docs[di]['id']}", "kind": "bundle", "lang": lang, "docs": units,
                            "chars": tot}
                    fo.write(json.dumps(item, ensure_ascii=False) + "\n")
                    used_d.update(members)
                    got += 1
                    st[rc_docs[di]["source"]] += 1
            st[f"lang:{lang}"] += got
            if got < want:
                st[f"short:{lang}"] += want - got
        log(f"build {lang}: {len(rc_docs)} rc docs, {len(long_refs)} long docs, {len(passages)} passages; "
            + ", ".join(f"{p.name} {stats[p.name][f'lang:{lang}']}" for p in cfg.pools))
    for p in cfg.pools:
        outs[p.name].close()
        os.replace(bd / f"{p.name}.jsonl.tmp", bd / f"{p.name}.jsonl")
    res = {p.name: dict(stats[p.name]) for p in cfg.pools}
    (bd / "stats.json").write_text(json.dumps({"quotas": quotas, "stats": res}, indent=1))
    return res


# ============================================================================ shard / push


def shard(cfg: RcLongItemsConfig) -> dict:
    from oellm_autoexp.synthgen import seeds
    from oellm_autoexp.synthgen.itempool import sha256_file

    man = {"built": dt.datetime.now().isoformat(timespec="seconds"), "code": _code_stamp(), "seed": cfg.seed,
           "shards": cfg.shards, "scale": cfg.scale, "pools": {}}
    for pool in cfg.pools:
        src = Path(cfg.work) / "build" / f"{pool.name}.jsonl"
        if not src.exists():
            continue
        od = Path(cfg.out) / pool.name
        od.mkdir(parents=True, exist_ok=True)
        fhs = {k: open(od / f"S{k:02d}.jsonl.tmp", "w") for k in range(cfg.shards)}
        per = collections.Counter()
        langs = collections.Counter()
        chars = 0
        for line in open(src):
            it = json.loads(line)
            k = seeds.item_shard(str(it["id"]), cfg.shards)
            fhs[k].write(line)
            per[f"S{k:02d}"] += 1
            langs[it.get("lang")] += 1
            chars += sum(len(u.get("text") or "") for u in it.get("passages") or it.get("docs") or [])
        for k, fh in fhs.items():
            fh.close()
            os.replace(od / f"S{k:02d}.jsonl.tmp", od / f"S{k:02d}.jsonl")
        total = sum(per.values())
        (od / "_counts.json").write_text(json.dumps({"pool": pool.name, "total": total, "per_shard": dict(per)},
                                                    indent=1))
        man["pools"][pool.name] = {"kind": pool.kind, "items": total, "target": qp(cfg, pool.target),
                                   "languages": dict(langs), "context_chars": chars, "licence": pool.licence,
                                   "note": pool.note, "sha256": {f"S{k:02d}": sha256_file(od / f"S{k:02d}.jsonl")
                                                                 for k in range(cfg.shards)}}
        log(f"shard {pool.name}: {total} items")
    (Path(cfg.out) / cfg.manifest_name).write_text(json.dumps(man, indent=1) + "\n")
    return man


def push(cfg: RcLongItemsConfig) -> None:
    for pool in cfg.pools:
        od = Path(cfg.out) / pool.name
        if od.exists():
            subprocess.run(["rsync", "-a", "--partial", f"{od}/", f"{cfg.remote}:{cfg.remote_dir}/{pool.name}/"],
                           check=True)
            log(f"push {pool.name} -> {cfg.remote}:{cfg.remote_dir}/{pool.name}/")
    m = Path(cfg.out) / cfg.manifest_name
    if m.exists():
        subprocess.run(["rsync", "-a", str(m), f"{cfg.remote}:{cfg.remote_dir}/{cfg.manifest_name}"], check=True)


def _code_stamp() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or None
    except OSError:
        return None


def status(cfg: RcLongItemsConfig) -> dict:
    out = {"sources": {}, "pools": {}}
    for s in cfg.sources:
        c = Path(cfg.work) / "docs" / f"{s.name}.count.json"
        out["sources"][s.name] = {**(json.loads(c.read_text()) if c.exists() else {}),
                                  "want": {"rc": q(cfg, s.rc_docs), "long": q(cfg, s.long_docs)}}
    for p in cfg.pools:
        b = Path(cfg.work) / "build" / f"{p.name}.jsonl"
        out["pools"][p.name] = {"built": sum(1 for _ in open(b)) if b.exists() else 0, "target": qp(cfg, p.target)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "status"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--set", action="append", default=[], help="config override key.sub=value (YAML value)")
        if name == "run":
            p.add_argument("--stages", nargs="+", default=list(STAGES), choices=STAGES)
            p.add_argument("--sources", nargs="+", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    if a.cmd == "status":
        print(json.dumps(status(cfg), indent=1))
        return 0
    srcs = [s for s in cfg.sources if not a.sources or s.name in a.sources]
    for stage in a.stages:
        log(f"stage {stage}")
        if stage == "fetch":
            for s in srcs:
                fetch_source(cfg, s)
        elif stage == "decon":
            for s in srcs:
                decon_source(cfg, s)
        elif stage == "build":
            log(json.dumps(build(cfg))[:2000])
        elif stage == "shard":
            shard(cfg)
        elif stage == "push":
            push(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
