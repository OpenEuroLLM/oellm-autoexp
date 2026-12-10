"""Wikipedia into the offline web store from dumps (never crawl Wikipedia).

Two formats:

``hf`` -- the ``wikimedia/wikipedia`` HF dataset (parquet: id, url, title, text). Clean text,
  no links; the replay proxy wraps it in a minimal HTML page. Small and fast: English
  20231101.en is 41 files / 11.6 GB, Simple English one 157 MB file.

    python -m oellm_autoexp.rl.web.wiki hf --store web.sqlite \\
        https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.simple/train-00000-of-00001.parquet

``enterprise`` -- Wikimedia Enterprise HTML dumps (``*-NS0-*-ENTERPRISE-HTML.json.tar.gz``
  from https://dumps.wikimedia.org/other/enterprise_html/runs/): one ndjson record per
  article with the rendered Parsoid HTML (links work: ``<base href>`` + ``./Title``), url and
  redirects. Large (English 140 GB compressed). Streams from a file or straight from the URL
  (``--limit`` stops early); text extraction runs in ``--workers`` processes. Parsoid
  bookkeeping attributes are stripped (~2-3x smaller HTML).

    python -m oellm_autoexp.rl.web.wiki enterprise --store web.sqlite --limit 20000 \\
        https://dumps.wikimedia.org/other/enterprise_html/runs/20250320/simplewiki-NS0-20250320-ENTERPRISE-HTML.json.tar.gz

URLs get the store's normalization (``/wiki/Title``, desktop host), so training-data links
such as ``en.m.wikipedia.org/wiki/Marie%20Curie`` hit the same page. Existing keys are kept
(first one wins), so ingest the preferred source first.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Iterable, Iterator

from .store import Page, PageStore, html_to_text

logger = logging.getLogger(__name__)
USER_AGENT = "oellm-offline-web-ingest/1.0 (+https://openeurollm.eu/; research; dump download)"
# Wikipedia text: CC BY-SA 4.0 (and GFDL); authors are credited by the article history.
WIKI_LICENSE = "CC BY-SA 4.0"
WIKI_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
WIKI_ATTRIBUTION_SUFFIX = "?action=history"


def _open_url_or_file(src: str):
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": USER_AGENT})
        return urllib.request.urlopen(req, timeout=120)
    return open(src, "rb")


def download(url: str, dest: str | os.PathLike, chunk: int = 1 << 22) -> Path:
    """Resumable download (HTTP Range) to ``dest``; returns the path."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists():
        return dest
    have = part.stat().st_size if part.exists() else 0
    headers = {"User-Agent": USER_AGENT}
    if have:
        headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        mode = "ab" if have and r.status == 206 else "wb"
        with open(part, mode) as fh:
            while True:
                buf = r.read(chunk)
                if not buf:
                    break
                fh.write(buf)
    part.rename(dest)
    return dest


# --------------------------------------------------------------------------- HF parquet


def iter_hf_parquet(paths: Iterable[str], source: str = "wikipedia",
                    limit: int = 0) -> Iterator[Page]:
    import pyarrow.parquet as pq

    n = 0
    for path in paths:
        if path.startswith(("http://", "https://")):
            cache = Path(os.environ.get("OELLM_WEB_DL", "dl")) / "/".join(path.split("/")[-2:])
            path = str(download(path, cache))
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=4096, columns=["url", "title", "text"]):
            cols = batch.to_pydict()
            for url, title, text in zip(cols["url"], cols["title"], cols["text"]):
                yield Page(url=url, title=title or "", text=text or "", content_type="text/html",
                           source=source, license=WIKI_LICENSE, license_url=WIKI_LICENSE_URL,
                           attribution=url + WIKI_ATTRIBUTION_SUFFIX)
                n += 1
                if limit and n >= limit:
                    return


# --------------------------------------------------------------------------- Enterprise HTML

_PARSOID_ATTRS = re.compile(
    r'\s(?:data-mw|data-parsoid|data-mw-section-id|about|typeof|property|resource|'
    r'data-mw-deduplicate)="[^"]*"'
    r"|\sid=\"mw[\w-]{1,8}\""
)
_PARSOID_TAGS = re.compile(r'<(?:link|meta)\s[^>]*(?:rel|property)="mw:[^"]*"[^>]*/?>')


def strip_parsoid(html: str) -> str:
    """Drop Parsoid round-trip bookkeeping (data-mw JSON, about/typeof, mw ids)."""
    return _PARSOID_ATTRS.sub("", _PARSOID_TAGS.sub("", html))


def _parse_enterprise_line(args: tuple[bytes, bool]) -> tuple | None:
    line, strip = args
    try:
        rec = json.loads(line)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    url = rec.get("url")
    body = (rec.get("article_body") or {}).get("html")
    if not url or not body:
        return None
    if strip:
        body = strip_parsoid(body)
    _, text = html_to_text(body)
    title = rec.get("name") or ""
    aliases = []
    for r in rec.get("redirects") or []:
        if isinstance(r, dict) and r.get("url"):
            aliases.append(r["url"])
        elif isinstance(r, dict) and r.get("name"):
            aliases.append(url.rsplit("/wiki/", 1)[0] + "/wiki/" + r["name"].replace(" ", "_"))
    lic = (rec.get("license") or [{}])[0] if isinstance(rec.get("license"), list) else {}
    license = (lic.get("identifier") or lic.get("name") or WIKI_LICENSE) if lic else WIKI_LICENSE
    return url, title, text, body, tuple(aliases), (
        license, (lic or {}).get("url") or WIKI_LICENSE_URL, url + WIKI_ATTRIBUTION_SUFFIX)


def _iter_enterprise_lines(src: str) -> Iterator[bytes]:
    with _open_url_or_file(src) as raw:
        with tarfile.open(fileobj=raw, mode="r|gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                for line in fh:
                    if line.strip():
                        yield line


def iter_enterprise(srcs: Iterable[str], source: str = "wikipedia", limit: int = 0,
                    workers: int = 4, strip: bool = True) -> Iterator[Page]:
    n = 0
    pool = multiprocessing.get_context("fork").Pool(workers) if workers > 1 else None
    try:
        for src in srcs:
            jobs = ((line, strip) for line in _iter_enterprise_lines(src))
            results = pool.imap(_parse_enterprise_line, jobs, chunksize=32) if pool else \
                map(_parse_enterprise_line, jobs)
            for res in results:
                if res is None:
                    continue
                url, title, text, body, aliases, (lic, lic_url, attribution) = res
                yield Page(url=url, title=title, text=text, html=body, content_type="text/html",
                           source=source, aliases=aliases, license=lic, license_url=lic_url,
                           attribution=attribution)
                n += 1
                if limit and n >= limit:
                    return
    finally:
        if pool is not None:
            pool.terminate()


# --------------------------------------------------------------------------- driver


def ingest(store: PageStore, pages: Iterable[Page], log_every: int = 20000) -> int:
    conn = store._conn()
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-1000000")  # ~1 GB page cache for the FTS merge
    t0 = time.monotonic()
    count = [0]

    def counted():
        for page in pages:
            count[0] += 1
            if count[0] % log_every == 0:
                dt = time.monotonic() - t0
                logger.info("%d pages, %.0f/s", count[0], count[0] / dt)
            yield page

    n = store.put_many(counted(), batch=2000)
    logger.info("inserted %d pages in %.0f s; optimizing FTS", n, time.monotonic() - t0)
    store.optimize()
    conn.execute("PRAGMA synchronous=NORMAL")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ingest Wikipedia dumps into the offline web store")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("hf", "enterprise"):
        p = sub.add_parser(name)
        p.add_argument("--store", required=True)
        p.add_argument("--source", default="wikipedia")
        p.add_argument("--limit", type=int, default=0)
        p.add_argument("inputs", nargs="+", help="files or URLs")
        if name == "enterprise":
            p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
            p.add_argument("--keep-parsoid", action="store_true")
        else:
            p.add_argument("--download-dir", default=None, help="for URL inputs (default ./dl)")
    d = sub.add_parser("download")
    d.add_argument("url")
    d.add_argument("dest")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.cmd == "download":
        print(download(args.url, args.dest))
        return 0
    store = PageStore(args.store)
    if args.cmd == "hf":
        if args.download_dir:
            os.environ["OELLM_WEB_DL"] = args.download_dir
        pages = iter_hf_parquet(args.inputs, args.source, args.limit)
    else:
        pages = iter_enterprise(args.inputs, args.source, args.limit, args.workers,
                                strip=not args.keep_parsoid)
    n = ingest(store, pages)
    print(json.dumps({"ingested": n, **store.stats()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
