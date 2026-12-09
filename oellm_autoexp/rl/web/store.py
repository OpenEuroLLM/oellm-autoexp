"""Offline web page cache + BM25 search index in one SQLite file.

Tables
  pages(id, url_key UNIQUE, url, final_url, status, content_type, title, text, html(zlib),
        fetched_at, source)                       -- one row per normalized URL
  aliases(url_key PRIMARY KEY, page_id)           -- redirects / alternative URLs
  pages_fts(title, text) FTS5, external content   -- BM25 index (title weighted x3)
  serps(query_key PRIMARY KEY, query, engine, results_json, fetched_at)
                                                  -- recorded search-engine result pages

``search(query)`` returns a recorded SERP when the normalized query was recorded (only its
cached results), else BM25 over all pages. ``fetch(url)`` returns the cached page or None.
Both are deterministic: same store + same input -> same output.

Large dumps (Wikipedia, our corpus) go into the same schema with ``source`` set; stage the
file to node-local disk and open it read-only (``PageStore(path, readonly=True)``).
"""

from __future__ import annotations

import dataclasses
import json
import re
import sqlite3
import threading
import time
import zlib
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable, Iterator, Mapping
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

TRACKING_PARAMS = re.compile(r"^(utm_.*|gclid|fbclid|mc_[a-z]+|ref|ref_src|igshid|_ga)$")


def normalize_url(url: str, drop_www: bool = True) -> str:
    """Cache key: scheme-less, lower-case host, no default port / fragment / tracking params,
    sorted query, no trailing slash. ``http`` and ``https`` map to the same key."""
    url = url.strip()
    if "://" not in url:
        url = "http://" + url
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if drop_www and host.startswith("www."):
        host = host[4:]
    port = parts.port
    if port and not (
        (parts.scheme == "http" and port == 80) or (parts.scheme == "https" and port == 443)
    ):
        host = f"{host}:{port}"
    path = quote(unquote(parts.path or "/"), safe="/:@!$&'()*+,;=-._~%")
    path = re.sub(r"/{2,}", "/", path)
    if len(path) > 1:
        path = path.rstrip("/")
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not TRACKING_PARAMS.match(k)]
    query.sort()
    key = host + path
    if query:
        key += "?" + urlencode(query)
    return key


def normalize_query(query: str) -> str:
    return " ".join(re.findall(r"\w+", query.lower()))


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg", "head", "nav", "footer", "form"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section",
             "article", "table", "ul", "ol", "pre", "blockquote", "dd", "dt", "header"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        elif tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag in self.SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title_parts.append(data)
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> tuple[str, str]:
    """(title, text) from HTML with stdlib only (no readability heuristics)."""
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # malformed markup: keep what we have
        pass
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    lines = [ln.strip() for ln in text.split("\n")]
    text = "\n".join(lines).strip()
    title = " ".join("".join(parser.title_parts).split())
    return title, text


@dataclasses.dataclass
class Page:
    url: str
    title: str
    text: str
    status: int = 200
    content_type: str = "text/html"
    html: str | None = None
    final_url: str | None = None
    fetched_at: float = 0.0
    source: str = "web"


@dataclasses.dataclass
class SearchHit:
    url: str
    title: str
    snippet: str
    score: float = 0.0


SCHEMA = """
CREATE TABLE IF NOT EXISTS pages(
  id INTEGER PRIMARY KEY,
  url_key TEXT UNIQUE NOT NULL,
  url TEXT NOT NULL,
  final_url TEXT,
  status INTEGER NOT NULL DEFAULT 200,
  content_type TEXT,
  title TEXT NOT NULL DEFAULT '',
  text TEXT NOT NULL DEFAULT '',
  html BLOB,
  fetched_at REAL,
  source TEXT
);
CREATE TABLE IF NOT EXISTS aliases(url_key TEXT PRIMARY KEY, page_id INTEGER NOT NULL);
CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(
  title, text, content='pages', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS pages_ai AFTER INSERT ON pages BEGIN
  INSERT INTO pages_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
END;
CREATE TRIGGER IF NOT EXISTS pages_ad AFTER DELETE ON pages BEGIN
  INSERT INTO pages_fts(pages_fts, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
END;
CREATE TRIGGER IF NOT EXISTS pages_au AFTER UPDATE ON pages BEGIN
  INSERT INTO pages_fts(pages_fts, rowid, title, text) VALUES('delete', old.id, old.title, old.text);
  INSERT INTO pages_fts(rowid, title, text) VALUES (new.id, new.title, new.text);
END;
CREATE TABLE IF NOT EXISTS serps(
  query_key TEXT PRIMARY KEY, query TEXT, engine TEXT, results_json TEXT, fetched_at REAL
);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
"""


def _fts_query(query: str, max_terms: int = 32) -> str | None:
    terms = re.findall(r"\w+", query.lower())[:max_terms]
    if not terms:
        return None
    return " OR ".join('"' + t.replace('"', "") + '"' for t in dict.fromkeys(terms))


class PageStore:
    """Thread-safe (one connection per thread). Open ``readonly=True`` on compute nodes."""

    def __init__(self, path: str | Path, readonly: bool = False):
        self.path = Path(path)
        self.readonly = readonly
        self._local = threading.local()
        if not readonly:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self._conn() as conn:
                conn.executescript(SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if self.readonly:
                uri = f"file:{self.path}?mode=ro&immutable=1"
                conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
            else:
                conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    # ------------------------------------------------------------------ writes
    def put(self, page: Page, aliases: Iterable[str] = ()) -> int:
        key = normalize_url(page.url)
        html = zlib.compress(page.html.encode("utf-8", "replace")) if page.html else None
        conn = self._conn()
        with conn:
            conn.execute(
                """INSERT INTO pages(url_key, url, final_url, status, content_type, title, text,
                                     html, fetched_at, source)
                   VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(url_key) DO UPDATE SET url=excluded.url,
                     final_url=excluded.final_url, status=excluded.status,
                     content_type=excluded.content_type, title=excluded.title,
                     text=excluded.text, html=excluded.html, fetched_at=excluded.fetched_at,
                     source=excluded.source""",
                (key, page.url, page.final_url, page.status, page.content_type, page.title,
                 page.text, html, page.fetched_at or time.time(), page.source),
            )
            page_id = conn.execute("SELECT id FROM pages WHERE url_key=?", (key,)).fetchone()[0]
            for alias in {normalize_url(a) for a in aliases if a} - {key}:
                conn.execute(
                    "INSERT OR REPLACE INTO aliases(url_key, page_id) VALUES (?,?)",
                    (alias, page_id),
                )
        return page_id

    def put_many(self, pages: Iterable[Page], batch: int = 1000) -> int:
        n = 0
        conn = self._conn()
        buf: list[Page] = []

        def flush():
            with conn:
                conn.executemany(
                    """INSERT OR IGNORE INTO pages(url_key, url, status, content_type, title,
                                                  text, fetched_at, source)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    [(normalize_url(p.url), p.url, p.status, p.content_type, p.title, p.text,
                      p.fetched_at or time.time(), p.source) for p in buf],
                )
            buf.clear()

        for page in pages:
            buf.append(page)
            n += 1
            if len(buf) >= batch:
                flush()
        if buf:
            flush()
        return n

    def put_serp(self, query: str, results: list[Mapping], engine: str = "") -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO serps VALUES (?,?,?,?,?)",
                (normalize_query(query), query, engine,
                 json.dumps(list(results), ensure_ascii=False), time.time()),
            )

    def optimize(self) -> None:
        with self._conn() as conn:
            conn.execute("INSERT INTO pages_fts(pages_fts) VALUES('optimize')")

    # ------------------------------------------------------------------ reads
    def _row_to_page(self, row: sqlite3.Row, with_html: bool) -> Page:
        html = None
        if with_html and row["html"] is not None:
            html = zlib.decompress(row["html"]).decode("utf-8", "replace")
        return Page(url=row["url"], title=row["title"], text=row["text"], status=row["status"],
                    content_type=row["content_type"] or "text/html", html=html,
                    final_url=row["final_url"], fetched_at=row["fetched_at"] or 0.0,
                    source=row["source"] or "")

    def get(self, url: str, with_html: bool = False) -> Page | None:
        key = normalize_url(url)
        conn = self._conn()
        row = conn.execute("SELECT * FROM pages WHERE url_key=?", (key,)).fetchone()
        if row is None:
            alias = conn.execute("SELECT page_id FROM aliases WHERE url_key=?", (key,)).fetchone()
            if alias is not None:
                row = conn.execute("SELECT * FROM pages WHERE id=?", (alias[0],)).fetchone()
        return None if row is None else self._row_to_page(row, with_html)

    def __contains__(self, url: str) -> bool:
        return self.get(url) is not None

    def get_serp(self, query: str) -> list[dict] | None:
        row = self._conn().execute(
            "SELECT results_json FROM serps WHERE query_key=?", (normalize_query(query),)
        ).fetchone()
        return None if row is None else json.loads(row[0])

    def bm25(self, query: str, k: int = 10, snippet_tokens: int = 32) -> list[SearchHit]:
        fts = _fts_query(query)
        if fts is None:
            return []
        rows = self._conn().execute(
            f"""SELECT p.url, p.title, snippet(pages_fts, 1, '', '', ' ... ', {int(snippet_tokens)})
                       AS snip, bm25(pages_fts, 3.0, 1.0) AS score
                FROM pages_fts JOIN pages p ON p.id = pages_fts.rowid
                WHERE pages_fts MATCH ? AND p.status < 400
                ORDER BY score, p.id LIMIT ?""",
            (fts, int(k)),
        ).fetchall()
        return [SearchHit(r["url"], r["title"], " ".join(r["snip"].split()), -r["score"])
                for r in rows]

    def search(self, query: str, k: int = 10, use_serps: bool = True) -> list[SearchHit]:
        if use_serps:
            serp = self.get_serp(query)
            if serp is not None:
                hits = []
                for r in serp:
                    page = self.get(r["url"])
                    if page is None or page.status >= 400:
                        continue
                    snippet = r.get("snippet") or page.text[:200]
                    hits.append(SearchHit(r["url"], r.get("title") or page.title,
                                          " ".join(snippet.split())))
                    if len(hits) >= k:
                        break
                if hits:
                    return hits
        return self.bm25(query, k)

    def stats(self) -> dict:
        conn = self._conn()
        return {
            "pages": conn.execute("SELECT count(*) FROM pages").fetchone()[0],
            "aliases": conn.execute("SELECT count(*) FROM aliases").fetchone()[0],
            "serps": conn.execute("SELECT count(*) FROM serps").fetchone()[0],
            "sources": dict(conn.execute(
                "SELECT coalesce(source,''), count(*) FROM pages GROUP BY source").fetchall()),
        }

    def iter_pages(self) -> Iterator[Page]:
        for row in self._conn().execute("SELECT * FROM pages ORDER BY id"):
            yield self._row_to_page(row, with_html=False)


def ingest_jsonl(store: PageStore, paths: Iterable[str | Path], source: str = "dump") -> int:
    """Import ``{"url", "title", "text"}`` lines (e.g. a WikiExtractor dump or our corpus).

    ``.jsonl.zst`` needs the optional ``zstandard`` package; ``.gz`` uses stdlib gzip.
    """
    import gzip

    def lines():
        for path in paths:
            path = str(path)
            if path.endswith(".gz"):
                fh = gzip.open(path, "rt", encoding="utf-8")
            elif path.endswith(".zst"):
                import io

                import zstandard  # optional dependency

                fh = io.TextIOWrapper(
                    zstandard.ZstdDecompressor().stream_reader(open(path, "rb")), "utf-8"
                )
            else:
                fh = open(path, encoding="utf-8")
            with fh:
                for line in fh:
                    if line.strip():
                        rec = json.loads(line)
                        yield Page(url=rec["url"], title=rec.get("title", ""),
                                   text=rec.get("text", ""), content_type="text/plain",
                                   source=rec.get("source", source))

    n = store.put_many(lines())
    store.optimize()
    return n
