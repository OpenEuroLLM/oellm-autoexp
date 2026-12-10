"""Recorder: populate the offline web cache on a machine WITH internet (the workstation).

    python -m oellm_autoexp.rl.web.recorder --store web.sqlite \\
        --seeds seeds.jsonl --from-tasks tasks.jsonl \\
        --search-backend searxng:http://127.0.0.1:8888 --k 8 --follow-links 5

Seeds are jsonl lines ``{"query": ...}`` or ``{"url": ...}``; ``--from-tasks`` reads each
task's ``web_seeds: {"queries": [...], "urls": [...]}``. For a query the search backend's
result list is stored as a SERP (replayed verbatim for the same query) and every result page
is fetched. ``--follow-links N`` also stores up to N outgoing links of every fetched page
(one hop), so browse tasks can click through.

Search backends (``--search-backend``):
  searxng:URL     self-hosted SearXNG JSON API (no key)
  brave           Brave Search API, key in $BRAVE_API_KEY
  static:FILE     {query: [{"url", "title", "snippet"}]} json (tests / curated SERPs)
  none            URLs only

Polite by default: robots.txt honoured (incl. Crawl-delay, capped at 30 s), >= 1 s between
requests to one host, seeds interleaved across hosts so the workers spread over sites, pages
over the size cap (2 MB) skipped. Resumable: cached URLs are skipped, and misses (robots,
too large, non-text, network errors, 5xx) go to the store's ``fetch_log`` and are skipped on
the next run unless ``--retry-failed``. Redirect hops are recorded as 3xx rows, so the replay
proxy answers them with the same status + ``Location``; the page is stored under its final
URL. ``--follow-links N`` takes links that pass ``--follow-policy`` (same host by default, or
the url policy of ``urls.py``).

Seed lists from training data: ``python -m oellm_autoexp.rl.web.urls extract``.
The cache is then copied to MN5 (``scripts/posttrain/rl/web/stage_to_mn5.sh``) and served
read-only there.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import json
import logging
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable, Mapping

from .store import Page, PageStore, html_to_text

logger = logging.getLogger(__name__)

UA_TOKEN = "oellm-offline-web-recorder"  # product token matched against robots.txt groups
PROJECT_URL = "https://openeurollm.eu/"
# TODO(mailbox): add the crawler contact address (e.g. crawler@openeurollm.eu) once it exists
USER_AGENT = (f"{UA_TOKEN}/1.0 (+{PROJECT_URL}; research crawler building an offline web cache "
              "for RL tool-use environments; honours robots.txt, X-Robots-Tag, TDMRep)")
# robots / X-Robots-Tag directives that opt a text page out of our cache: noai (no AI use),
# none / noindex (not to be indexed or kept), noarchive (we serve cached copies). noimageai
# concerns images only, which are never recorded: it is counted, not enforced.
OPTOUT_DIRECTIVES = ("noai", "none", "noindex", "noarchive")
_SCOPED_DIRECTIVE = re.compile(r"^\s*([A-Za-z0-9_*-]+)\s*:\s*(.+)$")
_DIRECTIVES_WITH_VALUE = {"unavailable_after", "max-snippet", "max-image-preview",
                          "max-video-preview"}
TEXT_TYPES = ("text/html", "application/xhtml+xml", "text/plain", "application/json",
              "text/markdown", "text/csv", "application/xml", "text/xml")


# ------------------------------------------------------------------ search backends


class SearchBackend:
    name = "none"

    def search(self, query: str, k: int) -> list[dict]:
        return []


class StaticSearch(SearchBackend):
    name = "static"

    def __init__(self, table: Mapping[str, list[dict]]):
        from .store import normalize_query

        self.table = {normalize_query(q): v for q, v in table.items()}
        self._norm = normalize_query

    def search(self, query, k):
        return list(self.table.get(self._norm(query), []))[:k]


class SearxngSearch(SearchBackend):
    name = "searxng"

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def search(self, query, k):
        url = f"{self.base_url}/search?" + urllib.parse.urlencode(
            {"q": query, "format": "json", "safesearch": 1})
        data = json.loads(_get(url, accept="application/json")[2])
        return [{"url": r["url"], "title": r.get("title", ""), "snippet": r.get("content", "")}
                for r in data.get("results", [])[:k]]


class BraveSearch(SearchBackend):
    name = "brave"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("BRAVE_API_KEY")
        if not self.api_key:
            raise ValueError("brave search needs $BRAVE_API_KEY")

    def search(self, query, k):
        url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(
            {"q": query, "count": min(k, 20)})
        data = json.loads(_get(url, accept="application/json",
                               headers={"X-Subscription-Token": self.api_key})[2])
        return [{"url": r["url"], "title": r.get("title", ""),
                 "snippet": re.sub(r"<[^>]+>", "", r.get("description", ""))}
                for r in data.get("web", {}).get("results", [])[:k]]


def make_search_backend(spec: str | None) -> SearchBackend:
    if not spec or spec == "none":
        return SearchBackend()
    kind, _, arg = spec.partition(":")
    if kind == "searxng":
        return SearxngSearch(arg)
    if kind == "brave":
        return BraveSearch(arg or None)
    if kind == "static":
        return StaticSearch(json.loads(Path(arg).read_text()))
    raise ValueError(f"unknown search backend {spec!r}")


# ------------------------------------------------------------------ fetching


class TooLarge(ValueError):
    pass


class _RecordingRedirects(urllib.request.HTTPRedirectHandler):
    max_redirections = 10

    def __init__(self):
        self.chain: list[tuple[str, int, str]] = []  # (from, status, to)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.chain.append((req.full_url, int(code), newurl))
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _get(url: str, accept: str = "*/*", headers: Mapping[str, str] | None = None,
         timeout: float = 20.0, max_bytes: int = 2 << 20, truncate: bool = True,
         chain: list | None = None, user_agent: str | None = None,
         resp_headers: list | None = None) -> tuple[int, str, str, str]:
    """(status, final_url, body_text, content_type). Raises URLError on network errors and
    :class:`TooLarge` for bodies over ``max_bytes`` unless ``truncate``. Redirect hops are
    appended to ``chain`` as (from, status, to); the final response's headers to
    ``resp_headers`` as (name, value) pairs."""
    req = urllib.request.Request(url, headers={"User-Agent": user_agent or USER_AGENT,
                                               "Accept": accept,
                                               **(headers or {})})
    redirects = _RecordingRedirects()
    opener = urllib.request.build_opener(redirects)
    try:
        resp = opener.open(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        resp = exc
    finally:
        if chain is not None:
            chain.extend(redirects.chain)
    with resp:
        status = resp.status if hasattr(resp, "status") else resp.code
        if resp_headers is not None:
            resp_headers.extend(resp.headers.items())
        ctype = resp.headers.get("Content-Type", "") or ""
        length = resp.headers.get("Content-Length")
        if not truncate and length and length.isdigit() and int(length) > max_bytes:
            raise TooLarge(f"{length} bytes")
        raw = resp.read(max_bytes + 1)
        if len(raw) > max_bytes:
            if not truncate:
                raise TooLarge(f"> {max_bytes} bytes")
            raw = raw[:max_bytes]
        charset = "utf-8"
        m = re.search(r"charset=([\w-]+)", ctype)
        if m:
            charset = m.group(1)
        try:
            body = raw.decode(charset, "replace")
        except LookupError:
            body = raw.decode("utf-8", "replace")
        return status, resp.geturl() if hasattr(resp, "geturl") else url, body, ctype


def robots_directives(values: Iterable[str], ua_token: str = UA_TOKEN) -> set[str]:
    """Directives of X-Robots-Tag values / meta robots contents that apply to us: unscoped
    ones, and those scoped to our token or ``*`` (``"otherbot: noindex"`` does not)."""
    out: set[str] = set()
    for value in values:
        scope = None
        for part in value.split(","):
            m = _SCOPED_DIRECTIVE.match(part)
            if m and m.group(1).lower() not in _DIRECTIVES_WITH_VALUE:
                scope, part = m.group(1).lower(), m.group(2)
            token = part.strip().lower().split(":")[0].strip()
            if token and (scope is None or scope in ("*", ua_token.lower())):
                out.add(token)
    return out


class _MetaParser(HTMLParser):
    """<meta name=... content=...> of a page (robots, <ua token>, tdm-reservation, tdm-policy)."""

    def __init__(self):
        super().__init__()
        self.meta: list[tuple[str, str]] = []

    def handle_starttag(self, tag, attrs):
        if tag == "meta":
            a = {k.lower(): (v or "") for k, v in attrs}
            if a.get("name"):
                self.meta.append((a["name"].strip().lower(), a.get("content", "")))
        elif tag == "body":
            raise StopIteration


def html_meta(html: str) -> list[tuple[str, str]]:
    parser = _MetaParser()
    try:
        parser.feed(html[:200_000])
    except (StopIteration, Exception):  # noqa: BLE001 -- head parsed, or malformed markup
        pass
    return parser.meta


def tdmrep_reserved(rules, path: str) -> bool | None:
    """TDMRep ``/.well-known/tdmrep.json`` rules (a list of {location, tdm-reservation}):
    the first rule whose location pattern (``*`` wildcards) matches ``path`` decides."""
    import fnmatch

    for rule in rules if isinstance(rules, list) else []:
        if not isinstance(rule, Mapping):
            continue
        loc = str(rule.get("location", ""))
        if loc and not loc.startswith("/"):
            loc = "/" + loc
        if fnmatch.fnmatchcase(path, loc) or fnmatch.fnmatchcase(path, loc.rstrip("*") + "*"):
            return str(rule.get("tdm-reservation", "0")).strip() == "1"
    return None


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href and not href.startswith(("#", "javascript:", "mailto:")):
                self.links.append(href)


def extract_links(html: str, base_url: str) -> list[str]:
    parser = _LinkParser()
    try:
        parser.feed(html)
    except Exception:
        pass
    out = []
    for href in parser.links:
        url = urllib.parse.urljoin(base_url, href).split("#")[0]
        if url.startswith(("http://", "https://")) and url not in out:
            out.append(url)
    return out


@dataclasses.dataclass
class FetchResult:
    page: Page | None
    html: str | None = None
    chain: list = dataclasses.field(default_factory=list)  # redirect hops (from, status, to)
    failure: str | None = None  # robots | network | non-text | too-large | server-error


def same_host_filter(page_url: str) -> Callable[[str], bool]:
    host = (urllib.parse.urlsplit(page_url).hostname or "").removeprefix("www.")
    return lambda u: (urllib.parse.urlsplit(u).hostname or "").removeprefix("www.") == host


class Recorder:
    def __init__(self, store: PageStore, search: SearchBackend | None = None,
                 respect_robots: bool = True, min_host_interval_s: float = 1.0,
                 timeout_s: float = 20.0, max_bytes: int = 2 << 20,
                 skip_failed: bool = True, max_crawl_delay_s: float = 30.0,
                 link_filter: Callable[[str, str], bool] | None = None,
                 user_agent: str = USER_AGENT, ua_token: str = UA_TOKEN,
                 respect_tdm: bool = True):
        """``link_filter(page_url, link) -> bool`` chooses followed links (default: same
        host). ``skip_failed``: do not retry URLs in the store's fetch_log.

        Opt-outs honoured (each skip is logged in the store's crawl_log with its reason and
        counted as ``optout:<reason>``): robots.txt (5xx / 429 / unreachable robots.txt =
        disallow all, RFC 9309 2.3.1.4; 4xx = allow all), ``X-Robots-Tag`` and
        ``<meta name="robots">`` with one of ``OPTOUT_DIRECTIVES``, TDMRep
        (``tdm-reservation: 1`` header or meta, ``/.well-known/tdmrep.json``)."""
        self.store = store
        self.search_backend = search or SearchBackend()
        self.respect_robots = respect_robots
        self.min_host_interval_s = min_host_interval_s
        self.timeout_s = timeout_s
        self.max_bytes = max_bytes
        self.skip_failed = skip_failed
        self.max_crawl_delay_s = max_crawl_delay_s
        self.link_filter = link_filter or (lambda page, link: same_host_filter(page)(link))
        self.user_agent = user_agent
        self.ua_token = ua_token
        self.respect_tdm = respect_tdm
        self._robots: dict[str, urllib.robotparser.RobotFileParser | None] = {}
        self._robots_state: dict[str, str] = {}
        self._tdmrep: dict[str, object] = {}
        self._last_hit: dict[str, float] = {}
        self._host_interval: dict[str, float] = {}
        self._lock = threading.Lock()
        self.counts: collections.Counter = collections.Counter()

    def _robots_check(self, url: str) -> str | None:
        """None if robots.txt allows ``url``, else the reason (robots | robots-unreachable)."""
        if not self.respect_robots:
            return None
        parts = urllib.parse.urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._lock:
            if origin not in self._robots:
                rp = urllib.robotparser.RobotFileParser()
                state = "ok"
                try:
                    status, _, body, _ = _get(origin + "/robots.txt", timeout=self.timeout_s,
                                              user_agent=self.user_agent)
                    if status >= 500 or status == 429:  # unreachable: disallow all
                        rp.disallow_all, state = True, "unreachable"
                    elif status >= 400:  # unavailable: allow all
                        rp.parse([])
                    else:
                        rp.parse(body.splitlines())
                except (OSError, urllib.error.URLError, ValueError):
                    rp.disallow_all, state = True, "unreachable"
                self._robots[origin] = rp
                self._robots_state[origin] = state
                delay = None if rp.disallow_all else rp.crawl_delay(self.ua_token)
                if delay:
                    self._host_interval[parts.netloc] = min(float(delay),
                                                            self.max_crawl_delay_s)
            rp = self._robots[origin]
            state = self._robots_state[origin]
        if rp.can_fetch(self.ua_token, url):
            return None
        return "robots-unreachable" if state == "unreachable" else "robots"

    def _allowed(self, url: str) -> bool:
        return self._robots_check(url) is None

    def _tdmrep_rules(self, url: str):
        parts = urllib.parse.urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self._lock:
            if origin in self._tdmrep:
                return self._tdmrep[origin]
        rules = None
        try:
            status, _, body, _ = _get(origin + "/.well-known/tdmrep.json",
                                      accept="application/json", timeout=self.timeout_s,
                                      user_agent=self.user_agent, max_bytes=256 << 10)
            if status == 200:
                rules = json.loads(body)
        except (OSError, urllib.error.URLError, ValueError):
            rules = None
        with self._lock:
            self._tdmrep[origin] = rules
        return rules

    def _optout(self, url: str, headers: list, html: str | None) -> str | None:
        """Reason a fetched page must not be kept (TDM / indexing opt-out), or None."""
        if not self.respect_tdm:
            return None
        hdr = [(k.lower(), v) for k, v in headers]
        if any(k == "tdm-reservation" and v.strip() == "1" for k, v in hdr):
            return "tdm-reservation-header"
        directives = robots_directives([v for k, v in hdr if k == "x-robots-tag"], self.ua_token)
        if "noimageai" in directives:
            self.counts["noimageai-seen"] += 1
        for d in OPTOUT_DIRECTIVES:
            if d in directives:
                return f"x-robots-tag:{d}"
        if html:
            meta = html_meta(html)
            if any(n == "tdm-reservation" and c.strip() == "1" for n, c in meta):
                return "tdm-reservation-meta"
            directives = robots_directives(
                [c for n, c in meta if n in ("robots", self.ua_token.lower())], self.ua_token)
            for d in OPTOUT_DIRECTIVES:
                if d in directives:
                    return f"meta-robots:{d}"
        if tdmrep_reserved(self._tdmrep_rules(url), urllib.parse.urlsplit(url).path or "/"):
            return "tdmrep-json"
        return None

    def _throttle(self, url: str) -> None:
        host = urllib.parse.urlsplit(url).netloc
        while True:
            with self._lock:
                now = time.monotonic()
                interval = max(self.min_host_interval_s, self._host_interval.get(host, 0.0))
                wait = self._last_hit.get(host, 0) + interval - now
                if wait <= 0:
                    self._last_hit[host] = now
                    return
            time.sleep(wait)

    def fetch_full(self, url: str) -> FetchResult:
        """Fetch live (no store)."""
        why = self._robots_check(url)
        if why:
            logger.info("%s: skip %s", why, url)
            return FetchResult(None, failure=why)
        self._throttle(url)
        chain: list = []
        headers: list = []
        try:
            status, final_url, body, ctype = _get(url, timeout=self.timeout_s,
                                                  max_bytes=self.max_bytes, truncate=False,
                                                  chain=chain, user_agent=self.user_agent,
                                                  resp_headers=headers)
        except TooLarge as exc:
            logger.info("skip too large %s (%s)", url, exc)
            return FetchResult(None, chain=chain, failure="too-large")
        except (OSError, urllib.error.URLError, ValueError) as exc:
            logger.info("fetch failed %s: %s", url, exc)
            return FetchResult(None, chain=chain, failure="network")
        if status >= 500 or status == 429:
            return FetchResult(None, chain=chain, failure=f"server-error:{status}")
        if final_url and final_url != url:  # the page actually served must be allowed too
            why = self._robots_check(final_url)
            if why:
                return FetchResult(None, chain=chain, failure=why)
        base_type = ctype.split(";")[0].strip().lower()
        if base_type and base_type not in TEXT_TYPES:
            logger.info("skip non-text %s (%s)", url, base_type)
            return FetchResult(None, chain=chain, failure="non-text")
        is_html = base_type in ("text/html", "application/xhtml+xml") or (
            not base_type and "<html" in body[:2000].lower())
        why = self._optout(final_url or url, headers, body if is_html else None)
        if why:
            logger.info("opt-out %s: skip %s", why, url)
            return FetchResult(None, chain=chain, failure=why)
        if is_html:
            title, text = html_to_text(body)
            page = Page(url=final_url or url, final_url=final_url, status=status,
                        content_type="text/html", title=title, text=text, html=body,
                        fetched_at=time.time())
            return FetchResult(page, body, chain)
        page = Page(url=final_url or url, final_url=final_url, status=status,
                    content_type=base_type or "text/plain", title="", text=body,
                    fetched_at=time.time())
        return FetchResult(page, None, chain)

    def fetch(self, url: str) -> tuple[Page | None, str | None]:
        """Fetch live (no store). Returns (page, html)."""
        res = self.fetch_full(url)
        return res.page, res.html

    def _store_result(self, url: str, res: FetchResult) -> None:
        for src, code, dst in res.chain:
            self.store.put_redirect(src, dst, code)
        if res.page is None:
            reason = res.failure or "unknown"
            self.store.log_failure(url, reason)
            self.store.log_decision(url, "skipped", reason, self.user_agent)
            if is_optout(reason):
                self.counts[f"optout:{reason}"] += 1
            return
        aliases = [url] if not res.chain else []  # hops are redirect rows instead
        self.store.put(res.page, aliases=aliases)
        self.store.log_decision(url, "stored", "allowed", self.user_agent)

    def record_url(self, url: str, follow_links: int = 0) -> Page | None:
        existing = self.store.get(url)
        if existing is not None:
            self.counts["cached"] += 1
            return existing
        if self.skip_failed and self.store.failure(url) is not None:
            self.counts["skipped-failed"] += 1
            return None
        res = self.fetch_full(url)
        self._store_result(url, res)
        self.counts["fetched" if res.page is not None else (res.failure or "failed")] += 1
        page = res.page
        if page is None:
            return None
        if follow_links and res.html:
            base = page.final_url or url
            links = [u for u in extract_links(res.html, base) if self.link_filter(base, u)]
            for link in links[:follow_links]:
                if self.store.get(link) is None and not (
                        self.skip_failed and self.store.failure(link) is not None):
                    sub = self.fetch_full(link)
                    self._store_result(link, sub)
                    self.counts["followed" if sub.page is not None else "follow-failed"] += 1
        return page

    def record_query(self, query: str, k: int = 8, follow_links: int = 0) -> list[dict]:
        try:
            results = self.search_backend.search(query, k)
        except (OSError, urllib.error.URLError, ValueError, KeyError) as exc:
            logger.warning("search failed for %r: %s", query, exc)
            return []
        kept = []
        for r in results:
            if self.record_url(r["url"], follow_links) is not None:
                kept.append(r)
        if kept:
            self.store.put_serp(query, kept, engine=self.search_backend.name)
        return kept

    def record_seeds(self, seeds: Iterable[Mapping], k: int = 8, follow_links: int = 0,
                     workers: int = 8) -> dict:
        seeds = interleave_by_host(list(seeds))
        counts = {"queries": 0, "urls": 0, "failed": 0}
        t0 = time.monotonic()

        def one(seed):
            if "query" in seed:
                ok = bool(self.record_query(seed["query"], k, follow_links))
                return "queries", ok
            return "urls", self.record_url(seed["url"], follow_links) is not None

        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            for i, (kind, ok) in enumerate(pool.map(one, seeds), 1):
                counts[kind] += 1
                counts["failed"] += 0 if ok else 1
                if i % 500 == 0:
                    logger.info("%d/%d seeds, %.1f/s, %s", i, len(seeds),
                                i / (time.monotonic() - t0), dict(self.counts))
        logger.info("opt-outs honoured: %s", self.optout_stats())
        return counts

    def optout_stats(self) -> dict:
        return {k.split(":", 1)[1]: v for k, v in sorted(self.counts.items())
                if k.startswith("optout:")}


def is_optout(reason: str) -> bool:
    return reason.startswith(("robots", "x-robots-tag", "meta-robots", "tdm"))


def interleave_by_host(seeds: list[Mapping]) -> list[Mapping]:
    """Round-robin over hosts (order within a host kept), so concurrent workers hit
    different sites instead of queueing on one host's rate limit. Queries go first."""
    queries = [s for s in seeds if "url" not in s]
    by_host: dict[str, collections.deque] = {}
    for s in seeds:
        if "url" in s:
            host = (urllib.parse.urlsplit(s["url"]).hostname or "").removeprefix("www.")
            by_host.setdefault(host, collections.deque()).append(s)
    out = list(queries)
    queues = list(by_host.values())
    while queues:
        queues = [q for q in queues if q]
        for q in queues:
            out.append(q.popleft())
    return out


def seeds_from_tasks(paths: Iterable[str | Path]) -> list[dict]:
    seeds: list[dict] = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                ws = json.loads(line).get("web_seeds") or {}
                seeds += [{"query": q} for q in ws.get("queries", [])]
                seeds += [{"url": u} for u in ws.get("urls", [])]
    return seeds


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--store", required=True)
    ap.add_argument("--seeds", nargs="*", default=[])
    ap.add_argument("--from-tasks", nargs="*", default=[])
    ap.add_argument("--search-backend", default="none")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--follow-links", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-robots", action="store_true")
    ap.add_argument("--max-bytes", type=int, default=2 << 20, help="skip larger pages")
    ap.add_argument("--min-host-interval", type=float, default=1.0, help="seconds per host")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--retry-failed", action="store_true",
                    help="retry URLs that failed in an earlier run (fetch_log)")
    ap.add_argument("--follow-policy", choices=["same-host", "policy", "any"],
                    default="same-host", help="which links --follow-links may take")
    ap.add_argument("--policy", default=None,
                    help="url policy json (urls.py) for --follow-policy policy")
    ap.add_argument("--limit", type=int, default=0, help="only the first N seeds")
    ap.add_argument("--user-agent", default=USER_AGENT,
                    help="User-Agent header (keep a contact URL / address in it)")
    ap.add_argument("--ua-token", default=UA_TOKEN, help="token matched in robots.txt")
    ap.add_argument("--max-per-host", type=int, default=0,
                    help="at most N url seeds per host (sample crawls)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    seeds: list[dict] = []
    for path in args.seeds:
        with open(path, encoding="utf-8") as fh:
            seeds += [json.loads(line) for line in fh if line.strip()]
    seeds += seeds_from_tasks(args.from_tasks)
    if args.max_per_host:
        per_host: collections.Counter = collections.Counter()
        kept = []
        for seed in seeds:
            if "url" in seed:
                host = (urllib.parse.urlsplit(seed["url"]).hostname or "").removeprefix("www.")
                per_host[host] += 1
                if per_host[host] > args.max_per_host:
                    continue
            kept.append(seed)
        seeds = kept
    if args.limit:
        seeds = seeds[:args.limit]
    link_filter = None
    if args.follow_policy == "any":
        link_filter = lambda page, link: True  # noqa: E731
    elif args.follow_policy == "policy":
        from .urls import UrlPolicy

        policy = UrlPolicy.load(args.policy)
        link_filter = lambda page, link: policy.decide(link)[0]  # noqa: E731
    store = PageStore(args.store)
    rec = Recorder(store, make_search_backend(args.search_backend),
                   respect_robots=not args.no_robots, min_host_interval_s=args.min_host_interval,
                   timeout_s=args.timeout, max_bytes=args.max_bytes,
                   skip_failed=not args.retry_failed, link_filter=link_filter,
                   user_agent=args.user_agent, ua_token=args.ua_token)
    print(json.dumps(rec.record_seeds(seeds, args.k, args.follow_links, args.workers)))
    print(json.dumps(dict(rec.counts)))
    print(json.dumps({"optouts_honoured": rec.optout_stats()}))
    print(json.dumps(store.stats()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
