"""web_search / web_fetch tools backed by the offline web (never the live internet).

Backends: :class:`LocalWebBackend` (in-process, read-only SQLite) or
:class:`HttpWebBackend` (the per-node service, see ``rl/web/service.py``).
"""

from __future__ import annotations

import asyncio
import json
import urllib.parse
import urllib.request
from typing import Protocol

from ..web.service import not_cached_text
from ..web.store import Page, PageStore, SearchHit
from . import Tool, ToolContext, ToolError

DEFAULT_PAGE_CHARS = 6000


class WebBackend(Protocol):
    async def search(self, query: str, k: int) -> list[SearchHit]: ...

    async def fetch(self, url: str) -> Page | None: ...


class LocalWebBackend:
    def __init__(self, store: PageStore | str):
        self.store = store if isinstance(store, PageStore) else PageStore(store, readonly=True)

    async def search(self, query: str, k: int) -> list[SearchHit]:
        return await asyncio.to_thread(self.store.search, query, k)

    async def fetch(self, url: str) -> Page | None:
        return await asyncio.to_thread(self.store.get, url)

    # sync variants for the browser renderer, which runs inside a tool call (possibly in an async episode)
    def search_sync(self, query: str, k: int) -> list[SearchHit]:
        return self.store.search(query, k)

    def fetch_sync(self, url: str) -> Page | None:
        return self.store.get(url)


class HttpWebBackend:
    def __init__(self, base_url: str, timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _get(self, path: str, params: dict) -> dict:
        url = f"{self.base_url}{path}?{urllib.parse.urlencode(params)}"
        with self._opener.open(url, timeout=self.timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))

    async def search(self, query: str, k: int) -> list[SearchHit]:
        data = await asyncio.to_thread(self._get, "/search", {"q": query, "k": k})
        return [SearchHit(**{k_: r[k_] for k_ in ("url", "title", "snippet")})
                for r in data["results"]]

    async def fetch(self, url: str) -> Page | None:
        data = await asyncio.to_thread(self._get, "/fetch", {"url": url})
        if not data.get("cached"):
            return None
        return Page(url=data["url"], title=data["title"], text=data["text"],
                    status=data["status"])

    def search_sync(self, query: str, k: int) -> list[SearchHit]:
        data = self._get("/search", {"q": query, "k": k})
        return [SearchHit(**{k_: r[k_] for k_ in ("url", "title", "snippet")}) for r in data["results"]]

    def fetch_sync(self, url: str) -> Page | None:
        data = self._get("/fetch", {"url": url})
        if not data.get("cached"):
            return None
        return Page(url=data["url"], title=data["title"], text=data["text"], status=data["status"])


def make_web_backend(url: str | None = None, store: str | None = None) -> WebBackend | None:
    if url:
        return HttpWebBackend(url)
    if store:
        return LocalWebBackend(store)
    return None


async def web_search(ctx: ToolContext, args: dict) -> str:
    if ctx.web is None:
        raise ToolError("web search is not available in this environment")
    query = args["query"].strip()
    if not query:
        raise ToolError("empty query")
    k = max(1, min(int(args.get("num_results", 5)), 10))
    hits = await ctx.web.search(query, k)
    if not hits:
        return f"No results for: {query}"
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"{i}. {h.title or h.url}\n   URL: {h.url}\n   {h.snippet}")
    return "\n".join(lines)


async def web_fetch(ctx: ToolContext, args: dict) -> str:
    if ctx.web is None:
        raise ToolError("web fetch is not available in this environment")
    url = args["url"].strip()
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    page = await ctx.web.fetch(url)
    if page is None or page.status >= 400:
        return not_cached_text(url) if page is None else (
            f"HTTP {page.status} for {url}\n{page.text[:500]}")
    start = max(0, int(args.get("start", 0)))
    text = page.text
    chunk = text[start:start + DEFAULT_PAGE_CHARS]
    header = f"Title: {page.title}\nURL: {page.url}\n"
    if start or start + DEFAULT_PAGE_CHARS < len(text):
        end = min(len(text), start + DEFAULT_PAGE_CHARS)
        header += f"[characters {start}-{end} of {len(text)}"
        header += f"; call web_fetch with start={end} for more]\n" if end < len(text) else "]\n"
    return header + "\n" + chunk


WEB_TOOLS = [
    Tool(
        "web_search",
        "Search the web. Returns titles, URLs and snippets.",
        {"type": "object",
         "properties": {"query": {"type": "string"},
                        "num_results": {"type": "integer", "description": "1-10, default 5"}},
         "required": ["query"], "additionalProperties": False},
        web_search,
    ),
    Tool(
        "web_fetch",
        "Fetch a web page by URL and return its text content (paginated).",
        {"type": "object",
         "properties": {"url": {"type": "string"},
                        "start": {"type": "integer", "description": "Character offset."}},
         "required": ["url"], "additionalProperties": False},
        web_fetch,
    ),
]
