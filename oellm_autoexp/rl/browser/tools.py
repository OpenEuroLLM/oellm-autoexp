"""Browser tools: a headless Chrome on a local offline site, exposed like any other tool.

``browser_open`` / ``browser_search`` / ``browser_click`` / ``browser_type`` / ``browser_text`` /
``browser_links`` / ``browser_back`` / ``browser_screenshot``. The page is served from the episode's offline
corpus (``rl/browser/site.py``), so navigation, clicking and form submission work without a network, and a
screenshot lands in the episode workspace.

The session lives in ``ctx.extra["browser"]`` (a :class:`BrowserSession`) so one Chrome serves every call of an
episode; the episode runner closes it.
"""

from __future__ import annotations

import os
import urllib.parse
from typing import Any

from ..tools import Tool, ToolContext, ToolError


class BrowserSession:
    """One Chrome + one offline site for an episode."""

    def __init__(self, web: Any, *, binary: str | None = None, host: str = "127.0.0.1",
                 timeout: float = 30.0, entry_urls: list[str] | None = None,
                 screenshot_dir: str | os.PathLike | None = None):
        self.web = web
        self.binary = binary
        self.host = host
        self.timeout = float(timeout)
        self.entry_urls = list(entry_urls or [])
        self.screenshot_dir = str(screenshot_dir) if screenshot_dir else None
        self.site = None
        self.browser = None
        self.base = ""

    def start(self) -> "BrowserSession":
        from .site import Site
        from .launch import Browser

        self.site = Site(self.web, host=self.host, entry_urls=self.entry_urls)
        self.base = self.site.start()
        self.browser = Browser(self.binary, timeout=self.timeout).start()
        self.browser.navigate(self.base)
        return self

    # ---- navigation --------------------------------------------------------------------
    def _target_url(self, url: str) -> str:
        url = (url or "").strip()
        if not url:
            return self.base
        if url.startswith(self.base):
            return url
        if url.startswith("http://") or url.startswith("https://") or url.startswith("www."):
            return f"{self.base}page?url={urllib.parse.quote(url)}"
        return f"{self.base}{url.lstrip('/')}"

    def open(self, url: str) -> str:
        assert self.browser is not None
        self.browser.navigate(self._target_url(url))
        return self.describe()

    def search(self, query: str) -> str:
        return self.open(f"search?q={urllib.parse.quote(query)}")

    def back(self) -> str:
        assert self.browser is not None
        self.browser.evaluate("history.back()")
        return self.describe()

    def describe(self) -> str:
        assert self.browser is not None
        links = self.browser.links(20)
        out = [f"url: {self.browser.url()}", f"title: {self.browser.title()}", "",
               self.browser.text(4000)]
        if links:
            out += ["", "links:"] + [f"- {l.get('text') or '(no text)'} -> {l.get('href')}" for l in links]
        return "\n".join(out)

    def click(self, selector: str) -> str:
        assert self.browser is not None
        self.browser.click(selector)
        return self.describe()

    def type(self, selector: str, text: str, submit: bool = False) -> str:
        assert self.browser is not None
        before = self.browser.url()
        self.browser.type(selector, text, submit=submit)
        if submit:
            self.browser.wait_url_change(before)
        return self.describe()

    def screenshot(self, path: str) -> str:
        assert self.browser is not None
        if self.screenshot_dir and not os.path.isabs(path):
            path = os.path.join(self.screenshot_dir, path)
        return self.browser.screenshot(path)

    def stop(self) -> None:
        try:
            if self.browser is not None:
                self.browser.close()
        finally:
            self.browser = None
            if self.site is not None:
                self.site.stop()
                self.site = None


def _call(sess: BrowserSession, fn, *a, **kw) -> str:
    from .cdp import BrowserError

    try:
        return str(fn(*a, **kw))
    except BrowserError as exc:
        raise ToolError(str(exc)) from exc


def browser_tools(session: BrowserSession) -> list[Tool]:
    """The browser tools, bound to one episode session (a lazy wrapper around Site + Chrome)."""

    def mk(name: str, description: str, params: dict, fn) -> Tool:
        return Tool(name, description, params, lambda ctx, args: _call(session, lambda: fn(**args)))

    def open_(url: str) -> str:
        return session.open(url)

    def search(query: str) -> str:
        return session.search(query)

    def click(selector: str) -> str:
        return session.click(selector)

    def type_(selector: str, text: str, submit: bool = False) -> str:
        return session.type(selector, text, submit)

    def text() -> str:
        return session.describe()

    def back() -> str:
        return session.back()

    def screenshot(path: str) -> str:
        return session.screenshot(path)

    return [
        mk("browser_open", "Open a URL in the offline browser and return the rendered page text and links.",
           {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"],
            "additionalProperties": False}, open_),
        mk("browser_search", "Search the offline web in the browser and return the results page.",
           {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
            "additionalProperties": False}, search),
        mk("browser_click", "Click the first element matching a CSS selector and return the resulting page.",
           {"type": "object", "properties": {"selector": {"type": "string"}}, "required": ["selector"],
            "additionalProperties": False}, click),
        mk("browser_type", "Type into the element matching a CSS selector (optionally submit the form).",
           {"type": "object", "properties": {"selector": {"type": "string"}, "text": {"type": "string"},
                                             "submit": {"type": "boolean"}},
            "required": ["selector", "text"], "additionalProperties": False}, type_),
        mk("browser_text", "Return the visible text, title and URL of the current page.",
           {"type": "object", "properties": {}, "additionalProperties": False}, text),
        mk("browser_back", "Go back in the browser history.",
           {"type": "object", "properties": {}, "additionalProperties": False}, back),
        mk("browser_screenshot", "Save a PNG screenshot of the page (relative paths go to the workspace).",
           {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
            "additionalProperties": False}, screenshot),
    ]


BROWSER_TOOL_NAMES = ["browser_open", "browser_search", "browser_click", "browser_type", "browser_text",
                      "browser_back", "browser_screenshot"]
