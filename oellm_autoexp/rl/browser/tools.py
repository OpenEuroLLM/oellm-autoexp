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
from .cdp import BrowserError


class BrowserSession:
    """One Chrome + the offline corpus, rendered into the page through CDP (no network).

    Pages are built from the recorded store (``rl/browser/site.py`` renderers) and set as the document, so the
    browser needs no HTTP at all -- Chrome's network service is not usable inside the training container. Links
    carry ``data-oellm-href`` so a click is re-rendered by the tool, and a submitted search box renders results.
    """

    def __init__(self, web: Any, *, binary: str | None = None, host: str = "127.0.0.1",
                 timeout: float = 30.0, entry_urls: list[str] | None = None,
                 screenshot_dir: str | os.PathLike | None = None):
        self.web = web
        self.binary = binary
        self.timeout = float(timeout)
        self.entry_urls = list(entry_urls or [])
        self.screenshot_dir = str(screenshot_dir) if screenshot_dir else None
        self.renderer = None
        self.browser = None
        self.history: list[str] = []
        self.current = "/"

    def start(self) -> "BrowserSession":
        from .site import Site
        from .launch import Browser

        self.renderer = Site(self.web, entry_urls=self.entry_urls)
        self.browser = Browser(self.binary, timeout=self.timeout).start()
        self.open("/")
        return self

    # ---- rendering ---------------------------------------------------------------------
    def _html_for(self, path: str) -> str:
        path = (path or "/").strip()
        if path in ("", "/", "index.html"):
            return self.renderer.render_home()
        if path.startswith("/search"):
            q = path.split("?", 1)[1] if "?" in path else ""
            q = urllib.parse.parse_qs(q).get("q", [""])[0]
            return self.renderer.render_search(q)
        if path.startswith("/page"):
            q = path.split("?", 1)[1] if "?" in path else ""
            url = urllib.parse.parse_qs(q).get("url", [""])[0]
            return self.renderer.render_page(url)
        if path.startswith("http://") or path.startswith("https://") or path.startswith("www."):
            return self.renderer.render_page(path)
        return self.renderer.render_page(path)

    def _show(self, path: str) -> str:
        assert self.browser is not None
        html_text = self._html_for(path)
        # links inside the rendered page re-enter this session instead of using the network
        html_text = html_text.replace("href='/", "data-oellm-href='/" ).replace('href="/', 'data-oellm-href="/')
        self.browser.set_document_content(html_text)
        self.history.append(self.current)
        self.current = path
        return self.describe()

    def open(self, url: str) -> str:
        url = (url or "/").strip()
        if not url.startswith("/"):
            url = url if url.startswith("http") else "/" + url.lstrip("/")
        return self._show(url)

    def search(self, query: str) -> str:
        return self._show("/search?q=" + urllib.parse.quote(query))

    def back(self) -> str:
        if not self.history:
            return self.describe()
        prev = self.history.pop()
        html_text = self._html_for(prev).replace("href='/", "data-oellm-href='/").replace(
            'href="/', 'data-oellm-href="/')
        assert self.browser is not None
        self.browser.set_document_content(html_text)
        self.current = prev
        return self.describe()

    def describe(self) -> str:
        assert self.browser is not None
        links = self.browser.links(20)
        out = [f"url: {self.current}", f"title: {self.browser.title()}", "", self.browser.text(4000)]
        if links:
            out += ["", "links:"] + [f"- {l.get('text') or '(no text)'} -> {l.get('href')}" for l in links]
        return "\n".join(out)

    def click(self, selector: str) -> str:
        assert self.browser is not None
        sel = selector.replace("\\", "\\\\").replace("'", "\\'")
        href = self.browser.evaluate(
            f"""(() => {{ const e = document.querySelector('{sel}');
                if (!e) return null;
                return e.getAttribute('data-oellm-href') || e.getAttribute('href') || ''; }})()""")
        if href is None:
            raise BrowserError(f"no element matches {selector!r}")
        if href:
            return self._show(href)
        self.browser.click(selector)
        return self.describe()

    def type(self, selector: str, text: str, submit: bool = False) -> str:
        assert self.browser is not None
        sel = selector.replace("\\", "\\\\").replace("'", "\\'")
        val = text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n")
        ok = self.browser.evaluate(
            f"""(() => {{ const e = document.querySelector('{sel}');
                if (!e) return 'missing'; e.focus(); e.value = '{val}';
                e.dispatchEvent(new Event('input', {{bubbles: true}}));
                e.dispatchEvent(new Event('change', {{bubbles: true}})); return 'ok'; }})()""")
        if ok == "missing":
            raise BrowserError(f"no element matches {selector!r}")
        if submit:
            return self._show("/search?q=" + urllib.parse.quote(text))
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
            self.renderer = None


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
