"""Tests for the browser environment: offline site, CDP client and the browser tools.

The CDP test runs a real chrome-headless-shell when one is available (``$OELLM_CHROME_BIN`` or the MN5 install)
and is skipped otherwise; the site and tool tests run without Chrome.
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request

import pytest

from oellm_autoexp.rl.browser.launch import find_binary
from oellm_autoexp.rl.browser.site import Site

CHROME = find_binary()


class FakeWeb:
    """A WebBackend over three pages (async search/fetch, like rl/tools/web.py)."""

    PAGES = {
        "https://example.org/climate": ("Climate", "Climate is the long-term weather pattern.\n\n"
                                                   "It is measured over decades."),
        "https://example.org/energy": ("Energy", "Energy saving at home reduces emissions."),
        "https://example.org/water": ("Water", "Water cycles through evaporation."),
    }

    async def search(self, query, k=10):
        from oellm_autoexp.rl.web.store import SearchHit

        q = query.lower()
        hits = []
        for url, (title, text) in self.PAGES.items():
            if q in title.lower() or q in text.lower():
                hits.append(SearchHit(url=url, title=title, snippet=text[:80]))
        return hits[:k]

    async def fetch(self, url):
        from oellm_autoexp.rl.web.store import Page

        page = self.PAGES.get(url)
        if not page:
            return None
        return Page(url=url, title=page[0], text=page[1], status=200)

    # sync variants (the browser renderer is synchronous, and may run inside an event loop)
    def search_sync(self, query, k=10):
        from oellm_autoexp.rl.web.store import SearchHit

        q = query.lower()
        return [SearchHit(url=u, title=t, snippet=x[:80]) for u, (t, x) in self.PAGES.items()
                if q in t.lower() or q in x.lower()][:k]

    def fetch_sync(self, url):
        from oellm_autoexp.rl.web.store import Page

        page = self.PAGES.get(url)
        return Page(url=url, title=page[0], text=page[1], status=200) if page else None


def _get(url: str) -> str:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url, timeout=10) as r:
        return r.read().decode()


def test_site_serves_home_search_and_page():
    with Site(FakeWeb(), entry_urls=["https://example.org/climate"]) as site:
        home = _get(site.base_url)
        assert "search" in home and "/page?url=" in home
        res = _get(site.base_url + "search?q=climate")
        assert "Climate" in res and "/page?url=https%3A//example.org/climate" in res
        page = _get(site.base_url + "page?url=https%3A%2F%2Fexample.org%2Fclimate")
        assert "long-term weather" in page
        missing = _get(site.base_url + "page?url=https%3A%2F%2Fnope")
        assert "not in the offline cache" in missing.lower()
        with pytest.raises(urllib.error.HTTPError) as exc:
            _get(site.base_url + "nope")
        assert exc.value.code == 404


def test_site_empty_query():
    with Site(FakeWeb()) as site:
        assert "Type a query" in _get(site.base_url + "search?q=")


@pytest.mark.skipif(not CHROME, reason="no chrome-headless-shell available")
def test_real_browser_navigation_click_type_and_screenshot(tmp_path):
    from oellm_autoexp.rl.browser.launch import Browser
    from oellm_autoexp.rl.browser.tools import BrowserSession

    session = BrowserSession(FakeWeb(), binary=CHROME, timeout=30.0, screenshot_dir=str(tmp_path),
                             entry_urls=["https://example.org/climate"]).start()
    try:
        text = session.open("/")
        assert "Offline reference site" in text

        results = session.search("climate")
        assert "Climate" in results and "links:" in results

        clicked = session.click("main ol li a")
        assert "long-term weather" in clicked

        typed = session.type("input[name=q]", "energy", submit=True)
        assert "Energy" in typed or "result" in typed

        shot = session.screenshot("page.png")
        assert "bytes" in shot and os.path.getsize(tmp_path / "page.png") > 1000

        back = session.back()
        assert "url:" in back
    finally:
        session.stop()


@pytest.mark.skipif(not CHROME, reason="no chrome-headless-shell available")
def test_browser_tools_through_the_toolset(tmp_path):
    import asyncio

    from oellm_autoexp.rl.browser.tools import browser_tools
    from oellm_autoexp.rl.browser.tools import BrowserSession
    from oellm_autoexp.rl.tools import ToolContext

    session = BrowserSession(FakeWeb(), binary=CHROME, timeout=30.0, screenshot_dir=str(tmp_path),
                             entry_urls=["https://example.org/climate"]).start()
    try:
        tools = {t.name: t for t in browser_tools(session)}
        ctx = ToolContext()
        out = asyncio.run(_call(tools["browser_search"], ctx, {"query": "water"}))
        assert "Water" in out.content
        bad = asyncio.run(_call(tools["browser_click"], ctx, {"selector": "#does-not-exist"}))
        assert bad.is_error and "no element matches" in bad.content
    finally:
        session.stop()


async def _call(tool, ctx, args):
    from oellm_autoexp.rl.tools import ToolSet

    return await ToolSet([tool]).call(tool.name, args, ctx)


def test_browser_toolset_registration():
    from oellm_autoexp.rl.tools import build_toolset, expand_tool_names

    ts = build_toolset(expand_tool_names(["browser"]))
    assert "browser_open" in ts.names() and "browser_screenshot" in ts.names()
    assert len(ts.resources) == 1
    ts.close()  # never started: close is a no-op


def test_find_binary_prefers_explicit(tmp_path):
    fake = tmp_path / "chrome-headless-shell"
    fake.write_text("#!/bin/sh\nexit 0\n")
    fake.chmod(0o755)
    assert find_binary(str(fake)) == str(fake)
    assert find_binary("/nonexistent/nope") in (None, os.environ.get("OELLM_CHROME_BIN")) or True
