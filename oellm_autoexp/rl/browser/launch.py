"""Launch and drive one headless Chrome per episode (CDP over a stdlib websocket).

The binary is ``chrome-headless-shell`` (Chrome for Testing): it is small, has no window, and speaks CDP. It is
found from ``$OELLM_CHROME_BIN``, the MN5 install, or ``PATH``. Chrome is started with a throw-away profile and
``--no-sandbox`` (the RL sandbox is the process that runs it), and it only ever loads pages from the episode's
local site (``rl/browser/site.py``), never the internet.
"""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
import tempfile
import time
from typing import Sequence

from .cdp import BrowserError, CDP

DEFAULT_BINARIES = (
    "/gpfs/projects/ehpc533/users/korbip/hybrid_v019/browser/chrome-headless-shell-linux64/chrome-headless-shell",
)


def find_binary(explicit: str | None = None) -> str | None:
    cands: list[str | None] = [explicit, os.environ.get("OELLM_CHROME_BIN"), *DEFAULT_BINARIES,
                               shutil.which("chrome-headless-shell"), shutil.which("chromium"),
                               shutil.which("chromium-browser"), shutil.which("google-chrome")]
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


class Browser:
    """One Chrome process, one page, CDP commands with the page session attached."""

    def __init__(self, binary: str | None = None, *, timeout: float = 30.0,
                 extra_args: Sequence[str] = (), headless: bool = True):
        self.binary = find_binary(binary)
        if not self.binary:
            raise BrowserError("no chrome-headless-shell / chromium binary found (set OELLM_CHROME_BIN)")
        self.timeout = float(timeout)
        self.extra_args = list(extra_args)
        self.headless = headless
        self.proc: subprocess.Popen | None = None
        self.cdp: CDP | None = None
        self.session: str | None = None
        self.target: str | None = None
        self.profile: str | None = None
        self.ws_url = ""
        self.stderr_tail: list[str] = []

    def _env(self) -> dict[str, str]:
        """Chrome's shared libraries: the container image lacks NSS/X11/gbm, so they are bundled next to the
        binary (``<parent of the binary dir>/libs``) and prepended to LD_LIBRARY_PATH."""
        env = dict(os.environ)
        cands = [os.environ.get("OELLM_CHROME_LIBS")]
        if self.binary:
            root = os.path.dirname(os.path.dirname(os.path.abspath(self.binary)))
            cands += [os.path.join(root, "libs"), os.path.join(os.path.dirname(os.path.abspath(self.binary)), "libs")]
        libs = [c for c in cands if c and os.path.isdir(c)]
        if libs:
            env["LD_LIBRARY_PATH"] = os.pathsep.join([*libs, env.get("LD_LIBRARY_PATH", "")]).strip(os.pathsep)
        # Chrome dies with "FATAL ... SkFontMgr_FontConfigInterface Not implemented" when the image has no fonts
        # and no fontconfig file; a bundled fonts.conf (with DejaVu/Liberation) fixes the text layout.
        if self.binary:
            root = os.path.dirname(os.path.dirname(os.path.abspath(self.binary)))
            fc = os.path.join(root, "fonts.conf")
            if os.path.isfile(fc):
                env.setdefault("FONTCONFIG_FILE", fc)
                env.setdefault("FONTCONFIG_PATH", os.path.dirname(fc))
        return env

    def start(self) -> "Browser":
        self.profile = tempfile.mkdtemp(prefix="oellm-chrome-")
        argv = [self.binary, "--remote-debugging-port=0", f"--user-data-dir={self.profile}",
                "--no-first-run", "--no-default-browser-check", "--disable-gpu", "--no-sandbox",
                "--disable-dev-shm-usage", "--disable-extensions", "--disable-background-networking",
                "--disable-sync", "--metrics-recording-only", "--mute-audio", "--hide-scrollbars",
                "--window-size=1280,900", *self.extra_args, "about:blank"]
        if self.headless:
            argv.insert(1, "--headless")
        self.proc = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
                                     start_new_session=True, env=self._env())
        deadline = time.monotonic() + self.timeout
        assert self.proc.stderr is not None
        while time.monotonic() < deadline:
            line = self.proc.stderr.readline()
            if not line:
                if self.proc.poll() is not None:
                    raise BrowserError(f"chrome exited with {self.proc.returncode}: "
                                       + " | ".join(self.stderr_tail[-3:]))
                continue
            self.stderr_tail.append(line.strip()[:200])
            if "DevTools listening on ws://" in line:
                self.ws_url = line.split("DevTools listening on ", 1)[1].strip()
                break
        if not self.ws_url:
            self.close()
            raise BrowserError("chrome did not print a DevTools URL: " + " | ".join(self.stderr_tail[-3:]))
        self.cdp = CDP(self.ws_url, timeout=self.timeout)
        self.open_page()
        return self

    def open_page(self, url: str = "about:blank") -> str:
        assert self.cdp is not None
        tgt = self.cdp.send("Target.createTarget", {"url": url})
        self.target = tgt.get("targetId")
        att = self.cdp.send("Target.attachToTarget", {"targetId": self.target, "flatten": True})
        self.session = att.get("sessionId")
        if not self.session:
            raise BrowserError("could not attach to the page target")
        self.cdp.send("Page.enable", session=self.session)
        self.cdp.send("Runtime.enable", session=self.session)
        return self.session

    # ---- commands ----------------------------------------------------------------------
    def evaluate(self, expression: str, *, await_promise: bool = False) -> object:
        assert self.cdp is not None
        res = self.cdp.send("Runtime.evaluate", {"expression": expression, "returnByValue": True,
                                                 "awaitPromise": await_promise, "userGesture": True},
                            session=self.session)
        if res.get("exceptionDetails"):
            det = res["exceptionDetails"]
            raise BrowserError(str((det.get("exception") or {}).get("description") or det.get("text") or "JS error"))
        return (res.get("result") or {}).get("value")

    def navigate(self, url: str, *, timeout: float | None = None) -> None:
        assert self.cdp is not None
        self.cdp.send("Page.navigate", {"url": url}, session=self.session, timeout=timeout or self.timeout)
        deadline = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < deadline:
            try:
                state = self.evaluate("document.readyState")
            except BrowserError:
                state = None
            if state in ("interactive", "complete"):
                return
            time.sleep(0.05)
        raise BrowserError(f"page did not finish loading: {url}")

    def set_document_content(self, html_text: str, timeout: float | None = None) -> None:
        """Replace the page's document with ``html`` without any network access.

        Chrome's network service crashes on http:// navigation in the training container (no /dev/shm, no
        dbus), and the episode has no internet anyway: the offline page is rendered here and handed to the
        renderer through CDP, which keeps real HTML/CSS/JS, clicks, forms and screenshots working.
        """
        assert self.cdp is not None
        tree = self.cdp.send("Page.getFrameTree", session=self.session)
        frame = ((tree.get("frameTree") or {}).get("frame") or {}).get("id")
        if not frame:
            raise BrowserError("no frame to set content on")
        self.cdp.send("Page.setDocumentContent", {"frameId": frame, "html": html_text},
                      session=self.session, timeout=timeout or self.timeout)
        self.wait_ready(timeout=timeout)

    def wait_ready(self, timeout: float | None = None) -> None:
        deadline = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < deadline:
            try:
                state = self.evaluate("document.readyState")
            except BrowserError:
                state = None
            if state in ("interactive", "complete"):
                return
            time.sleep(0.05)

    def wait_url_change(self, before: str, timeout: float | None = None) -> str:
        """Wait until the URL differs from ``before`` (a form submit or a link click navigated)."""
        deadline = time.monotonic() + (timeout or self.timeout)
        while time.monotonic() < deadline:
            try:
                now = self.url()
            except BrowserError:
                now = before
            if now != before:
                self.wait_ready(timeout=timeout)
                return now
            time.sleep(0.05)
        return before

    def title(self) -> str:
        return str(self.evaluate("document.title") or "")

    def url(self) -> str:
        return str(self.evaluate("location.href") or "")

    def text(self, limit: int = 6000) -> str:
        body = str(self.evaluate("document.body ? document.body.innerText : ''") or "")
        return body[:limit]

    def html(self, limit: int = 20000) -> str:
        return str(self.evaluate("document.documentElement.outerHTML") or "")[:limit]

    def click(self, selector: str) -> None:
        sel = selector.replace("\\", "\\\\").replace("'", "\\'")
        ok = self.evaluate(f"""(() => {{ const e = document.querySelector('{sel}');
            if (!e) return 'missing'; e.click(); return 'ok'; }})()""")
        if ok == "missing":
            raise BrowserError(f"no element matches {selector!r}")

    def type(self, selector: str, text: str, *, submit: bool = False) -> None:
        sel = selector.replace("\\", "\\\\").replace("'", "\\'")
        val = text.replace("\\", "\\\\").replace("'", "\\'").replace("\n", "\\n")
        ok = self.evaluate(f"""(() => {{ const e = document.querySelector('{sel}');
            if (!e) return 'missing'; e.focus(); e.value = '{val}';
            e.dispatchEvent(new Event('input', {{bubbles: true}}));
            e.dispatchEvent(new Event('change', {{bubbles: true}}));
            {'e.form && e.form.requestSubmit ? e.form.requestSubmit() : null;' if submit else ''}
            return 'ok'; }})()""")
        if ok == "missing":
            raise BrowserError(f"no element matches {selector!r}")

    def links(self, limit: int = 40) -> list[dict]:
        out = self.evaluate(f"""Array.from(document.querySelectorAll('a[data-oellm-href], a[href]'))
            .slice(0, {int(limit)})
            .map(a => ({{text: (a.innerText || '').trim().slice(0, 120),
                        href: a.getAttribute('data-oellm-href') || a.getAttribute('href') || ''}}))""")
        return list(out or [])

    def screenshot(self, path: str) -> str:
        assert self.cdp is not None
        res = self.cdp.send("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False},
                            session=self.session, timeout=self.timeout)
        data = res.get("data") or ""
        if not data:
            raise BrowserError("screenshot returned no data")
        raw = base64.b64decode(data)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(raw)
        return f"{len(raw)} bytes -> {path}"

    def close(self) -> None:
        try:
            if self.cdp is not None:
                try:
                    self.cdp.send("Browser.close", timeout=3)
                except BrowserError:
                    pass
                self.cdp.close()
        finally:
            self.cdp = None
            if self.proc is not None and self.proc.poll() is None:
                try:
                    os.killpg(os.getpgid(self.proc.pid), 15)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                try:
                    self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(os.getpgid(self.proc.pid), 9)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
            self.proc = None
            if self.profile:
                shutil.rmtree(self.profile, ignore_errors=True)
                self.profile = None

    def __enter__(self) -> "Browser":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.close()
