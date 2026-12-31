"""Host-detail scrubbing for tool traces (tool_traces.md §5).

Tool outputs of a real sandbox show the machine they ran on: the bwrap / rlimit backends mount the Python prefix at
its host path (``find /`` lists ``/home/<user>/.miniconda3/...``), ``ls -l`` / ``id`` / ``whoami`` print the host
user and group, the rlimit backend shows host workspace paths and the hostname. The training data must contain none
of it. ``Scrubber.for_host()`` builds the rewrite map for THIS process:

* paths (longest first): the episode workspace roots given by the generator -> their fixed paths
  (``/workspace``, ``/home/user/project``), the Python prefixes -> ``/opt/conda``, the node prefix -> ``/usr/local``,
  ``$HOME`` -> ``/home/user``;
* names (whole words): the user name, the primary group name, extra names (``OELLM_SCRUB_NAMES``) -> ``user``;
  the hostname (full and short) -> ``sandbox``.

``leaks(text)`` is the hard check after scrubbing: the host user / home / hostname, cluster paths (``/gpfs/``,
``/e/scratch``, ``/p/project``), MN5 / JSC account and host names, Claude scratch dirs, ``miniconda3`` / ``.nvm``.
A conversation with a leak is dropped (``host_leak``) and export rejects it again.
"""

from __future__ import annotations

import getpass
import grp
import os
import pwd
import re
import shutil
import socket
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# never rewritten as "names" (would corrupt ordinary text); their presence is not a leak either
_COMMON = {"user", "users", "root", "staff", "wheel", "admin", "sudo", "adm", "docker", "nogroup", "nobody", "sandbox",
           "test", "dev", "data", "home", "project"}
DENY_STATIC = [r"/gpfs/", r"/e/scratch", r"/e/data1", r"/p/project", r"/p/scratch", r"/scratch/project_\d+", r"\beit\d{6}\b",
               r"\behpc\d{3}\b", r"\bcns\d{3}\b", r"\balogin\d\b", r"\bglogin\d\b", r"\bas\d\dr\d+b\d+\b",
               r"\.bsc\.es\b", r"\.fz-juelich\.de\b", r"/tmp/claude-\d+", r"miniconda3", r"/\.nvm/", r"\bkorbip\b",
               r"\bpoeppel\w*\b"]


def _real(p: str | None) -> list[str]:
    if not p:
        return []
    out = {str(p).rstrip("/")}
    try:
        out.add(str(Path(p).resolve()).rstrip("/"))
    except OSError:
        pass
    return [x for x in out if x and x != "/"]


class Scrubber:
    def __init__(self, paths: Mapping[str, str], names: Mapping[str, str], deny: Sequence[str]):
        self.paths = sorted(((a, b) for a, b in paths.items() if a), key=lambda ab: -len(ab[0]))
        self.names = {a: b for a, b in names.items() if a and a.lower() not in _COMMON}
        self._name_re = re.compile(r"(?<![\w.-])(" + "|".join(map(re.escape, sorted(self.names, key=len,
                                                                                   reverse=True))) + r")(?![\w-])") \
            if self.names else None
        self.deny = re.compile("|".join(f"(?:{d})" for d in deny), re.I) if deny else None

    @classmethod
    def for_host(cls, workspace_paths: Mapping[str, str] | None = None, extra_deny: Sequence[str] = (),
                 node: str | None = None) -> "Scrubber":
        paths: dict[str, str] = {}
        for host, canon in (workspace_paths or {}).items():
            for h in _real(host):
                paths[h] = canon
        prefixes = {sys.prefix, sys.base_prefix, os.path.dirname(os.path.dirname(os.path.realpath(sys.executable)))}
        for pre in prefixes:
            for h in _real(pre):
                paths.setdefault(h, "/opt/conda")
        node = node or os.environ.get("OELLM_PI_NODE") or shutil.which("node")
        if node:
            for h in _real(str(Path(node).resolve().parents[1])):
                paths.setdefault(h, "/usr/local")
        home = os.path.expanduser("~")
        for h in _real(home):
            paths.setdefault(h, "/home/user")
        names: dict[str, str] = {}
        try:
            names[getpass.getuser()] = "user"
            names[pwd.getpwuid(os.getuid()).pw_name] = "user"
            names[grp.getgrgid(os.getgid()).gr_name] = "user"
        except (KeyError, OSError):
            pass
        for n in filter(None, os.environ.get("OELLM_SCRUB_NAMES", "").split(",")):
            names[n] = "user"
        host = socket.gethostname()
        for h in {host, host.split(".")[0], socket.getfqdn()}:
            if h and h not in ("localhost", "localhost.localdomain"):
                names[h] = "sandbox"
        deny = list(DENY_STATIC) + list(extra_deny)
        deny += [re.escape(h) for h in _real(home)]
        deny += [r"(?<![\w.-])" + re.escape(n) + r"(?![\w-])" for n in names if n.lower() not in _COMMON]
        return cls(paths, names, deny)

    def text(self, s: str) -> str:
        for a, b in self.paths:
            if a in s:
                s = s.replace(a, b)
        if self._name_re is not None:
            s = self._name_re.sub(lambda m: self.names[m.group(1)], s)
        return s

    def conversation(self, conv: Iterable[Mapping[str, Any]]) -> list[dict]:
        return [{**m, "content": self.text(m.get("content") or "")} for m in conv]

    def leaks(self, conv_or_text: Any) -> list[str]:
        if self.deny is None:
            return []
        texts = [conv_or_text] if isinstance(conv_or_text, str) else [m.get("content") or "" for m in conv_or_text]
        found: list[str] = []
        for t in texts:
            for m in self.deny.finditer(t):
                if m.group(0) not in found:
                    found.append(m.group(0))
        return found


_DEFAULT: Scrubber | None = None


def default_scrubber() -> Scrubber:
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = Scrubber.for_host()
    return _DEFAULT


def scrub(conv: Sequence[Mapping[str, Any]], workspace_paths: Mapping[str, str] | None = None,
          scrubber: Scrubber | None = None) -> tuple[list[dict], list[str]]:
    """(scrubbed conversation, leaks left after scrubbing). Workspace paths of the episode go first."""
    base = scrubber or default_scrubber()
    if workspace_paths:
        extra = Scrubber({h: c for host, c in workspace_paths.items() for h in _real(host)}, {}, [])
        conv = extra.conversation(conv)
    conv = base.conversation(conv)
    return conv, base.leaks(conv)
