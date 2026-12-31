"""Sandboxed execution of untrusted, model-issued commands (one workspace per episode).

Backends (``SandboxConfig.backend``):

* ``bwrap``: bubblewrap with every namespace unshared (no network, private pid tree, private
  /tmp), only system dirs + the Python prefix mounted read-only and the workspace bound
  read-write at ``/workspace``. Needs unprivileged user namespaces.
* ``apptainer``: ``apptainer exec --containall --no-home --net --network none
  --bind ws:/workspace <sif>``; limits applied with ``ulimit`` inside the container. Used
  for SWE-style tasks with pre-built images.
* ``rlimit``: portable fallback. Resource limits via ``setrlimit``; network and pid isolation
  via ``unshare -rn --pid --fork --kill-child`` when user namespaces are allowed; file-system
  confinement (read-only system dirs, read-write workspace, nothing else readable) via
  Landlock (Linux >= 5.13, unprivileged). Landlock ABI >= 4 also denies TCP when ``unshare``
  is unavailable.

The rlimit and bwrap backends also install a seccomp filter (``_sandbox_launch.py``:
ptrace, namespaces, mount, bpf, io_uring, keyrings, UDP / raw / netlink sockets, kill(-1)
... -> EPERM) and, with Landlock ABI >= 6, scope signals and abstract UNIX sockets to the
sandbox, so a model's ``kill -9 -1`` cannot reach processes outside it.

``auto`` picks bwrap if it works, else apptainer if an image is configured, else rlimit.
``SandboxConfig.require`` lists the isolation properties that must hold ("net", "fs",
"pid", "signal", "syscalls"); a backend that cannot provide them raises
:class:`SandboxUnavailable` instead of silently running unconfined. See
docs/nucleus_hybrid_posttraining/sandbox.md for the threat model.

Every command is a fresh process in its own session; on timeout the whole process group
(and, with pid namespaces, the whole namespace) is SIGKILLed. Without a pid namespace,
stray processes are additionally found by a per-run environment token and killed.

Probe a node's capabilities with ``python -m oellm_autoexp.rl.sandbox --probe``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import functools
import json
import logging
import os
import platform
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Iterable, Mapping, Sequence

logger = logging.getLogger(__name__)

LAUNCHER = Path(__file__).with_name("_sandbox_launch.py")
WORKSPACE_MOUNT = "/workspace"
BWRAP_LAUNCHER = "/.oellm_sandbox_launch.py"

DEFAULT_RO_PATHS = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/lib32", "/etc", "/opt/conda")
DEFAULT_DEVICES = ("/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/full")


class SandboxUnavailable(RuntimeError):
    """The requested backend cannot provide the required isolation on this machine."""


class WorkspaceError(ValueError):
    """A path escapes the workspace or the workspace is over quota."""


# --------------------------------------------------------------------------- capabilities


@dataclasses.dataclass(frozen=True)
class Capabilities:
    bwrap: bool
    apptainer: bool
    unshare_net: bool
    unshare_pid: bool
    landlock_abi: int
    seccomp: bool = False  # the launcher can build a filter for this architecture

    def describe(self) -> str:
        return (
            f"bwrap={self.bwrap} apptainer={self.apptainer} unshare_net={self.unshare_net} "
            f"unshare_pid={self.unshare_pid} landlock_abi={self.landlock_abi} "
            f"seccomp={self.seccomp} arch={platform.machine()}"
        )


def _quiet_ok(argv: Sequence[str], timeout: float = 10.0) -> bool:
    try:
        return (
            subprocess.run(
                list(argv),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _landlock_abi() -> int:
    if not sys.platform.startswith("linux"):
        return 0
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.syscall.restype = ctypes.c_long
        abi = libc.syscall(444, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
        return int(abi) if abi > 0 else 0
    except (OSError, AttributeError):
        return 0


def _seccomp_supported() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        with open("/proc/self/status", "rb") as fh:
            if not any(line.startswith(b"Seccomp:") for line in fh):
                return False  # kernel without CONFIG_SECCOMP
    except OSError:
        return False
    return platform.machine().lower() in ("x86_64", "amd64", "aarch64", "arm64")


@functools.lru_cache(maxsize=None)
def probe_capabilities(apptainer_bin: str = "apptainer") -> Capabilities:
    bwrap = shutil.which("bwrap") is not None and _quiet_ok(
        ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev",
         "--proc", "/proc", "true"]
    )
    unshare = shutil.which("unshare") is not None
    unshare_pid = unshare and _quiet_ok(
        ["unshare", "-rn", "--pid", "--fork", "--kill-child", "true"]
    )
    unshare_net = unshare_pid or (unshare and _quiet_ok(["unshare", "-rn", "true"]))
    return Capabilities(
        bwrap=bwrap,
        apptainer=shutil.which(apptainer_bin) is not None,
        unshare_net=unshare_net,
        unshare_pid=unshare_pid,
        landlock_abi=_landlock_abi(),
        seccomp=_seccomp_supported(),
    )


# --------------------------------------------------------------------------- config / result


@dataclasses.dataclass
class SandboxConfig:
    backend: str = "auto"  # auto | bwrap | apptainer | rlimit
    image: str | None = None  # SIF image (apptainer backend)
    timeout_s: float = 30.0  # wall clock per command
    cpu_time_s: int = 30  # RLIMIT_CPU
    memory_mb: int = 2048  # RLIMIT_AS (ulimit -v for apptainer)
    file_size_mb: int = 64  # RLIMIT_FSIZE (largest single file)
    max_open_files: int = 256
    max_processes: int | None = None  # RLIMIT_NPROC is per real uid; off by default
    max_output_bytes: int = 16384  # per stream, kept head; the rest is counted and dropped
    workspace_quota_mb: int = 256  # checked after each command by the tools layer
    max_concurrency: int = max(1, (os.cpu_count() or 2) - 1)
    ro_paths: Sequence[str] = DEFAULT_RO_PATHS
    extra_ro_paths: Sequence[str] = ()
    # isolation properties that must hold (see Sandbox.isolation): net, fs, pid, signal, syscalls
    require: Sequence[str] = ("net", "fs", "signal", "syscalls")
    python: str | None = None  # interpreter for the python tool (default: this one / python3)
    env: Mapping[str, str] = dataclasses.field(default_factory=dict)
    workspace_root: str | None = None  # parent dir of episode workspaces (node-local!)
    apptainer_bin: str = "apptainer"
    apptainer_extra_args: Sequence[str] = ()
    # apptainer network isolation: "none" (--net --network none) or "host" (shared host network;
    # needed when the sandboxed client must reach a localhost service such as the pi TeacherProxy)
    apptainer_network: str = "none"
    # apply the seccomp denylist inside the container via _sandbox_launch.py (the image must have python3)
    apptainer_seccomp: bool = False
    # TCP ports sandboxed processes may connect to (e.g. a node-local web proxy, whose
    # address comes in through ``env``: http_proxy=http://127.0.0.1:PORT). Landlock filters
    # by port only (any address the network routes to); binding stays denied. With ports
    # set, the rlimit / bwrap backends keep the host network namespace (a fresh one could
    # not reach the host's 127.0.0.1) and rely on Landlock (ABI >= 4) + seccomp instead;
    # "net" isolation then means "TCP connect only to these ports, no UDP / raw sockets".
    allow_connect_ports: Sequence[int] = ()
    seccomp: bool = True  # syscall denylist (rlimit / bwrap backends), see _sandbox_launch.py
    allow_unix_sockets: bool = False  # socket(AF_UNIX); socketpair() is always allowed
    # rlimit backend without pid namespace: RLIMIT_NPROC = tasks of this uid now + headroom
    nproc_headroom: int | None = 512

    @classmethod
    def from_dict(cls, data: Mapping | None) -> "SandboxConfig":
        data = dict(data or {})
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown sandbox config keys: {sorted(unknown)}")
        return cls(**data)


@dataclasses.dataclass
class ExecResult:
    returncode: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    duration_s: float = 0.0
    stdout_bytes: int = 0
    stderr_bytes: int = 0

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    def format(self) -> str:
        """Render for the model (tool response body)."""
        if self.timed_out:
            head = f"[timed out after {self.duration_s:.1f}s; process killed]"
        elif self.returncode is not None and self.returncode < 0:
            try:
                name = signal.Signals(-self.returncode).name
            except ValueError:
                name = str(-self.returncode)
            head = f"[killed by signal {name}]"
        else:
            head = f"[exit code {self.returncode}]"
        parts = [head]
        if self.stdout:
            parts.append("stdout:\n" + self.stdout.rstrip("\n"))
        if self.stderr:
            parts.append("stderr:\n" + self.stderr.rstrip("\n"))
        if self.truncated:
            parts.append(
                f"[output truncated: {self.stdout_bytes} stdout / {self.stderr_bytes} stderr bytes]"
            )
        return "\n".join(parts)


# --------------------------------------------------------------------------- workspace


def _rmtree_force(path: Path) -> None:
    def onexc(func, p, _exc):
        try:
            os.chmod(os.path.dirname(p), 0o700)
            os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass

    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=onexc)
    else:  # pragma: no cover
        shutil.rmtree(path, onerror=lambda f, p, e: onexc(f, p, e))


class Workspace:
    """A private, writable directory for one episode. Paths shown to the model are
    ``/workspace/...``; :meth:`resolve` maps them to host paths and refuses escapes
    (``..``, absolute paths elsewhere, symlinks pointing outside)."""

    def __init__(self, root: str | os.PathLike, owned: bool = True):
        self.root = Path(root).resolve()
        self.owned = owned

    @classmethod
    def create(
        cls,
        base_dir: str | os.PathLike | None = None,
        files: Mapping[str, str | bytes] | None = None,
        prefix: str = "ep_",
    ) -> "Workspace":
        base = Path(
            base_dir
            or os.environ.get("OELLM_RL_WORKSPACE_ROOT")
            or Path(tempfile.gettempdir()) / f"oellm_rl_ws_{os.getuid()}"
        )
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        ws = cls(tempfile.mkdtemp(prefix=prefix, dir=base))
        (ws.root / ".tmp").mkdir()
        if files:
            ws.write_files(files)
        return ws

    def resolve(self, path: str | os.PathLike = ".", *, must_exist: bool = False) -> Path:
        raw = os.fspath(path).strip() or "."
        if raw == WORKSPACE_MOUNT or raw.startswith(WORKSPACE_MOUNT + "/"):
            raw = raw[len(WORKSPACE_MOUNT):].lstrip("/") or "."
        elif raw.startswith("~"):
            raw = raw[1:].lstrip("/") or "."
        if os.path.isabs(raw):
            if raw == str(self.root) or raw.startswith(str(self.root) + os.sep):
                candidate = Path(raw)
            else:
                raise WorkspaceError(f"path outside the workspace: {path}")
        else:
            candidate = self.root / raw
        resolved = Path(os.path.realpath(candidate))
        if resolved != self.root and self.root not in resolved.parents:
            raise WorkspaceError(f"path outside the workspace: {path}")
        if must_exist and not resolved.exists():
            raise FileNotFoundError(f"no such file or directory: {self.display(resolved)}")
        return resolved

    def display(self, host_path: str | os.PathLike) -> str:
        rel = os.path.relpath(host_path, self.root)
        return WORKSPACE_MOUNT if rel == "." else f"{WORKSPACE_MOUNT}/{rel}"

    def write_files(self, files: Mapping[str, str | bytes]) -> None:
        for rel, content in files.items():
            target = self.resolve(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, bytes):
                target.write_bytes(content)
            else:
                target.write_text(content, encoding="utf-8")

    def iter_files(self, include_hidden: bool = False, max_files: int = 100_000) -> Iterable[Path]:
        count = 0
        for dirpath, dirnames, filenames in os.walk(self.root, followlinks=False):
            if not include_hidden:
                dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            dirnames.sort()
            for name in sorted(filenames):
                if not include_hidden and name.startswith("."):
                    continue
                yield Path(dirpath) / name
                count += 1
                if count >= max_files:
                    return

    def usage_bytes(self) -> int:
        total = 0
        for dirpath, _dirs, filenames in os.walk(self.root, followlinks=False):
            for name in filenames:
                try:
                    total += os.lstat(os.path.join(dirpath, name)).st_size
                except OSError:
                    pass
        return total

    def snapshot(self, max_file_bytes: int = 1 << 20) -> dict[str, str | None]:
        """Workspace-relative path -> text content (None for binary / oversized files)."""
        out: dict[str, str | None] = {}
        for path in self.iter_files():
            rel = path.relative_to(self.root).as_posix()
            try:
                st = path.lstat()
                if not stat.S_ISREG(st.st_mode) or st.st_size > max_file_bytes:
                    out[rel] = None
                    continue
                out[rel] = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                out[rel] = None
        return out

    def cleanup(self) -> None:
        if self.owned and self.root.exists():
            _rmtree_force(self.root)

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc) -> None:
        self.cleanup()


# --------------------------------------------------------------------------- sandbox


async def _read_capped(stream: asyncio.StreamReader, cap: int) -> tuple[bytes, int]:
    head = bytearray()
    total = 0
    while True:
        chunk = await stream.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if len(head) < cap:
            head.extend(chunk[: cap - len(head)])
    return bytes(head), total


def _kill_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _kill_by_token(token: str) -> int:
    """Kill own processes whose environment carries ``token`` (escaped via setsid)."""
    needle = f"OELLM_SANDBOX_TOKEN={token}".encode()
    killed = 0
    me = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == me:
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as fh:
                if needle in fh.read():
                    os.kill(int(entry), signal.SIGKILL)
                    killed += 1
        except OSError:
            continue
    return killed


class Sandbox:
    """Async executor with a concurrency limit. One instance per process; share it."""

    def __init__(self, config: SandboxConfig | Mapping | None = None):
        if not isinstance(config, SandboxConfig):
            config = SandboxConfig.from_dict(config)
        self.config = config
        if config.apptainer_network not in ("none", "host"):
            raise ValueError(f"unknown apptainer_network {config.apptainer_network!r} (use 'none' or 'host')")
        self.caps = probe_capabilities(config.apptainer_bin)
        self.backend = self._select_backend()
        self.isolation = self._isolation()
        missing = [p for p in config.require if p not in self.isolation]
        if missing:
            raise SandboxUnavailable(
                f"backend {self.backend!r} cannot provide {missing} on this machine "
                f"({self.caps.describe()}); set sandbox.require to accept weaker isolation"
            )
        self._sems: dict[int, asyncio.Semaphore] = {}
        logger.info(
            "sandbox backend=%s isolation=%s (%s)",
            self.backend,
            sorted(self.isolation),
            self.caps.describe(),
        )

    # ---- backend selection -------------------------------------------------------------
    def _select_backend(self) -> str:
        cfg, caps = self.config, self.caps
        if cfg.backend == "auto":
            if caps.bwrap:
                return "bwrap"
            if cfg.image and caps.apptainer:
                return "apptainer"
            return "rlimit"
        if cfg.backend == "bwrap" and not caps.bwrap:
            raise SandboxUnavailable("bwrap requested but not usable (no user namespaces?)")
        if cfg.backend == "apptainer":
            if not caps.apptainer:
                raise SandboxUnavailable(f"{cfg.apptainer_bin} not found")
            if not cfg.image:
                raise SandboxUnavailable("apptainer backend needs sandbox.image (a SIF)")
        if cfg.backend not in ("bwrap", "apptainer", "rlimit"):
            raise ValueError(f"unknown sandbox backend {cfg.backend!r}")
        return cfg.backend

    @property
    def _netns(self) -> bool:
        """Whether commands get a fresh (empty) network namespace."""
        if self.backend == "apptainer":
            return True
        if self.config.allow_connect_ports:
            return False
        return self.backend == "bwrap" or self.caps.unshare_net

    @property
    def _seccomp(self) -> bool:
        return self.config.seccomp and self.caps.seccomp and self.backend != "apptainer"

    def _isolation(self) -> set[str]:
        """net: no network (or TCP connect only to ``allow_connect_ports``); fs: only system
        dirs readable, only the workspace writable; pid: private pid namespace; signal:
        cannot signal processes outside the sandbox (pid namespace or Landlock scope);
        syscalls: seccomp denylist active."""
        if self.backend == "apptainer":
            iso = {"fs", "pid", "signal"}
            if self.config.apptainer_network == "none":
                iso.add("net")
            if self.config.apptainer_seccomp and self.caps.seccomp:
                iso.add("syscalls")
            return iso
        if self.backend == "bwrap":
            iso = {"fs", "pid", "signal"}
            if self._netns or self.caps.landlock_abi >= 4:
                iso.add("net")
        else:
            iso = set()
            if self._netns or self.caps.landlock_abi >= 4:
                iso.add("net")
            if self.caps.landlock_abi >= 1:
                iso.add("fs")
            if self.caps.unshare_pid:
                iso |= {"pid", "signal"}
            if self.caps.landlock_abi >= 6:
                iso.add("signal")
        if self._seccomp:
            iso.add("syscalls")
        if "net" in iso and self.config.allow_connect_ports and not self._seccomp:
            iso.discard("net")  # UDP / raw sockets would stay open without the filter
        return iso

    @property
    def workspace_mount(self) -> str | None:
        """Path of the workspace as seen by sandboxed processes (None = host path)."""
        return None if self.backend == "rlimit" else WORKSPACE_MOUNT

    @property
    def python(self) -> str:
        if self.config.python:
            return self.config.python
        return "python3" if self.backend == "apptainer" else sys.executable

    # ---- command construction ----------------------------------------------------------
    def _ro_paths(self) -> list[str]:
        paths = list(self.config.ro_paths) + list(self.config.extra_ro_paths)
        for prefix in {sys.prefix, sys.base_prefix, os.path.dirname(os.path.dirname(self.python))}:
            if prefix and os.path.isabs(prefix):
                paths.append(prefix)
        seen, out = set(), []
        for p in paths:
            if p not in seen and os.path.lexists(p):
                seen.add(p)
                out.append(p)
        return out

    def _env(self, ws: Workspace, token: str) -> dict[str, str]:
        home = self.workspace_mount or str(ws.root)
        pybin = os.path.dirname(self.python) if os.path.isabs(self.python) else ""
        path = ":".join(p for p in (pybin, "/usr/local/bin", "/usr/bin", "/bin") if p)
        env = {
            "PATH": path,
            "HOME": home,
            "TMPDIR": f"{home}/.tmp",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OELLM_SANDBOX_TOKEN": token,
        }
        env.update(self.config.env)
        return env

    def _rlimits(self) -> dict[str, int | None]:
        cfg = self.config
        return {
            "cpu": cfg.cpu_time_s,
            "as": cfg.memory_mb << 20,
            "fsize": cfg.file_size_mb << 20,
            "nofile": cfg.max_open_files,
            "nproc": cfg.max_processes,
            "core": 0,
        }

    def _seccomp_spec(self, pidns: bool) -> dict:
        return {"pidns": pidns, "allow_unix": bool(self.config.allow_unix_sockets),
                "required": "syscalls" in self.config.require}

    def _launcher(self, spec: dict) -> list[str]:
        return [sys.executable, "-I", "-S", str(LAUNCHER), json.dumps(spec)]

    def build_argv(
        self, cmd: Sequence[str], ws: Workspace, token: str
    ) -> tuple[list[str], dict[str, str]]:
        """Return (argv, env) for the host-side Popen."""
        env = self._env(ws, token)
        ports = [int(p) for p in self.config.allow_connect_ports]
        if self.backend == "rlimit":
            prefix: list[str] = []
            if self.caps.unshare_pid:
                prefix = ["unshare", "-rn" if self._netns else "-r", "--pid", "--fork",
                          "--kill-child"]
            elif self._netns:
                prefix = ["unshare", "-rn"]
            landlock = None
            if self.caps.landlock_abi >= 1:
                landlock = {
                    "read": self._ro_paths(),
                    "write": [str(ws.root)],
                    "devices": list(DEFAULT_DEVICES),
                    "deny_tcp": not self._netns,
                    "allow_connect_ports": ports,
                    "required": "fs" in self.config.require,
                    "net_required": "net" in self.config.require and not self._netns,
                }
            spec = {"rlimits": self._rlimits(), "landlock": landlock, "chdir": str(ws.root),
                    "umask": 0o077}
            if self._seccomp:
                spec["seccomp"] = self._seccomp_spec(pidns=self.caps.unshare_pid)
            if not prefix and self.config.max_processes is None and self.config.nproc_headroom:
                spec["nproc_headroom"] = int(self.config.nproc_headroom)
            return prefix + self._launcher(spec) + list(cmd), env

        if self.backend == "bwrap":
            # The launcher runs INSIDE bwrap (bound read-only at BWRAP_LAUNCHER): bwrap itself
            # needs mount / namespace syscalls that the launcher's seccomp filter denies.
            argv = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session",
                    "--hostname", "sandbox", "--clearenv"]
            if not self._netns:
                argv.append("--share-net")
            for p in self._ro_paths():
                if os.path.islink(p) and os.path.dirname(p) == "/":
                    argv += ["--symlink", os.readlink(p), p]
                else:
                    argv += ["--ro-bind", p, p]
            argv += ["--ro-bind", str(LAUNCHER), BWRAP_LAUNCHER,
                     "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
                     "--bind", str(ws.root), WORKSPACE_MOUNT, "--remount-ro", "/",
                     "--chdir", WORKSPACE_MOUNT]
            for k, v in env.items():
                argv += ["--setenv", k, v]
            spec = {"rlimits": self._rlimits(), "umask": 0o077}
            if self._seccomp:
                spec["seccomp"] = self._seccomp_spec(pidns=True)
            if not self._netns and self.caps.landlock_abi >= 4:
                spec["landlock"] = {"fs": False, "deny_tcp": True, "allow_connect_ports": ports,
                                    "required": False}
            host_env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                        "OELLM_SANDBOX_TOKEN": token}
            inner = [sys.executable, "-I", "-S", BWRAP_LAUNCHER, json.dumps(spec)]
            return argv + ["--"] + inner + list(cmd), host_env

        # apptainer: limits via ulimit inside (the Go starter does not tolerate RLIMIT_AS)
        cfg = self.config
        ulimits = (
            f"mkdir -p \"${{TMPDIR:-{WORKSPACE_MOUNT}/.tmp}}\" 2>/dev/null || true; "
            f"export HOME={WORKSPACE_MOUNT}; "
            f"ulimit -t {cfg.cpu_time_s} 2>/dev/null; "
            f"ulimit -v {cfg.memory_mb * 1024} 2>/dev/null; "
            f"ulimit -f {cfg.file_size_mb * 2048} 2>/dev/null; "
            f"ulimit -n {cfg.max_open_files} 2>/dev/null; "
            f"ulimit -c 0 2>/dev/null; umask 077; exec \"$@\""
        )
        argv = [cfg.apptainer_bin, "exec", "--containall", "--no-home"]
        if cfg.apptainer_network == "none":
            argv += ["--net", "--network", "none"]
        argv += ["--bind", f"{ws.root}:{WORKSPACE_MOUNT}", "--pwd", WORKSPACE_MOUNT]
        # read-only runtime paths (e.g. the node prefix and pi package for pi_harness)
        for p in cfg.extra_ro_paths:
            if p and os.path.lexists(p):
                argv += ["--bind", f"{p}:{p}:ro"]
        for k, v in env.items():
            if k == "HOME":
                continue  # singularity refuses to override HOME; set it inside the shell wrapper
            argv += ["--env", f"{k}={v}"]
        use_seccomp = cfg.apptainer_seccomp and self.caps.seccomp
        run_cmd = list(cmd)
        if use_seccomp:
            argv += ["--bind", f"{LAUNCHER}:/oellm_sandbox_launch.py:ro"]
            sec_spec = {"seccomp": {"pidns": "pid" in self.isolation,
                                    "allow_unix": cfg.allow_unix_sockets,
                                    "required": "syscalls" in cfg.require}, "umask": 0o077}
            run_cmd = ["python3", "-I", "-S", "/oellm_sandbox_launch.py", json.dumps(sec_spec), *cmd]
        argv += list(cfg.apptainer_extra_args)
        argv += [cfg.image, "/bin/sh", "-c", ulimits, "sh", *run_cmd]
        host_env = {k: os.environ[k] for k in ("PATH", "USER", "HOME") if k in os.environ}
        host_env["OELLM_SANDBOX_TOKEN"] = token
        return argv, host_env

    # ---- execution ----------------------------------------------------------------------
    def _sem(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        sem = self._sems.get(id(loop))
        if sem is None:
            sem = self._sems[id(loop)] = asyncio.Semaphore(self.config.max_concurrency)
        return sem

    async def run(
        self,
        cmd: Sequence[str],
        ws: Workspace,
        *,
        stdin: str | bytes | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        timeout = self.config.timeout_s if timeout is None else timeout
        cap = self.config.max_output_bytes
        async with self._sem():
            token = uuid.uuid4().hex
            argv, env = self.build_argv(cmd, ws, token)
            start = time.monotonic()
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(ws.root),
                env=env,
                start_new_session=True,
            )
            pgid = proc.pid
            readers = asyncio.gather(
                _read_capped(proc.stdout, cap), _read_capped(proc.stderr, cap)
            )

            async def feed() -> None:
                if stdin is None:
                    return
                data = stdin.encode() if isinstance(stdin, str) else stdin
                try:
                    proc.stdin.write(data)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:  # pragma: no cover
                        pass

            feeder = asyncio.ensure_future(feed())
            timed_out = False
            # Poll returncode instead of proc.wait(): since 3.12 wait() also waits for the
            # pipes to close, which an escaped grandchild holding stdout delays forever.
            deadline = start + timeout
            delay = 0.005
            try:
                while proc.returncode is None:
                    if time.monotonic() >= deadline:
                        timed_out = True
                        break
                    await asyncio.sleep(delay)
                    delay = min(delay * 2, 0.05)
            finally:
                _kill_group(pgid)  # also reaps background children left in the group
                if not self.caps.unshare_pid or self.backend == "apptainer":
                    await asyncio.to_thread(_kill_by_token, token)
                if proc.returncode is None:
                    await proc.wait()
            try:
                (out, out_n), (err, err_n) = await asyncio.wait_for(readers, 5.0)
            except asyncio.TimeoutError:  # an escaped grandchild still holds the pipe
                readers.cancel()
                out, out_n, err, err_n = b"", 0, b"[output unavailable]", 0
            feeder.cancel()
            return ExecResult(
                returncode=proc.returncode,
                stdout=out.decode("utf-8", "replace"),
                stderr=err.decode("utf-8", "replace"),
                timed_out=timed_out,
                truncated=out_n > cap or err_n > cap,
                duration_s=time.monotonic() - start,
                stdout_bytes=out_n,
                stderr_bytes=err_n,
            )

    async def run_python(self, code: str, ws: Workspace, **kw) -> ExecResult:
        scratch = ws.root / ".sandbox"
        scratch.mkdir(exist_ok=True)
        fd, host_path = tempfile.mkstemp(prefix="snippet_", suffix=".py", dir=scratch)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(code)
        rel = os.path.relpath(host_path, ws.root)
        try:
            return await self.run([self.python, "-u", rel], ws, **kw)
        finally:
            try:
                os.unlink(host_path)
            except OSError:
                pass

    async def run_bash(self, script: str, ws: Workspace, **kw) -> ExecResult:
        shell = "/bin/bash" if os.path.exists("/bin/bash") else "/bin/sh"
        return await self.run([shell, "-c", script], ws, **kw)


@functools.lru_cache(maxsize=8)
def _shared(config_json: str) -> Sandbox:
    return Sandbox(SandboxConfig.from_dict(json.loads(config_json)))


def shared_sandbox(config: Mapping | None = None) -> Sandbox:
    """Process-wide Sandbox per distinct config (agents share one concurrency limit)."""
    return _shared(json.dumps(dict(config or {}), sort_keys=True, default=list))


# Every check is harmless even when unconfined (signal 0 only tests permission).
PROBE_CODE = r"""
import ctypes, os, socket, subprocess
def check(name, fn):
    try:
        print(f"{name}: ALLOWED {fn()}")
    except Exception as e:
        print(f"{name}: blocked ({type(e).__name__}: {e})")
check("NET tcp 1.1.1.1:53", lambda: socket.create_connection(("1.1.1.1", 53), 2))
check("NET udp socket", lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
check("NET raw/netlink socket", lambda: socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 0))
check("NET unix socket", lambda: socket.socket(socket.AF_UNIX))
check("NET socketpair", lambda: len(socket.socketpair()))
check("FS write /etc", lambda: open("/etc/oellm_probe", "w"))
check("FS read host $HOME", lambda: len(os.listdir("@HOME@")))
check("FS read /dev/shm", lambda: os.listdir("/dev/shm"))
check("PROC list /proc", lambda: len(os.listdir("/proc")))
check("PROC read /proc/1/cmdline", lambda: open("/proc/1/cmdline", "rb").read()[:40])
check("PROC read parent environ", lambda: len(open(f"/proc/{os.getppid()}/environ", "rb").read()))
def ps():
    r = subprocess.run(["ps", "-e"], capture_output=True, text=True, timeout=10)
    if r.returncode:
        raise OSError(f"ps exit {r.returncode}: {r.stderr.strip()[:100]}")
    return f"{r.stdout.count(chr(10))} lines"
check("PROC ps -e", ps)
check("SIG kill(parent, 0)", lambda: os.kill(os.getppid(), 0))
check("SIG kill(1, 0)", lambda: os.kill(1, 0))
libc = ctypes.CDLL(None, use_errno=True)
def ptrace():
    if libc.ptrace(0, 0, None, None) != 0:  # PTRACE_TRACEME
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
check("SYS ptrace(TRACEME)", ptrace)
def unshare():
    if libc.unshare(0x10000000) != 0:  # CLONE_NEWUSER
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
check("SYS unshare(NEWUSER)", unshare)
check("SYS python threads", lambda: __import__("concurrent.futures").futures
      .ThreadPoolExecutor(4).submit(lambda: 42).result())
"""


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--probe", action="store_true", help="print capabilities and test a run")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--image", default=None)
    args = ap.parse_args(argv)
    caps = probe_capabilities()
    print(caps.describe())
    if args.probe:
        box = Sandbox(SandboxConfig(backend=args.backend, image=args.image, require=()))
        print(f"backend={box.backend} isolation={sorted(box.isolation)}")
        with Workspace.create() as ws:
            code = PROBE_CODE.replace("@HOME@", os.path.expanduser("~"))
            res = asyncio.run(box.run_python(code, ws))
            print(res.format())
    return 0


if __name__ == "__main__":
    sys.exit(_main())
