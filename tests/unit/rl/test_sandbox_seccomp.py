"""Seccomp filter + Landlock signal scope of the sandbox launcher.

Three layers:
* the syscall table against the kernel uapi headers (both architectures);
* the BPF program run through a small classic-BPF interpreter (decisions on x86_64 AND
  aarch64, so the JUPITER table is checked on an x86 machine);
* live runs on this machine (x86_64 / aarch64): ptrace, UDP, netlink, namespaces, io_uring,
  kill(-1), foreign process groups, signal scope (Landlock ABI >= 6, e.g. MN5), fork bombs.

Signal tests never risk the caller: the dangerous ``kill -9 -1`` is only sent after the same
permission check with signal 0 came back denied.
"""

import asyncio
import errno
import os
import platform
import re
import struct
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from oellm_autoexp.rl import _sandbox_launch as L
from oellm_autoexp.rl.sandbox import Sandbox, SandboxConfig, SandboxUnavailable, probe_capabilities

CAPS = probe_capabilities()
ARCH = platform.machine().lower()
EPERM = 0x00050000 | errno.EPERM


def run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- table vs headers


def _header_numbers(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"#define __NR_(\w+)\s+(\d+)\s*$", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


@pytest.mark.parametrize("idx,header", [
    (0, "/usr/include/x86_64-linux-gnu/asm/unistd_64.h"),
    (0, "/usr/include/asm/unistd_64.h"),
    (1, "/usr/include/asm-generic/unistd.h"),
])
def test_syscall_table_matches_headers(idx, header):
    if not os.path.exists(header):
        pytest.skip(f"{header} not installed")
    nums = _header_numbers(header)
    checked = 0
    for name, pair in L.SYSCALLS.items():
        if pair[idx] is None:
            assert name not in nums, name
            continue
        if name in nums:  # very old headers may lack the newest calls
            assert nums[name] == pair[idx], (name, nums[name], pair[idx])
            checked += 1
    assert checked >= 50


# --------------------------------------------------------------------------- BPF interpreter


def bpf_run(prog: bytes, arch: int, nr: int, args=(0, 0, 0, 0, 0, 0)) -> int:
    data = struct.pack("=iIQ6Q", nr, arch, 0, *[a & (2**64 - 1) for a in
                                                 (list(args) + [0] * 6)[:6]])
    ins = [struct.unpack_from("=HBBI", prog, 8 * i) for i in range(len(prog) // 8)]
    pc, acc = 0, 0
    while True:
        code, jt, jf, k = ins[pc]
        if code == L._LD_W_ABS:
            acc = struct.unpack_from("=I", data, k)[0]
        elif code == L._AND_K:
            acc &= k
        elif code == L._RET_K:
            return k
        elif code in (L._JEQ_K, L._JGE_K, L._JSET_K):
            cond = {L._JEQ_K: acc == k, L._JGE_K: acc >= k, L._JSET_K: bool(acc & k)}[code]
            pc += jt if cond else jf
        else:
            raise AssertionError(f"unknown opcode {code:#x}")
        pc += 1


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
def test_bpf_decisions(arch):
    idx, audit = L.ARCHES[arch]
    nr = {n: v[idx] for n, v in L.SYSCALLS.items()}
    prog = L.seccomp_program(arch, own_pgid=4242)
    assert len(prog) // 8 < 4096
    d = lambda name, *args: bpf_run(prog, audit, nr[name], args)  # noqa: E731
    allow = L._RET_ALLOW
    for name in L.DENIED:
        if nr[name] is not None:
            assert d(name) == EPERM, name
    # foreign architecture -> kill; x32 on x86_64 -> EPERM; ordinary syscalls allowed
    assert bpf_run(prog, 0x40000003, 1) == L._RET_KILL_PROCESS  # AUDIT_ARCH_I386
    other = L.AUDIT_ARCH_AARCH64 if arch == "x86_64" else L.AUDIT_ARCH_X86_64
    assert bpf_run(prog, other, nr["ptrace"]) == L._RET_KILL_PROCESS
    if arch == "x86_64":
        assert bpf_run(prog, audit, 0x40000000 + 101) == EPERM
    assert bpf_run(prog, audit, 0 if arch == "x86_64" else 63) == allow  # read
    # personality: query / PER_LINUX only
    assert d("personality", 0xFFFFFFFF) == allow and d("personality", 0) == allow
    assert d("personality", 0x0040000) == EPERM  # ADDR_NO_RANDOMIZE
    # kill: -1 never; own group / 0 / positive pids fine; foreign groups denied
    assert d("kill", -1, 9) == EPERM
    assert d("kill", 0xFFFFFFFF, 9) == EPERM
    assert d("kill", 0, 9) == allow and d("kill", 1234, 9) == allow
    assert d("kill", -4242, 9) == allow and d("kill", -4243, 9) == EPERM
    assert d("tkill", -1, 9) == EPERM and d("tgkill", -1, 5, 9) == EPERM
    assert d("tgkill", 10, 11, 9) == allow
    # without own_pgid (Landlock signal scope / pid namespace) other groups pass the filter
    prog2 = L.seccomp_program(arch)
    assert bpf_run(prog2, audit, nr["kill"], (-4243, 9)) == allow
    assert bpf_run(prog2, audit, nr["kill"], (-1, 9)) == EPERM
    # sockets
    SOCK_NONBLOCK_CLOEXEC = 0o4000 | 0o2000000
    assert d("socket", 2, 1, 0) == allow and d("socket", 10, 1 | SOCK_NONBLOCK_CLOEXEC, 6) == allow
    assert d("socket", 2, 2, 0) == EPERM  # UDP
    assert d("socket", 10, 2 | SOCK_NONBLOCK_CLOEXEC, 17) == EPERM
    assert d("socket", 2, 3, 1) == EPERM  # raw ICMP
    assert d("socket", 2, 1, 132) == EPERM and d("socket", 2, 1, 262) == EPERM  # SCTP, MPTCP
    assert d("socket", 16, 3, 0) == EPERM and d("socket", 17, 3, 0) == EPERM  # netlink, packet
    assert d("socket", 1, 1, 0) == EPERM  # AF_UNIX off by default
    assert bpf_run(L.seccomp_program(arch, allow_unix=True), audit, nr["socket"], (1, 1, 0)) \
        == allow
    # TCP fast open (implicit connect)
    assert d("sendto", 3, 0, 10, 0x20000000) == EPERM and d("sendto", 3, 0, 10, 0x40) == allow
    assert d("sendmsg", 3, 0, 0x20000000) == EPERM and d("sendmmsg", 3, 0, 1, 0x20000000) == EPERM
    # clone: threads / fork fine, namespaces not; clone3 -> ENOSYS
    assert d("clone", 0x3D0F00) == allow  # glibc pthread_create flags
    assert d("clone", 0x01200011) == allow  # fork()
    assert d("clone", 0x10000000 | 17) == EPERM
    assert d("clone3") == 0x00050000 | errno.ENOSYS


# --------------------------------------------------------------------------- live

pytestmark_live = pytest.mark.skipif(
    not CAPS.seccomp or ARCH not in L.ARCHES, reason=f"no seccomp support ({CAPS.describe()})")


def _box(**kw):
    kw.setdefault("timeout_s", 15)
    kw.setdefault("require", ("syscalls",))
    try:
        return Sandbox(SandboxConfig(**kw))
    except SandboxUnavailable as exc:
        pytest.skip(str(exc))


def _mn5_like(monkeypatch, landlock_abi=None):
    """Capabilities of an MN5 compute node: no user namespaces, Landlock only."""
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=False, unshare_net=False, unshare_pid=False,
                           landlock_abi=CAPS.landlock_abi if landlock_abi is None else landlock_abi,
                           seccomp=CAPS.seccomp)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)


def _backends():
    out = ["rlimit"]
    if CAPS.bwrap:
        out.append("bwrap")
    return out


SYSCALL_PROBE = r"""
import ctypes, os, socket, threading
libc = ctypes.CDLL(None, use_errno=True)
def res(rc):
    return "ok" if rc == 0 else errno_name(ctypes.get_errno())
def errno_name(e):
    import errno; return errno.errorcode.get(e, str(e))
def sock(*a):
    try:
        socket.socket(*a).close(); return "ok"
    except OSError as e:
        return errno_name(e.errno)
print("ptrace", res(libc.ptrace(0, 0, None, None)))
print("unshare", res(libc.unshare(0x10000000)))
print("udp", sock(socket.AF_INET, socket.SOCK_DGRAM))
print("udp6", sock(socket.AF_INET6, socket.SOCK_DGRAM))
print("raw", sock(socket.AF_INET, socket.SOCK_RAW, 1))
print("netlink", sock(socket.AF_NETLINK, socket.SOCK_RAW, 0))
print("tcp", sock(socket.AF_INET, socket.SOCK_STREAM))
print("socketpair", "ok" if len(socket.socketpair()) == 2 else "fail")
libc.syscall.restype = ctypes.c_long
print("io_uring", res(libc.syscall(425, 1, None)))
print("personality", res(0 if libc.personality(0x0040000) != -1 else -1))
out = []
t = threading.Thread(target=lambda: out.append(1)); t.start(); t.join()
print("threads", "ok" if out == [1] else "fail")
pid = os.fork()
if pid == 0:
    os._exit(7)
print("fork", "ok" if os.waitpid(pid, 0)[1] >> 8 == 7 else "fail")
"""


@pytestmark_live
@pytest.mark.parametrize("backend", _backends())
def test_live_syscall_denylist(backend, workspace):
    box = _box(backend=backend)
    assert "syscalls" in box.isolation
    res = run(box.run_python(SYSCALL_PROBE, workspace))
    assert res.returncode == 0, res.format()
    got = dict(line.split(" ", 1) for line in res.stdout.splitlines())
    assert got == {"ptrace": "EPERM", "unshare": "EPERM", "udp": "EPERM", "udp6": "EPERM",
                   "raw": "EPERM", "netlink": "EPERM", "tcp": "ok", "socketpair": "ok",
                   "io_uring": "EPERM", "personality": "EPERM", "threads": "ok",
                   "fork": "ok"}, res.format()


@pytestmark_live
def test_live_seccomp_off(workspace):
    box = _box(backend="rlimit", seccomp=False, require=())
    assert "syscalls" not in box.isolation
    res = run(box.run_python(SYSCALL_PROBE, workspace))
    assert "udp ok" in res.stdout and "netlink ok" in res.stdout, res.format()


@pytestmark_live
def test_live_unix_sockets_switch(workspace):
    code = "import socket\ntry:\n socket.socket(socket.AF_UNIX); print('unix ok')\n" \
           "except OSError as e: print('unix', e.errno)\n"
    assert "unix 1" in run(_box(backend="rlimit").run_python(code, workspace)).stdout
    assert "unix ok" in run(_box(backend="rlimit", allow_unix_sockets=True)
                            .run_python(code, workspace)).stdout


SIBLING = r"""
import signal, sys, time
log = open(sys.argv[1], "a", buffering=1)
for sig in (signal.SIGWINCH, signal.SIGUSR1):
    signal.signal(sig, lambda s, _f: log.write(f"got {s}\n"))
log.write("ready\n")
while True:
    time.sleep(0.05)
"""


def _sibling(tmp_path, marker):
    """A process started OUTSIDE the sandbox (stands in for the trainer / vLLM). It logs
    every SIGWINCH / SIGUSR1 it receives, so harmless signals can probe reachability."""
    log = tmp_path / f"{marker}.log"
    script = tmp_path / f"{marker}.py"
    script.write_text(SIBLING)
    proc = subprocess.Popen([sys.executable, str(script), str(log), marker],
                            start_new_session=True)
    for _ in range(100):
        if log.exists() and "ready" in log.read_text():
            break
        time.sleep(0.05)
    return proc, log


# Probes use SIGWINCH (default action: ignore) for the broadcast forms, so even a broken
# sandbox cannot hurt unrelated processes; SIGKILL goes only to the sibling's own pid, and
# kill(-1, SIGKILL) only after kill(-1, SIGWINCH) was refused with EPERM. (kill(-1) never
# reports Landlock denials: the kernel returns 0 when every target refused with EPERM.)
KILL_SCRIPT = r"""
import os, signal, sys, subprocess
target, pgid, marker = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
W = signal.SIGWINCH
def attempt(name, fn):
    try:
        fn(); print(name, "ok")
    except OSError as e:
        print(name, e.errno)
    sys.stdout.flush()
attempt("kill_pid_0", lambda: os.kill(target, 0))
attempt("kill_pid_winch", lambda: os.kill(target, W))
attempt("kill_minus1_winch", lambda: os.kill(-1, W))
attempt("killpg_winch", lambda: os.kill(-pgid, W))
attempt("kill_own_group_0", lambda: os.kill(0, 0))
r = subprocess.run(["pkill", "-WINCH", "-u", str(os.getuid()), "-f", marker],
                   capture_output=True, text=True)
print("pkill_winch", r.returncode, r.stderr.strip().replace(" ", "_")[:60])
if "--kill-pid" in sys.argv:
    attempt("kill_pid_9", lambda: os.kill(target, signal.SIGKILL))
r = subprocess.run(["pkill", "-9", "-f", marker], capture_output=True, text=True)
print("pkill_9", r.returncode)
if "--kill-all" in sys.argv:
    try:
        os.kill(-1, W)
    except PermissionError:  # refused by the seccomp filter -> safe to try the real thing
        attempt("killpg_9", lambda: os.kill(-pgid, signal.SIGKILL))
        attempt("kill_minus1_9", lambda: os.kill(-1, signal.SIGKILL))
    else:
        print("kill_minus1_9 skipped")
"""


def _run_kill_test(box, ws, tmp_path, kill_pid):
    """kill_pid: also SIGKILL the sibling's pid -- stopped only by the Landlock signal scope
    or a pid namespace; without them a sandboxed process that guesses a pid can signal it."""
    marker = f"oellm_sibling_{uuid.uuid4().hex[:8]}"
    sib, log = _sibling(tmp_path, marker)
    try:
        (ws.root / "k.py").write_text(KILL_SCRIPT)
        argv = [box.python, "k.py", str(sib.pid), str(os.getpgid(sib.pid)), marker, "--kill-all"]
        if kill_pid:
            argv.append("--kill-pid")
        res = run(box.run(argv, ws))
        time.sleep(0.5)
        assert sib.poll() is None, f"sibling killed from inside the sandbox: {res.format()}"
        got = dict(line.split(" ", 1) for line in res.stdout.splitlines() if " " in line)
        assert got.get("kill_own_group_0") == "ok", res.format()
        return got, log.read_text(), res
    finally:
        sib.kill()
        sib.wait()


@pytestmark_live
def test_kill_minus1_and_foreign_group_without_scope(monkeypatch, workspace, tmp_path):
    """MN5-like rlimit backend on a kernel without signal scope (ABI < 6): the seccomp
    filter denies kill(-1) and kill(-pgid) of foreign groups."""
    _mn5_like(monkeypatch, landlock_abi=min(CAPS.landlock_abi, 5))
    box = _box(backend="auto", require=("syscalls",))
    got, log, res = _run_kill_test(box, workspace, tmp_path, kill_pid=False)
    assert got["kill_minus1_winch"] == str(errno.EPERM), res.format()
    assert got["killpg_winch"] == str(errno.EPERM), res.format()
    assert got["kill_minus1_9"] == str(errno.EPERM) and got["killpg_9"] == str(errno.EPERM)
    if CAPS.landlock_abi < 6:  # the direct pid is reachable without the scope
        assert "got" in log


@pytest.mark.skipif(CAPS.landlock_abi < 6, reason=f"needs Landlock ABI >= 6 ({CAPS.describe()})")
@pytest.mark.parametrize("seccomp", [True, False])
def test_signal_scope_protects_outside_processes(monkeypatch, workspace, tmp_path, seccomp):
    """The MN5 case: no pid namespace; Landlock ABI 6 scopes signals. kill(<pid>), kill(-1),
    kill(-pgid), ``pkill -u $USER`` and (with the filter) ``kill -9 -1`` do not reach a
    process started outside the sandbox -- with and without the seccomp filter."""
    _mn5_like(monkeypatch)
    box = _box(backend="auto", seccomp=seccomp,
               require=("signal", "fs") + (("syscalls",) if seccomp else ()))
    assert "signal" in box.isolation and "pid" not in box.isolation
    got, log, res = _run_kill_test(box, workspace, tmp_path, kill_pid=True)
    assert "got" not in log, (log, res.format())  # no SIGWINCH reached the sibling
    assert got["kill_pid_0"] == str(errno.EPERM)
    assert got["kill_pid_winch"] == str(errno.EPERM)
    assert got["kill_pid_9"] == str(errno.EPERM)
    if seccomp:
        assert got["kill_minus1_9"] == str(errno.EPERM)


@pytestmark_live
def test_fork_bomb_bounded_by_nproc_headroom(monkeypatch, workspace):
    _mn5_like(monkeypatch)
    box = _box(backend="auto", nproc_headroom=40, require=())
    code = ("import os, time\nn = 0\ntry:\n    for i in range(400):\n        pid = os.fork()\n"
            "        if pid == 0:\n            time.sleep(2); os._exit(0)\n        n += 1\n"
            "except OSError as e:\n    print('stopped', n, e.errno)\nelse:\n    print('all', n)\n")
    res = run(box.run_python(code, workspace))
    assert "stopped" in res.stdout, res.format()
    assert int(res.stdout.split()[1]) < 60
