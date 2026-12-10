"""Sandbox launcher: apply resource limits, Landlock and a seccomp filter, then exec the command.

Run as ``python -I -S _sandbox_launch.py '<json spec>' cmd [args...]``. Stdlib only and
executed by path, so it starts in ~20 ms and works in any interpreter (``sandbox.py`` and the
tests import it only to build / inspect the filter).

Spec keys (all optional):
  rlimits:  {"cpu": s, "as": bytes, "fsize": bytes, "nofile": n, "nproc": n, "core": 0}
  nproc_headroom: n   RLIMIT_NPROC = (tasks of this uid right now) + n. RLIMIT_NPROC counts
                      every task of the real uid on the node, so a fixed value would starve
                      or not bound; "current + headroom" bounds fork bombs without touching
                      the processes that already run (vLLM keeps its own, higher limit).
  landlock: {"fs": bool (default true), "read": [paths], "write": [paths], "devices": [paths],
             "deny_tcp": bool, "allow_connect_ports": [ports], "scope": bool (default true),
             "required": bool, "net_required": bool}
  seccomp:  {"pidns": bool, "allow_unix": bool, "required": bool}
  chdir:    path
  umask:    int

Landlock (Linux >= 5.13, unprivileged) restricts the file system to read-only ``read`` paths
plus read-write ``write`` paths. ABI >= 4 can deny every TCP bind/connect except connects to
``allow_connect_ports`` (Landlock filters by port only, not by address: an allowed port is
reachable on every host the network routes to). ABI >= 6 scopes signals and abstract UNIX
sockets to the sandbox's own Landlock domain: a sandboxed ``kill -9 -1`` / ``pkill`` cannot
reach any process started outside it (the trainer, vLLM, the sandbox service).

The seccomp filter (classic BPF assembled here, no libseccomp) is default-allow with a
denylist answered with EPERM (tools see an error, nothing is killed), see
:func:`seccomp_program`. A syscall of a foreign architecture (e.g. i386 ``int 0x80`` on
x86_64) kills the process.

Exit code 125 means the launcher itself failed (limits not applied).
"""

import ctypes
import errno
import json
import os
import platform
import resource
import struct
import sys

_SYS_CREATE, _SYS_ADD, _SYS_RESTRICT = 444, 445, 446  # same on x86_64 and aarch64
_PR_SET_NO_NEW_PRIVS = 38
_PR_SET_SECCOMP = 22
_SECCOMP_MODE_FILTER = 2
_RULE_PATH_BENEATH = 1
_RULE_NET_PORT = 2

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_ABI1_ALL = (1 << 13) - 1
_FS_REFER = 1 << 13  # ABI 2
_FS_TRUNCATE = 1 << 14  # ABI 3
_FS_IOCTL_DEV = 1 << 15  # ABI 5
_NET_BIND_TCP = 1 << 0  # ABI 4
_NET_CONNECT_TCP = 1 << 1
_SCOPE_ABSTRACT_UNIX_SOCKET = 1 << 0  # ABI 6
_SCOPE_SIGNAL = 1 << 1


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _NetPort(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64),
                ("scoped", ctypes.c_uint64)]


def _die(msg):
    sys.stderr.write(f"[sandbox launcher] {msg}\n")
    sys.stderr.flush()
    os._exit(125)


def _libc():
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    return libc


def landlock_abi(libc=None):
    libc = libc or _libc()
    abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return int(abi) if abi > 0 else 0


def _no_new_privs(libc):
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        _die("prctl(NO_NEW_PRIVS) failed")


def apply_landlock(spec):
    """Apply the ruleset; returns the enforced subset of {"fs", "net", "signal"}."""
    libc = _libc()
    abi = landlock_abi(libc)
    if abi < 1:
        if spec.get("required", True):
            _die("landlock requested but not supported by this kernel")
        return set()
    confine_fs = spec.get("fs", True)
    handled = _FS_ABI1_ALL
    if abi >= 2:
        handled |= _FS_REFER
    if abi >= 3:
        handled |= _FS_TRUNCATE
    if abi >= 5:
        handled |= _FS_IOCTL_DEV
    if not confine_fs:
        handled = 0
    ports = [int(p) for p in spec.get("allow_connect_ports") or ()]
    want_net = bool(spec.get("deny_tcp") or ports)
    if want_net and abi < 4 and spec.get("net_required", False):
        _die("landlock network rules need ABI >= 4")
    net = want_net and abi >= 4
    scoped = (_SCOPE_ABSTRACT_UNIX_SOCKET | _SCOPE_SIGNAL) if (
        spec.get("scope", True) and abi >= 6) else 0
    if not (handled or net or scoped):
        return set()
    attr = _RulesetAttr(handled, 0, scoped)
    size = 8
    if net:
        # handled + no rule -> denied; only connects to the listed ports get a rule
        attr.handled_access_net = _NET_BIND_TCP | _NET_CONNECT_TCP
        size = 16
    if scoped:
        size = 24
    fd = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if fd < 0:
        _die(f"landlock_create_ruleset failed errno={ctypes.get_errno()}")

    read_access = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
    file_rw = _FS_READ_FILE | _FS_WRITE_FILE | (_FS_TRUNCATE if abi >= 3 else 0)

    def add_rule(kind, rule, what):
        rc = libc.syscall(_SYS_ADD, ctypes.c_int(fd), ctypes.c_int(kind), ctypes.byref(rule),
                          ctypes.c_uint32(0))
        if rc != 0:
            _die(f"landlock_add_rule({what}) failed errno={ctypes.get_errno()}")

    def add(path, access):
        try:
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                # Only file-type rights are valid on non-directories.
                access &= _FS_EXECUTE | _FS_READ_FILE | _FS_WRITE_FILE | _FS_TRUNCATE
            add_rule(_RULE_PATH_BENEATH, _PathBeneath(access & handled, pfd), path)
        finally:
            os.close(pfd)

    if confine_fs:
        for path in spec.get("read", []):
            add(path, read_access)
        for path in spec.get("devices", []):
            add(path, file_rw)
        for path in spec.get("write", []):
            add(path, handled)
    if net:
        for port in ports:
            add_rule(_RULE_NET_PORT, _NetPort(_NET_CONNECT_TCP, port), f"port {port}")
    _no_new_privs(libc)
    if libc.syscall(_SYS_RESTRICT, ctypes.c_int(fd), ctypes.c_uint32(0)) != 0:
        _die(f"landlock_restrict_self failed errno={ctypes.get_errno()}")
    os.close(fd)
    return ({"fs"} if handled else set()) | ({"net"} if net else set()) | (
        {"signal"} if scoped else set())


# --------------------------------------------------------------------------- seccomp

AUDIT_ARCH_X86_64 = 0xC000003E
AUDIT_ARCH_AARCH64 = 0xC00000B7
_X32_SYSCALL_BIT = 0x40000000

# name: (x86_64, aarch64); None = does not exist on that architecture.
# Checked against the kernel uapi headers in tests/unit/rl/test_sandbox_seccomp.py.
SYSCALLS = {
    "ptrace": (101, 117), "process_vm_readv": (310, 270), "process_vm_writev": (311, 271),
    "kcmp": (312, 272), "pidfd_getfd": (438, 438), "perf_event_open": (298, 241),
    "bpf": (321, 280), "userfaultfd": (323, 282), "io_uring_setup": (425, 425),
    "io_uring_enter": (426, 426), "io_uring_register": (427, 427), "keyctl": (250, 219),
    "add_key": (248, 217), "request_key": (249, 218), "mount": (165, 40), "umount2": (166, 39),
    "pivot_root": (155, 41), "chroot": (161, 51), "unshare": (272, 97), "setns": (308, 268),
    "kexec_load": (246, 104), "kexec_file_load": (320, 294), "reboot": (169, 142),
    "init_module": (175, 105), "finit_module": (313, 273), "delete_module": (176, 106),
    "swapon": (167, 224), "swapoff": (168, 225), "acct": (163, 89), "quotactl": (179, 60),
    "quotactl_fd": (443, 443), "clock_settime": (227, 112), "settimeofday": (164, 170),
    "adjtimex": (159, 171), "clock_adjtime": (305, 266), "open_tree": (428, 428),
    "move_mount": (429, 429), "fsopen": (430, 430), "fsconfig": (431, 431),
    "fsmount": (432, 432), "fspick": (433, 433), "mount_setattr": (442, 442),
    "syslog": (103, 116), "name_to_handle_at": (303, 264), "open_by_handle_at": (304, 265),
    "fanotify_init": (300, 262), "lookup_dcookie": (212, 18), "vhangup": (153, 58),
    "iopl": (172, None), "ioperm": (173, None), "uselib": (134, None),
    # conditional
    "personality": (135, 92), "kill": (62, 129), "tkill": (200, 130), "tgkill": (234, 131),
    "socket": (41, 198), "sendto": (44, 206), "sendmsg": (46, 211), "sendmmsg": (307, 269),
    "clone": (56, 220), "clone3": (435, 435),
}
DENIED = (
    "ptrace", "process_vm_readv", "process_vm_writev", "kcmp", "pidfd_getfd", "perf_event_open",
    "bpf", "userfaultfd", "io_uring_setup", "io_uring_enter", "io_uring_register", "keyctl",
    "add_key", "request_key", "mount", "umount2", "pivot_root", "chroot", "unshare", "setns",
    "kexec_load", "kexec_file_load", "reboot", "init_module", "finit_module", "delete_module",
    "swapon", "swapoff", "acct", "quotactl", "quotactl_fd", "clock_settime", "settimeofday",
    "adjtimex", "clock_adjtime", "open_tree", "move_mount", "fsopen", "fsconfig", "fsmount",
    "fspick", "mount_setattr", "syslog", "name_to_handle_at", "open_by_handle_at",
    "fanotify_init", "lookup_dcookie", "vhangup", "iopl", "ioperm", "uselib",
)
ARCHES = {"x86_64": (0, AUDIT_ARCH_X86_64), "amd64": (0, AUDIT_ARCH_X86_64),
          "aarch64": (1, AUDIT_ARCH_AARCH64), "arm64": (1, AUDIT_ARCH_AARCH64)}

_AF_UNIX, _AF_INET, _AF_INET6 = 1, 2, 10
_SOCK_STREAM, _SOCK_TYPE_MASK = 1, 0xF
_IPPROTO_TCP = 6
_MSG_FASTOPEN = 0x20000000
# CLONE_NEWNS | NEWCGROUP | NEWUTS | NEWIPC | NEWUSER | NEWPID | NEWNET
_CLONE_NS_FLAGS = (0x00020000 | 0x02000000 | 0x04000000 | 0x08000000 | 0x10000000
                   | 0x20000000 | 0x40000000)

_RET_KILL_PROCESS = 0x80000000
_RET_ERRNO = 0x00050000
_RET_ALLOW = 0x7FFF0000
_LD_W_ABS = 0x20
_JEQ_K = 0x15
_JGE_K = 0x35
_JSET_K = 0x45
_AND_K = 0x54
_RET_K = 0x06


def _arg_lo(i):  # low 32 bits of seccomp_data.args[i] (little endian)
    return 16 + 8 * i


class _Asm:
    """Classic-BPF assembler with forward labels (jump offsets are 8 bit)."""

    def __init__(self):
        self.ins, self.jumps, self.labels = [], [], {}

    def stmt(self, code, k):
        self.ins.append([code, 0, 0, k & 0xFFFFFFFF])

    def jump(self, code, k, jt, jf):
        """Conditional jump to label ``jt`` / ``jf`` (None = next instruction)."""
        self.jumps.append((len(self.ins), jt, jf))
        self.ins.append([code, 0, 0, k & 0xFFFFFFFF])

    def label(self, name):
        self.labels[name] = len(self.ins)

    def assemble(self):
        for pc, jt, jf in self.jumps:
            for slot, target in ((1, jt), (2, jf)):
                off = 0 if target is None else self.labels[target] - (pc + 1)
                if not 0 <= off <= 255:
                    raise ValueError(f"BPF jump out of range ({off})")
                self.ins[pc][slot] = off
        return b"".join(struct.pack("=HBBI", *i) for i in self.ins)


def seccomp_program(arch, *, own_pgid=None, allow_unix=False, eperm=errno.EPERM):
    """Classic BPF bytes for ``arch`` ('x86_64' / 'aarch64'). Default ALLOW; EPERM for:

    * every syscall in ``DENIED`` (ptrace & co, mount API, namespaces, keyrings, io_uring,
      bpf, perf, kexec / modules / reboot / swap, clock setting, handle-based opens ...);
    * ``personality`` other than query (0xffffffff) / PER_LINUX (0);
    * ``kill`` / ``tkill`` / ``tgkill`` with pid -1; with ``own_pgid`` set (no Landlock signal
      scope and no pid namespace) also ``kill`` of any other process group (pid < -1 and
      != -own_pgid);
    * ``socket`` outside AF_INET / AF_INET6 (+ AF_UNIX if ``allow_unix``): no netlink,
      packet, raw ...; AF_INET* only as SOCK_STREAM with protocol 0 / TCP (no UDP, raw,
      SCTP, MPTCP: Landlock filters TCP only). AF_UNIX is off by default because Landlock's
      fs rules do not cover connecting to pathname UNIX sockets (vLLM's ZMQ ipc:// sockets
      live in /tmp); ``socketpair`` stays allowed;
    * ``sendto`` / ``sendmsg`` / ``sendmmsg`` with MSG_FASTOPEN (an implicit connect that
      does not pass Landlock's connect hook);
    * ``clone`` with namespace flags; ``clone3`` gets ENOSYS (its flags sit behind a pointer
      the filter cannot read; glibc then falls back to ``clone``).

    The x32 ABI (syscall bit 30 on x86_64) is denied; any other ``AUDIT_ARCH`` is killed.
    """
    idx, audit = ARCHES[arch]
    nr = {name: v[idx] for name, v in SYSCALLS.items() if v[idx] is not None}
    deny = _RET_ERRNO | (eperm & 0xFFFF)
    a = _Asm()
    a.stmt(_LD_W_ABS, 4)  # seccomp_data.arch
    a.jump(_JEQ_K, audit, "arch_ok", None)
    a.stmt(_RET_K, _RET_KILL_PROCESS)
    a.label("arch_ok")
    a.stmt(_LD_W_ABS, 0)  # seccomp_data.nr
    if idx == 0:
        a.jump(_JGE_K, _X32_SYSCALL_BIT, None, "nr_ok")
        a.stmt(_RET_K, deny)
        a.label("nr_ok")
    counter = [0]

    def fresh():
        counter[0] += 1
        return f"L{counter[0]}"

    for name in DENIED:
        if name in nr:
            nxt = fresh()
            a.jump(_JEQ_K, nr[name], None, nxt)
            a.stmt(_RET_K, deny)
            a.label(nxt)

    def ret_allow_deny(ok, bad):
        a.label(bad)
        a.stmt(_RET_K, deny)
        a.label(ok)
        a.stmt(_RET_K, _RET_ALLOW)

    def block(name, body):
        """Syscall-specific check; every path inside returns (A holds args, not nr)."""
        nxt, ok, bad = fresh(), fresh(), fresh()
        a.jump(_JEQ_K, nr[name], None, nxt)
        body(ok, bad)
        ret_allow_deny(ok, bad)
        a.label(nxt)

    def personality(ok, bad):
        a.stmt(_LD_W_ABS, _arg_lo(0))
        a.jump(_JEQ_K, 0, ok, None)
        a.jump(_JEQ_K, 0xFFFFFFFF, ok, bad)

    def kill_minus1(ok, bad):
        a.stmt(_LD_W_ABS, _arg_lo(0))
        a.jump(_JEQ_K, 0xFFFFFFFF, bad, ok)

    def kill(ok, bad):
        a.stmt(_LD_W_ABS, _arg_lo(0))
        if own_pgid:
            a.jump(_JEQ_K, 0xFFFFFFFF, bad, None)
            a.jump(_JSET_K, 0x80000000, None, ok)  # pid < 0: a process group
            a.jump(_JEQ_K, (-int(own_pgid)) & 0xFFFFFFFF, ok, bad)
        else:
            a.jump(_JEQ_K, 0xFFFFFFFF, bad, ok)

    def socket(ok, bad):
        inet = fresh()
        a.stmt(_LD_W_ABS, _arg_lo(0))  # domain
        a.jump(_JEQ_K, _AF_INET, inet, None)
        a.jump(_JEQ_K, _AF_INET6, inet, None)
        a.jump(_JEQ_K, _AF_UNIX if allow_unix else 0xFFFFFFFF, ok, bad)
        a.label(inet)
        a.stmt(_LD_W_ABS, _arg_lo(1))  # type | SOCK_NONBLOCK | SOCK_CLOEXEC
        a.stmt(_AND_K, _SOCK_TYPE_MASK)
        a.jump(_JEQ_K, _SOCK_STREAM, None, bad)
        a.stmt(_LD_W_ABS, _arg_lo(2))  # protocol
        a.jump(_JEQ_K, 0, ok, None)
        a.jump(_JEQ_K, _IPPROTO_TCP, ok, bad)

    def flags_clear(i, mask):
        def body(ok, bad):
            a.stmt(_LD_W_ABS, _arg_lo(i))
            a.jump(_JSET_K, mask, bad, ok)
        return body

    block("personality", personality)
    block("kill", kill)
    block("tkill", kill_minus1)
    block("tgkill", kill_minus1)
    block("socket", socket)
    block("sendto", flags_clear(3, _MSG_FASTOPEN))
    block("sendmsg", flags_clear(2, _MSG_FASTOPEN))
    block("sendmmsg", flags_clear(3, _MSG_FASTOPEN))
    block("clone", flags_clear(0, _CLONE_NS_FLAGS))
    nxt = fresh()
    a.jump(_JEQ_K, nr["clone3"], None, nxt)
    a.stmt(_RET_K, _RET_ERRNO | errno.ENOSYS)
    a.label(nxt)
    a.stmt(_RET_K, _RET_ALLOW)
    return a.assemble()


class _SockFprog(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]


def apply_seccomp(spec, signal_scoped):
    arch = platform.machine().lower()
    if arch not in ARCHES:
        if spec.get("required", True):
            _die(f"seccomp: unsupported architecture {arch}")
        return False
    own_pgid = None if (signal_scoped or spec.get("pidns")) else os.getpgrp()
    prog = seccomp_program(arch, own_pgid=own_pgid, allow_unix=spec.get("allow_unix", False))
    buf = ctypes.create_string_buffer(prog, len(prog))
    fprog = _SockFprog(len(prog) // 8, ctypes.cast(buf, ctypes.c_void_p))
    libc = _libc()
    _no_new_privs(libc)
    if libc.prctl(_PR_SET_SECCOMP, _SECCOMP_MODE_FILTER, ctypes.byref(fprog), 0, 0) != 0:
        if spec.get("required", True):
            _die(f"seccomp filter failed errno={ctypes.get_errno()}")
        return False
    return True


# --------------------------------------------------------------------------- rlimits

_RLIMITS = {
    "cpu": resource.RLIMIT_CPU,
    "as": resource.RLIMIT_AS,
    "fsize": resource.RLIMIT_FSIZE,
    "nofile": resource.RLIMIT_NOFILE,
    "nproc": resource.RLIMIT_NPROC,
    "core": resource.RLIMIT_CORE,
}


def user_task_count(uid=None):
    """Tasks (threads) whose real uid is ``uid``: what RLIMIT_NPROC is compared against."""
    uid = os.getuid() if uid is None else uid
    total = 0
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/status", "rb") as fh:
                real = None
                for line in fh:
                    if line.startswith(b"Uid:"):
                        real = int(line.split()[1])
                    elif line.startswith(b"Threads:"):
                        if real == uid:
                            total += int(line.split()[1])
                        break
        except (OSError, ValueError, IndexError):
            continue
    return total


def main(argv):
    if len(argv) < 3:
        _die("usage: _sandbox_launch.py SPEC_JSON CMD [ARGS...]")
    try:
        spec = json.loads(argv[1])
    except ValueError as exc:
        _die(f"bad spec: {exc}")
    cmd = argv[2:]
    if "umask" in spec:
        os.umask(int(spec["umask"]))
    rlimits = dict(spec.get("rlimits") or {})
    if spec.get("nproc_headroom") and rlimits.get("nproc") is None:
        rlimits["nproc"] = user_task_count() + int(spec["nproc_headroom"])
    for key, value in rlimits.items():
        if value is None:
            continue
        value = int(value)
        hard = resource.getrlimit(_RLIMITS[key])[1]
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)  # an unprivileged process cannot raise its hard limit
        try:
            resource.setrlimit(_RLIMITS[key], (value, value))
        except (ValueError, OSError) as exc:
            _die(f"setrlimit {key}={value}: {exc}")
    enforced = apply_landlock(spec["landlock"]) if spec.get("landlock") else set()
    if spec.get("seccomp"):
        apply_seccomp(spec["seccomp"], "signal" in enforced)
    if spec.get("chdir"):
        os.chdir(spec["chdir"])
    try:
        os.execvp(cmd[0], cmd)
    except OSError as exc:
        sys.stderr.write(f"{cmd[0]}: {exc.strerror}\n")
        os._exit(127)


if __name__ == "__main__":
    main(sys.argv)
