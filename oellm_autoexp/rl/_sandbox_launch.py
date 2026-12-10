"""Sandbox launcher: apply resource limits (+ optional Landlock) and exec the command.

Run as ``python -I -S _sandbox_launch.py '<json spec>' cmd [args...]``. Stdlib only and
executed by path (never imported), so it starts in ~20 ms and works in any interpreter.

Spec keys (all optional):
  rlimits:  {"cpu": s, "as": bytes, "fsize": bytes, "nofile": n, "nproc": n, "core": 0}
  landlock: {"read": [paths], "write": [paths], "devices": [paths], "deny_tcp": bool,
             "allow_connect_ports": [ports], "required": bool}
  chdir:    path
  umask:    int

Landlock (Linux >= 5.13, unprivileged) restricts the file system to read-only
``read`` paths plus read-write ``write`` paths; with ABI >= 4 it can also deny every TCP
bind/connect except connects to ``allow_connect_ports`` (Landlock filters by port only, not
by address: an allowed port is reachable on every host the network routes to). Exit code
125 means the launcher itself failed (limits not applied).
"""

import ctypes
import json
import os
import resource
import sys

_SYS_CREATE, _SYS_ADD, _SYS_RESTRICT = 444, 445, 446  # same on x86_64 and aarch64
_PR_SET_NO_NEW_PRIVS = 38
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


class _PathBeneath(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]


class _NetPort(ctypes.Structure):
    _fields_ = [("allowed_access", ctypes.c_uint64), ("port", ctypes.c_uint64)]


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64), ("handled_access_net", ctypes.c_uint64)]


def _die(msg):
    sys.stderr.write(f"[sandbox launcher] {msg}\n")
    sys.stderr.flush()
    os._exit(125)


def landlock_abi(libc=None):
    libc = libc or ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = libc.syscall(_SYS_CREATE, None, ctypes.c_size_t(0), ctypes.c_uint32(1))
    return int(abi) if abi > 0 else 0


def apply_landlock(spec):
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    abi = landlock_abi(libc)
    if abi < 1:
        if spec.get("required", True):
            _die("landlock requested but not supported by this kernel")
        return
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
    attr = _RulesetAttr(handled, 0)
    size = 8
    ports = [int(p) for p in spec.get("allow_connect_ports") or ()]
    net = (spec.get("deny_tcp") or ports) and abi >= 4
    if (spec.get("deny_tcp") or ports) and abi < 4 and spec.get("net_required", False):
        _die("landlock network rules need ABI >= 4")
    if not net and not handled:
        return
    if net:
        # handled + no rule -> denied; only connects to the listed ports get a rule
        attr.handled_access_net = _NET_BIND_TCP | _NET_CONNECT_TCP
        size = 16
    fd = libc.syscall(_SYS_CREATE, ctypes.byref(attr), ctypes.c_size_t(size), ctypes.c_uint32(0))
    if fd < 0:
        _die(f"landlock_create_ruleset failed errno={ctypes.get_errno()}")

    read_access = _FS_EXECUTE | _FS_READ_FILE | _FS_READ_DIR
    file_rw = _FS_READ_FILE | _FS_WRITE_FILE | (_FS_TRUNCATE if abi >= 3 else 0)

    def add(path, access):
        try:
            pfd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except OSError:
            return
        try:
            if not os.path.isdir(path):
                # Only file-type rights are valid on non-directories.
                access &= _FS_EXECUTE | _FS_READ_FILE | _FS_WRITE_FILE | _FS_TRUNCATE
            rule = _PathBeneath(access & handled, pfd)
            rc = libc.syscall(
                _SYS_ADD, ctypes.c_int(fd), ctypes.c_int(_RULE_PATH_BENEATH), ctypes.byref(rule),
                ctypes.c_uint32(0),
            )
            if rc != 0:
                _die(f"landlock_add_rule({path}) failed errno={ctypes.get_errno()}")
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
            rule = _NetPort(_NET_CONNECT_TCP, port)
            rc = libc.syscall(
                _SYS_ADD, ctypes.c_int(fd), ctypes.c_int(_RULE_NET_PORT), ctypes.byref(rule),
                ctypes.c_uint32(0),
            )
            if rc != 0:
                _die(f"landlock_add_rule(port {port}) failed errno={ctypes.get_errno()}")
    if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
        _die("prctl(NO_NEW_PRIVS) failed")
    if libc.syscall(_SYS_RESTRICT, ctypes.c_int(fd), ctypes.c_uint32(0)) != 0:
        _die(f"landlock_restrict_self failed errno={ctypes.get_errno()}")
    os.close(fd)


_RLIMITS = {
    "cpu": resource.RLIMIT_CPU,
    "as": resource.RLIMIT_AS,
    "fsize": resource.RLIMIT_FSIZE,
    "nofile": resource.RLIMIT_NOFILE,
    "nproc": resource.RLIMIT_NPROC,
    "core": resource.RLIMIT_CORE,
}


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
    for key, value in (spec.get("rlimits") or {}).items():
        if value is None:
            continue
        value = int(value)
        try:
            resource.setrlimit(_RLIMITS[key], (value, value))
        except (ValueError, OSError) as exc:
            _die(f"setrlimit {key}={value}: {exc}")
    if spec.get("landlock"):
        apply_landlock(spec["landlock"])
    if spec.get("chdir"):
        os.chdir(spec["chdir"])
    try:
        os.execvp(cmd[0], cmd)
    except OSError as exc:
        sys.stderr.write(f"{cmd[0]}: {exc.strerror}\n")
        os._exit(127)


if __name__ == "__main__":
    main(sys.argv)
