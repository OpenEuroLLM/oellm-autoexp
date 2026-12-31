"""Sandbox isolation on the local machine: rlimit (+ unshare/Landlock) and bwrap backends."""

import asyncio
import os
import uuid

import pytest

from oellm_autoexp.rl.sandbox import (
    Sandbox,
    SandboxConfig,
    SandboxUnavailable,
    Workspace,
    WorkspaceError,
    probe_capabilities,
)

CAPS = probe_capabilities()


def _backends():
    out = []
    try:
        Sandbox(SandboxConfig(backend="rlimit"))
        out.append("rlimit")
    except SandboxUnavailable:
        pass
    if CAPS.bwrap:
        out.append("bwrap")
    return out


BACKENDS = _backends()
pytestmark = pytest.mark.skipif(not BACKENDS, reason=f"no isolating backend ({CAPS.describe()})")


@pytest.fixture(params=BACKENDS)
def box(request):
    return Sandbox(SandboxConfig(backend=request.param, timeout_s=10, cpu_time_s=10,
                                 memory_mb=1024, max_output_bytes=4096))


def run(coro):
    return asyncio.run(coro)


def alive(marker: str) -> list[int]:
    """PIDs whose argv[0] is ``marker`` (scans /proc; no pgrep self-match)."""
    pids = []
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                with open(f"/proc/{entry}/cmdline", "rb") as fh:
                    if fh.read().split(b"\0")[0] == marker.encode():
                        pids.append(int(entry))
            except OSError:
                pass
    return pids


def test_basic_python_and_bash(box, workspace):
    res = run(box.run_python("print(sum(range(10)))", workspace))
    assert res.ok and res.stdout.strip() == "45"
    res = run(box.run_bash("echo hi > out.txt && cat out.txt && pwd", workspace))
    assert res.ok, res.format()
    assert res.stdout.splitlines()[0] == "hi"
    assert (workspace.root / "out.txt").read_text() == "hi\n"
    res = run(box.run_bash("exit 3", workspace))
    assert res.returncode == 3 and "[exit code 3]" in res.format()


def test_no_network(box, workspace):
    code = (
        "import socket\n"
        "for addr in [('1.1.1.1', 53), ('127.0.0.1', 22), ('8.8.8.8', 443)]:\n"
        "    s = socket.socket(); s.settimeout(2)\n"
        "    try:\n"
        "        s.connect(addr); print('CONNECTED', addr)\n"
        "    except OSError as e:\n"
        "        print('blocked', e.errno)\n"
    )
    res = run(box.run_python(code, workspace))
    assert res.returncode == 0, res.format()
    assert "CONNECTED" not in res.stdout
    assert res.stdout.count("blocked") == 3


def test_writes_outside_workspace_fail(box, workspace, tmp_path):
    outside = tmp_path / f"escape_{uuid.uuid4().hex}.txt"
    home_target = os.path.expanduser(f"~/.oellm_sandbox_escape_{uuid.uuid4().hex}")
    res = run(box.run_bash(
        f"echo x > {outside}; echo rc1=$?; echo x > {home_target}; echo rc2=$?; "
        f"echo x > /tmp/escape_$$; echo rc3=$?; echo ok > inside.txt", workspace))
    assert not outside.exists()
    assert not os.path.exists(home_target)
    assert "rc1=0" not in res.stdout and "rc2=0" not in res.stdout
    assert (workspace.root / "inside.txt").exists()


def test_cannot_read_host_files(box, workspace, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("TOPSECRET")
    res = run(box.run_bash(f"cat {secret} 2>&1; ls {tmp_path} 2>&1", workspace))
    assert "TOPSECRET" not in res.stdout


def test_time_limit_kills_process_group(box, workspace):
    marker = f"oellm_sleep_{uuid.uuid4().hex[:8]}"
    res = run(box.run_bash(f"(exec -a {marker} sleep 100) & sleep 100", workspace, timeout=1.5))
    assert res.timed_out
    assert res.duration_s < 8
    assert "timed out" in res.format()
    # nothing survives
    assert alive(marker) == []


def test_background_children_reaped_after_exit(box, workspace):
    marker = f"oellm_bg_{uuid.uuid4().hex[:8]}"
    res = run(box.run_bash(f"(exec -a {marker} sleep 100) & sleep 0.2; echo started", workspace))
    assert res.ok and "started" in res.stdout
    assert alive(marker) == []


def test_cpu_and_memory_limits(workspace):
    box = Sandbox(SandboxConfig(backend=BACKENDS[0], timeout_s=20, cpu_time_s=1, memory_mb=256))
    res = run(box.run_python("while True: pass", workspace))
    assert not res.ok and not res.timed_out  # killed by RLIMIT_CPU (SIGXCPU/SIGKILL)
    res = run(box.run_python("x = bytearray(1024 * 1024 * 1024)\nprint('allocated')", workspace))
    assert not res.ok and "allocated" not in res.stdout and "MemoryError" in res.stderr


def test_output_cap(box, workspace):
    res = run(box.run_python("print('x' * 100000)", workspace))
    assert res.ok and res.truncated
    assert len(res.stdout) <= 4096
    assert "output truncated" in res.format()


def test_stdin_and_env_scrubbed(box, workspace, monkeypatch):
    monkeypatch.setenv("OELLM_SECRET_TOKEN", "leak")
    res = run(box.run([box.python, "-c", "import os,sys; print(sys.stdin.read().upper()); "
                       "print(os.environ.get('OELLM_SECRET_TOKEN'))"], workspace, stdin="abc"))
    assert res.ok, res.format()
    assert res.stdout.split() == ["ABC", "None"]


def test_concurrency_limit(workspace):
    box = Sandbox(SandboxConfig(backend=BACKENDS[0], max_concurrency=2, timeout_s=10))

    async def main():
        return await asyncio.gather(*[box.run_bash("sleep 0.5", workspace) for _ in range(4)])

    import time

    t0 = time.monotonic()
    results = run(main())
    assert all(r.ok for r in results)
    assert time.monotonic() - t0 >= 0.9  # 4 jobs, 2 at a time


def test_require_unavailable_isolation_raises(monkeypatch):
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=False, unshare_net=False, unshare_pid=False,
                           landlock_abi=0)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)
    with pytest.raises(SandboxUnavailable):
        Sandbox(SandboxConfig(backend="rlimit"))
    box = Sandbox(SandboxConfig(backend="auto", require=()))
    assert box.backend == "rlimit" and box.isolation == set()


def test_apptainer_command_line(monkeypatch, workspace):
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=True, unshare_net=False, unshare_pid=False,
                           landlock_abi=0)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)
    ro = workspace.root.parent / "ro_runtime"
    ro.mkdir()
    box = Sandbox(SandboxConfig(backend="auto", image="/img/task.sif", memory_mb=512,
                                require=("net", "fs", "pid"), extra_ro_paths=(str(ro),),
                                apptainer_bin="singularity"))
    assert box.backend == "apptainer"
    argv, _env = box.build_argv(["python3", "x.py"], workspace, "tok")
    joined = " ".join(argv)
    for frag in ("singularity exec --containall --no-home --net --network none",
                 f"--bind {workspace.root}:/workspace", f"--bind {ro}:{ro}:ro",
                 "--pwd /workspace", "/img/task.sif", "ulimit -v 524288",
                 "export HOME=/workspace"):
        assert frag in joined
    assert not any(a == "HOME=/workspace" for a in argv)  # cannot override HOME via singularity --env
    assert argv[-2:] == ["python3", "x.py"]


def test_apptainer_host_network_and_validation(monkeypatch, workspace):
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=True, unshare_net=False, unshare_pid=False,
                           landlock_abi=0)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)
    box = Sandbox(SandboxConfig(backend="apptainer", image="/img/task.sif", apptainer_network="host",
                                require=("fs", "pid", "signal")))
    assert box.isolation == {"fs", "pid", "signal"}
    argv, _env = box.build_argv(["python3", "x.py"], workspace, "tok")
    joined = " ".join(argv)
    assert "--net" not in argv and "--network" not in argv
    assert "--containall --no-home --bind" in joined
    with pytest.raises(ValueError):
        Sandbox(SandboxConfig(backend="apptainer", image="/img/task.sif", apptainer_network="bogus"))


def test_apptainer_seccomp_launcher(monkeypatch, workspace):
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=True, unshare_net=False, unshare_pid=False,
                           landlock_abi=0, seccomp=True)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)
    box = Sandbox(SandboxConfig(backend="apptainer", image="/img/task.sif", apptainer_seccomp=True,
                                require=("net", "fs", "pid", "signal", "syscalls")))
    assert "syscalls" in box.isolation
    argv, _env = box.build_argv(["python3", "x.py"], workspace, "tok")
    joined = " ".join(argv)
    assert "/oellm_sandbox_launch.py" in joined and "seccomp" in joined
    assert argv[-1] == "x.py" and "x.py" in argv


@pytest.mark.skipif(not os.environ.get("OELLM_RL_TEST_SIF"), reason="set OELLM_RL_TEST_SIF")
def test_apptainer_live(workspace):  # pragma: no cover - needs an image
    box = Sandbox(SandboxConfig(backend="apptainer", image=os.environ["OELLM_RL_TEST_SIF"]))
    res = run(box.run_bash("echo hi > a && cat a", workspace))
    assert res.ok and res.stdout.strip() == "hi"


def test_workspace_resolve(workspace):
    (workspace.root / "a").mkdir()
    assert workspace.resolve("a") == workspace.root / "a"
    assert workspace.resolve("/workspace/a") == workspace.root / "a"
    assert workspace.resolve("/workspace") == workspace.root
    for bad in ("../x", "/etc/passwd", "a/../../x", "/workspacefoo"):
        with pytest.raises(WorkspaceError):
            workspace.resolve(bad)
    os.symlink("/etc", workspace.root / "link")
    with pytest.raises(WorkspaceError):
        workspace.resolve("link/passwd")


def test_workspace_cleanup_handles_readonly_dirs(tmp_path):
    ws = Workspace.create(tmp_path, files={"d/f.txt": "x"})
    os.chmod(ws.root / "d", 0o500)
    ws.cleanup()
    assert not ws.root.exists()


@pytest.mark.skipif(CAPS.landlock_abi < 4, reason="needs Landlock ABI >= 4")
def test_rlimit_landlock_only_without_namespaces(monkeypatch, workspace, tmp_path):
    """MN5-like case: no user namespaces. Landlock confines the file system and denies TCP;
    stray processes are killed through the per-run environment token."""
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=False, unshare_net=False, unshare_pid=False,
                           landlock_abi=CAPS.landlock_abi, seccomp=CAPS.seccomp)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)
    box = Sandbox(SandboxConfig(backend="auto", require=("net", "fs"), timeout_s=10))
    assert box.backend == "rlimit" and {"net", "fs"} <= box.isolation
    outside = tmp_path / "escape.txt"
    res = run(box.run_python(
        "import socket\ns = socket.socket(); s.settimeout(2)\n"
        "try:\n    s.connect(('127.0.0.1', 22)); print('CONNECTED')\n"
        "except OSError as e:\n    print('blocked', e.errno)\n"
        f"try:\n    open({str(outside)!r}, 'w')\nexcept OSError as e:\n    print('fs blocked')\n",
        workspace))
    assert "CONNECTED" not in res.stdout and "blocked" in res.stdout, res.format()
    assert "fs blocked" in res.stdout and not outside.exists()
    marker = f"oellm_setsid_{uuid.uuid4().hex[:8]}"
    res = run(box.run_bash(f"setsid bash -c 'exec -a {marker} sleep 100' & sleep 0.3; echo ok",
                           workspace))
    assert res.ok
    assert alive(marker) == []


# --------------------------------------------------------------------------- allowed ports


def _listener():
    import socket

    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(8)
    return srv


_CONNECT = (
    "import socket, sys\n"
    "for port in map(int, sys.argv[1:]):\n"
    "    s = socket.socket(); s.settimeout(3)\n"
    "    try:\n"
    "        s.connect(('127.0.0.1', port)); print('CONNECTED', port)\n"
    "    except OSError as e:\n"
    "        print('blocked', port, e.errno)\n"
    "s = socket.socket()\n"
    "try:\n"
    "    s.bind(('127.0.0.1', 0)); s.listen(1); print('BOUND')\n"
    "except OSError as e:\n"
    "    print('bind blocked', e.errno)\n"
)


def _connect_ports(box, ws, ports):
    (ws.root / "c.py").write_text(_CONNECT)
    return run(box.run([box.python, "c.py", *map(str, ports)], ws))


@pytest.mark.skipif(CAPS.landlock_abi < 4, reason="needs Landlock ABI >= 4")
@pytest.mark.parametrize("backend", BACKENDS)
def test_allow_connect_ports(backend, workspace):
    allowed, other = _listener(), _listener()
    try:
        port, other_port = allowed.getsockname()[1], other.getsockname()[1]
        box = Sandbox(SandboxConfig(backend=backend, allow_connect_ports=[port], timeout_s=10))
        assert "net" in box.isolation
        res = _connect_ports(box, workspace, [port, other_port])
        assert f"CONNECTED {port}" in res.stdout, res.format()
        assert f"blocked {other_port}" in res.stdout, res.format()
        assert "BOUND" not in res.stdout and "bind blocked" in res.stdout
    finally:
        allowed.close()
        other.close()


@pytest.mark.skipif(CAPS.landlock_abi < 4, reason="needs Landlock ABI >= 4")
def test_allow_connect_ports_mn5_like(monkeypatch, workspace):
    """No user namespaces: Landlock alone allows the listed port, denies the rest."""
    import oellm_autoexp.rl.sandbox as sb

    fake = sb.Capabilities(bwrap=False, apptainer=False, unshare_net=False, unshare_pid=False,
                           landlock_abi=CAPS.landlock_abi, seccomp=CAPS.seccomp)
    monkeypatch.setattr(sb, "probe_capabilities", lambda *_: fake)
    allowed, other = _listener(), _listener()
    try:
        port, other_port = allowed.getsockname()[1], other.getsockname()[1]
        box = Sandbox(SandboxConfig(backend="auto", require=("net", "fs"),
                                    allow_connect_ports=[port], timeout_s=10))
        res = _connect_ports(box, workspace, [port, other_port])
        assert f"CONNECTED {port}" in res.stdout and f"blocked {other_port}" in res.stdout, \
            res.format()
    finally:
        allowed.close()
        other.close()
