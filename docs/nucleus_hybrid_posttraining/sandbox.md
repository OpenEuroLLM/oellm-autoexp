# RL sandbox: isolation on MN5 and the sandbox service on the rollout nodes

Code: `oellm_autoexp/rl/sandbox.py` (backends, config, probe), `oellm_autoexp/rl/_sandbox_launch.py`
(rlimits, Landlock, seccomp, exec), `oellm_autoexp/rl/sandbox_service.py` (service + client),
`oellm_autoexp/rl/agents.py` (remote mode), `scripts/posttrain/rl/rl_node.sh` (launch).
Tests: `tests/unit/rl/test_sandbox.py`, `test_sandbox_seccomp.py`, `test_sandbox_service.py`,
`test_agents_remote.py`. This file supersedes the "MN5 compute nodes [open]" notes in
`rl_environments.md` §4.

## Threat model

The policy writes arbitrary `bash` / `python` (tool calls, code answers). We assume it may be buggy or
adversarial, for example by reward hacking or by accident (`kill -9 -1`, `pkill python`, `rm -rf ~`, fork
bombs). The goals, in order:

1. **Never hurt the run.** No signal reaches the trainer, vLLM or the service. Nothing outside the episode
   workspace is written. The node's CPUs, processes and memory are not exhausted.
2. **No data leaves and none comes in.** No network except explicitly allowed localhost ports.
3. **No reward tampering.** No access to other episodes, the task files, hidden tests or the verifier's
   nonce (`rewards/code_tests.py`).

Out of scope: kernel exploits. The sandbox runs as our own uid with no privilege boundary beyond
Landlock and seccomp, and an exploit of a kernel bug escapes. The containers we could use for that
boundary (user namespaces, nested apptainer) do not exist on MN5 compute nodes.

## What is isolated on MN5 now

MN5 nodes run RHEL 9 (kernel 5.14.0-687.25.1.el9_8), and the training image has Python 3.12. There are no
user namespaces, no bwrap and no nested apptainer, so the `rlimit` backend is used. It provides
Landlock ABI 6, the seccomp filter and rlimits.

| property (`Sandbox.isolation`) | mechanism on MN5 | verified |
|---|---|---|
| `fs` | Landlock: system dirs + Python prefix read-only (exec allowed), workspace read-write, `/dev/{null,zero,urandom,random,full}`; everything else is unreadable, including `/proc`, `$HOME`, `/gpfs`, `/dev/shm` (Engram tables), `/dev/nvidia*` and `/tmp` | probe + tests, MN5 login (below) |
| `net` | Landlock ABI ≥ 4: every TCP bind/connect is denied except connects to `allow_connect_ports`; seccomp blocks every non-TCP socket (UDP, raw, ICMP, netlink, packet, SCTP, MPTCP) and TCP fast open | tests, MN5 login |
| `signal` | Landlock ABI 6 scope (`LANDLOCK_SCOPE_SIGNAL` + `ABSTRACT_UNIX_SOCKET`): a sandboxed process can only signal processes of its own sandbox run. `kill -9 -1`, `pkill -9 -f`, `kill -9 <trainer pid>` and `kill(pid, 0)` probing of outside pids all fail with EPERM | tests, MN5 login |
| `syscalls` | seccomp denylist (see below), EPERM instead of kill | tests, MN5 login |
| `pid` | **not available** (no pid namespace). `ps` fails anyway because `/proc` is unreadable | probe |
| resources | RLIMIT_CPU / AS / FSIZE / NOFILE / CORE per command; RLIMIT_NPROC = the uid's current task count + `nproc_headroom` (512) bounds fork bombs; wall-clock timeout kills the process group plus setsid escapees (environment token) | tests |

`/proc` findings (MN5 login, inside the image): listing `/proc`, reading `/proc/1/cmdline` and reading
the parent's `/proc/<pid>/environ` all fail with EACCES. `ps -e` exits 47 ("mount -t proc proc /proc").
Python runs normally: threads, fork and subprocess all work. Python's `subprocess` falls back to closing
fds without `/proc/self/fd`. The sandbox's own housekeeping (the token
kill, the nproc count) runs outside the sandbox and still reads `/proc`.

### Seccomp filter (`_sandbox_launch.seccomp_program`)

The filter is classic BPF built by hand with ctypes; there is no libseccomp. Syscall tables cover x86_64 (MN5)
and aarch64 (JUPITER), and both are checked against the kernel uapi headers in the tests. A syscall from a
foreign `AUDIT_ARCH` (e.g. i386 `int 0x80`) **kills** the process. The x32 ABI is denied. The rest is
default-allow, and these return **EPERM**:

- **Always:**
  - `ptrace`, `process_vm_readv/writev`, `kcmp`, `pidfd_getfd`;
  - `perf_event_open`, `bpf`, `userfaultfd`, `io_uring_*`;
  - keyrings (`keyctl`, `add_key`, `request_key`);
  - `mount`, `umount2`, `pivot_root`, `chroot`, the new mount API (`open_tree`, `move_mount`, `fs*`,
    `mount_setattr`);
  - `unshare`, `setns`;
  - `kexec_*`, `reboot`, the `*_module` calls, `swapon/off`, `acct`, `quotactl(_fd)`;
  - clock setting (`clock_settime`, `settimeofday`, `adjtimex`, `clock_adjtime`);
  - `syslog`, `name_to_handle_at`, `open_by_handle_at`, `fanotify_init`, `lookup_dcookie`, `vhangup`;
  - on x86 only: `iopl`, `ioperm`, `uselib`.
- **Conditional:**
  - `personality`: only query or PER_LINUX.
  - `kill` / `tkill` / `tgkill` with pid −1. Without signal scope or a pid namespace, `kill` of any
    foreign process group is also denied (pid < −1 and ≠ −own pgid).
  - `socket`: only AF_INET / AF_INET6 with SOCK_STREAM and protocol 0 or TCP. AF_UNIX is denied unless
    `allow_unix_sockets` (see below); `socketpair` is always allowed.
  - `sendto` / `sendmsg` / `sendmmsg` with MSG_FASTOPEN: an implicit connect that bypasses Landlock's
    connect hook.
  - `clone` with namespace flags.
- **`clone3`:** returns ENOSYS. Its flags are behind a pointer, and glibc falls back to `clone`.

**AF_UNIX is off by default (`allow_unix_sockets: false`).** Landlock's file-system rules do not cover
*connecting* to an existing pathname UNIX socket. vLLM's ZMQ `ipc://` sockets live in `/tmp`, and a model
that guessed a name could talk to the engine. Abstract sockets are scoped by ABI 6. Turn it on only for
tasks that need e.g. `multiprocessing.Manager`.

### Kernels with older Landlock ABIs

| kernel | what changes |
|---|---|
| ABI < 6 (e.g. this workstation: 6.8 = ABI 4) | No signal scope. `signal` then requires a pid namespace, which bwrap and `unshare` provide locally. The seccomp filter still stops `kill(-1)` and foreign process groups, but a positive pid of an outside process can be signalled if guessed. The service on the vLLM nodes keeps the trainer out of reach anyway. |
| ABI < 4 | No TCP rules. `net` needs a network namespace, and `allow_connect_ports` cannot be honoured. |
| ABI 0 | No `fs`. |

`require` (default `[net, fs, signal, syscalls]`) makes `Sandbox()` raise `SandboxUnavailable` instead of
silently running weaker. Apptainer tasks (a per-task SIF) provide `net, fs, pid, signal` but no seccomp of
ours, so set `require: [net, fs, pid]` for them.

### Allowed ports (interface for the network emulation)

`SandboxConfig.allow_connect_ports: [8765, ...]` adds Landlock `LANDLOCK_RULE_NET_PORT` connect rules.
Proxy addresses come in through `SandboxConfig.env` (`http_proxy=http://127.0.0.1:8765`).

- Landlock filters by **port only**. An allowed port is reachable on every host the network routes to,
  including other compute nodes. Bind stays denied.
- With ports set, the rlimit / bwrap backends keep the host network namespace, because a fresh one could
  not reach the host's 127.0.0.1. They rely on Landlock net + seccomp instead.
- `net` is then reported only if Landlock ABI ≥ 4 *and* seccomp are active, since UDP would otherwise
  stay open.
- Apptainer (`--network none`) cannot reach host ports.

## Remote sandbox service (tools run on the vLLM nodes)

Megatron-RL collects rollouts in the trainer's process. Before this change every tool call and code
verifier ran next to trainer rank 0. Now:

```
trainer (agents.py) ── RemoteToolSet / SandboxPool ──HTTP──> sandbox_service on vLLM node k
   web / mock-API tools stay here                              ├─ workspaces in $TMPDIR/oellm_sbx_<uid>_8400
   episode pinned to one server                                ├─ fs tools (in-process, path-checked)
                                                               ├─ bash / python -> Sandbox (rlimit + Landlock + seccomp)
                                                               └─ verifiers needing the workspace (fs_state, command, code)
```

- **Server** (`python -m oellm_autoexp.rl.sandbox_service serve`): stdlib only
  (`ThreadingHTTPServer` + one asyncio loop that owns all sandboxed processes), so it runs in the image's
  Python.
  - Routes: create workspace (inline files and/or a tar `archive` path on GPFS), call a tool, verify,
    snapshot, delete, a stateless `/verify` for single-turn code rewards, `/health` and `/stats`.
  - Bearer-token auth on everything except `/health`. The service listens on the cluster network, and
    other MN5 users must not get code execution as us.
  - One global semaphore (`--max-concurrency`, default 32) limits commands running at once.
  - `--max-workspaces` (512, then 503) and idle GC (`--idle-ttl-s` 3600 s).
  - `--cpus last:32` pins the service and therefore every sandboxed command to the last 32 cores. vLLM
    nodes have 80, and the vLLM server stays unpinned unless `RL_VLLM_CPUS` is set. A sandboxed process
    can still widen its own affinity with `sched_setaffinity`, so the pin is soft.
  - The workspace root is node-local (`$TMPDIR` or `/tmp`); the service warns if it is on `/gpfs`.
- **Isolation belongs to the service.** Backend, `require`, seccomp, paths, `allow_connect_ports` and
  `env` come only from `--sandbox-config` (`RL_SANDBOX_CONFIG`). A client may send only the per-command
  limits `timeout_s, cpu_time_s, memory_mb, file_size_mb, max_output_bytes, workspace_quota_mb,
  max_open_files`, which are capped. The agent warns once if its env config sets isolation keys that remote
  mode ignores.
- **Client** (`SandboxPool`, `RemoteWorkspace`, `RemoteToolSet`):
  - Routing: a new workspace goes to the endpoint with the fewest open episodes of this process, with ties
    broken by a hash of the problem id. Refused connections mark an endpoint down for 30 s and try the
    next; a full server (503) also tries the next.
  - If no server takes the episode, the client raises `SandboxServiceUnavailable` (**fail loudly**),
    unless the env sets `sandbox_fallback_local: true`.
  - Tool errors come back as `Error: ...` strings for the model.
  - A server lost mid-episode (unreachable / 404) ends the episode (`ctx.fatal`). The episode records
    `info["infra_error"]` so these rollouts can be filtered; reward 0 for now.
  - Tool calls are never retried, because they are not idempotent.
- **Agents:** `OellmToolUseAgent` and `OellmVerifiableAgent` (code rewards) switch to remote mode when
  `sandbox_endpoints` (env arg: comma list or `@file`) or `$OELLM_RL_SANDBOX_ENDPOINTS` is set. Web-only and
  mock-API-only episodes need no workspace and create none. Tasks with an apptainer `image` are refused in
  remote mode, because there is no nested apptainer on MN5.

### Running it

`rl_node.sh` (RL jobs; `RL_SANDBOX=1` is the default):

1. On every vLLM node it starts the service before `vllm_server.sh`, with a fresh 24-byte token per node.
2. After vLLM is healthy, it checks the service's `/health` and appends `http://<host>:8400 <token>` to
   `$RL_RUN_DIR/sandbox_endpoints.<job>_<step>`. The file is written with umask 077, so it is mode 600.
3. It restarts a dead service on the same port and token, up to 20 times.
4. The trainer waits for one line per vLLM node and exports `OELLM_RL_SANDBOX_ENDPOINTS=@<file>`.

| knob | default | meaning |
|---|---|---|
| `RL_SANDBOX` | 1 | 0 = tools on the trainer (debugging only) |
| `RL_SANDBOX_PORT` | 8400 | service port |
| `RL_SANDBOX_CONCURRENCY` | 32 | concurrent commands per node |
| `RL_SANDBOX_CPUS` | `last:32` | `last:N`, `first:N` or `40-79` |
| `RL_SANDBOX_CONFIG` | – | JSON `SandboxConfig` overrides (ports, env, limits, `allow_unix_sockets`) |
| `RL_VLLM_CPUS` | – | `taskset` list for the vLLM server |
| `RL_ROLLOUT_NODE_HOOK` | – | background command on every rollout node, e.g. a node-local web / replay proxy that sandboxed code reaches via `allow_connect_ports` |

By hand:

```bash
OELLM_RL_SANDBOX_TOKEN=$(openssl rand -hex 24) python -m oellm_autoexp.rl.sandbox_service serve \
    --port 8400 --max-concurrency 32 --cpus last:32 --sandbox-config '{"allow_connect_ports": [8765]}'
python -m oellm_autoexp.rl.sandbox_service check @$RL_RUN_DIR/sandbox_endpoints.<job>_<step>   # /stats of all
python -m oellm_autoexp.rl.sandbox --probe                                                     # node capabilities
```

The web tools (`web_search` / `web_fetch`) still run on the trainer against the offline-web service, as
before. Network emulation for sandboxed processes needs its proxy on the vLLM nodes: use
`RL_ROLLOUT_NODE_HOOK` together with `RL_SANDBOX_CONFIG` ports + env.

## Config keys (`SandboxConfig`, new in this change)

| key | default | |
|---|---|---|
| `require` | `[net, fs, signal, syscalls]` | was `[net, fs, pid]`; `pid` is still available as a stricter requirement |
| `seccomp` | true | install the denylist (rlimit, bwrap) |
| `allow_unix_sockets` | false | permit `socket(AF_UNIX)` |
| `allow_connect_ports` | `[]` | TCP connect allowlist (Landlock ABI ≥ 4) |
| `nproc_headroom` | 512 | rlimit backend without pid namespace: RLIMIT_NPROC = current uid tasks + headroom |

The bwrap backend now runs the launcher *inside* bwrap: it is bound read-only at `/.oellm_sandbox_launch.py`.
Bwrap itself needs the namespace and mount syscalls that the filter denies.

## Test results

**Workstation** (x86_64, kernel 6.8, Landlock ABI 4, bwrap available): `python -m pytest tests/unit/rl`
passes in full. Skipped there:

- ABI-6 scope tests;
- the apptainer live test;
- rl_utils consumption checks, which need Python ≥ 3.12.

The BPF interpreter test checks both the x86_64 and the aarch64 filter decisions. The tables match the
uapi headers (`asm/unistd_64.h`, `asm-generic/unistd.h`).

**MN5 login node** (alogin2, x86_64, kernel 5.14.0-687.25.1.el9_8, Landlock ABI 6). The runs used
`singularity exec` of `MegatronTraining-hybrid-ep_x86_64_202610161948.sif` with Python 3.12 and pytest from
`$HYB/pylibs_ep`, on snapshot `autoexp_sbx`, CPU only. Each file ran in its own process, at most about 40 s
CPU per process:

| file | result |
|---|---|
| `test_sandbox_seccomp.py` | 11 passed, 1 skipped (alternative header path). Includes both ABI-6 scope tests, with and without the filter: the sibling outside the sandbox survives `kill -9 <pid>`, `kill(-1)`, `kill(-pgid)`, `pkill -u $USER` and (behind the filter) `kill -9 -1` |
| `test_sandbox.py` | 17 passed, 1 skipped (apptainer live) |
| `test_sandbox_service.py` | 13 passed |
| `test_agents_remote.py` | 4 passed, incl. the Megatron rl_utils consumption check (Python 3.12) |
| `test_tools.py` / `test_agents.py` | 10 passed / 9 passed, 1 skipped (tokenizer not staged) |

**Service CLI smoke test on MN5** (`serve` exactly as rl_node.sh starts it, `--cpus last:8`, token auth):

- `/health` is public; `/stats` without the token returns 401.
- `check @endpoints` returns 200.
- Remote commands:
  - `python3 x.py` → 45;
  - `cat /proc/1/cmdline` → Permission denied;
  - `ls /dev/shm /gpfs` → Permission denied;
  - `kill -9 -1` → Operation not permitted;
  - `kill -9 <sibling pid>` → Operation not permitted;
  - `pkill -9 -u $(id -u) python` → rc 1 (it cannot even list `/proc`);
  - UDP socket → EPERM;
  - `taskset -pc $$` → 152-159 (the pinned cores).
- The `command` verifier returns 1.0, and the sibling and the service are still alive.
- The workspace root defaulted to the node-local `$TMPDIR` (`/scratch/tmp/oellm_sbx_<uid>_<port>`).
- The endpoints file came out `-rw-rw----` despite `umask 077`, because of the GPFS default ACL.
  rl_node.sh therefore also runs `chmod 600`.

**JUPITER login node** (aarch64, kernel 5.14.0-687.66.1.el9_8 64k pages, Landlock ABI 6; host Python 3.12,
not inside a container; a minimal copy of `sandbox.py` + `_sandbox_launch.py`): the probe gives the same picture
as on MN5 (`isolation=['fs', 'net', 'signal', 'syscalls']`). `test_sandbox.py` + `test_sandbox_seccomp.py`:
27 passed, 3 skipped (x86 header paths, apptainer live). This includes the live aarch64 filter and the
signal-scope kill tests.

`python -m oellm_autoexp.rl.sandbox --probe` on MN5 (login node, in the image):

```
bwrap=False apptainer=False unshare_net=False unshare_pid=False landlock_abi=6 seccomp=True arch=x86_64
backend=rlimit isolation=['fs', 'net', 'signal', 'syscalls']
NET tcp 1.1.1.1:53: blocked (PermissionError: [Errno 13] Permission denied)
NET udp socket: blocked (PermissionError: [Errno 1] Operation not permitted)
NET raw/netlink socket: blocked (PermissionError: [Errno 1] Operation not permitted)
NET unix socket: blocked (PermissionError: [Errno 1] Operation not permitted)
NET socketpair: ALLOWED 2
FS write /etc: blocked (OSError: [Errno 30] Read-only file system: '/etc/oellm_probe')
FS read host $HOME: blocked (PermissionError: [Errno 13] Permission denied: '/home/eit/eit847786')
FS read /dev/shm: blocked (PermissionError: [Errno 13] Permission denied: '/dev/shm')
PROC list /proc: blocked (PermissionError: [Errno 13] Permission denied: '/proc')
PROC read /proc/1/cmdline: blocked (PermissionError: [Errno 13] Permission denied: '/proc/1/cmdline')
PROC read parent environ: blocked (PermissionError: [Errno 13] Permission denied: '/proc/1164731/environ')
PROC ps -e: blocked (OSError: ps exit 47: Error, do this: mount -t proc proc /proc)
SIG kill(parent, 0): blocked (PermissionError: [Errno 1] Operation not permitted)
SIG kill(1, 0): blocked (PermissionError: [Errno 1] Operation not permitted)
SYS ptrace(TRACEME): blocked (PermissionError: [Errno 1] Operation not permitted)
SYS unshare(NEWUSER): blocked (PermissionError: [Errno 1] Operation not permitted)
SYS python threads: ALLOWED 42
```

## Open items

- **Compute nodes:** the probe and tests ran on the MN5 *login* node (same RHEL 9 image family). Run the probe
  once inside an RL job on a vLLM node before trusting `require`; the service logs its isolation at start.
- **JUPITER (aarch64):** the filter and scope ran live on the login node only, with the host Python
  (2026-12-29 recheck: `rlimit` backend, Landlock ABI 6, seccomp; `bwrap`/`unshare` fail because there are no
  user namespaces; `apptainer` is installed). They have not run inside a JUPITER training image or with the
  service. The first 16-node e-ext test allocation must run the probe, sandbox tests and sandbox-service smoke
  on a compute node before agentic trace generation is trusted.
- **Infra-error episodes** get reward 0 and `info.infra_error`. They should probably be dropped from the
  GRPO group instead, which needs a Megatron-RL hook.
- **Resource sharing on the vLLM node:** memory is bounded only per process (RLIMIT_AS 2 GB × up to 32
  commands). There is no cgroup, so a node-wide memory cap is not possible without Slurm support.
