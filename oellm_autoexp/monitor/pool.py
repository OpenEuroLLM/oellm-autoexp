"""Sub-SLURM jobs: one allocation ("host") runs a sequence of sub-jobs ("runs").

SLURM only controls the allocation. What runs inside it is decided by the
monitor on the login node, through files on the shared filesystem:

* a **host** is an ordinary SLURM job whose batch shell runs
  ``scripts/pool/supervisor.sh``. The supervisor does nothing on its own: it
  runs the runs the monitor ASSIGNS to it, one ``srun`` step at a time, and
  reports what happened in files;
* a **run** is one attempt of an ordinary autoexp job (one resolved config,
  its own slurm settings, its own log). It is rendered on the login node, like
  any sbatch script, into a *step script*: the job's own template with the
  ``#SBATCH`` header commented out and ``srun`` pinned to the nodes the
  supervisor hands it;
* the :class:`PoolManager` is the monitor-side half. It implements the
  ``JobClientProtocol`` for runs (``submit`` = enqueue, ``cancel`` = stop file,
  ``squeue`` = status from the run's files), so a run is a normal
  :class:`~oellm_autoexp.monitor.loop.JobRecord` and every existing log event,
  condition and RestartAction keeps working. It also schedules: assigns
  queued runs to idle hosts, keeps hosts submitted, hands a run over from an
  old host to a freshly started one, and retires idle hosts.

Pool directory layout (everything a human needs is ``ls`` + ``cat``)::

    <pool>/pool.json             name, session dir, PoolHostConfig (written by run_autoexp / pool_ctl)
    <pool>/pool.env              the same config as shell variables, sourced by the supervisors
    <pool>/host_definition.json  the host job (SlurmJobConfig) every host is cloned from
    <pool>/state.json            monitor-owned: closed flag, host counter
    <pool>/monitor.alive         mtime = last monitor tick (supervisors exit when idle and this is stale)
    <pool>/exclude_nodes         pool-wide node exclusions, honoured at every step launch
    <pool>/ledger.tsv            one line per run start / end, appended by the supervisors
    <pool>/requests/*.json       pool_ctl -> monitor (cancel, close, open, drain)
    <pool>/slurm-<jobid>.log     a host's main log (supervisor lines)
    <pool>/slurm-<jobid>.<k>-<name>.log -> the k-th run of that host's own log (symlink)
    <pool>/hosts/<hid>/          info.env, alive, state, assign/<rid>, control/{exit,drain}, exited
    <pool>/runs/<rid>/           step.sh, meta.env, run.json, assigned, started, rc, stop, preempt

A run's status is a pure function of its directory:

    rc present        -> by its reason: COMPLETED / FAILED / CANCELLED / PREEMPTED / TIMEOUT
    started, no rc    -> RUNNING (the manager writes rc "-1 host_lost" once the host is gone)
    otherwise         -> PENDING (queued, or assigned and not yet launched)
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from compoconf import asdict, parse_config

from oellm_autoexp.monitor.submission import SlurmJobConfig, dump_job_config
from oellm_autoexp.monitor.utils.paths import expand_log_path

if TYPE_CHECKING:  # pragma: no cover
    from oellm_autoexp.monitor.loop import JobFileStore, JobRecord, MonitorLoop
    from oellm_autoexp.slurm_gen.schema import SlurmConfig

LOGGER = logging.getLogger(__name__)

# The rank processes Megatron's --exit-signal-handler listens on are the DIRECT
# CHILDREN of the torchrun / ft_launcher elastic agents. Signalling the agents
# instead makes them tear their workers down ~30 s later, before the exit
# checkpoint is written (templates/jupiter_relay.sbatch, smoke 1691088). The
# pattern anchors on the python executable because the srun task's bash and the
# apptainer wrapper carry the same words in their command lines.
DEFAULT_RANK_PATTERN = r"^[^ ]*python[^ ]*( +-[A-Za-z]+)* +(-m +torch\.distributed\.run|[^ ]*/(torchrun|ft_launcher))( |$)"

POOL_ROLE_HOST = "host"

# rc reason -> monitor status
_REASON_STATUS = {
    "completed": "COMPLETED",
    "failed": "FAILED",
    "launch_failed": "FAILED",
    "cancelled": "CANCELLED",
    "preempted": "PREEMPTED",
    "host_lost": "PREEMPTED",
    "insufficient_nodes": "PREEMPTED",
    "timeout": "TIMEOUT",
}

ACTIVE_HOST_STATES = frozenset(
    {"PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "REQUEUED", "RESIZING"}
)


@dataclass
class PoolHostConfig:
    """How a pool behaves. Lives in ``job.pool_host`` of a HOST config.

    Two typical shapes:

    * speed ablations / interactive queue: ``max_hosts_running: 1``,
      ``keep_pending: 0``, ``min_hosts: 1`` -- one allocation that works through
      the queue and stays reachable while you look at results and enqueue more;
    * continuous training without queue gaps: ``max_hosts_running: 1``,
      ``keep_pending: 1``, ``handover: true`` -- a successor allocation always
      waits in the queue (accumulating age priority, no dependency); when it
      starts, the current run is stopped gracefully on the old host (checkpoint
      save) and continues on the new one, and the old allocation is released.
    """

    name: str = ""
    # hosts allowed to run at the same time; with handover, the oldest beyond
    # this number is retired as soon as a newer one is up
    max_hosts_running: int = 1
    # extra hosts kept waiting in the SLURM queue while there is work
    keep_pending: int = 0
    # hosts kept submitted even without work (until `pool_ctl close`)
    min_hosts: int = 0
    handover: bool = False
    # Handover is worth one save + one startup only if the old host has already
    # used a good part of its allocation: a host younger than this is not retired
    # (the newer host waits for it, and is not released as idle meanwhile).
    # Without it a short queue makes runs ping-pong between fresh allocations
    # (JUPITER 2026-10-26: successors started every 3-4 min).
    handover_min_age_s: float = 1800.0
    # A host that cannot run any queued job (too few usable nodes, too little time left) is
    # released only once that has lasted this long: right after a run ends, nodes can show
    # as completing/not responding for a poll or two (JUPITER 2026-11-05: a preempt for a node
    # check read 507 of 514 usable and released a held 516-node allocation at once). This holds
    # for hosts within min_hosts too: a held host that cannot run the job only idles, and
    # min_hosts submits its replacement (JUPITER 2026-11-09 20:53: host075 at 511 of 512 usable,
    # held and idle until released by hand).
    insufficient_grace_s: float = 900.0
    # A newer host that starts while the run's host is still younger than handover_min_age_s
    # (the "block time"): False -- it waits until that host is old enough, then takes the run
    # (not released as idle meanwhile); True -- it never takes the run during the block time and
    # is released like any idle host after idle_exit_s, a standby until then (if the running host
    # fails meanwhile, the run moves to it). JUPITER 2026-11-06: two queued hosts started 3 min
    # apart and the run was handed over twice.
    handover_release_newer: bool = False
    # How long such a block-time newcomer is kept as a standby before it is released (seconds
    # since it started); < 0 = like any idle host, after idle_exit_s. 0 = at once: a standby is
    # used only if the running host fails within that window (JUPITER 2026-11-07: six standbys,
    # ~520 GPU-h idle each, none used), so with a short queue it is mostly idle compute.
    block_standby_s: float = -1.0
    # Successor gate (empty-cluster regime): while a host trains the run and its block time
    # (handover_min_age_s) is not over, a new host is submitted only if `sbatch --test-only`
    # predicts it starts no earlier than `successor_lead_s` before the block ends -- else the
    # monitor keeps polling every `successor_test_interval_s`. From `block end - lead` on it is
    # submitted whatever the estimate (a successor is queued by the time a switch is allowed).
    # In a full cluster the estimate is late and the host is submitted at once (it ages).
    # JUPITER 2026-11-07: four successors started inside the block and were released at once.
    successor_test_start: bool = False
    successor_test_interval_s: float = 600.0
    successor_lead_s: float = 900.0
    # Successor ADMISSION CONTROL (closed loop, replaces successor_test_start/successor_delay_s):
    # every poll the monitor asks SLURM what start a new host would get (`sbatch --test-only`,
    # corrected by the bias it measured itself) and compares it with the block end (run host
    # start + handover_min_age_s):
    #   * submit once that start lies after the block end plus `successor_wait_margin_s` (a
    #     guard against the estimator's own error) -- the host then ages in the queue instead of
    #     starting inside the block;
    #   * a queued host whose start would fall inside the block is cancelled (its queue age is
    #     lost with it -- `scontrol hold` is no alternative: JUPITER resets a held job's
    #     priority to 0 and it does not age, probe 2026-11-17 19:57-21:00);
    #   * a decision must hold for `successor_debounce` polls, and a queued host is left alone
    #     within `successor_min_pending_s` of its submission.
    # A host that starts early anyway is given back by the supervisor in ~3 s
    # (AUTOEXP_NOT_BEFORE_TS). JUPITER 2026-11-17: `--test-only` was hours late, so the estimate
    # is only trusted after the measured bias is removed.
    successor_admission: bool = False
    # the predicted start must be at least this far past the block end before a host is
    # submitted (guard against the estimator's error: JUPITER 2026-11-17 it was hours late)
    successor_wait_margin_s: float = 900.0
    # a queued host whose predicted start is earlier than block end - this is hopeless for the
    # handover and is parked/cancelled (0: never, only submit decisions are gated)
    successor_cancel_floor_s: float = 14400.0
    # consecutive polls a submit/wait decision must hold
    successor_debounce: int = 2
    # no hold/cancel within this many seconds of a host's submission
    successor_min_pending_s: float = 300.0
    # after a host was released for starting too early, submit nothing for this long (the loop
    # of submit -> early start -> release -> submit is what costs allocations, not one event)
    successor_retry_s: float = 600.0
    # PARKED successors (successor_nice > 0): the pool submits its keep_pending hosts with
    # `#SBATCH --nice=<successor_nice>`, so they sit behind other users' work while they keep
    # accruing queue age (nice is a 1:1, reversible priority offset that resets nothing --
    # JUPITER probe 2026-11-19, same as MareNostrum 5). They are promoted to nice 0
    # `successor_promote_lead_s` before the block end, or as soon as the run has no host.
    # Nice cannot stop a job in an idle cluster; it only keeps us out of the way of contenders.
    successor_nice: int = 0
    successor_promote_lead_s: float = 1800.0
    # Every successor_probe_interval_s the monitor asks `sbatch --test-only` (read-only, plus the
    # measured bias) when a NEW host would start, and unparks a successor early when that start
    # lies past the transition point (wall clock - promote_lead, or the block end with handover):
    # the host then builds real priority instead of waiting behind our own nice value. A
    # `scontrol update Nice` peek is NOT used: JUPITER publishes no start estimate for an
    # existing job (squeue --start N/A, StartTime unknown) and the peek can start the host early
    # (probe 2026-11-20 14:02: 590 idle nodes, priority 56k -> 356k and back, no estimate).
    successor_probe_interval_s: float = 1800.0
    # A promoted successor whose SETTLED start still lies more than this before the block end
    # would start mid-run and be released as a standby, so the next probe parks it again
    # (JUPITER 2026-12-02 14:12: host264 unparked, start estimated 22:45, block end 02:51).
    # 0 disables the re-park.
    successor_early_window_s: float = 7200.0
    # After a promotion, ignore the start estimate for this long: SLURM needs several
    # scheduler cycles to publish a usable value, and a single poll is not a measurement
    # (JUPITER 2026-12-02: 22:45 at the first poll, 16:51 an hour later).
    successor_settle_s: float = 300.0
    # A SLURM requeue (prologue health check failure, node failure) rewrites the job's
    # SubmitTime and therefore RESETS its queue age -- the asset a parked successor is meant to
    # build (JUPITER 2026-11-21: host216 at 04:23, host219 at 18:06, both after a prologue
    # failure; their unparked priority fell ~5k below an untouched host). So the candidate is
    # chosen by its LIVE priority (sprio prio + nice), not by the pool's submit time, and a
    # detected requeue re-selects: the promoted host is parked again and the parked host with
    # the highest unparked priority takes its place.
    successor_reselect: bool = True
    # Keep the unparked candidate the best one even when no submit time changed: a requeue that
    # happened before the monitor saw the job (its baseline) is invisible to the change test,
    # so every poll compares the promoted host with the parked ones and switches on a clear
    # margin (priority points) -- no flapping on noise.
    successor_rebalance_margin: float = 2000.0
    # reuse a `--test-only` estimate for this long
    successor_est_ttl_s: float = 240.0
    # Hold the pool's runs (`pool_ctl set hold_runs=true`): nothing is assigned, a host with
    # nothing to run is released at once instead of after idle_exit_s, and no new host is
    # submitted; hosts already queued stay queued (they keep their queue age). For a cluster in a bad state (JUPITER 2026-11-08:
    # congested fabric, every allocation at ~20-60% speed for 8 h).
    hold_runs: bool = False
    # Cancel queued hosts the pool no longer needs (keep_pending lowered, work gone, an account's
    # share shrank when another host started). False: never cancel a queued host automatically --
    # its queue age is the point (JUPITER 2026-11-05: the 2+2 account split cancelled e-sta hosts
    # each time one started). New hosts are then only submitted while the total is below target.
    # `pool_ctl close` still cancels queued hosts.
    cancel_surplus_queued: bool = True
    # Queue the keep_pending successors only once every running host is this old.
    # 0 = right away (maximum age priority; right for long queues). For short
    # queues set it to roughly (wall time - expected queue wait).
    successor_delay_s: float = 0.0
    # an idle host with nothing to do is released after this long
    idle_exit_s: float = 1200.0
    # a supervisor releases an idle host on its own once the monitor has been
    # silent this long (dead man's switch, so a dead monitor costs no GPU-hours)
    monitor_dead_exit_s: float = 1800.0
    # do not start a run on a host with less allocation time left than this
    min_remaining_s: float = 900.0
    # SIGTERM -> hard kill grace for a cancelled run, and for a preempted one
    # (preemption saves a checkpoint, which takes minutes at scale)
    stop_grace_s: float = 120.0
    preempt_grace_s: float = 900.0
    # UNHEALTHY requeues of one job (lost host, host without enough nodes) before
    # it is given up; healthy ones (handover, wall clock, pool_ctl preempt) are
    # unlimited, a continuous run has one per segment
    max_attempts: int = 20
    # a RUNNING host whose supervisor heartbeat is older than this is cancelled
    host_stale_s: float = 900.0
    # supervisor poll period
    poll_s: float = 10.0
    rank_pattern: str = DEFAULT_RANK_PATTERN
    # Several SLURM accounts, in order of preference ("cns144,ehpc533"; empty = the host
    # definition's own). Each host is submitted under one of them; a run's steps simply use
    # the allocation they land in. The FIRST account keeps the usual queued hosts
    # (keep_pending successors age in its queue); every other one gets queued hosts only
    # while nothing runs, or once the running hosts have less than `fallback_lead_s` left
    # (0: always -- the accounts race, and the first host to start takes the run).
    host_accounts: str = ""
    fallback_lead_s: float = 0.0
    # queued hosts each non-first host_accounts account holds (its insurance hosts age in that
    # account's queue); raise it to keep several aging there too
    fallback_hosts: int = 1
    # Budget cut (JUPITER: an account out of budget drops to QOS lowcont/nocont -- 6 h wall,
    # lower priority). Every qos_check_s (0 = never) the pool reads each host account's
    # default QOS and its MaxWall (sacctmgr). An account whose QOS caps below the host's wall
    # time is "capped": its new hosts are submitted with the cap as wall time, and its queued
    # hosts are shortened in place (scontrol update TimeLimit/QOS -- their queue age is kept,
    # nothing is cancelled). While any account is capped and capped_queued_per_account > 0,
    # every host account keeps that many hosts queued (instead of keep_pending,
    # fallback_hosts and max_own_hosts): at low priority hosts start rarely, so several age
    # in each queue.
    qos_check_s: float = 0.0
    capped_queued_per_account: int = 0
    # ADOPTED hosts (pool_ctl adopt: an ordinary queued job whose own step is held by the
    # adoption hook): stop the runs this long before the job's own end time (it has no
    # B:USR1), and cancel the job when it runs but the hook's start marker has not
    # appeared within adopt_hook_timeout_s (the hook did not engage: its own training must
    # not proceed)
    adopt_stop_margin_s: float = 1800.0
    adopt_hook_timeout_s: float = 90.0
    # hosts the pool submits itself (-1: as many as the settings above ask for; 0: none, the
    # pool only uses adopted jobs)
    max_own_hosts: int = -1
    # the monitor stays up while the pool is open (not `pool_ctl close`d), also with no work:
    # a pool that is used in bursts (speed tests) otherwise loses its monitor when it runs empty,
    # and the next `run_autoexp --pool --no-monitor` enqueue sits unscheduled
    keep_monitor: bool = False
    # runs a host executes side by side on disjoint nodes (packing small jobs into one
    # allocation, e.g. three 8-node runs in a 33-node host); 1 = one run per host
    max_runs_per_host: int = 1
    # one run per job across pools (job.metadata.pool_singleton): a run in a pool of higher
    # priority supersedes the holder in a pool of lower priority, whatever their sizes (equal
    # priority: the run on more nodes supersedes). E.g. the pool on the budget to use first.
    singleton_priority: int = 0
    # pre-run node check (off when empty): run once per usable node, as one step, before a run
    # starts on an idle host; output lines in scripts/nodecheck.sh's format. Nodes reporting
    # FAIL or nothing, then -- as far as the spare nodes allow -- the slowest (gemm_tflops more
    # than precheck_slow_tolerance below the median) are excluded for the rest of the
    # allocation (scripts/pool/precheck_verdict.py).
    precheck_command: str = ""
    precheck_timeout_s: float = 600.0
    precheck_slow_tolerance: float = 0.10
    # after a run that did not complete normally: wait up to settle_timeout_s for its step to
    # leave SLURM and its nodes' GPUs to drop below settle_gpu_mib in use; still busy -> excluded
    settle_timeout_s: float = 600.0
    settle_gpu_mib: int = 2048
    # more nodes than this still busy after settle_timeout_s is systemic (leftovers that could
    # not be killed), not a few bad nodes: exclude none rather than strand the next run
    settle_max_exclude: int = 8


def host_accounts(cfg: PoolHostConfig) -> list[str]:
    return [a.strip() for a in (cfg.host_accounts or "").split(",") if a.strip()]


# ---------------------------------------------------------------------------
# small file helpers
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def read_env_file(path: Path) -> dict[str, str]:
    """Parse the ``KEY=value`` files the supervisor writes (values may be
    shell-quoted)."""
    text = _read(path)
    out: dict[str, str] = {}
    if not text:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        try:
            parts = shlex.split(value)
            out[key.strip()] = parts[0] if parts else ""
        except ValueError:
            out[key.strip()] = value
    return out


def write_env_file(path: Path, values: dict[str, Any]) -> None:
    lines = [f"{k}={shlex.quote(str(v))}" for k, v in values.items()]
    _atomic_write(path, "\n".join(lines) + "\n")


def parse_slurm_time(value: str | None) -> float | None:
    """SLURM time string -> seconds. ``None``/"UNLIMITED" -> None.

    Accepts M, M:S, H:M:S, D-H, D-H:M, D-H:M:S.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.upper() in ("UNLIMITED", "INFINITE", "NONE"):
        return None
    days = 0
    if "-" in text:
        d, text = text.split("-", 1)
        days = int(d)
        parts = [int(p) for p in text.split(":")]
        while len(parts) < 3:
            parts.append(0)
        h, m, s = parts[:3]
    else:
        parts = [int(p) for p in text.split(":")]
        if len(parts) == 1:
            h, m, s = 0, parts[0], 0
        elif len(parts) == 2:
            h, m, s = 0, parts[0], parts[1]
        else:
            h, m, s = parts[:3]
    return float(days * 86400 + h * 3600 + m * 60 + s)


def format_slurm_time(seconds: float) -> str:
    """Seconds -> SLURM time string (H:MM:SS, D-HH:MM:SS from a day on)."""
    total = int(seconds)
    days, rest = divmod(total, 86400)
    h, rest = divmod(rest, 3600)
    m, s = divmod(rest, 60)
    return f"{days}-{h:02d}:{m:02d}:{s:02d}" if days else f"{h}:{m:02d}:{s:02d}"


def read_account_qos(
    account: str, partition: str | None
) -> tuple[str, float | None, set[str]] | None:
    """(default QOS, its MaxWall in seconds or None, the QOSes allowed) of this
    user's association with ``account`` (the row of ``partition``, else the
    partition-less one); None when sacctmgr fails or knows no such
    association."""
    user = os.environ.get("USER") or ""
    try:
        out = subprocess.run(
            [
                "sacctmgr",
                "-n",
                "-P",
                "show",
                "assoc",
                f"user={user}",
                f"account={account}",
                "format=partition,qos,defaultqos",
            ],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
        rows = [line.split("|") for line in out.splitlines() if line.count("|") == 2]
        row = next((r for r in rows if partition and r[0] == partition), None)
        row = row or next((r for r in rows if not r[0]), None) or (rows[0] if rows else None)
        if row is None or not row[2]:
            return None
        qos = row[2]
        wall = (
            subprocess.run(
                ["sacctmgr", "-n", "-P", "show", "qos", qos, "format=maxwall"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            .stdout.strip()
            .splitlines()
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("[pool] sacctmgr failed for account %s: %s", account, exc)
        return None
    allowed = {q for q in row[1].split(",") if q} | {qos}
    return qos, (parse_slurm_time(wall[0]) if wall else None), allowed


def read_job_qos(job_ids: list[str]) -> dict[str, str]:
    """Job id -> its QOS (squeue); jobs squeue does not list are left out."""
    if not job_ids:
        return {}
    try:
        out = subprocess.run(
            ["squeue", "-h", "-j", ",".join(job_ids), "-o", "%i|%q"],
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return dict(line.split("|", 1) for line in out.splitlines() if "|" in line)


def update_queued_job(job_id: str, time_limit: str, qos: str | None) -> bool:
    """Shorten a pending job in place (its queue age is kept); with ``qos``
    also move it to that QOS.

    True on success.
    """
    argv = ["scontrol", "update", f"JobId={job_id}", f"TimeLimit={time_limit}"]
    if qos:
        argv.append(f"QOS={qos}")
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOGGER.warning("[pool] %s failed: %s", " ".join(argv), exc)
        return False
    if out.returncode != 0:
        LOGGER.warning("[pool] %s failed: %s", " ".join(argv), (out.stderr or out.stdout).strip())
    return out.returncode == 0


def _sanitize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._+-]+", "-", name).strip("-") or "run"


def pool_tag(name: str) -> str:
    """Run ids must not contain ``_``: ``expand_log_path`` reads ``A_B`` as an
    array id."""
    return _sanitize(name).replace(".", "-").replace("_", "-")


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------


class PoolLayout:
    def __init__(self, pool_dir: str | Path) -> None:
        self.root = Path(pool_dir).absolute()

    pool_json = property(lambda self: self.root / "pool.json")
    pool_env = property(lambda self: self.root / "pool.env")
    host_definition = property(lambda self: self.root / "host_definition.json")
    state_json = property(lambda self: self.root / "state.json")
    monitor_alive = property(lambda self: self.root / "monitor.alive")
    exclude_nodes = property(lambda self: self.root / "exclude_nodes")
    ledger = property(lambda self: self.root / "ledger.tsv")
    requests_dir = property(lambda self: self.root / "requests")
    manifests_dir = property(lambda self: self.root / "manifests")
    runs_dir = property(lambda self: self.root / "runs")
    hosts_dir = property(lambda self: self.root / "hosts")

    def run_dir(self, rid: str) -> Path:
        return self.runs_dir / rid

    def host_dir(self, hid: str) -> Path:
        return self.hosts_dir / hid

    def exists(self) -> bool:
        return self.pool_json.exists()

    # --- pool metadata ----------------------------------------------------
    def load_meta(self) -> dict[str, Any]:
        text = _read(self.pool_json)
        if text is None:
            raise FileNotFoundError(f"not a pool (no pool.json): {self.root}")
        return json.loads(text)

    def load_config(self) -> PoolHostConfig:
        meta = self.load_meta()
        values = dict(meta.get("config") or {})
        known = {f for f in PoolHostConfig.__dataclass_fields__}
        cfg = PoolHostConfig(**{k: v for k, v in values.items() if k in known})
        if not cfg.name:
            cfg.name = meta.get("name") or self.root.name
        return cfg

    def write_meta(self, meta: dict[str, Any]) -> None:
        _atomic_write(self.pool_json, json.dumps(meta, indent=2, sort_keys=True))
        cfg = self.load_config()
        write_env_file(
            self.pool_env,
            {
                # whole seconds: the supervisor compares them in bash arithmetic
                "POOL_NAME": cfg.name,
                "POOL_POLL_S": max(1, int(round(cfg.poll_s))),
                "POOL_IDLE_EXIT_S": int(round(cfg.idle_exit_s)),
                "POOL_MONITOR_DEAD_EXIT_S": int(round(cfg.monitor_dead_exit_s)),
                "POOL_STOP_GRACE_S": int(round(cfg.stop_grace_s)),
                "POOL_PREEMPT_GRACE_S": int(round(cfg.preempt_grace_s)),
                "POOL_RANK_PATTERN": cfg.rank_pattern,
                "POOL_ADOPT_STOP_MARGIN_S": int(round(cfg.adopt_stop_margin_s)),
                "POOL_MAX_RUNS_PER_HOST": max(1, int(cfg.max_runs_per_host)),
                "POOL_PRECHECK_COMMAND": cfg.precheck_command,
                "POOL_PRECHECK_TIMEOUT_S": int(round(cfg.precheck_timeout_s)),
                "POOL_PRECHECK_SLOW_TOL": cfg.precheck_slow_tolerance,
                "POOL_SETTLE_TIMEOUT_S": int(round(cfg.settle_timeout_s)),
                "POOL_SETTLE_GPU_MIB": int(cfg.settle_gpu_mib),
                "POOL_SETTLE_MAX_EXCLUDE": int(cfg.settle_max_exclude),
            },
        )

    def load_state(self) -> dict[str, Any]:
        text = _read(self.state_json)
        try:
            return json.loads(text) if text else {}
        except json.JSONDecodeError:
            return {}

    def write_state(self, state: dict[str, Any]) -> None:
        _atomic_write(self.state_json, json.dumps(state, indent=2, sort_keys=True))

    def load_host_definition(self) -> SlurmJobConfig:
        payload = json.loads(self.host_definition.read_text(encoding="utf-8"))
        _import_registry()
        return parse_config(SlurmJobConfig, payload)

    # --- ids --------------------------------------------------------------
    def allocate_run_id(self, tag: str) -> str:
        """``<tag>.<seq>``; ``mkdir`` is the lock, so two allocators never
        collide."""
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        existing = [p.name.rsplit(".", 1)[-1] for p in self.runs_dir.iterdir()]
        seq = max([int(s) for s in existing if s.isdigit()] or [0]) + 1
        while True:
            rid = f"{tag}.{seq:04d}"
            try:
                (self.runs_dir / rid).mkdir()
                return rid
            except FileExistsError:
                seq += 1

    def allocate_host_id(self) -> str:
        self.hosts_dir.mkdir(parents=True, exist_ok=True)
        existing = [p.name[4:] for p in self.hosts_dir.iterdir() if p.name.startswith("host")]
        seq = max([int(s) for s in existing if s.isdigit()] or [0]) + 1
        while True:
            hid = f"host{seq:03d}"
            try:
                (self.hosts_dir / hid).mkdir()
                return hid
            except FileExistsError:
                seq += 1


# ---------------------------------------------------------------------------
# run state
# ---------------------------------------------------------------------------


@dataclass
class RunState:
    rid: str
    status: str  # PENDING / RUNNING / COMPLETED / FAILED / CANCELLED / PREEMPTED / TIMEOUT
    reason: str = ""
    code: int | None = None
    host: str | None = None  # assigned host
    started: dict[str, str] = field(default_factory=dict)


def read_run_state(layout: PoolLayout, rid: str) -> RunState:
    rd = layout.run_dir(rid)
    assigned = (_read(rd / "assigned") or "").strip() or None
    rc_text = _read(rd / "rc")
    started = read_env_file(rd / "started")
    host = started.get("host") or assigned
    if rc_text is not None:
        parts = rc_text.split()
        code = int(parts[0]) if parts and re.fullmatch(r"-?\d+", parts[0]) else -1
        reason = parts[1] if len(parts) > 1 else ("completed" if code == 0 else "failed")
        status = _REASON_STATUS.get(reason, "FAILED")
        if status == "COMPLETED" and code != 0:
            status = "FAILED"
        return RunState(rid, status, reason, code, host, started)
    if started:
        return RunState(rid, "RUNNING", host=host, started=started)
    return RunState(rid, "PENDING", host=assigned)


def write_rc(layout: PoolLayout, rid: str, code: int, reason: str) -> None:
    rc = layout.run_dir(rid) / "rc"
    if rc.exists():
        return
    _atomic_write(rc, f"{code} {reason}\n")


# ---------------------------------------------------------------------------
# step script rendering
# ---------------------------------------------------------------------------

# The batch-shell env exports of a cluster config describe the WHOLE allocation
# (MASTER_ADDR = first node of SLURM_JOB_NODELIST, NUM_NODES = SLURM_JOB_NUM_NODES).
# A run uses the nodes the supervisor picked for its step, which may be fewer.
_STEP_ENV_SUBSTITUTIONS = (
    ("SLURM_JOB_NODELIST", "AUTOEXP_STEP_NODELIST"),
    ("SLURM_JOB_NUM_NODES", "AUTOEXP_STEP_NUM_NODES"),
    ("SLURM_NNODES", "AUTOEXP_STEP_NUM_NODES"),
)


_EXIT_SIGNAL = re.compile(r"--exit[-_]signal[\s=]+['\"]?(?:SIG)?([A-Z0-9]+)")


def stop_signal_of(step_text: str) -> str:
    """The signal that stops a run gracefully: the job's own Megatron ``--exit-signal``
    (SIGUSR2 in our MareNostrum production runs: SIGTERM would kill it without a save),
    else TERM (Megatron's default ``--exit-signal-handler`` signal)."""
    m = _EXIT_SIGNAL.search(step_text)
    return m.group(1) if m else "TERM"


def render_step_script(
    slurm: SlurmConfig, run_id: str, *, log_path: str, workdir: str | None = None
) -> str:
    """The job's own sbatch template, turned into a script for one srun step.

    * the ``#SBATCH`` header is kept, commented out: it documents what the job
      asked for, but the allocation belongs to the host;
    * node-list variables in the env exports point at the step's nodes;
    * ``MASTER_PORT`` moves with the step index, so a rendezvous never meets
      the TCPStore of the step before it;
    * ``srun`` is pinned to the supervisor's nodes, named after the run (that
      is how the supervisor finds the step to cancel it).
    """
    from oellm_autoexp.slurm_gen.generator import build_replacements
    from oellm_autoexp.slurm_gen.template_renderer import render_template

    replacements = build_replacements(
        slurm, job_name=slurm.name, log_path=log_path, command=list(slurm.command)
    )
    directives = replacements["sbatch_directives"].splitlines()
    replacements["sbatch_directives"] = "\n".join(
        ["# [pool] the sub-job's own sbatch header (the allocation belongs to the pool host):"]
        + [f"#   {line}" for line in directives]
    )
    env = replacements["env_exports"]
    for old, new in _STEP_ENV_SUBSTITUTIONS:
        env = env.replace(old, new)
    if "MASTER_PORT" in (slurm.env or {}):
        env += "\nexport MASTER_PORT=$(( MASTER_PORT + AUTOEXP_STEP_INDEX % 64 ))"
    replacements["env_exports"] = env

    sbatch = slurm.sbatch
    srun_flags = [
        "--nodes=$AUTOEXP_STEP_NUM_NODES",
        "--ntasks=$AUTOEXP_STEP_NTASKS",
        "--ntasks-per-node=$AUTOEXP_STEP_NTASKS_PER_NODE",
        '--nodelist="$AUTOEXP_STEP_NODELIST"',
        '--job-name="$AUTOEXP_RUN_ID"',
    ]
    cpus = getattr(sbatch, "cpus_per_task", None)
    if cpus:
        srun_flags.append(f"--cpus-per-task={cpus}")
    replacements["srun_opts"] = replacements["srun_opts"] + " ".join(srun_flags) + " "

    text = render_template(Path(slurm.template_path).read_text(), replacements)
    header = (
        f"# [pool] step script of run {run_id} (job {slurm.name}), rendered "
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')} from {slurm.template_path}\n"
        "# [pool] the supervisor exports AUTOEXP_RUN_ID, AUTOEXP_STEP_INDEX, AUTOEXP_STEP_NODELIST,\n"
        "# [pool] AUTOEXP_STEP_NUM_NODES, AUTOEXP_STEP_NTASKS(_PER_NODE), AUTOEXP_POOL_DIR, AUTOEXP_POOL_HOST\n"
    )
    if workdir:
        # the job's relative paths (PYTHONPATH=., ./submodules/...) resolve against the
        # directory it was enqueued from, not the host's
        header += (
            f'cd {shlex.quote(workdir)} || {{ echo "[pool] no workdir {workdir}" >&2; exit 97; }}\n'
        )
    if text.startswith("#!"):
        first, _, rest = text.partition("\n")
        return f"{first}\n{header}{rest}"
    return "#!/bin/bash\n" + header + text


def sbatch_get(sbatch, key: str):
    """A value of a (non-strict) SbatchConfig, declared field or not.

    Keys the dataclass does not declare (``exclude``, ``output``, ``signal``)
    live in ``_extras``, which plain ``getattr`` does NOT see; an attribute set
    later with ``setattr`` (the restart hook) shadows the extra and wins.
    """
    if key in vars(sbatch):
        return vars(sbatch)[key]
    return (getattr(sbatch, "_extras", None) or {}).get(key)


def sbatch_set(sbatch, key: str, value) -> None:
    """Set a SbatchConfig value so that the rendered ``#SBATCH`` header sees
    it."""
    if key in {f.name for f in dataclasses.fields(sbatch)}:
        setattr(sbatch, key, value)
        return
    sbatch._extras[key] = value
    if key in vars(sbatch):  # drop a shadowing attribute, the extra is what renders
        delattr(sbatch, key)


def _split_nodes(text: str | None) -> list[str]:
    """Comma/whitespace separated node list, hostlist ranges kept as they
    are."""
    return [t for t in re.split(r"[\s,]+(?![^\[]*\])", text or "") if t]


def _exclude_list(slurm: SlurmConfig) -> str:
    """The job's own exclusion list, re-read from exclude_file like
    build_sbatch_directives."""
    current = sbatch_get(slurm.sbatch, "exclude")
    exclude_file = getattr(slurm, "exclude_file", None)
    if exclude_file:
        from oellm_autoexp.hydra_staged_sweep.config.resolvers import oc_exclude_nodes

        fresh = oc_exclude_nodes(str(exclude_file))
        if isinstance(fresh, (list, tuple)):
            fresh = ",".join(fresh)
        if fresh:
            current = fresh
    return str(current or "")


def run_fault_context(layout: PoolLayout, rid: str) -> dict | None:
    """What the restart hooks need to know about a pool run, or None.

    A pool run is not a SLURM job: ``runtime_job_id`` is its run id, so a hook
    templated with ``{runtime_job_id}`` would hand ``sacct`` an id it does not
    know. This gives the HOST's SLURM job id, the run's own nodes (the step's,
    not the allocation's) and its time window.
    """
    state = read_run_state(layout, rid)
    started = state.started
    if not started.get("job"):
        return None
    rd = layout.run_dir(rid)
    try:
        start = float(started.get("ts", "0"))
    except ValueError:
        start = 0.0
    end = _mtime(rd / "rc") or time.time()
    nodes = [n for n in (started.get("nodes") or "").split(",") if n]
    return {
        "slurm_job_id": started["job"],
        "run_id": rid,
        "host": started.get("host", ""),
        "nodes": nodes,
        "start": start,
        "end": end,
        "status": state.status,
        "reason": state.reason,
    }


_TEST_ONLY_START = re.compile(r"to start at (\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)")


def parse_test_only_start(text: str) -> float | None:
    """`sbatch --test-only` reports "sbatch: Job 123 to start at
    2026-11-08T03:12:00 using ..."; the start as an epoch (local time), or
    None."""
    m = _TEST_ONLY_START.search(text or "")
    if not m:
        return None
    try:
        return time.mktime(time.strptime(m[1], "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def exclude_in_pool(layout: PoolLayout, nodes) -> list[str]:
    """Append nodes to the pool's exclude_nodes (honoured at every step launch,
    also in hosts that are already up); returns the ones that were new."""
    existing = set(_read(layout.exclude_nodes).split())
    added = [n for n in dict.fromkeys(nodes) if n and n not in existing]
    if added:
        with layout.exclude_nodes.open("a", encoding="utf-8") as fh:
            fh.write("".join(f"{n}\n" for n in added))
        LOGGER.info("[pool %s] excluded for every later launch: %s", layout.root.name, added)
    return added


def scan_pool_run(
    context: dict, *, log_root: str | Path, job_log: str | Path, exclude_file: str | Path
) -> dict:
    """The NCCL / node-fault attribution of monitor/nccl_peers.py for ONE pool
    run.

    nccl_peers.py reads a FAILED SLURM ALLOCATION from sacct (state,
    node list, time window) and stays silent for a live one -- but a
    pool run fails inside an allocation that keeps running. Its rules
    only need five facts about the failed attempt, so they are applied
    here to the RUN: its host's job id, its step's nodes in task order,
    its own window, and a failed state. Exclusions are applied exactly
    as nccl_peers.py --apply does (append-only, locked, audited next to
    the job's NCCL sidecars).
    """
    from oellm_autoexp.monitor import nccl_peers

    state = context["status"] if context["status"] in nccl_peers.FAILED else "FAILED"
    job = {
        "job_id": context["slurm_job_id"],
        "state": state,
        "start": context["start"],
        "end": context["end"],
        "hosts": list(context["nodes"]),
    }
    nodes: dict = {}
    try:
        for line in nccl_peers.command(["scontrol", "show", "nodes", "--oneliner"]).splitlines():
            fields = dict(re.findall(r"(\w+)=([^\s]+)", line))
            if fields.get("NodeName") in job["hosts"]:
                nodes[fields["NodeName"]] = fields
    except Exception as exc:  # scheduler view is corroboration only
        LOGGER.warning("[pool] node scan without scheduler state (%s)", exc)
    result = nccl_peers.scan(Path(log_root), job, nodes, job_log=Path(job_log))
    result["pool_run"] = context["run_id"]
    result["newly_excluded"] = nccl_peers.apply(
        result, Path(exclude_file), Path(log_root) / "nccl-peer-events.jsonl"
    )
    return result


# ---------------------------------------------------------------------------
# pool creation (login node, run_autoexp)
# ---------------------------------------------------------------------------


def create_or_update_pool(
    pool_dir: str | Path,
    *,
    host_definition: SlurmJobConfig,
    config: PoolHostConfig,
    session_dir: str | Path,
) -> PoolLayout:
    layout = PoolLayout(pool_dir)
    layout.root.mkdir(parents=True, exist_ok=True)
    for sub in (layout.runs_dir, layout.hosts_dir, layout.requests_dir, layout.manifests_dir):
        sub.mkdir(parents=True, exist_ok=True)
    meta = layout.load_meta() if layout.exists() else {"created": time.time()}
    cfg = replace(config, name=config.name or host_definition.name)
    meta.update(
        {
            "name": cfg.name,
            "pool_dir": str(layout.root),
            "session_dir": str(Path(session_dir).absolute()),
            "config": asdict(cfg),
            "updated": time.time(),
        }
    )
    _atomic_write(layout.host_definition, json.dumps(asdict(host_definition), indent=2))
    layout.write_meta(meta)
    if not layout.exclude_nodes.exists():
        layout.exclude_nodes.write_text("", encoding="utf-8")
    register_pool_in_session(session_dir, layout.root)
    return layout


def register_pool_in_session(session_dir: str | Path, pool_dir: str | Path) -> None:
    path = Path(session_dir) / "pools.txt"
    path.parent.mkdir(parents=True, exist_ok=True)
    pools = set((_read(path) or "").split())
    if str(Path(pool_dir).absolute()) not in pools:
        pools.add(str(Path(pool_dir).absolute()))
        _atomic_write(path, "\n".join(sorted(pools)) + "\n")


def submit_request(pool_dir: str | Path, op: str, **payload: Any) -> Path:
    layout = PoolLayout(pool_dir)
    path = layout.requests_dir / f"{time.time():.6f}-{uuid.uuid4().hex[:6]}.json"
    _atomic_write(path, json.dumps({"op": op, **payload}))
    return path


def pools_have_pending_requests(session_dir: str | Path) -> bool:
    """Whether a pool of this monitor session still needs its monitor although no job record
    is active: unprocessed pool_ctl requests (an `adopt` creates the first record), or a pool
    that keeps hosts without work (min_hosts > 0, not closed) and has none yet."""
    for pool_dir in (_read(Path(session_dir) / "pools.txt") or "").split():
        layout = PoolLayout(pool_dir)
        try:
            if any(layout.requests_dir.glob("*.json")):
                return True
            if layout.exists() and not layout.load_state().get("closed"):
                cfg = layout.load_config()
                if cfg.min_hosts > 0 or cfg.keep_monitor:
                    return True
        except (OSError, ValueError):
            continue
    return False


def check_fits_host(
    job: SlurmJobConfig, host: SlurmJobConfig, accounts: list[str] | None = None
) -> list[str]:
    """Reasons a job cannot run inside this pool's hosts (empty = fine).

    ``accounts``:
    the pool's ``host_accounts``; a job of any of them fits.
    """
    problems: list[str] = []
    jsb, hsb = job.slurm.sbatch, host.slurm.sbatch
    if int(jsb.nodes or 1) > int(hsb.nodes or 1):
        problems.append(f"needs {jsb.nodes} nodes, the pool's hosts have {hsb.nodes}")
    for key in ("account", "partition", "qos", "reservation"):
        mine, theirs = getattr(jsb, key, None), getattr(hsb, key, None)
        if key == "account" and accounts:
            if mine and str(mine) not in accounts:
                problems.append(f"sbatch.account={mine} but the pool's hosts use {accounts}")
            continue
        if mine and theirs and str(mine) != str(theirs):
            problems.append(f"sbatch.{key}={mine} but the pool's hosts use {theirs}")
    if job.slurm.array or job.array_group:
        problems.append("array jobs cannot run in a pool")
    return problems


# ---------------------------------------------------------------------------
# the monitor-side manager
# ---------------------------------------------------------------------------


@dataclass
class HostView:
    hid: str
    record: Any
    status: str | None
    layout: PoolLayout
    info: dict[str, str] = field(default_factory=dict)
    alive_age: float | None = None
    state: list[str] = field(default_factory=list)
    retiring: bool = False
    exited: bool = False
    nodes: int = 1
    time_limit_s: float | None = None

    @property
    def submitted(self) -> bool:
        return bool(self.record.runtime.submitted)

    @property
    def adopted(self) -> str | None:
        """The SLURM job id of an adopted host (pool_ctl adopt), else None."""
        meta = getattr(self.record.definition, "metadata", None) or {}
        jid = meta.get("pool_host_adopted")
        return str(jid) if jid else None

    @property
    def account(self) -> str | None:
        meta = getattr(self.record.definition, "metadata", None) or {}
        acc = meta.get("pool_host_account")
        if acc:
            return str(acc)
        acc = sbatch_get(self.record.definition.slurm.sbatch, "account")
        return str(acc) if acc else None

    @property
    def dead(self) -> bool:
        if self.exited:
            return True
        return self.status is not None and self.status not in ACTIVE_HOST_STATES

    @property
    def start_ts(self) -> float:
        try:
            return float(self.info.get("START_TS", "0"))
        except ValueError:
            return 0.0

    def live(self, stale_s: float) -> bool:
        # A supervisor only runs inside a started allocation, so its fresh heartbeat proves
        # the host runs even while SLURM's view still says PENDING (a poll behind, or the
        # monitor kept last known states because squeue timed out).
        return (
            self.status in ("RUNNING", "PENDING", "CONFIGURING")
            and bool(self.info)
            and not self.exited
            and self.alive_age is not None
            and self.alive_age < stale_s
        )

    @property
    def usable_nodes(self) -> int:
        # state: "idle <ts> <usable>" / "busy <rid> <ts> <usable>"
        try:
            return int(self.state[-1]) if len(self.state) >= 3 else self.nodes
        except ValueError:
            return self.nodes

    @property
    def state_ts(self) -> float:
        try:
            return float(self.state[-2]) if len(self.state) >= 3 else self.start_ts
        except ValueError:
            return self.start_ts

    def remaining_s(self, now: float) -> float:
        if self.time_limit_s is None or not self.start_ts:
            return float("inf")
        # an adopted host's allocation started before its supervisor (JOB_START_TS)
        try:
            start = float(self.info.get("JOB_START_TS") or self.start_ts)
        except ValueError:
            start = self.start_ts
        return start + self.time_limit_s - now

    def assignments(self) -> list[str]:
        d = self.layout.host_dir(self.hid) / "assign"
        try:
            return sorted(p.name for p in d.iterdir() if not p.name.startswith("."))
        except OSError:
            return []


class PoolManager:
    """``JobClientProtocol`` for pool runs + the pool scheduler (see module
    doc)."""

    def __init__(self) -> None:
        # rid -> pool dir
        self._runs: dict[str, str] = {}
        # hid views of the current poll, by pool dir
        self._hosts: dict[str, dict[str, HostView]] = {}
        # account -> wall cap (s) of the accounts on a capped QOS (qos_check_s), by pool dir
        self._caps: dict[str, dict[str, float]] = {}

    # --- JobClientProtocol --------------------------------------------------
    def submit(self, job: SlurmJobConfig) -> str:
        if not job.pool_dir:
            raise ValueError(f"job {job.name} has no pool_dir")
        layout = PoolLayout(job.pool_dir)
        cfg = layout.load_config()
        rid = layout.allocate_run_id(pool_tag(cfg.name))
        rd = layout.run_dir(rid)
        log_path = str(expand_log_path(job.log_path, rid).absolute())
        sbatch = job.slurm.sbatch
        nodes = int(sbatch.nodes or 1)
        tpn = int(getattr(sbatch, "ntasks_per_node", None) or 1)
        max_runtime = parse_slurm_time(getattr(sbatch, "time", None)) or 0
        metadata = dict(job.metadata or {})
        priority = int(metadata.get("pool_priority", 0) or 0)
        enqueued_ts = float(metadata.get("pool_enqueued_ts") or time.time())

        workdir = metadata.get("pool_workdir") or ""
        step_text = render_step_script(job.slurm, rid, log_path=log_path, workdir=workdir or None)
        (rd / "step.sh").write_text(step_text, encoding="utf-8")
        write_env_file(
            rd / "meta.env",
            {
                "STOP_SIGNAL": metadata.get("pool_stop_signal") or stop_signal_of(step_text),
                "WORKDIR": workdir,
                "NODES": nodes,
                "NTASKS_PER_NODE": tpn,
                "MAX_RUNTIME_S": int(max_runtime),
                "LOG": log_path,
                "NAME": _sanitize(job.name),
                "EXCLUDE": _exclude_list(job.slurm),
            },
        )
        _atomic_write(
            rd / "run.json",
            json.dumps(
                {
                    "rid": rid,
                    "job_id": metadata.get("pool_job_id", ""),
                    "name": job.name,
                    "log": log_path,
                    "nodes": nodes,
                    "priority": priority,
                    "enqueued_ts": enqueued_ts,
                    "submitted_ts": time.time(),
                    # the code it was planned with; the supervisor compares the code it
                    # launches with against this (launch_provenance.json)
                    "provenance": metadata.get("provenance"),
                },
                indent=2,
            ),
        )
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if job.config_path:
            config_path = expand_log_path(job.config_path, rid)
            config_path.parent.mkdir(parents=True, exist_ok=True)
            dump_job_config(config_path, job)
        self._runs[rid] = str(layout.root)
        LOGGER.info("[pool %s] queued run %s (%s, %d node(s))", cfg.name, rid, job.name, nodes)
        return rid

    def submit_array(self, job: SlurmJobConfig, indices: list[int]) -> list[str]:
        raise ValueError("array jobs cannot run in a pool")

    def cancel(self, job_id: str) -> None:
        pool_dir = self._runs.get(job_id)
        if pool_dir is None:
            return
        layout = PoolLayout(pool_dir)
        state = read_run_state(layout, job_id)
        if state.status not in ("PENDING", "RUNNING"):
            return
        _atomic_write(layout.run_dir(job_id) / "stop", f"{time.time()}\n")
        if state.status == "PENDING" and state.host is None:
            # never handed to a supervisor: nobody else will close it
            write_rc(layout, job_id, 0, "cancelled")
        LOGGER.info("[pool] cancel requested for run %s (%s)", job_id, state.status)

    def remove(self, job_id: str) -> None:
        # the record is done with this run; scheduling reads the run's files, not this map
        self._runs.pop(job_id, None)

    def register_job(self, job: SlurmJobConfig, job_id: str, state: str | None = None) -> None:
        if job.pool_dir:
            self._runs[job_id] = str(PoolLayout(job.pool_dir).root)

    def update_excludes(self, job_id: str, nodelist: str) -> None:
        return

    def squeue(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for rid, pool_dir in self._runs.items():
            out[rid] = read_run_state(PoolLayout(pool_dir), rid).status
        return out

    # --- per-poll host view -------------------------------------------------
    @staticmethod
    def is_host(record) -> bool:
        return (record.definition.metadata or {}).get("pool_role") == POOL_ROLE_HOST

    @staticmethod
    def is_run(record) -> bool:
        return isinstance(record.definition, SlurmJobConfig) and bool(
            getattr(record.definition, "pool_dir", None)
        )

    def refresh(self, statuses: dict[str, str], records: list[JobRecord]) -> None:
        """Build the host views and close runs whose host is gone.

        Called by the monitor after the SLURM statuses are known and before
        :meth:`squeue`, so a run on a dead host reads PREEMPTED in the same poll.
        """
        self._hosts = {}
        for record in records:
            if not self.is_host(record):
                continue
            pool_dir = str(PoolLayout(record.definition.metadata["pool_dir"]).root)
            hid = record.definition.metadata["pool_host_id"]
            layout = PoolLayout(pool_dir)
            hdir = layout.host_dir(hid)
            rid = record.runtime.runtime_job_id
            alive = _mtime(hdir / "alive")
            view = HostView(
                hid=hid,
                record=record,
                status=statuses.get(rid) if rid else None,
                layout=layout,
                info=read_env_file(hdir / "info.env"),
                alive_age=(time.time() - alive) if alive else None,
                state=(_read(hdir / "state") or "").split(),
                retiring=(hdir / "control" / "exit").exists()
                or (hdir / "control" / "drain").exists(),
                exited=(hdir / "exited").exists(),
                nodes=int(record.definition.slurm.sbatch.nodes or 1),
                time_limit_s=parse_slurm_time(
                    getattr(record.definition.slurm.sbatch, "time", None)
                ),
            )
            self._hosts.setdefault(pool_dir, {})[hid] = view

        for rid, pool_dir in list(self._runs.items()):
            layout = PoolLayout(pool_dir)
            state = read_run_state(layout, rid)
            if state.status not in ("PENDING", "RUNNING") or state.host is None:
                continue
            host = self._hosts.get(pool_dir, {}).get(state.host)
            # COMPLETING: SLURM is tearing the allocation down (it failed or ended) -- the run
            # cannot survive that; waiting for the heartbeat to go stale only cost host_stale_s
            # (JUPITER 2026-11-07 06:38: host024 COMPLETING for 15 min before host_lost)
            gone = host is None or host.dead or host.status == "COMPLETING"
            if host is not None and not gone and host.status == "RUNNING" and host.info:
                cfg = layout.load_config()
                if (host.alive_age is None or host.alive_age > cfg.host_stale_s) and host.adopted:
                    LOGGER.warning(
                        "[pool] adopted host %s (job %s): supervisor heartbeat %s s old -- "
                        "replacing the supervisor (the allocation is kept)",
                        host.hid,
                        host.adopted,
                        "?" if host.alive_age is None else f"{host.alive_age:.0f}",
                    )
                    self._kill_adopted_supervisor(host)
                    for name in ("info.env", "alive", "state"):
                        (layout.host_dir(host.hid) / name).unlink(missing_ok=True)
                    host.info = {}
                    gone = True
                elif host.alive_age is None or host.alive_age > cfg.host_stale_s:
                    LOGGER.warning(
                        "[pool] host %s (job %s) heartbeat is %s s old: cancelling it",
                        host.hid,
                        host.record.runtime.runtime_job_id,
                        "?" if host.alive_age is None else f"{host.alive_age:.0f}",
                    )
                    _atomic_write(layout.host_dir(host.hid) / "exited", "stale heartbeat\n")
                    host.exited = True
                    gone = True
                    self._cancel_host_job(host)
            if not gone:
                continue
            if state.status == "RUNNING":
                LOGGER.warning("[pool] run %s lost its host %s", rid, state.host)
                write_rc(layout, rid, -1, "host_lost")
            else:
                # assigned but never launched: back into the queue
                self._unassign(layout, rid, state.host)

    _slurm_cancel = None  # set by the monitor loop: callable(job_id)
    _slurm_nice = None  # callable(job_id, nice): scontrol update Nice=

    def _cancel_host_job(self, host: HostView) -> None:
        rid = host.record.runtime.runtime_job_id
        if rid and self._slurm_cancel is not None:
            try:
                self._slurm_cancel(rid)
            except Exception as exc:  # pragma: no cover - best effort
                LOGGER.warning("[pool] could not cancel host job %s: %s", rid, exc)

    def _cancel_host_record(self, loop: MonitorLoop, host: HostView) -> None:
        if host.adopted:  # never cancel an adopted job just because it is not needed
            return
        LOGGER.info("[pool] cancelling queued host %s", host.hid)
        self._cancel_host_job(host)
        _atomic_write(host.layout.host_dir(host.hid) / "exited", "cancelled while queued\n")
        loop._store.mark_finished(host.record.job_id, "cancelled")

    @staticmethod
    def _unassign(layout: PoolLayout, rid: str, hid: str | None) -> None:
        for path in (
            layout.run_dir(rid) / "assigned",
            layout.host_dir(hid) / "assign" / rid if hid else None,
        ):
            if path is not None:
                try:
                    path.unlink()
                except OSError:
                    pass

    # --- scheduling ---------------------------------------------------------
    def pool_dirs(self, store: JobFileStore, records: list[JobRecord]) -> list[str]:
        pools = set((_read(Path(store.root) / "pools.txt") or "").split())
        for record in records:
            if self.is_run(record):
                pools.add(str(PoolLayout(record.definition.pool_dir).root))
            elif self.is_host(record):
                pools.add(str(PoolLayout(record.definition.metadata["pool_dir"]).root))
        return sorted(p for p in pools if PoolLayout(p).exists())

    def tick(self, loop: MonitorLoop) -> None:
        records = loop._store.load_all()
        for pool_dir in self.pool_dirs(loop._store, records):
            try:
                self._tick_pool(loop, PoolLayout(pool_dir), records)
            except Exception:
                if loop.no_error_catching:
                    raise
                LOGGER.exception("[pool] scheduling of %s failed", pool_dir)

    def _tick_pool(self, loop: MonitorLoop, layout: PoolLayout, records: list[JobRecord]) -> None:
        now = time.time()
        cfg = layout.load_config()
        _atomic_write(layout.monitor_alive, f"{os.getpid()} {now:.0f}\n")
        state = layout.load_state()
        self._warn_admission_conflicts(cfg, state)
        self._process_requests(loop, layout, state)

        runs = [
            r
            for r in records
            if self.is_run(r)
            and str(PoolLayout(r.definition.pool_dir).root) == str(layout.root)
            and r.runtime.final_state is None
        ]
        hosts = list(self._hosts.get(str(layout.root), {}).values())
        self._manage_adopted(loop, layout, cfg, hosts, state, now)

        # 1. close assignments of finished runs a dead supervisor left behind
        for host in hosts:
            for rid in host.assignments():
                if (layout.run_dir(rid) / "rc").exists() and host.dead:
                    self._unassign(layout, rid, host.hid)

        live = [h for h in hosts if h.live(cfg.host_stale_s) and not h.retiring]
        busy = {
            h.hid
            for h in hosts
            if any(not (layout.run_dir(r) / "rc").exists() for r in h.assignments())
        }

        # 2. handover: retire the oldest hosts beyond max_hosts_running once a
        #    newer one is up. `exit` makes its supervisor preempt the run
        #    (graceful stop, checkpoint) and release the allocation; the run comes
        #    back PREEMPTED, is requeued by the monitor, and goes to the new host.
        handover_waiting = False
        if cfg.handover and len(live) > cfg.max_hosts_running:
            excess = len(live) - cfg.max_hosts_running
            ordered = sorted(live, key=lambda h: h.start_ts)
            for host in ordered[:excess]:
                if host.hid not in busy and any(
                    h.hid in busy and h.start_ts > host.start_ts for h in ordered
                ):
                    # nothing to hand over: the run went to a newer host (its own host died
                    # meanwhile); without this it idled until handover_min_age_s
                    # (JUPITER 2026-11-07 06:54: host027, up to 6 h with a 6 h block)
                    self._control(layout, host.hid, "exit", "no run: a newer host has it")
                    host.retiring = True
                    LOGGER.info(
                        "[pool %s] releasing %s: no run, a newer host has it", cfg.name, host.hid
                    )
                    continue
                if now - host.start_ts < cfg.handover_min_age_s:
                    newer = [
                        h
                        for h in ordered
                        if not h.retiring and h.start_ts > host.start_ts and h.hid not in busy
                    ]
                    if cfg.handover_release_newer and newer:
                        # block time: no handover; the newcomer is a standby until block_standby_s
                        # (or, < 0, until idle_exit_s releases it like any idle host)
                        if cfg.block_standby_s >= 0:
                            for victim in newer:
                                if now - victim.start_ts >= cfg.block_standby_s:
                                    self._control(
                                        layout,
                                        victim.hid,
                                        "exit",
                                        f"standby during the block time of {host.hid}: released",
                                    )
                                    victim.retiring = True
                                    LOGGER.info(
                                        "[pool %s] releasing standby %s (block time of %s)",
                                        cfg.name,
                                        victim.hid,
                                        host.hid,
                                    )
                        continue
                    handover_waiting = True
                    continue
                self._control(layout, host.hid, "exit", "handover to a newer host")
                host.retiring = True
                LOGGER.info(
                    "[pool %s] handover: retiring %s (job %s)",
                    cfg.name,
                    host.hid,
                    host.record.runtime.runtime_job_id,
                )
            live = [h for h in live if not h.retiring]
        handover_in_progress = handover_waiting or any(
            h.retiring and h.hid in busy and not h.dead for h in hosts
        )

        # 3. queue
        queued = []
        for record in runs:
            rid = record.runtime.runtime_job_id
            if not rid or not record.runtime.submitted:
                continue
            rstate = read_run_state(layout, rid)
            if rstate.status == "PENDING" and rstate.host is None:
                meta = read_env_file(layout.run_dir(rid) / "meta.env")
                md = record.definition.metadata or {}
                queued.append(
                    (
                        -int(md.get("pool_priority", 0) or 0),
                        float(md.get("pool_enqueued_ts") or 0.0),
                        rid,
                        int(meta.get("NODES", "1") or 1),
                        str(md.get("pool_singleton") or ""),
                        record.job_id,
                    )
                )
        queued.sort()

        def fits(host: HostView, nodes: int) -> bool:
            return nodes <= host.usable_nodes and host.remaining_s(now) >= cfg.min_remaining_s

        # 4. assign: newest host first (after a handover that is the new one), as many runs
        #    as its free nodes and max_runs_per_host allow (packing; default one per host)
        def run_nodes(rid: str) -> int:
            try:
                return int(read_env_file(layout.run_dir(rid) / "meta.env").get("NODES", "1") or 1)
            except ValueError:
                return 1

        max_runs = max(1, int(cfg.max_runs_per_host))
        for host in [] if cfg.hold_runs else sorted(live, key=lambda h: -h.start_ts):
            active = [r for r in host.assignments() if not (layout.run_dir(r) / "rc").exists()]
            free = host.usable_nodes - sum(run_nodes(r) for r in active)
            for item in list(queued):
                if len(active) >= max_runs:
                    break
                _, _, rid, nodes, singleton, job_id = item
                if nodes <= free and host.remaining_s(now) >= cfg.min_remaining_s:
                    if singleton and not self._claim_singleton(
                        layout, singleton, rid, nodes, job_id, int(cfg.singleton_priority)
                    ):
                        continue
                    self._assign(layout, rid, host.hid)
                    busy.add(host.hid)
                    active.append(rid)
                    free -= nodes
                    queued.remove(item)
                    LOGGER.info(
                        "[pool %s] assigned %s to %s (job %s)",
                        cfg.name,
                        rid,
                        host.hid,
                        host.record.runtime.runtime_job_id,
                    )

        # 5. release idle hosts that have had nothing to do for idle_exit_s -- or
        #    sooner when there IS queued work and this host can run none of it:
        #    too few usable nodes (excluded bad nodes) or too little time left only
        #    get worse, so waiting idle_exit_s would buy nothing -- but only once that
        #    has lasted insufficient_grace_s (a host min_hosts holds too: min_hosts refills it).
        #    The freed slot is refilled by a fresh allocation in step 6.
        short_since = state.setdefault("insufficient_since", {})
        for host in live:
            if host.hid in busy or handover_in_progress:
                short_since.pop(host.hid, None)
                continue
            if cfg.hold_runs:
                self._control(layout, host.hid, "exit", "runs on hold (hold_runs)")
                host.retiring = True
                LOGGER.info("[pool %s] releasing host %s: runs on hold", cfg.name, host.hid)
                continue
            if any(fits(host, item[3]) for item in queued):
                short_since.pop(host.hid, None)
                continue
            # only if a FRESH host would do better: a job bigger than every host of
            # this pool (host definition changed after enqueue) must not turn into
            # a loop of allocations that start and are released at once
            fresh_fit = [item for item in queued if item[3] <= host.nodes]
            if queued and not fresh_fit:
                LOGGER.warning(
                    "[pool %s] queued job(s) %s need more nodes than any host of this pool (%d)",
                    cfg.name,
                    [item[2] for item in queued],
                    host.nodes,
                )
            if fresh_fit:
                need = min(item[3] for item in fresh_fit)
                why = (
                    f"needs {need} node(s), {host.usable_nodes} usable"
                    if need > host.usable_nodes
                    else f"{host.remaining_s(now):.0f}s left, {cfg.min_remaining_s:.0f}s needed"
                )
                since = short_since.setdefault(host.hid, now)
                if now - since < cfg.insufficient_grace_s:
                    if since == now:
                        LOGGER.warning(
                            "[pool %s] host %s cannot run any queued job (%s): %s",
                            cfg.name,
                            host.hid,
                            why,
                            f"released if it lasts {cfg.insufficient_grace_s:.0f}s",
                        )
                    continue
                short_since.pop(host.hid, None)
                self._control(layout, host.hid, "exit", f"cannot run any queued job ({why})")
                host.retiring = True
                LOGGER.info(
                    "[pool %s] releasing host %s: cannot run any queued job (%s)",
                    cfg.name,
                    host.hid,
                    why,
                )
                continue
            short_since.pop(host.hid, None)
            idle_for = now - host.state_ts
            if idle_for >= cfg.idle_exit_s:
                self._control(layout, host.hid, "exit", f"idle for {idle_for:.0f}s")
                host.retiring = True
                LOGGER.info("[pool %s] releasing idle host %s", cfg.name, host.hid)

        for hid in [h for h in short_since if h not in {x.hid for x in live}]:
            short_since.pop(hid)

        # 6. keep hosts submitted, and their exclusion lists current while queued
        self._refresh_queued_host_excludes(loop, layout, hosts)
        work = bool(runs)
        running = [h for h in hosts if h.live(cfg.host_stale_s) and not h.retiring]
        successors = cfg.keep_pending
        if cfg.successor_delay_s and (
            not running or any(now - h.start_ts < cfg.successor_delay_s for h in running)
        ):
            successors = 0
        desired = (cfg.max_hosts_running + successors) if work else 0
        desired = max(desired, cfg.min_hosts)
        if cfg.hold_runs:
            # nothing to run: submit no new host (in an empty cluster each would start and be
            # released at once); hosts already queued stay queued
            desired = 0
        if state.get("closed"):
            desired = 0
            for host in hosts:
                if host.dead or host.retiring:
                    continue
                if host.info:
                    # up: finish what it runs, then release
                    self._control(layout, host.hid, "drain", "pool closed")
                else:
                    # still waiting in the queue: it would only start to sit idle
                    self._cancel_host_record(loop, host)
                host.retiring = True
        # adopted jobs still in their queue are not the pool's to count or cancel. Count only
        # hosts that are live or still queued: an allocation that is going away (a node failed,
        # SLURM shows COMPLETING, its supervisor is gone) is no host any more -- counting it made
        # the queued successor look surplus, and it was cancelled (JUPITER 2026-10-29 04:09).
        current = [
            h
            for h in hosts
            if not h.retiring
            and not h.dead
            and not (h.adopted and not h.info)
            and (not h.info or h.live(cfg.host_stale_s))
        ]
        accounts = host_accounts(cfg)
        # budget cut: capped wall times, and a longer queue on every account
        own_account = sbatch_get(layout.load_host_definition().slurm.sbatch, "account")
        caps = self._account_caps(
            loop, layout, cfg, state, accounts or [str(own_account)], current, now
        )
        self._caps[str(layout.root)] = caps
        capped = bool(caps) and cfg.capped_queued_per_account > 0 and desired > 0
        create_account: str | None = None
        if capped:
            missing, create_account = self._capped_targets(
                cfg, accounts or [str(own_account)], current
            )
        elif accounts:
            missing, create_account = self._account_targets(
                loop, cfg, accounts, current, running, desired, now
            )
            current = [h for h in current if not h.retiring]
        else:
            # hosts still waiting in the queue beyond what is needed (keep_pending
            # lowered, work gone): cancel the newest; an up host is left to idle_exit
            queued_hosts = sorted(
                (h for h in current if not h.info), key=lambda h: h.record.job_id, reverse=True
            )
            if cfg.cancel_surplus_queued:
                for host in queued_hosts[: max(0, len(current) - desired)]:
                    self._cancel_host_record(loop, host)
                    host.retiring = True
            current = [h for h in current if not h.retiring]
            missing = desired - len(current)
        # A host that ended without its supervisor ever starting -- sbatch failed,
        # or SLURM killed it before the batch shell ran -- and that the pool did not
        # cancel on purpose (those carry an `exited` file) is a FAILED START. Back
        # off exponentially and say so loudly: retrying every poll would only fill
        # the session with dead host records (a tutorial monitor without sbatch on
        # its PATH created ten in twenty seconds).
        last = state.get("last_host_id")
        if last and state.get("last_host_judged") != last:
            record = loop._store.load(f"{pool_tag(cfg.name)}.{last}", include_finished=True)
            hdir = layout.host_dir(last)
            if (hdir / "info.env").exists():
                state["host_failures"] = 0
                state["last_host_judged"] = last
            elif (
                record is not None and record.runtime.final_state and not (hdir / "exited").exists()
            ):
                state["host_failures"] = int(state.get("host_failures", 0)) + 1
                state["last_host_judged"] = last
                LOGGER.error(
                    "[pool %s] host %s ended without ever starting (sbatch failed, or the job "
                    "died before its batch shell ran; see the monitor log above). "
                    "Failed starts in a row: %d",
                    cfg.name,
                    last,
                    state["host_failures"],
                )
        failures = int(state.get("host_failures", 0))
        backoff = 0.0 if failures == 0 else min(600.0, 30.0 * 2 ** (failures - 1))
        waited = now - float(state.get("last_host_created_ts", 0.0))
        if cfg.max_own_hosts >= 0 and not capped:
            own = [h for h in current if not h.adopted]
            missing = min(missing, max(0, cfg.max_own_hosts - len(own)))
        # One host at a time while one is still waiting for its sbatch.
        if cfg.successor_admission:
            gate_open = self._admission(
                loop,
                layout,
                cfg,
                state,
                running,
                [h for h in current if not h.info and not h.retiring],
                busy,
                create_account,
                now,
            )
        else:
            gate_open = not self._successor_held(
                layout, cfg, state, running, busy, create_account, now
            )
        if missing > 0 and not any(not h.submitted for h in current):
            if waited >= backoff and gate_open:
                adm = state.get("admission") or {}
                hid = self._create_host(
                    loop, layout, cfg, create_account, not_before=adm.get("not_before")
                )
                state["last_host_id"] = hid
                if cfg.successor_admission:
                    # remember what was predicted, to measure the estimator's bias at the start
                    adm.setdefault("est_at_submit", {})[hid] = adm.get("last_est")
                state["last_host_created_ts"] = now
            elif failures:
                LOGGER.info(
                    "[pool %s] next host in %.0f s (backing off after %d failed start(s))",
                    cfg.name,
                    backoff - waited,
                    failures,
                )
        layout.write_state(state)

    # set by tests; default: read_account_qos, read_job_qos, update_queued_job
    _qos_probe = None
    _job_qos = None
    _queued_update = None

    def _account_caps(
        self,
        loop: MonitorLoop,
        layout: PoolLayout,
        cfg: PoolHostConfig,
        state: dict,
        accounts: list[str],
        current: list[HostView],
        now: float,
    ) -> dict[str, float]:
        """qos_check_s: the host accounts whose default QOS caps the wall time below the
        host's (a budget cut) -> that cap in seconds. On each check the queued hosts of a
        capped account whose QOS it no longer allows are shortened and moved to the default
        QOS in place (queue age kept, nothing cancelled)."""
        if cfg.qos_check_s <= 0:
            return {}
        qstate = state.setdefault("qos", {})
        caps = {a: float(c) for a, c in (qstate.get("caps") or {}).items() if a in accounts}
        if now - float(qstate.get("ts", 0.0)) < cfg.qos_check_s:
            return caps
        base = layout.load_host_definition()
        host_s = parse_slurm_time(getattr(base.slurm.sbatch, "time", None))
        partition = sbatch_get(base.slurm.sbatch, "partition")
        known: dict[str, tuple[str, set[str]]] = {}
        for account in accounts:
            got = (self._qos_probe or read_account_qos)(account, partition)
            if got is None:
                continue  # unknown this time: keep what was known
            qos, wall, allowed = got
            known[account] = (qos, allowed)
            cap = wall if wall is not None and (host_s is None or wall < host_s) else None
            if cap != caps.get(account):
                LOGGER.warning(
                    "[pool %s] account %s: default QOS %s, %s",
                    cfg.name,
                    account,
                    qos,
                    f"wall time capped at {format_slurm_time(cap)} (budget cut?): new hosts get "
                    "that, queued ones are shortened"
                    if cap
                    else "no wall cap below the host's",
                )
            if cap:
                caps[account] = cap
            else:
                caps.pop(account, None)
        qstate.update(ts=now, caps=caps)
        queued = [
            h
            for h in current
            if not h.info
            and not h.retiring
            and h.record.runtime.runtime_job_id
            and (h.account or accounts[0]) in caps
            and (h.account or accounts[0]) in known
        ]
        job_qos = (self._job_qos or read_job_qos)(
            [str(h.record.runtime.runtime_job_id) for h in queued]
        )
        for host in queued:
            account = host.account or accounts[0]
            cap, (qos, allowed) = caps[account], known[account]
            jid = str(host.record.runtime.runtime_job_id)
            sbatch = host.record.definition.slurm.sbatch
            limit = parse_slurm_time(getattr(sbatch, "time", None))
            old_qos = job_qos.get(jid)
            if old_qos is None:
                continue  # squeue no longer lists it (started or gone)
            if old_qos in allowed and old_qos != qos:
                continue  # its QOS is still allowed: it keeps that (and its priority)
            if old_qos == qos and limit is not None and limit <= cap:
                continue
            wall = format_slurm_time(cap)
            ok = (self._queued_update or update_queued_job)(
                jid, wall, None if old_qos == qos else qos
            )
            LOGGER.log(
                logging.WARNING if ok else logging.ERROR,
                "[pool %s] queued host %s (job %s, QOS %s, %s): %s",
                cfg.name,
                host.hid,
                jid,
                old_qos,
                getattr(sbatch, "time", None),
                f"shortened in place to {wall}, QOS {qos}"
                if ok
                else f"could NOT be moved to {wall}/QOS {qos}: it may never start; left queued "
                "(its age), check it by hand",
            )
            if ok:
                sbatch.time = wall
                host.time_limit_s = cap
                loop._store.upsert(host.record)
        return caps

    def _capped_targets(
        self, cfg: PoolHostConfig, accounts: list[str], current: list[HostView]
    ) -> tuple[int, str | None]:
        """Budget cut: every host account keeps capped_queued_per_account hosts queued. Returns
        (hosts missing, the account to create the next one in: the one with fewest queued)."""
        per = int(cfg.capped_queued_per_account)
        counts = {
            a: len([h for h in current if not h.info and (h.account or accounts[0]) == a])
            for a in accounts
        }
        missing = sum(max(0, per - n) for n in counts.values())
        short = [a for a in accounts if counts[a] < per]
        return missing, (min(short, key=lambda a: counts[a]) if short else None)

    def _account_targets(
        self,
        loop: MonitorLoop,
        cfg: PoolHostConfig,
        accounts: list[str],
        current: list[HostView],
        running: list[HostView],
        desired: int,
        now: float,
    ) -> tuple[int, str | None]:
        """host_accounts: the queued hosts wanted per account, surplus ones cancelled
        (newest first). Returns (hosts missing, the account to create the next one in).

        ``desired`` (max_hosts_running + successors, at least min_hosts) is the total the
        single-account pool keeps. The hosts that are up count once. Of the queued rest,
        every other account holds ``fallback_hosts`` insurance hosts (default 1) while nothing
        runs or once the running hosts have less than ``fallback_lead_s`` left (0 = always); the
        FIRST account the remainder, and always at least one (its queue keeps an aging host).
        Whichever starts first takes the run (handover)."""
        up = [h for h in current if h.info]
        wanted_queued = max(0, desired - len(up))
        left = min((h.remaining_s(now) for h in running), default=None)
        fallback_on = cfg.fallback_lead_s <= 0 or left is None or left < cfg.fallback_lead_s
        missing, create_account = 0, None
        # a fallback account holds fallback_hosts insurance allocations, not a full set of successors;
        # the first account the rest, and always at least one while any is wanted (it ages)
        fallback = min(max(0, int(cfg.fallback_hosts)), wanted_queued) if fallback_on else 0
        primary = max(min(1, wanted_queued), wanted_queued - fallback * (len(accounts) - 1))
        for i, account in enumerate(accounts):
            target = primary if i == 0 else fallback
            queued = sorted(
                (h for h in current if not h.info and (h.account or accounts[0]) == account),
                key=lambda h: h.record.job_id,
                reverse=True,
            )
            if cfg.cancel_surplus_queued:
                for host in queued[: max(0, len(queued) - target)]:
                    self._cancel_host_record(loop, host)
                    host.retiring = True
            gap = target - min(len(queued), target)
            if gap > 0 and create_account is None:
                create_account = account
            missing += gap
        # queued hosts of an account no longer in the list
        for host in current:
            if (
                cfg.cancel_surplus_queued
                and not host.info
                and not host.retiring
                and host.account
                and host.account not in accounts
            ):
                self._cancel_host_record(loop, host)
                host.retiring = True
        if not cfg.cancel_surplus_queued:
            # surplus queued hosts are kept: they count against every account's gap, so the
            # total never grows beyond what is wanted
            queued_total = len([h for h in current if not h.info and not h.retiring])
            missing = min(missing, max(0, wanted_queued - queued_total))
        return missing, create_account

    # --- one run per job across pools (job.metadata.pool_singleton) ----------
    @staticmethod
    def _singleton_dir(layout: PoolLayout, key: str) -> Path:
        # next to the pools (every pool of a cluster lives under one root): shared by the
        # monitors of all of them
        return layout.root.parent / "_singletons" / _sanitize(key)

    @staticmethod
    def _singleton_holder(d: Path) -> dict | None:
        """The run that holds the key, while it has not ended (no rc), else
        None."""
        try:
            holder = json.loads((d / "holder.json").read_text())
        except (OSError, json.JSONDecodeError):
            return None
        rd = Path(holder.get("pool", "")) / "runs" / str(holder.get("rid", ""))
        if not rd.is_dir() or (rd / "rc").exists():
            return None
        return holder

    @staticmethod
    def _singleton_reservation(d: Path, max_age_s: float = 3 * 3600) -> dict | None:
        """The run the key is reserved for (it superseded the holder), while
        that run has not ended and the reservation is younger than max_age_s,
        else None."""
        try:
            res = json.loads((d / "reserved.json").read_text())
        except (OSError, json.JSONDecodeError):
            return None
        rd = Path(res.get("pool", "")) / "runs" / str(res.get("rid", ""))
        if (
            not rd.is_dir()
            or (rd / "rc").exists()
            or time.time() - float(res.get("ts", 0)) > max_age_s
        ):
            return None
        return res

    def _claim_singleton(
        self, layout: PoolLayout, key: str, rid: str, nodes: int, job_id: str, priority: int = 0
    ) -> bool:
        """May run `rid` (`nodes` nodes) of the singleton job `key` start in
        this pool now?

        One run per key across every pool: the key is free (no holder, or its run ended, and no
        reservation for a larger run), or held by this very run. A holder in ANOTHER pool of
        lower ``singleton_priority`` -- or of equal priority on fewer nodes -- is superseded -- its run is preempted there (graceful stop with a save, its
        job requeued in that pool) and the key reserved for this run, which starts once the
        holder's run has ended; on as many or more nodes the holder keeps it.
        Checked and claimed under a mkdir lock (atomic on GPFS), so two monitors never both
        start the job.
        """
        d = self._singleton_dir(layout, key)
        d.mkdir(parents=True, exist_ok=True)
        lock = d / "lock"
        for _ in range(50):
            try:
                lock.mkdir()
                break
            except FileExistsError:
                if time.time() - (_mtime(lock) or time.time()) > 120:  # a monitor died holding it
                    shutil.rmtree(lock, ignore_errors=True)
                time.sleep(0.2)
        else:
            return False
        try:
            holder = self._singleton_holder(d)
            me = {"pool": str(layout.root), "rid": rid}
            reserved = self._singleton_reservation(d)

            def rank(entry: dict) -> tuple[int, int]:
                return int(entry.get("priority", 0) or 0), int(entry.get("nodes", 0) or 0)

            mine = (int(priority), int(nodes))
            if (
                holder is None
                and reserved is not None
                and {k: reserved.get(k) for k in me} != me
                and rank(reserved) > mine
            ):
                return False  # the key is promised to a larger run that superseded the holder
            if holder is None or {k: holder.get(k) for k in me} == me:
                _atomic_write(
                    d / "holder.json",
                    json.dumps(
                        {
                            **me,
                            "nodes": nodes,
                            "priority": priority,
                            "job_id": job_id,
                            "ts": time.time(),
                        }
                    ),
                )
                return True
            if holder.get("pool") != str(layout.root) and mine > rank(holder):
                if not holder.get("superseded"):
                    LOGGER.info(
                        "[pool %s] singleton %s: superseding run %s in %s (%s nodes, priority %s)"
                        " with %s (%d nodes, priority %d)",
                        layout.root.name,
                        key,
                        holder["rid"],
                        holder["pool"],
                        holder.get("nodes"),
                        holder.get("priority", 0),
                        rid,
                        nodes,
                        priority,
                    )
                    # PREEMPT, not cancel: the smaller pool's run saves and its job is requeued
                    # there; the reservation keeps the key for this run, so the requeued run waits.
                    # If this run never starts or ends, the reservation lapses and the job
                    # continues in the smaller pool on its own.
                    hold_rd = Path(holder["pool"]) / "runs" / str(holder["rid"])
                    _atomic_write(hold_rd / "preempt", f"superseded by {layout.root.name} {rid}\n")
                    holder["superseded"] = time.time()
                    _atomic_write(d / "holder.json", json.dumps(holder))
                    _atomic_write(
                        d / "reserved.json",
                        json.dumps(
                            {
                                **me,
                                "nodes": nodes,
                                "priority": priority,
                                "job_id": job_id,
                                "ts": time.time(),
                            }
                        ),
                    )
            return False
        finally:
            shutil.rmtree(lock, ignore_errors=True)

    # --- adopted hosts ------------------------------------------------------
    def _adopt(self, loop: MonitorLoop, layout: PoolLayout, state: dict, request: dict) -> str:
        """Register a queued SLURM job (its hook already installed by pool_ctl
        adopt) as a host of this pool."""
        from oellm_autoexp.monitor.loop import JobRecord, JobRuntime

        jid = str(request["job_id"])
        for view in self._hosts.get(str(layout.root), {}).values():
            if view.adopted == jid:
                return f"already adopted as {view.hid}"
        base = layout.load_host_definition()
        hid = layout.allocate_host_id()
        sbatch = copy.deepcopy(base.slurm.sbatch)
        sbatch.nodes = int(request.get("nodes") or sbatch.nodes or 1)
        if request.get("time"):
            sbatch.time = str(request["time"])
        if request.get("account"):
            sbatch_set(sbatch, "account", str(request["account"]))
        slurm = replace(base.slurm, name=f"adopted_{jid}", sbatch=sbatch, exclude_file=None)
        definition = replace(
            base,
            name=f"adopted_{jid}",
            slurm=slurm,
            pool_dir=None,
            metadata={
                **dict(base.metadata or {}),
                "pool_role": POOL_ROLE_HOST,
                "pool_dir": str(layout.root),
                "pool_host_id": hid,
                "pool_host_adopted": jid,
                "pool_host_account": request.get("account"),
                "pool_adopt_workdir": request.get("workdir"),
            },
        )
        record = JobRecord(
            job_id=f"{pool_tag(layout.load_config().name)}.{hid}",
            definition=definition,
            runtime=JobRuntime(submitted=True, runtime_job_id=jid),
        )
        loop._store.upsert(record)
        # the SLURM client only tracks what it submitted (or rehydrated at startup)
        register = getattr(loop._get_client(record), "register_job", None)
        if register is not None:
            register(record.definition, jid, "PENDING")
        layout.host_dir(hid).mkdir(parents=True, exist_ok=True)
        LOGGER.info("[pool] adopted SLURM job %s as host %s (%s nodes)", jid, hid, sbatch.nodes)
        return f"adopted {jid} as {hid}"

    def _manage_adopted(
        self, loop, layout: PoolLayout, cfg: PoolHostConfig, hosts, state, now
    ) -> None:
        """Adopted jobs: when one runs, check that its hook engaged (else cancel it: its own
        training must not proceed) and start the supervisor into it; release one the pool
        no longer wants before a supervisor is up."""
        adopt_dir = layout.root / "adopt"
        seen = state.setdefault("adopt", {})
        for host in hosts:
            jid = host.adopted
            if not jid or host.exited or host.dead:
                continue
            entry = seen.setdefault(jid, {})
            if host.status != "RUNNING":
                continue
            entry.setdefault("running_seen", now)
            started = adopt_dir / f"{jid}.started"
            if not started.exists():
                if now - entry["running_seen"] >= cfg.adopt_hook_timeout_s:
                    LOGGER.error(
                        "[pool] adopted job %s RUNS but its hook never engaged (no %s after %.0f s):"
                        " cancelling it so its own training cannot proceed",
                        jid,
                        started,
                        now - entry["running_seen"],
                    )
                    _atomic_write(
                        layout.host_dir(host.hid) / "exited", "adoption hook did not engage\n"
                    )
                    host.exited = True
                    self._cancel_host_job(host)
                    loop._store.mark_finished(host.record.job_id, "cancelled")
                continue
            if "start_logged" not in entry:
                entry["start_logged"] = now
                line = started.read_text().strip() if started.exists() else ""
                ledger_line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')}\t{host.hid}\t{jid}\t-\tadopted job started: {line}\n"
                with open(layout.root / "ledger.tsv", "a") as fh:
                    fh.write(ledger_line)
                log = os.environ.get("POOL_ADOPT_START_LOG")
                if log:
                    try:
                        with open(log, "a") as fh:
                            fh.write(
                                f"{time.strftime('%F %T')} {jid} started={line} (adopted by pool {cfg.name})\n"
                            )
                    except OSError:
                        pass
            if host.retiring and not host.info:
                _atomic_write(
                    adopt_dir / f"{jid}.release", f"{now:.0f} retired before its supervisor\n"
                )
                continue
            if host.info:
                continue
            last = float(entry.get("supervisor_launch_ts", 0))
            if now - last < max(120.0, cfg.poll_s * 4):
                continue
            entry["supervisor_launch_ts"] = now
            entry["supervisor_launches"] = int(entry.get("supervisor_launches", 0)) + 1
            self._launch_adopted_supervisor(layout, host, jid)

    def _launch_adopted_supervisor(self, layout: PoolLayout, host: HostView, jid: str) -> None:
        import subprocess

        nodes = subprocess.run(
            ["squeue", "-h", "-j", jid, "-o", "%N"], capture_output=True, text=True, timeout=60
        ).stdout.strip()
        first = subprocess.run(
            ["scontrol", "show", "hostnames", nodes], capture_output=True, text=True, timeout=60
        ).stdout.split()
        repo = Path(__file__).resolve().parents[2]
        env = dict(os.environ)
        env.update(
            AUTOEXP_POOL_DIR=str(layout.root),
            AUTOEXP_POOL_HOST=host.hid,
            AUTOEXP_POOL_ADOPTED_JOB=jid,
        )
        env.pop("PYTHONPATH", None)
        cmd = [
            "srun",
            f"--jobid={jid}",
            "--overlap",
            "--mem=0",
            "--nodes=1",
            "--ntasks=1",
            "--ntasks-per-node=1",
            "--cpus-per-task=1",
            "--job-name=pool-supervisor",
        ]
        if first:
            cmd.append(f"--nodelist={first[0]}")
        cmd += [
            "bash",
            str(repo / "scripts" / "pool" / "supervisor.sh"),
            str(layout.root),
            host.hid,
        ]
        out = open(layout.root / f"slurm-{jid}.log", "a")
        LOGGER.info(
            "[pool] starting the supervisor of adopted host %s (job %s): %s",
            host.hid,
            jid,
            " ".join(cmd),
        )
        subprocess.Popen(
            cmd,
            cwd=str(repo),
            env=env,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

    @staticmethod
    def _kill_adopted_supervisor(host: HostView) -> None:
        import subprocess

        jid = host.adopted
        try:
            rows = subprocess.run(
                ["squeue", "-h", "-s", "-j", jid, "-o", "%i %j"],
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout.splitlines()
            for row in rows:
                parts = row.split()
                if len(parts) == 2 and parts[1] == "pool-supervisor":
                    # KILL, never TERM: the supervisor traps TERM as a host-wide stop and
                    # then releases the adopted job (its held step 0 leaves, the job ends)
                    subprocess.run(["scancel", "--signal=KILL", parts[0]], timeout=60)
        except Exception as exc:  # pragma: no cover - best effort
            LOGGER.warning("[pool] could not stop the old supervisor of %s: %s", jid, exc)

    @staticmethod
    def _control(layout: PoolLayout, hid: str, name: str, reason: str) -> None:
        path = layout.host_dir(hid) / "control" / name
        if not path.exists():
            _atomic_write(path, f"{reason}\n")

    @staticmethod
    def _assign(layout: PoolLayout, rid: str, hid: str) -> None:
        _atomic_write(layout.run_dir(rid) / "assigned", f"{hid}\n")
        _atomic_write(layout.host_dir(hid) / "assign" / rid, f"{rid}\n")

    @staticmethod
    def _host_excludes(layout: PoolLayout, base: SlurmJobConfig) -> list[str]:
        """Nodes a host of this pool must avoid NOW: the host config's own list
        (its exclude_file re-read) plus the pool's exclude_nodes."""
        excluded = _split_nodes(_exclude_list(base.slurm)) + _split_nodes(
            _read(layout.exclude_nodes)
        )
        return list(dict.fromkeys(excluded))

    def _refresh_queued_host_excludes(
        self, loop: MonitorLoop, layout: PoolLayout, hosts: list[HostView]
    ) -> None:
        """Push exclusions found since a host was submitted to it while it
        waits.

        A successor (keep_pending) can sit in the queue for hours; a
        node that failed meanwhile -- appended to the fleet list by a
        fault scan, or to the pool's exclude_nodes -- must not end up in
        it when it starts. SLURM lets a PENDING job's ExcNodeList be
        edited (scontrol update), so the full, current list is set on
        every queued host that lacks part of it.
        """
        queued = [h for h in hosts if h.submitted and not h.info and not h.dead and not h.retiring]
        queued = [h for h in queued if h.status in (None, "PENDING")]
        if not queued or loop._slurm_client is None:
            return
        try:
            target = self._host_excludes(layout, layout.load_host_definition())
        except Exception as exc:  # pragma: no cover - never block the poll
            LOGGER.warning("[pool] could not read the exclusion lists: %s", exc)
            return
        for host in queued:
            sbatch = host.record.definition.slurm.sbatch
            current = _split_nodes(sbatch_get(sbatch, "exclude"))
            missing = [n for n in target if n not in current]
            if not missing:
                continue
            nodelist = ",".join(dict.fromkeys(current + target))
            try:
                loop._slurm_client.update_excludes(host.record.runtime.runtime_job_id, nodelist)
            except Exception as exc:  # it may have just started; next poll sees info
                LOGGER.warning(
                    "[pool] could not update the exclusions of queued host %s: %s", host.hid, exc
                )
                continue
            sbatch_set(sbatch, "exclude", nodelist)
            loop._store.upsert(host.record)
            LOGGER.info(
                "[pool %s] queued host %s (job %s): %d more node(s) excluded: %s",
                layout.root.name,
                host.hid,
                host.record.runtime.runtime_job_id,
                len(missing),
                ",".join(missing[:10]),
            )

    # set by tests; default: `sbatch --test-only` of the newest rendered host script
    _sbatch_test_start = None

    def _successor_held(self, layout, cfg, state, running, busy, account, now) -> bool:
        """True while a successor should NOT be submitted yet
        (successor_test_start): a host.

        trains the run, its block time is not over, and a dry-run submission predicts a start
        before `block end - successor_lead_s`. Fails open (submit) when the estimate is
        unavailable.
        """
        if not cfg.successor_test_start or cfg.handover_min_age_s <= 0:
            return False
        run_hosts = [h for h in running if h.hid in busy]
        if not run_hosts and busy and running:
            # a handover: the run is leaving a retiring host (still busy) for the newest live
            # one, whose block counts (JUPITER 2026-11-09 03:05: a successor went through
            # here, started inside the new block and was released)
            run_hosts = [max(running, key=lambda h: h.start_ts)]
        if not run_hosts:
            return False  # nothing trains: the run waits, submit at once
        block_end = max(h.start_ts for h in run_hosts) + cfg.handover_min_age_s
        due = block_end - cfg.successor_lead_s
        if now >= due:
            return False
        tests = state.setdefault("successor_test", {})
        key = account or "-"
        last = tests.get(key) or {}
        if now - float(last.get("ts", 0.0)) < cfg.successor_test_interval_s:
            return bool(last.get("held"))
        est = self._test_start_estimate(layout, account)
        held = est is not None and est < due
        tests[key] = {"ts": now, "est": est, "held": held}
        if est is None:
            LOGGER.warning(
                "[pool %s] successor gate: no start estimate (sbatch --test-only failed): submitting",
                cfg.name,
            )
        elif held:
            LOGGER.info(
                "[pool %s] successor held: estimated start %s is before %s (block end - lead); "
                "next test in %.0fs",
                cfg.name,
                time.strftime("%H:%M", time.localtime(est)),
                time.strftime("%H:%M", time.localtime(due)),
                cfg.successor_test_interval_s,
            )
        else:
            LOGGER.info(
                "[pool %s] successor gate: estimated start %s (block ends %s): submitting",
                cfg.name,
                time.strftime("%H:%M", time.localtime(est)),
                time.strftime("%H:%M", time.localtime(block_end)),
            )
        return held

    def _test_start_estimate(self, layout: PoolLayout, account: str | None) -> float | None:
        if self._sbatch_test_start is not None:
            return self._sbatch_test_start(layout, account)
        scripts = sorted(layout.hosts_dir.glob("*/host.sbatch"), key=lambda p: p.stat().st_mtime)
        if not scripts:
            return None
        base = layout.load_host_definition()
        argv = ["sbatch", "--test-only"]
        if account:
            argv.append(f"--account={account}")
        cap = self._caps.get(str(layout.root), {}).get(
            account or str(sbatch_get(base.slurm.sbatch, "account"))
        )
        if cap:
            argv.append(f"--time={format_slurm_time(cap)}")
        excluded = self._host_excludes(layout, base)
        if excluded:
            argv.append(f"--exclude={','.join(excluded)}")
        argv.append(str(scripts[-1]))
        try:
            out = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired) as exc:
            LOGGER.warning("[pool] sbatch --test-only failed: %s", exc)
            return None
        return parse_test_only_start(out.stdout + out.stderr)

    # --- successor admission control (cfg.successor_admission) ---------------
    def _start_estimate(
        self, layout: PoolLayout, cfg: PoolHostConfig, state: dict, account: str | None, now: float
    ) -> float | None:
        """Predicted start of a NEW host, with the pool's measured estimate
        bias removed.

        `sbatch --test-only` was hours late on JUPITER (2026-11-17: it said 15:51 while the
        host started within minutes), so the raw number is corrected by the median of
        (actual start - estimate at submission) over the hosts that started meanwhile.
        """
        adm = state.setdefault("admission", {})
        key = account or "-"
        cache = adm.setdefault("est", {})
        entry = cache.get(key) or {}
        if now - float(entry.get("ts") or 0.0) >= cfg.successor_est_ttl_s:
            cache[key] = entry = {"ts": now, "est": self._test_start_estimate(layout, account)}
        est = entry.get("est")
        if est is None:
            return None
        bias = adm.get("bias")
        if bias is not None:
            est += float(bias)
        return est

    def _record_estimate_bias(
        self, layout: PoolLayout, cfg: PoolHostConfig, state: dict, now: float
    ) -> None:
        """Compare the estimate taken at submission with the start that really
        happened.

        The start comes from the host's own directory, not from the live
        host cache: a host that starts and is released within one poll
        leaves that cache before its sample is taken, which is exactly
        the case this correction exists for (JUPITER 2026-11-17
        22:00-22:10: four hosts were submitted and released for starting
        too early while the estimate stayed uncorrected). A release for
        starting early also arms the retry cool-down, so submit ->
        release -> submit cannot loop.
        """
        adm = state.setdefault("admission", {})
        pending = adm.setdefault("est_at_submit", {})
        samples = adm.setdefault("bias_samples", [])
        for hid in list(pending):
            try:
                start = float(read_env_file(layout.host_dir(hid) / "info.env").get("START_TS") or 0)
            except (OSError, ValueError):
                continue
            if not start:
                continue
            est = pending.pop(hid)
            if est is None:
                continue
            samples.append(start - float(est))
            del samples[:-20]
            exited = layout.host_dir(hid) / "exited"
            try:
                reason = exited.read_text() if exited.exists() else ""
            except OSError:
                reason = ""
            if "early start" in reason:
                adm["retry_after"] = now + cfg.successor_retry_s
                LOGGER.info(
                    "[pool %s] host %s started too early and was released: no successor for %.0fs",
                    cfg.name,
                    hid,
                    cfg.successor_retry_s,
                )
        if samples:
            adm["bias"] = sorted(samples)[len(samples) // 2]

    @staticmethod
    def _warn_admission_conflicts(cfg: PoolHostConfig, state: dict) -> None:
        """Say it ONCE when two successor mechanisms are configured at the same
        time.

        These knobs are live and easy to leave behind: the older delay gate would silently
        suppress every submission the admission control wants to make, and the older dry-run
        gate would be dead code. Better a loud line than a pool that looks configured and
        never queues a successor.
        """
        if not cfg.successor_admission:
            return
        problems = []
        if cfg.successor_delay_s > 0:
            problems.append(
                f"successor_delay_s={cfg.successor_delay_s:.0f} holds the submission back until "
                "the run host is that old: set it to 0 for admission control"
            )
        if cfg.successor_test_start:
            problems.append("successor_test_start is ignored while successor_admission is on")
        if not problems:
            return
        key = "|".join(problems)
        if state.get("admission_warned") == key:
            return
        state["admission_warned"] = key
        LOGGER.warning("[pool %s] successor settings: %s", cfg.name, "; ".join(problems))

    def _promote_host(self, layout: PoolLayout, cfg: PoolHostConfig, host: HostView) -> None:
        """Give a parked successor its priority back (nice 0): it may start
        now."""
        jid = host.record.runtime.runtime_job_id
        if not jid or self._slurm_nice is None:
            return
        try:
            self._slurm_nice(jid, 0)
        except Exception as exc:  # pragma: no cover - best effort
            LOGGER.warning("[pool] could not promote host %s (job %s): %s", host.hid, jid, exc)
            return
        _atomic_write(layout.host_dir(host.hid) / "promoted", f"{time.time():.0f}\n")
        LOGGER.info(
            "[pool %s] promoted parked host %s (job %s): nice %d -> 0",
            cfg.name,
            host.hid,
            jid,
            cfg.successor_nice,
        )

    def _park_host(self, layout: PoolLayout, cfg: PoolHostConfig, host: HostView) -> None:
        """Park a promoted successor again: nice back to the parked value."""
        jid = host.record.runtime.runtime_job_id
        if not jid or self._slurm_nice is None:
            return
        try:
            self._slurm_nice(jid, int(cfg.successor_nice))
        except Exception as exc:  # pragma: no cover - best effort
            LOGGER.warning("[pool] could not park host %s (job %s): %s", host.hid, jid, exc)
            return
        (layout.host_dir(host.hid) / "promoted").unlink(missing_ok=True)

    # set by tests; defaults: sprio / squeue calls for this pool's hosts
    _sprio_map = None
    _submit_time = None

    def _live_priorities(self, hosts: list[HostView]) -> dict[str, tuple[float, int]]:
        """Job id -> (priority, nice) from SLURM, for choosing the best
        candidate.

        The pool's own submit times cannot answer this: a requeue rewrites SubmitTime, so a
        host created first may carry the least age. `sprio` is one call for all of them.
        """
        ids = [h.record.runtime.runtime_job_id for h in hosts if h.record.runtime.runtime_job_id]
        if not ids:
            return {}
        if self._sprio_map is not None:
            return self._sprio_map(ids)
        out: dict[str, tuple[float, int]] = {}
        for jid in ids:
            # one call per job: this sprio rejects a comma-separated -j list
            # ("Invalid job id"), which silently emptied the map before
            try:
                proc = subprocess.run(
                    ["sprio", "-h", "-o", "%i %Y %N", "-j", str(jid)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                LOGGER.warning("[pool] sprio failed for job %s: %s", jid, exc)
                continue
            parts = (proc.stdout or "").split()
            if len(parts) < 2:
                continue
            try:
                out[str(jid)] = (float(parts[1]), int(parts[2]) if len(parts) > 2 else 0)
            except ValueError:
                continue
        return out

    def _best_candidate(self, layout: PoolLayout, hosts: list[HostView]) -> HostView | None:
        """The queued host that would start soonest if unparked (highest prio +
        nice)."""
        cands = [h for h in hosts if h.record.runtime.runtime_job_id]
        if not cands:
            return None
        prio = self._live_priorities(cands)
        if not prio:
            return min(cands, key=lambda h: float(h.record.runtime.start_ts or 0.0))
        # a host without an entry (sprio hiccup) must not look like priority 0: rank only the
        # hosts whose priority is actually known
        known = [h for h in cands if str(h.record.runtime.runtime_job_id) in prio]
        if not known:
            return min(cands, key=lambda h: float(h.record.runtime.start_ts or 0.0))
        return max(
            known,
            key=lambda h: sum(prio[str(h.record.runtime.runtime_job_id)]),
        )

    def _detect_requeues(
        self, layout: PoolLayout, cfg: PoolHostConfig, state: dict, queued: list[HostView]
    ) -> None:
        """Warn when SLURM requeued a host (its queue age was reset) and re-
        select."""
        if cfg.successor_nice <= 0 or not queued:
            return
        adm = state.setdefault("admission", {})
        seen = adm.setdefault("submit_ts", {})
        changed = []
        for host in queued:
            jid = str(host.record.runtime.runtime_job_id or "")
            if not jid:
                continue
            if self._submit_time is not None:
                submit = str(self._submit_time(jid) or "").strip()
            else:
                try:
                    proc = subprocess.run(
                        ["squeue", "-h", "-j", jid, "-o", "%V"],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    submit = (proc.stdout or "").strip()
                except (OSError, subprocess.TimeoutExpired):
                    continue
            if not submit:
                continue
            if jid in seen and seen[jid] != submit:
                changed.append((host, seen[jid], submit))
            seen[jid] = submit
        if not changed:
            return
        for host, old_ts, new_ts in changed:
            LOGGER.warning(
                "[pool %s] host %s (job %s) was requeued by SLURM: submit time %s -> %s, its "
                "queue age was RESET",
                cfg.name,
                host.hid,
                host.record.runtime.runtime_job_id,
                old_ts,
                new_ts,
            )
        if cfg.successor_reselect:
            self._reselect_candidate(layout, cfg, queued, "a requeue reset a host's queue age")

    def _rebalance_candidate(
        self,
        layout: PoolLayout,
        cfg: PoolHostConfig,
        state: dict,
        queued: list[HostView],
        busy: set[str],
    ) -> None:
        """Switch the unparked host when another parked one is clearly better
        by live priority.

        Covers the case the submit-time comparison cannot see: the requeue happened before the
        monitor's first poll (baseline), so nothing "changed" while it watched -- but the
        promoted host may already be the worst candidate (JUPITER 2026-11-22 07:27: host221 was
        requeued before the monitor restarted at 08:41).
        """
        if cfg.successor_nice <= 0 or len(queued) < 2:
            return
        promoted = [h for h in queued if (layout.host_dir(h.hid) / "promoted").exists()]
        parked = [h for h in queued if h not in promoted]
        if len(promoted) != 1 or not parked:
            return
        prio = self._live_priorities(queued)
        if not prio:
            return

        def eff(host: HostView) -> float:
            p, n = prio.get(str(host.record.runtime.runtime_job_id), (0.0, 0))
            return float(p) + float(n)

        cur = promoted[0]
        if str(cur.record.runtime.runtime_job_id) not in prio:
            return  # priority unknown (sprio hiccup): never switch on a missing value
        best = max(parked, key=eff)
        if str(best.record.runtime.runtime_job_id) not in prio:
            return
        gain = eff(best) - eff(cur)
        if gain <= cfg.successor_rebalance_margin:
            return
        # Do not unpark a candidate that would start INSIDE the block: with handover on, such a
        # host is a standby that is released after a minute (JUPITER 2026-11-22 16:32/13:06 --
        # each burn ~1 min of 516 nodes). The estimate must lie past the transition point, the
        # same rule the probe uses.
        est = self._start_estimate(layout, cfg, state, None, time.time())
        if est is None:
            return
        run_hosts = [h for h in self._hosts.get(str(layout.root), {}).values() if h.hid in busy]
        if run_hosts:
            block_end = max(h.start_ts for h in run_hosts) + cfg.handover_min_age_s
            if est < block_end:
                LOGGER.info(
                    "[pool %s] not switching to %s yet: start estimated %s is before the block "
                    "end %s",
                    cfg.name,
                    best.hid,
                    time.strftime("%H:%M", time.localtime(est)),
                    time.strftime("%H:%M", time.localtime(block_end)),
                )
                return
        self._reselect_candidate(
            layout, cfg, queued, f"{best.hid} is {gain:.0f} priority points better"
        )

    def _reselect_candidate(
        self, layout: PoolLayout, cfg: PoolHostConfig, queued: list[HostView], why: str
    ) -> None:
        """Park the promoted host and unpark the parked one with the best live
        priority."""
        if cfg.successor_nice <= 0 or not queued:
            return
        promoted = [h for h in queued if (layout.host_dir(h.hid) / "promoted").exists()]
        parked = [h for h in queued if h not in promoted]
        if not parked:
            return
        best = self._best_candidate(layout, parked)
        if best is None:
            return
        for host in promoted:
            jid = host.record.runtime.runtime_job_id
            if not jid or self._slurm_nice is None:
                continue
            try:
                self._slurm_nice(jid, int(cfg.successor_nice))
            except Exception as exc:  # pragma: no cover - best effort
                LOGGER.warning("[pool] could not re-park host %s: %s", host.hid, exc)
                continue
            (layout.host_dir(host.hid) / "promoted").unlink(missing_ok=True)
            LOGGER.info(
                "[pool %s] re-parked host %s (%s): nice 0 -> %d",
                cfg.name,
                host.hid,
                why,
                int(cfg.successor_nice),
            )
        LOGGER.info("[pool %s] unparking the best-priority successor (%s)", cfg.name, why)
        self._promote_host(layout, cfg, best)

    def _promote_one(
        self, layout: PoolLayout, cfg: PoolHostConfig, queued: list[HostView], why: str
    ) -> None:
        """Unpark at most ONE parked successor; the others keep their age.

        Called before a transition, not after it: the successor then
        waits in the queue with full priority while the run still
        trains, so the move costs one restart instead of a queue wait
        (JUPITER 2026-11-20 00:54: the unpark came only after the wall-
        clock stop).
        """
        if cfg.successor_nice <= 0 or not queued:
            return
        marked = [h for h in queued if (layout.host_dir(h.hid) / "promoted").exists()]
        if marked:
            # Trust the marker only while the host is really unparked. A park done outside the
            # pool (`scontrol update Nice`, JUPITER 2026-12-01 23:33 host263) leaves the marker
            # behind, and it then suppressed every later promotion: the run waited 52 min for a
            # host after the wall-clock stop of 2026-12-02 10:14.
            prio = self._live_priorities(marked)
            live = [
                h
                for h in marked
                if str(h.record.runtime.runtime_job_id) not in prio
                or prio[str(h.record.runtime.runtime_job_id)][1] == 0
            ]
            if live:
                return  # a candidate is already unparked
            for host in marked:
                (layout.host_dir(host.hid) / "promoted").unlink(missing_ok=True)
                LOGGER.info(
                    "[pool %s] cleared the promoted marker of %s: it is parked outside the pool",
                    cfg.name,
                    host.hid,
                )
        best = self._best_candidate(layout, queued)
        if best is None:
            return
        LOGGER.info("[pool %s] unparking a successor (%s)", cfg.name, why)
        self._promote_host(layout, cfg, best)

    def _promote_for_capacity(
        self, layout: PoolLayout, cfg: PoolHostConfig, queued: list[HostView]
    ) -> None:
        """The run has no host: give ONE parked successor its priority back.

        Parked hosts sit behind other work, so after a wall-clock stop (or a lost host) the
        run would otherwise wait behind its own nice value. One candidate is enough: if it
        starts, the others stay parked and keep their age; if it does not, the next poll
        promotes another.
        """
        self._promote_one(layout, cfg, queued, "the run has no host")

    def _repark_if_too_early(
        self,
        layout: PoolLayout,
        cfg: PoolHostConfig,
        queued: list[HostView],
        block_end: float,
        est: float | None,
        now: float,
    ) -> bool:
        """Park a promoted successor again when its settled start is too early.

        A host that starts hours before the block end holds 516 nodes until the pool gives
        the allocation back, so it is a standby, not a successor (JUPITER 2026-12-02 14:12:
        host264, start estimated 22:45, block end 02:51). The estimate is read only after
        ``successor_settle_s``: SLURM needs several scheduler cycles to publish a usable
        value.
        """
        if cfg.successor_early_window_s <= 0 or est is None:
            return False
        if est >= block_end - cfg.successor_early_window_s:
            return False
        reparked = False
        for host in queued:
            marker = layout.host_dir(host.hid) / "promoted"
            if not marker.exists():
                continue
            try:
                promoted_at = float(marker.read_text().strip() or 0.0)
            except (OSError, ValueError):
                promoted_at = 0.0
            if now - promoted_at < cfg.successor_settle_s:
                continue  # not settled: one poll is not a measurement
            self._park_host(layout, cfg, host)
            LOGGER.info(
                "[pool %s] re-parked %s: start estimated %s is more than %d min before "
                "the block end %s",
                cfg.name,
                host.hid,
                time.strftime("%H:%M", time.localtime(est)),
                int(cfg.successor_early_window_s // 60),
                time.strftime("%H:%M", time.localtime(block_end)),
            )
            reparked = True
        return reparked

    def _admission_manage_queued(
        self,
        loop: MonitorLoop,
        layout: PoolLayout,
        cfg: PoolHostConfig,
        state: dict,
        queued: list[HostView],
        block_end: float,
        est: float | None,
        now: float,
        remaining: float | None = None,
    ) -> None:
        """Park, release or cancel the hosts already waiting in the queue."""
        if remaining is None:
            remaining = None
        if remaining is not None and remaining <= cfg.successor_promote_lead_s:
            # the training host is about to hit its wall clock: unpark now, so the successor
            # is already up (or at least queued at full priority) when the run is preempted
            self._promote_one(layout, cfg, queued, f"{remaining:.0f}s left on the run host")
        elif cfg.handover and now >= block_end - cfg.successor_promote_lead_s:
            self._promote_one(layout, cfg, queued, "handover window reached")
        elif cfg.successor_nice > 0 and remaining is not None:
            adm = state.setdefault("admission", {})
            if now - float(adm.get("probe_ts") or 0.0) >= cfg.successor_probe_interval_s:
                adm["probe_ts"] = now
                transition_at = now + remaining - cfg.successor_promote_lead_s
                if cfg.handover:
                    transition_at = min(transition_at, block_end)
                if self._repark_if_too_early(layout, cfg, queued, block_end, est, now):
                    pass  # a promoted successor was a standby: nothing to unpark this cycle
                elif est is not None and est >= transition_at:
                    self._promote_one(
                        layout,
                        cfg,
                        queued,
                        "probe: start estimated "
                        f"{time.strftime('%H:%M', time.localtime(est))} is past "
                        f"{time.strftime('%H:%M', time.localtime(transition_at))}",
                    )
                else:
                    LOGGER.info(
                        "[pool %s] probe: start estimated %s, transition at %s: successors stay "
                        "parked",
                        cfg.name,
                        "unknown" if est is None else time.strftime("%H:%M", time.localtime(est)),
                        time.strftime("%H:%M", time.localtime(transition_at)),
                    )
        for host in queued:
            hdir = layout.host_dir(host.hid)
            if now >= block_end:
                continue
            if cfg.successor_nice > 0:
                # parked: it cannot grab nodes ahead of other work, and its queue age is the
                # point -- a parked successor is promoted, never cancelled
                continue
            # A host SLURM has just started is still in this list until its supervisor writes
            # info.env: cancelling it then kills a live allocation (JUPITER 2026-11-18 11:35:30:
            # host209 started 11:35:31, this cancel killed it 7 s later). Only a job SLURM still
            # reports as PENDING, with no supervisor on it, may be cancelled.
            if (
                host.status not in (None, "PENDING")
                or (hdir / "info.env").exists()
                or (hdir / "alive").exists()
            ):
                continue
            submitted_ts = float(host.record.runtime.start_ts or 0.0)
            if submitted_ts and now - submitted_ts < cfg.successor_min_pending_s:
                continue
            if est is None or cfg.successor_cancel_floor_s <= 0:
                continue
            if est >= block_end - cfg.successor_cancel_floor_s:
                continue
            # predicted to start far inside the block: it cannot serve this handover
            LOGGER.info(
                "[pool %s] cancelling queued host %s (job %s): predicted start %s is before %s",
                cfg.name,
                host.hid,
                host.record.runtime.runtime_job_id,
                time.strftime("%H:%M", time.localtime(est)),
                time.strftime("%H:%M", time.localtime(block_end - cfg.successor_cancel_floor_s)),
            )
            self._cancel_host_record(loop, host)
            host.retiring = True

    def _admission(
        self,
        loop: MonitorLoop,
        layout: PoolLayout,
        cfg: PoolHostConfig,
        state: dict,
        running: list[HostView],
        queued: list[HostView],
        busy: set[str],
        account: str | None,
        now: float,
    ) -> bool:
        """Estimate-driven successor admission: may a new host be submitted now?

        The block end (run host start + handover_min_age_s) is the earliest moment a
        successor may take the run. A host submitted so that it starts AFTER that moment
        ages in the queue for free; one that would start before it only burns an
        allocation. Both the submission and the hosts already queued are steered by the
        same estimate, every poll.
        """
        adm = state.setdefault("admission", {})
        adm["last_est"] = None
        self._record_estimate_bias(layout, cfg, state, now)
        # A requeue resets a host's queue age, so this must run on EVERY poll -- also while
        # nothing trains (training down, run waiting for a host): that is exactly when the
        # candidates queue up and a requeue changes which one should be unparked.
        self._detect_requeues(layout, cfg, state, queued)
        self._rebalance_candidate(layout, cfg, state, queued, busy)
        run_hosts = [h for h in running if h.hid in busy]
        if not run_hosts and busy and running:
            # a handover: the run is leaving a retiring host for the newest live one
            run_hosts = [max(running, key=lambda h: h.start_ts)]
        if not run_hosts:
            # nothing trains (the host hit its wall clock, died, or the run waits in the
            # queue): unpark ONE successor so it can actually start, and leave the rest parked
            adm["not_before"] = None
            self._promote_for_capacity(layout, cfg, queued)
            return True
        block_end = max(h.start_ts for h in run_hosts) + cfg.handover_min_age_s
        adm["not_before"] = block_end
        retry_after = float(adm.get("retry_after") or 0.0)
        if now < retry_after and now < block_end:
            LOGGER.info(
                "[pool %s] admission: waiting until %s after an early start",
                cfg.name,
                time.strftime("%H:%M:%S", time.localtime(retry_after)),
            )
            return False
        est = self._start_estimate(layout, cfg, state, account, now)
        adm["last_est"] = est
        remaining = min((h.remaining_s(now) for h in run_hosts), default=None)
        self._admission_manage_queued(
            loop, layout, cfg, state, queued, block_end, est, now, remaining
        )
        if cfg.successor_nice > 0:
            # parked successors are safe by construction: they queue behind other work and
            # only a promotion (nice 0) lets them run, so no estimate is needed
            adm["streak"] = 0
            return True
        if now >= block_end:
            adm["streak"] = 0
            LOGGER.info(
                "[pool %s] admission: block over (since %s): submitting a successor",
                cfg.name,
                time.strftime("%H:%M", time.localtime(block_end)),
            )
            return True
        if est is None:
            LOGGER.warning(
                "[pool %s] admission: no start estimate (sbatch --test-only failed): "
                "falling back to the successor gate",
                cfg.name,
            )
            return not self._successor_held(layout, cfg, state, running, busy, account, now)
        threshold = block_end + cfg.successor_wait_margin_s
        wanted = est >= threshold
        streak = int(adm.get("streak") or 0)
        adm["streak"] = streak + 1 if wanted else 0
        LOGGER.info(
            "[pool %s] admission: predicted start %s, block ends %s, threshold %s: %s",
            cfg.name,
            time.strftime("%H:%M", time.localtime(est)),
            time.strftime("%H:%M", time.localtime(block_end)),
            time.strftime("%H:%M", time.localtime(threshold)),
            "submit" if wanted else "wait",
        )
        if not wanted:
            return False
        return adm["streak"] >= max(1, int(cfg.successor_debounce))

    def _create_host(
        self,
        loop: MonitorLoop,
        layout: PoolLayout,
        cfg: PoolHostConfig,
        account: str | None = None,
        not_before: float | None = None,
    ) -> str:
        from oellm_autoexp.monitor.loop import JobRecord, JobRuntime

        base = layout.load_host_definition()
        hid = layout.allocate_host_id()
        hdir = layout.host_dir(hid)
        name = f"{cfg.name}_{hid}"
        env = dict(base.slurm.env or {})
        env["AUTOEXP_POOL_DIR"] = str(layout.root)
        env["AUTOEXP_POOL_HOST"] = hid
        if not_before:
            # earliest moment this allocation may take the run (block end of the host that
            # trains it now). The supervisor gives the allocation back in ~3 s if SLURM starts
            # it earlier anyway -- a 516-node host released after 3 s costs ~120 core-h, after
            # 50 s (one monitor poll) ~2,000 (JUPITER 2026-11-17, jutil: exact seconds, no
            # minimum quantum).
            env["AUTOEXP_NOT_BEFORE_TS"] = f"{int(not_before)}"
        sbatch = copy.deepcopy(base.slurm.sbatch)
        # The new allocation avoids every node known to be bad NOW: the host
        # config's own list (its exclude_file re-read, e.g. the JUPITER fleet list
        # of a *_autoexclude_pool_host config) plus the pool's exclude_nodes
        # (pool_ctl exclude, which every pool has, autoexclude or not). The union
        # is baked into the clone and its exclude_file dropped, because rendering
        # would otherwise REPLACE the list with the file's content alone.
        excluded = self._host_excludes(layout, base)
        if excluded:
            sbatch_set(sbatch, "exclude", ",".join(excluded))
        if account:
            sbatch_set(sbatch, "account", account)
        if cfg.successor_nice > 0:
            # parked: low priority, keeps queue age (nice resets nothing)
            sbatch_set(sbatch, "nice", str(int(cfg.successor_nice)))
        cap = self._caps.get(str(layout.root), {}).get(
            account or str(sbatch_get(sbatch, "account"))
        )
        host_s = parse_slurm_time(getattr(sbatch, "time", None))
        if cap and (host_s is None or cap < host_s):
            sbatch.time = format_slurm_time(cap)  # budget cut: the account's QOS wall
        slurm = replace(
            base.slurm,
            name=name,
            script_path=str(hdir / "host.sbatch"),
            env=env,
            sbatch=sbatch,
            exclude_file=None,
        )
        definition = replace(
            base,
            name=name,
            slurm=slurm,
            pool_dir=None,
            metadata={
                **dict(base.metadata or {}),
                "pool_role": POOL_ROLE_HOST,
                "pool_dir": str(layout.root),
                "pool_host_id": hid,
                **({"pool_host_account": account} if account else {}),
            },
        )
        record = JobRecord(
            job_id=f"{pool_tag(cfg.name)}.{hid}",
            definition=definition,
            runtime=JobRuntime(submitted=False),
        )
        loop._store.upsert(record)
        LOGGER.info(
            "[pool %s] created host %s (%s nodes%s%s%s)",
            cfg.name,
            hid,
            sbatch.nodes,
            f", account {account}" if account else "",
            f", wall {sbatch.time} (capped QOS)"
            if cap and sbatch.time == format_slurm_time(cap)
            else "",
            f", {len(excluded)} node(s) excluded" if excluded else "",
        )
        return hid

    # --- requests from pool_ctl ---------------------------------------------
    def _process_requests(self, loop: MonitorLoop, layout: PoolLayout, state: dict) -> None:
        try:
            paths = sorted(p for p in layout.requests_dir.glob("*.json"))
        except OSError:
            return
        for path in paths:
            try:
                request = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            op = request.get("op")
            result = "ok"
            try:
                if op == "close":
                    state["closed"] = True
                elif op == "open":
                    state["closed"] = False
                elif op == "cancel":
                    targets = request.get("targets") or [str(request.get("target", ""))]
                    result = self._cancel_targets(loop, layout, [str(t) for t in targets])
                elif op == "adopt":
                    result = self._adopt(loop, layout, state, request)
                elif op == "drain":
                    for hid in request.get("hosts") or [
                        h.hid for h in self._hosts.get(str(layout.root), {}).values()
                    ]:
                        self._control(layout, hid, "drain", "pool_ctl drain")
                else:
                    result = f"unknown op {op!r}"
            except Exception as exc:  # pragma: no cover - never let a request kill the poll
                result = f"error: {exc}"
            LOGGER.info("[pool] request %s: %s -> %s", path.name, request, result)
            done = layout.requests_dir / "done"
            done.mkdir(exist_ok=True)
            request["result"] = result
            request["processed_ts"] = time.time()
            _atomic_write(done / path.name, json.dumps(request))
            path.unlink(missing_ok=True)

    def _cancel_targets(self, loop: MonitorLoop, layout: PoolLayout, targets: list[str]) -> str:
        matched = []
        for record in loop._store.load_all():
            if not self.is_run(record):
                continue
            if str(PoolLayout(record.definition.pool_dir).root) != str(layout.root):
                continue
            rid = record.runtime.runtime_job_id
            if {record.job_id, rid, record.definition.name} & set(targets):
                if rid:
                    self.cancel(rid)
                loop._store.mark_finished(record.job_id, "cancelled")
                matched.append(record.job_id)
        return f"cancelled {matched}" if matched else f"no active job matches {targets}"


def _import_registry() -> None:
    import oellm_autoexp.monitor.actions  # noqa: F401
    import oellm_autoexp.monitor.conditions  # noqa: F401
    import oellm_autoexp.monitor.submission  # noqa: F401
    import oellm_autoexp.config.conditions  # noqa: F401
    import oellm_autoexp.slurm_gen  # noqa: F401


__all__ = [
    "DEFAULT_RANK_PATTERN",
    "PoolHostConfig",
    "PoolLayout",
    "PoolManager",
    "RunState",
    "check_fits_host",
    "create_or_update_pool",
    "parse_slurm_time",
    "read_run_state",
    "register_pool_in_session",
    "render_step_script",
    "submit_request",
]
